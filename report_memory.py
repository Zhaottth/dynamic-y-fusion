"""从固定的 CSV 生成离线中文报告，含曲线和每个配对的实际差值。"""
import json
import math
import statistics as st
import sys
from pathlib import Path

from report_abc import table
from summarize_time import read

NAMES = {"plain":"原版 Transformer","current":"A　当前位置","lag":"B　上一位置",
         "recurrent":"C　学习记忆系数","fixed":"固定记忆系数 0.8"}
COLORS = dict(zip(NAMES,("#344055","#197662","#2062b1","#9d4592","#be581b")))
SECTIONS = ("", "match_")


def rule(v):
    return v.removeprefix("match_")


def group(prefix):
    return ["plain"]+[prefix+v for v in list(NAMES)[1:]]


def label(v):
    return f'<span class="key" style="--ink:{COLORS[rule(v)]}">{NAMES[rule(v)]}</span>'


def diff(val):
    val=float(val)
    return f'<b class="{"pos" if val>0 else "neg" if val<0 else ""}">{val:+.3f}</b>'


def checked(folder,meta):
    scores=read(folder/"scores.csv")
    summary=read(folder/"summary.csv")
    idx={(r["selection"],r["variant"],int(r["seed"])):r for r in scores}
    rows={(r["selection"],r["variant"]):r for r in summary}
    assert len(scores)==len(idx)==72 and len(rows)==len(summary)==18
    traces={}
    for (selection,v),r in rows.items():
        paired=[]
        accuracies=[]
        for seed in meta["seeds"]:
            entry=idx[selection,v,seed]
            size=meta["bytes_by_variant"][v]
            assert int(entry["weight_bytes"])==size==int(r["parameters"])*4
            ref=idx[selection,"plain",seed]
            assert int(entry["total"])==int(ref["total"])==meta["windows"][2]*meta["config"]["length"]
            paired.append(100*(int(entry["hits"])-int(ref["hits"]))/int(ref["total"]))
            accuracies.append(100*int(entry["hits"])/int(entry["total"]))
            if selection=="acc":
                trace=read(folder/f"transformer_{v}_{seed}.csv")
                assert trace[-1]["action"]=="stop" and len(trace)==int(entry["stop_epoch"])
                traces[v,seed]=trace
        assert abs(st.mean(accuracies)-float(r["accuracy"]))<1e-9
        assert abs(st.mean(paired)-float(r["plain_pp"]))<1e-9
        assert sum(d>0 for d in paired)==int(r["plain_wins"])
        assert " / ".join(f"{d:+.4f}" for d in paired)==r["plain_paired"]
    return rows,traces


def accuracy(rows,prefix,selection="acc"):
    body=[]
    for v in group(prefix):
        r=rows[selection,v]
        body.append([label(v),f'{int(r["parameters"]):,}',f'{float(r["accuracy"]):.3f}%',
                     "—" if v=="plain" else diff(r["plain_pp"]),
                     "—" if v=="plain" else r["plain_wins"]+"/4",f'{float(r["ppl"]):.3f}'])
    return table(["方案","参数量","测试准确率","比原版（百分点）","胜原版","困惑度 ↓"],body)


def paired(rows,meta,prefix):
    body=[]
    for v in group(prefix)[1:]:
        r=rows["acc",v]
        body.append([label(v),*[diff(s) for s in r["plain_paired"].split(" / ")],f'{float(r["plain_sd"]):.3f}'])
    return table(["方案",*[f"种子 {s}" for s in meta["seeds"]],"差值标准差"],body)


def compare_c(rows):
    body=[]
    for prefix in SECTIONS:
        r=rows["acc",prefix+"recurrent"]
        body.append(["等参数量" if prefix else "保留全部权重",diff(r["lag_pp"]),r["lag_wins"]+"/4",
                     diff(r["fixed_pp"]),r["fixed_wins"]+"/4"])
    return table(["设计","C 减 B","C 胜 B","C 减固定 0.8","C 胜固定 0.8"],body)


def activity(folder):
    gates,ab=read(folder/"gains.csv"),read(folder/"ablation.csv")
    assert len(gates)==288 and len(ab)==32
    body=[]
    for prefix in SECTIONS:
        for v in group(prefix)[1:]:
            a=[r for r in ab if r["variant"]==v]
            g=[r for r in gates if r["variant"]==v]
            assert len(a)==4 and len(g)==36
            total=sum(int(k["count"]) for k in g)
            def weighted(name):
                return sum(int(k["count"])*float(k[name]) for k in g)/total
            long=rule(v) in ("recurrent","fixed")
            body.append(["等量" if prefix else "完整",label(v),f'{weighted("u_abs"):.3f}',
                         f'{weighted("v_abs"):.3f}' if long else "—",f'{weighted("y_abs"):.3f}',
                         f'{100*sum(int(k["near_bounds"]) for k in g)/total:.2f}%',
                         diff(st.mean(float(k["history_pp"]) for k in a)) if long else "—",
                         diff(st.mean(float(k["all_pp"]) for k in a))])
    return table(["组别","方案","平均 |U|","平均 |V|","平均 |Y−1|","近边界","去掉 V 后下降","关闭 Y 后下降"],body)


def costs(folder,meta,rows,traces):
    speed,mem=read(folder/"inference.csv"),read(folder/"train_memory.csv")
    assert len(speed)==72 and len(mem)==18
    body=[]
    cutoff=min(10,math.floor(min(float(t[-1]["elapsed"]) for t in traces.values())))
    for v in meta["variants"]:
        r=rows["acc",v]
        times=[k for k in speed if k["variant"]==v]
        peaks=[int(k["extra_bytes"]) for k in mem if k["variant"]==v]
        assert len(times)==8 and len(peaks)==2
        early=st.mean(max(float(k["val_accuracy"]) for k in traces[v,s] if float(k["elapsed"])<=cutoff)
                      for s in meta["seeds"])
        body.append(["基准" if v=="plain" else "等量" if v.startswith("match_") else "完整",label(v),
                     f'{float(r["stop_epoch"]):.1f}',f'{float(r["seconds"]):.2f}',f'{early:.3f}%',
                     f'{max(peaks)/2**20:.1f}',*[f'{st.median(float(k["us_per_batch"]) for k in times if int(k["batch"])==b):,.0f}' for b in (1,64)]])
    return table(["组别","方案","停止轮次","训练秒数",f"{cutoff} 秒内验证","训练 MiB","单条 μs","64 条 μs"],body)


def curves(traces,meta,prefix):
    items=['<div class="legend">',*(label(v) for v in NAMES),'</div>']
    for seed in meta["seeds"]:
        data={v:traces[v,seed] for v in group(prefix)}
        count=max(len(t) for t in data.values())
        vals=[float(r["val_accuracy"]) for t in data.values() for r in t]
        lo,hi=math.floor(min(vals)/5)*5,math.ceil(max(vals)/5)*5
        def x(i):
            return 50+(i-1)*732/(count-1)
        def y(a):
            return 261-(a-lo)*236/(hi-lo)
        items.append(f'<details {"open" if seed==meta["seeds"][0] else ""}><summary>种子 {seed}</summary>'
                     '<div class="scroll"><svg viewBox="0 0 812 300" role="img" aria-label="逐轮验证准确率">')
        for acc in range(lo,hi+1,5):
            items.append(f'<path d="M50 {y(acc)} H782" stroke="#d8e0e9"/>'
                         f'<text x="40" y="{y(acc)+4}" text-anchor="end">{acc}%</text>')
        for step in (1,count//4,count//2,count*3//4,count):
            items.append(f'<text x="{x(step)}" y="285" text-anchor="middle">{step}轮</text>')
        for v,t in data.items():
            color=COLORS[rule(v)]
            best=int(t[-1]["best_acc_epoch"])
            xy=[(x(i),y(float(k["val_accuracy"]))) for i,k in enumerate(t,1)]
            line=" ".join(f"{a:.2f},{b:.2f}" for a,b in xy)
            items.append(f'<polyline points="{line}" stroke-width="2" stroke="{color}" fill="none"/>')
            for i,((a,b),k) in enumerate(zip(xy,t),1):
                title=f'{NAMES[rule(v)]} · 第 {i} 轮 · {float(k["val_accuracy"]):.3f}%'
                items.append(f'<circle cx="{a:.2f}" cy="{b:.2f}" r="4" fill="{color}" '
                             f'fill-opacity="{int(i==best)}"><title>{title}</title></circle>')
        items.append('</svg></div></details>')
    return "".join(items)


def locations(folder):
    data=read(folder/"locations.csv")
    assert len(data)==96
    body=[]
    for prefix in SECTIONS:
        for v in group(prefix)[1:]:
            row=["等量" if prefix else "完整",label(v)]
            for site in ("qkv","ff","projections"):
                part = [float(r["drop_pp"]) for r in data if r["variant"]==v and r["site"]==site]
                assert len(part)==4
                row.append(diff(st.mean(part)))
            body.append(row)
    return table(["组别","方案","关闭 Q/K/V 调节","关闭前馈调节","关闭投影调节"],body)


CSS = """
*{box-sizing:border-box}
body{margin:0;color:#182f41;background:#edf2f6;font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}
main{width:min(1100px,100%);padding:24px 14px 60px;margin:auto}
section,header{background:white;border-radius:16px;padding:clamp(16px,3vw,32px);margin-bottom:16px}
header{background:#123545;color:white}header small{letter-spacing:0.10em;color:#9ee7ce}
h1{font-size:clamp(24px,4vw,36px);margin:12px 0}h2{margin:0 0 10px;font-size:22px}
h3{font-size:17px}p{margin:10px 0}.note{font-size:14px;color:#4a6678}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;font-size:15px;white-space:nowrap;border-bottom:1px solid #dee6ed;padding:9px 11px}
th:first-child,td:first-child{text-align:left}th{background:#edf3f7;font-size:14px}
tr:hover td{background:#f4f9fa}.key{font-weight:600;color:var(--ink);display:inline-block}
.key:before{content:'';display:inline-block;background:var(--ink);margin-right:7px;height:9px;width:9px;border-radius:50%}
.pos,a,summary{color:#006657}.neg{color:#ac4a27}details{margin:11px 0}
summary{cursor:pointer;padding:6px 0}svg{display:block;min-width:600px;width:100%;height:auto}
text{font-size:12px;fill:#486071}circle:hover{fill-opacity:1}
.legend,nav{display:flex;gap:8px 20px;flex-wrap:wrap;font-size:14px;margin:12px 0}
code{font:15px Consolas,monospace}a{overflow-wrap:anywhere}
@media print{body{background:white}section{break-inside:avoid}main{padding:0}}
"""


def render(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf-8"))
    rows,traces=checked(folder,meta)
    best=max(group("match_")[1:],key=lambda v:float(rows["acc",v]["accuracy"]))
    winner=rows["acc",best]
    lead=float(winner["plain_pp"])
    stops=list(map(len,traces.values()))
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
          '<meta name="viewport" content="width=device-width, initial-scale=1">',
          f'<title>Transformer 的动态调节与记忆</title><style>{CSS}</style><main>',
          '<header><small>字符预测　/　36 次训练　/　4 个配对种子</small>',
          '<h1>神经元记住过去后，预测更准了吗？</h1>',
          f'<p>在与原版参数相同的四种方案中，{NAMES[rule(best)]} 的平均准确率最高，'
          f'为 {float(winner["accuracy"]):.3f}%，比原版{"高" if lead>0 else "低"} {abs(lead):.3f} 个百分点，'
          f'四个种子中有 {winner["plain_wins"]} 个超过原版。</p></header>',
          '<section><h2>01　与原版同样大小</h2>'
          '<p>每个模型有 251,681 个训练参数，纯 FP32 权重为 1,006,724 字节。动态版本把部分前馈连接的参数转给 U 和 V。</p>',
          accuracy(rows,"match_"),
          '<p class="note">选择验证准确率最高的轮次，同分时选验证损失较低者。表中是同一测试区间四次训练的平均成绩。'
          '差值单位为百分点，胜场与相同种子的原版配对统计。</p>',
          '<h3>各次测试准确率减去原版</h3>',paired(rows,meta,"match_"),
          '<details><summary>改用验证损失最低的轮次</summary>',accuracy(rows,"match_","loss"),
          '<p class="note">两种选法使用同一训练轨迹。</p></details></section>',
          '<section><h2>02　保留原版全部权重</h2>'
          '<p>先复制原版的初始化方式，再为每个隐藏通道加入调节参数。四种改法在训练前的预测都和原版逐项一致。</p>',
          accuracy(rows,""),'<details><summary>各次配对差值及按验证损失选模的结果</summary>',
          paired(rows,meta,""),'<h3>按最低验证损失选模</h3>',accuracy(rows,"","loss"),'</details>',
          '<h3>让模型学习记忆系数，能否超过只看上一步或使用固定系数？</h3>',compare_c(rows),
          '<p class="note">比较独立训练的模型。完整组的 C 多 1,824 个参数，等量组的 C 少 1,824 个前馈连接。'
          '两组各自回答不同问题，共用同一批原版结果。</p></section>',
          '<section><h2>03　Transformer 的哪些位置在使用 Y？</h2>'
          '<p>每次只关闭一组调节，保留原有神经元和注意力计算。数字是完整验证集准确率下降的百分点。'
          '正值表示关闭后表现下降，负值表示关闭后表现提高。</p>',locations(folder),
          '<p class="note">Q/K/V 组包括两层的查询、键和值。前馈组包括两层前馈网络的输入和 GELU 输出。'
          '投影组包括两个块的归一化输出和中间投影的输出。各组影响可能互相依赖，不能相加。'
          '关闭已训练的门只能说明模型对它的依赖。要估计某个位置的单独收益，还需在该位置单独开门并重新训练。</p></section>',
          '<section><h2>04　模型对记忆的依赖</h2>',activity(folder),
          '<p class="note">U、V 取通道平均，Y 取验证集前 64 个窗口所有调节位置的元素平均。'
          '近边界表示 Y ≤ 0.05 或 Y ≥ 1.95。最后两列为完整验证集准确率下降的百分点。'
          '去掉 V 保留上一位置的 U 项，关闭 Y 则将调节系数全设为 1。两者都保留训练好的其他权重。</p></section>']

    page.extend(['<section><h2>05　训练和推理开销</h2>',costs(folder,meta,rows,traces),
          f'<p class="note">全部运行在第 {min(stops)}～{max(stops)} 轮间达到停止条件。训练秒数含验证和保存。'
          '固定秒数一列取预算内已完整记录的最佳验证准确率，按种子平均，未重训或用测试集挑选轮次。'
          '训练显存在种子 42 上单独复测，使用批量 64 的前两轮，取 PyTorch 分配峰值减加载语料后的基线，'
          '包含梯度、优化器和第二轮保留的快照，排除验证、驱动和闲置缓存。'
          '推理为 64 字符完整前向，先预热 20 次再连续计时 100 次，取四次均摊时间的中位数。'
          '图捕获用于训练，推理使用普通前向。等量组前向时重建含零项的稠密矩阵，因此索引和工作区仍有开销。</p></section>',
          '<section><h2>06　逐轮验证曲线</h2><p class="note">实心圆代表主结果入选轮次。鼠标移到数据点可看精确值。</p>',
          '<h3>等参数量</h3>',curves(traces,meta,"match_"),'<h3>保留全部权重</h3>',curves(traces,meta,""),'</section>',
          '<section><h2>07　调节规则与实验条件</h2>'
          '<p>在两个因果 Transformer 块的 9 处隐藏输出上，为每个通道单独学习参数。'
          'X 表示通道输出，下一步计算读取 X × Y。注意力内对 Q、K、V 分别调节，再计算因果注意力。'
          '原有残差与层归一化保持不变，末端字符分类分数不再调节。</p>'
          '<p>A　<code>Y[t] = 1 + tanh(U × X[t])</code></p>'
          '<p>B　<code>Y[t+1] = 1 + tanh(U × X[t])</code></p>'
          '<p>C　<code>Y[t+1] = 1 + tanh(U × X[t] + V × (Y[t] − 1))</code></p>'
          '<p>固定 0.8 版沿用 C 的式子并固定 V。所有可学习 U、V 从 0 开始。B、C 和固定版首位置 Y 为 1，'
          '每个窗口单独初始化，记忆不跨窗口。A 在首位置即可用当前激活。实现用 Y−1 保存状态。</p>'
          '<p>等量组在两层前馈输出矩阵的每一行按固定间距省去连接。A、B 和固定版分别省去 9 和 10 个，'
          'C 每层省去 19 个。省去的参数不保存，索引由代码确定。初始化时各等量版与对应删减后的无调节模型一致。</p>'
          f'<p>显卡为 {meta["gpu"]}。Tiny Shakespeare 按文本顺序划分 80% 训练、10% 验证和 10% 测试。'
          f'验证和测试各预测 {meta["windows"][2]*meta["config"]["length"]:,} 个字符。'
          '两层、4 头、宽度 96、窗口长度 64、批量 64。种子为 42、11、22、33，同种子使用相同数据顺序。'
          'AdamW 初始学习率 0.002。验证准确率提高 0.05 个百分点或交叉熵下降 0.002 算作改善。'
          '连续 4 轮未改善，恢复验证准确率最高轮次的权重和优化器状态，学习率降至 0.0005。'
          '再遇 4 轮停滞则恢复并降至 0.000125，最后连续 6 轮停滞停止。</p>'
          '<p>结论只覆盖本次小模型和语料划分，早停不保证达到理论上限。历史实验也使用过同一测试集。'
          '四个种子衡量训练波动，无法替代多份独立语料。</p><nav>'])
    for key,title in [("summary.csv","配对摘要"),("scores.csv","各次测试"),("locations.csv","分位置关闭"),
                      ("ablation.csv","记忆与调节"),("gains.csv","各层 Y"),("train_memory.csv","训练显存"),
                      ("inference.csv","推理耗时"),("config.json","实验设置")]:
        page.append(f'<a href="{key}">{title}</a>')
    page.append('</nav></section></main></html>')
    path=folder/"Memory.html"
    path.write_text("\n".join(page),encoding="utf-8")
    print(path)


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    render(Path(sys.argv[1]) if len(sys.argv)>1 else max((root/"results").glob("memory_*")))
