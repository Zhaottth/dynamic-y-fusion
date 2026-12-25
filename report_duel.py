"""离线展示同参数量实验。报告由实际逐次成绩重新核对，推理包不含训练语料。"""
from pathlib import Path
import json
import math
import statistics as st
import sys
import zipfile

from report_abc import table
from report_memory import CSS
from summarize_time import read

NAMES={"plain_drop":"Transformer 原版","scale_drop":"Transformer 注意力头 Y","a_drop":"Transformer 九处 Y",
       "lstm":"普通 LSTM","cell":"LSTM 逐通道 Y","group":"LSTM 四组 Y","whole":"LSTM 整层 Y"}
MODS=("cell","group","whole")
MEASURES=(("accuracy","准确率"),("ppl","原始困惑度"),("adjusted_ppl","校准困惑度"))


def verify(folder,meta):
    sm={r["variant"]:r for r in read(folder/"summary.csv")}
    idx={(r["variant"],int(r["seed"])):r for r in read(folder/"scores.csv")}
    pairs={(r["variant"],r["reference"]):r for r in read(folder/"pairs.csv")}
    pos=read(folder/"positions.csv")
    assert len(sm)==7 and len(idx)==28 and len(pairs)==24 and len(pos)==112
    for (v,s),r in idx.items():
        assert (folder/r["file"]).stat().st_size==meta["size"]
        bins=[k for k in pos if k["variant"]==v and int(k["seed"])==s]
        assert sum(int(k["hits"]) for k in bins)==int(r["hits"])
        assert sum(int(k["total"]) for k in bins)==int(r["total"])==111488
        assert math.isclose(float(r["accuracy"]),100*int(r["hits"])/int(r["total"]))
        assert math.isclose(float(r["adjusted_ppl"]),math.exp(float(r["adjusted_loss"])))
    for (v,ref),p in pairs.items():
        for key,_ in MEASURES:
            actual=[float(idx[v,s][key]) for s in meta["seeds"]]
            d=[k-float(idx[ref,s][key]) for k,s in zip(actual,meta["seeds"])]
            assert abs(st.mean(actual)-float(sm[v][key]))<1e-8
            assert abs(st.mean(d)-float(p[key+"_diff"]))<1e-8
            assert sum((k>0 if key=="accuracy" else k<0) for k in d)==int(p[key+"_wins"])
    return sm,pairs,idx,pos


def paired(pairs):
    items=[]
    for ref in ("lstm","plain_drop","scale_drop","a_drop"):
        rows=[]
        for v in MODS:
            p=pairs[v,ref]
            row=[NAMES[v]]
            for k,_ in MEASURES:
                diff=float(p[k+"_diff"])
                good=diff>0 if k=="accuracy" else diff<0
                row.append(f'<b class="{"pos" if good else "neg"}">{diff:+.4f}</b>　{p[k+"_wins"]}/4')
            rows.append(row)
        items.append(f'<h3>与{NAMES[ref]}配对</h3>')
        items.append(table(["版本","准确率差 · 胜场","原始困惑度差 · 胜场","校准困惑度差 · 胜场"],rows))
    return "".join(items)


def by_seed(idx,meta):
    out=[]
    for key,title in MEASURES:
        body=[[NAMES[v],*[f'{float(idx[v,s][key]):.4f}'+("%" if key=="accuracy" else "")
                          for s in meta["seeds"]]] for v in NAMES]
        out.append(f'<details><summary>逐次{title}</summary>'+
                   table(["模型",*[f"种子 {s}" for s in meta["seeds"]]],body)+'</details>')
    return "".join(out)


def positions(pos):
    rows=[]
    for v,label in NAMES.items():
        vals=[]
        for start in (1,9,17,33):
            part=[r for r in pos if r["variant"]==v and int(r["start"])==start]
            assert len(part)==4
            vals.append(f'{st.mean(float(k["accuracy"]) for k in part):.3f}%')
        rows.append([label,*vals])
    return table(["模型","1～8","9～16","17～32","33～64"],rows)


def cost(folder,sm,meta):
    times=read(folder/"inference.csv")
    peaks=read(folder/"train_memory.csv")
    assert len(times)==56 and len(peaks)==14
    rows=[]
    traces={(v,s):read(folder/f"duel_{v}_{s}.csv") for v in NAMES for s in meta["seeds"]}
    cutoff=min(10,int(min(float(t[-1]["elapsed"]) for t in traces.values())))
    for v,r in sm.items():
        peak=max(int(k["extra_bytes"]) for k in peaks if k["variant"]==v)
        us=[st.median(float(k["us_per_batch"]) for k in times if int(k["batch"])==b and k["variant"]==v) for b in (1,64)]
        fast=st.mean(math.exp(min(float(k["val_loss"]) for k in traces[v,s] if float(k["elapsed"])<=cutoff)) for s in meta["seeds"])
        rows.append([NAMES[v],f'{float(r["stopped"]):.1f}',f'{float(r["seconds"]):.2f}',f'{fast:.4f}',
                     f'{peak/2**20:.1f}',*[f"{i:,.0f}" for i in us]])
    return table(["模型","停止轮次","训练秒数",f"{cutoff} 秒内验证 PPL","训练 MiB","单条 μs","64 条 μs"],rows)


def gates(folder):
    data=read(folder/"gates.csv")
    assert len(data)==32
    rows=[]
    for v in MODS:
        part=[k for k in data if k["variant"]==v]
        d=[st.mean(float(k["mean_distance"]) for k in part if int(k["layer"])==i) for i in (1,2)]
        drops=[st.mean(float(k[col]) for k in part) for col in ("off_drop_pp","off_loss_increase")]
        rows.append([NAMES[v],*[f"{v:.3f}" for v in d],*[f"{v:+.4f}" for v in drops]])
    return table(["方案","第一层 |Y−1|","第二层 |Y−1|","关掉后准确率下降","关掉后交叉熵增加"],rows)


def render(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    manifest=json.loads((folder/"models"/"models.json").read_text(encoding="utf8"))
    sm,pairs,idx,pos=verify(folder,meta)
    best=max(sm,key=lambda v:float(sm[v]["accuracy"]))
    lowest=min(sm,key=lambda v:float(sm[v]["adjusted_ppl"]))
    gap=max(abs(int(k["hit_difference"])) for k in idx.values())
    body=[]
    for v,label in NAMES.items():
        row=[label]
        for k,_ in MEASURES:
            val=float(sm[v][k])
            win=max if k=="accuracy" else min
            txt=f"{val:.4f}"+("%" if k=="accuracy" else "")
            row.append(f'<b class="pos">{txt}</b>' if val==win(float(a[k]) for a in sm.values()) else txt)
        row.append(f'{float(sm[v]["temperature"]):.3f}')
        body.append(row)
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
          '<meta name="viewport" content="width=device-width,initial-scale=1">',
          f'<title>LSTM 加上动态 Y 后，能超过 Transformer 吗？</title><style>{CSS}</style><main>',
          '<header><small>TINY SHAKESPEARE　/　28 次训练　/　每版 251,681 个参数</small>'
          '<h1>LSTM 加上 Y 后，能超过 Transformer 吗？</h1>'
          f'<p>平均测试准确率最高的是{NAMES[best]}，为 {float(sm[best]["accuracy"]):.4f}%。'
          f'平均校准困惑度最低的是{NAMES[lowest]}，为 {float(sm[lowest]["adjusted_ppl"]):.4f}。</p></header>',
          '<section><h2>一　相同参数量下的测试表现</h2>'
          '<p>每个版本独立重训四次，按相同种子配对。准确率考察第一候选，困惑度 PPL 考察分给正确字符的概率。'
          '困惑度越低越好。三个 Transformer 对照分别为原版、每头调节注意力结果和九处调节隐藏通道。</p>',
          table(["版本","准确率 ↑","原始 PPL ↓","校准 PPL ↓","平均温度"],body),
          '<p class="note">每份权重按最低验证损失选出，温度也仅在验证集拟合。校准只调整概率分布，保留类别排序。'
          '分数按四个种子取算术平均。绿色粗体标出各列最佳值。</p>',
          by_seed(idx,meta),'</section>',
          '<section><h2>二　Y 本身带来了多少变化？</h2>'
          '<p>先和普通 LSTM 对照，再和三种 Transformer 对照。各列给出动态版减对照的均值及四次配对胜场。'
          '准确率差以百分点表示，正数为改善。困惑度差以 PPL 表示，负数为改善。</p>',paired(pairs),'</section>',
          '<section><h2>三　按窗口内已读字符数分组</h2>',positions(pos),
          '<p class="note">四列是同一测试集不同字符位置的准确率。各窗口从头开始，不跨窗口传递状态。'
          '各组目标字符不同，因此不宜把相邻两列差值直接视为延长上下文的因果效果。</p></section>',
          '<section><h2>四　调节作用在哪里？</h2>'
          '<p>把一层 LSTM 看作一个处理单元，先算隐藏向量 h，再将 (h, Y) 交给层间投影或字符输出层。'
          '下一层接收 <code>W(h ⊙ Y) + b</code>。原有单元状态和时间递推路径保持原样。</p>'
          '<p>逐通道版使用 <code>Yᵢ = 1 + tanh(Uᵢ hᵢ)</code>。四组版把每层通道均分为四组，'
          '对组内的 Uᵢ hᵢ 求和后再取 tanh，组内共享同一个 Y。整层版只分一组。每个样本和位置都独立计算，Y 在 0～2 之间。</p>'
          '<p>原有 LSTM 的输入偏置和循环偏置只以和进入门计算。取输入门这两段偏置之差的一半作为 U。'
          '初始化时把这两段分别设成原来和的一半，令 U 为 0。所有 LSTM 从完全相同的参数与输出起步。</p>',
          gates(folder),'<p class="note">|Y−1| 在验证集前 64 个窗口上取均值。后两列使用完整验证集，'
          '临时将训练好的 Y 设为 1，保留所有其他权重。准确率变化以百分点计。模型依赖 Y 的程度和独立训练能获得多少提升是两个不同的问题。</p></section>',
          '<section><h2>五　资源和公平性</h2>',cost(folder,sm,meta),
          f'<p class="note">显卡为 {meta["gpu"]}。训练时间含训练、验证和保存。固定时间列取预算内完整轮次中的最低验证困惑度。'
          '训练显存用种子 42 单独复跑前两轮，取 PyTorch 已分配量峰值减语料加载后基线，含梯度、优化器和第二轮缓存的快照，'
          '排除驱动、验证和闲置缓存。推理是 64 字符完整前向，不用跨步缓存。预热 20 次后连续测 100 次，取四组均摊耗时的中位数。</p>'
          '<p>语料按顺序划分为训练 80%、验证 10%、测试 10%，每个模型测试 111,488 个字符位置。窗口长度 64，批量 64。'
          '两层 LSTM 的嵌入维度 128，隐藏层宽度 112 和 128，层间投影宽度 96。两层 Transformer 宽度 96、4 头。'
          '训练时 LSTM 在两个隐藏输出后使用 10% Dropout，Transformer 在残差支路输出使用相同比例。'
          '相同种子配对数据顺序，四种 LSTM 严格共享初值，不同架构的矩阵形状和计算量不同。</p>'
          '<p>验证交叉熵累计降低 0.002 计为改善。连续 4 轮未改善则恢复最佳参数和 AdamW 状态，学习率由 0.002 降为 0.0005，'
          '第二次停滞降至 0.000125，再连续 6 轮停滞则停止。历史实验使用过相同测试文本。本实验不能推断长文本、问答或大模型的排名。</p>'
          f'<p>推理包每个版本按校准后的验证交叉熵保留一份模型，默认候选为{NAMES[manifest["default"]]}。'
          f'已将温度合并到读出层。因 FP32 舍入，合并前后各次测试最多相差 {gap} 个命中。运行 <code>python predict_duel.py</code> 可比较七个模型。</p><nav>']
    for f,name in (("summary.csv","汇总"),("scores.csv","逐次测试"),("pairs.csv","配对结果"),("positions.csv","分位置结果"),
                   ("gates.csv","Y 统计"),("inference.csv","推理耗时"),("train_memory.csv","训练显存"),
                   ("config.json","设置"),("models/models.json","推理清单")):
        page.append(f'<a href="{f}">{name}</a>')
    page.append('</nav></section></main></html>')
    (folder/"Duel.html").write_text("\n".join(page),encoding="utf8")
    print(folder/"Duel.html")


def package(folder):
    root=Path(__file__).resolve().parent
    out=folder/"LSTM-Transformer.zip"
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("predict_duel.py","model.py","sequence_model.py","memory_scan.py","memory_neuron.py",
                     "context_head.py","budget_model.py","lstm_gain.py"):
            z.write(root/name,name)
        for name in ("Duel.html","summary.csv","scores.csv","pairs.csv","positions.csv","gates.csv","inference.csv",
                     "train_memory.csv","config.json","models/models.json",*[f"models/{v}.f32" for v in NAMES]):
            z.write(folder/name,name)
        info="""解压后用浏览器打开 Duel.html。
离线推理需要 Python 和 PyTorch，可以在 CPU 上运行。无需下载语料。
python predict_duel.py --text "To be, or not to be"
默认比较七个模型的下一个英文字符预测。可加 --model whole 仅查看整层 Y。
lstm 为普通 LSTM，cell 为逐通道 Y，group 为四组共享 Y，whole 为整层共用 Y。
plain_drop 为原版 Transformer，scale_drop 调节注意力头，a_drop 在九处调节通道。
输入仅限字符表内的英文字符，读取最后 64 个字符。每种版本按验证集选择一份权重，温度已合入读出层。
报告给出四次训练平均成绩。推理包不包括训练语料和训练程序。工作区内双击 run_duel.cmd 可复跑。
"""
        z.writestr("README.txt",info.encode("utf-8-sig"))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    print(out)


if __name__=="__main__":
    results=Path(__file__).resolve().parent/"results"
    target=Path(sys.argv[1]) if len(sys.argv)>1 else max(results.glob("duel_*"))
    render(target)
    package(target)
