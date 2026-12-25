"""从现成的 CSV 生成离线报告，使用 Python 标准库。"""
import json
import math
import statistics as stats
import sys
from pathlib import Path

from report_abc import table
from summarize_time import read

NAMES = {"plain":"普通 Transformer", "unit":"保留旧 Z，Y 固定为 1",
         "agreement":"① 新旧一致性", "energy":"② 相对活跃度", "history":"③ 历史 Y"}
COLORS = {"plain":"#344355","unit":"#12806e","agreement":"#b95c15",
          "energy":"#355fc1","history":"#94459c"}


def label(name):
    return f'<span class="key" style="--ink:{COLORS[name]}">{NAMES[name]}</span>'


def diff(n):
    style = "good" if n>0 else "bad"
    return f'<strong class="{style}">{n:+.3f}</strong>'


def read_data(folder, meta):
    summary = {(r["selection"],r["variant"]):r for r in read(folder/"summary.csv")}
    scores = read(folder/"scores.csv")
    lookup = {(r["selection"],r["variant"],int(r["seed"])):r for r in scores}
    assert len(scores) == len(lookup) == 40 and len(summary) == 10
    for (pick,v),r in summary.items():
        group = [lookup[pick,v,s] for s in meta["seeds"]]
        assert all(int(k["weight_bytes"]) == meta["bytes"]["transformer"] for k in group)
        assert math.isclose(float(r["accuracy"]),stats.mean(100*int(k["hits"])/int(k["total"]) for k in group))
        for base in ("unit","plain"):
            deltas = [float(k["accuracy"])-float(lookup[pick,base,int(k["seed"])]["accuracy"]) for k in group]
            assert abs(stats.mean(deltas)-float(r[base+"_pp"])) < 1e-8
            assert sum(d>0 for d in deltas)==int(r[base+"_wins"])
    return summary


def score_table(summary,pick):
    data = []
    for v in NAMES:
        r = summary[pick,v]
        data.append([label(v),f'{float(r["accuracy"]):.3f}%',
                     "—" if v=="plain" else diff(float(r["plain_pp"])),
                     "—" if v=="unit" else diff(float(r["unit_pp"])),
                     "—" if v=="unit" else f'{r["unit_wins"]}/4',f'{float(r["ppl"]):.3f}'])
    return table(["版本","测试准确率","比普通版","比固定 Y","胜固定 Y","困惑度 ↓"],data)


def curves(folder, meta):
    lines = []
    for seed in meta["seeds"]:
        traces = {v:read(folder/f"transformer_{v}_{seed}.csv") for v in NAMES}
        assert all(t[-1]["action"]=="stop" for t in traces.values())
        last = max(map(len,traces.values()))
        # 主图覆盖每条轨迹的所有轮次，不补齐提前停止的曲线。
        lo = math.floor(min(float(r["val_accuracy"]) for t in traces.values() for r in t)/5)*5
        hi = math.ceil(max(float(r["val_accuracy"]) for t in traces.values() for r in t)/5)*5
        def xval(step):
            return 48+722*(step-1)/(last-1)
        def yval(acc):
            return 262-236*(acc-lo)/(hi-lo)
        items = [f'<details {"open" if seed==meta["seeds"][0] else ""}><summary>种子 {seed} 的验证准确率</summary>',
                 '<div class="scroll"><svg viewBox="0 0 795 300" role="img" aria-label="每轮验证准确率">'
                 '<rect width="795" height="300" rx="8" fill="#f6f8fa"/>']
        for tick in range(lo,hi+1,5):
            y = yval(tick)
            items.append(f'<path d="M48 {y} H770" stroke="#dee6ec"/><text x="39" y="{y+4}" text-anchor="end">{tick}%</text>')
        for tick in (1,last//4,last//2,3*last//4,last):
            items.append(f'<text x="{xval(tick)}" y="284" text-anchor="middle">{tick}轮</text>')
        for v,t in traces.items():
            best = int(t[-1]["best_acc_epoch"])
            points = [(xval(int(r["epoch"])),yval(float(r["val_accuracy"]))) for r in t]
            xy = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
            items.append(f'<polyline points="{xy}" fill="none" stroke="{COLORS[v]}" stroke-width="1.9"/>')
            for i,((x,y),r) in enumerate(zip(points,t),1):
                text = f'{NAMES[v]} · 第 {i} 轮 · {float(r["val_accuracy"]):.3f}%'
                items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{4 if i==best else 3}" '
                             f'fill="{COLORS[v]}" fill-opacity="{1 if i==best else 0}"><title>{text}</title></circle>')
        items.append('</svg></div></details>')
        lines.append("".join(items))
    return "".join(lines)


def costs(folder, summary):
    speed = read(folder/"inference.csv")
    memory = read(folder/"train_memory.csv")
    assert len(speed) == 40 and len(memory) == 10
    body = []
    for v in NAMES:
        r = summary["acc",v]
        values = [label(v),f'{float(r["stop_epoch"]):.1f}',f'{float(r["seconds"]):.2f}']
        peaks = [int(o["extra_bytes"]) for o in memory if o["variant"]==v]
        assert len(peaks)==2 and min(peaks)>0
        values.append(f'{max(peaks)/2**20:.1f}')
        for b in (1,64):
            rows = [o for o in speed if o["variant"]==v and int(o["batch"])==b]
            assert len(rows)==4
            values.append(f'{stats.median(float(o["us_per_batch"]) for o in rows):,.0f}')
            if b==64:
                values.append(f'{max(int(o["extra_bytes"]) for o in rows)/2**20:.1f}')
        body.append(values)
    return table(["版本","停止轮次","训练秒数","训练峰值 MiB","单条 μs","64 条 μs","64 条临时 MiB"],body)


def activity(folder):
    gates,ablation = read(folder/"gains.csv"),read(folder/"ablation.csv")
    assert len(gates)==4*4*13 and len(ablation)==16
    body = []
    for v in list(NAMES)[1:]:
        rows = [r for r in gates if r["variant"]==v]
        n = sum(int(r["count"]) for r in rows)
        distance = sum(int(r["count"])*float(r["mean_abs_from_one"]) for r in rows)/n
        low,high = [100*sum(int(r[col]) for r in rows)/n for col in ("low","high")]
        at_limit = 100*sum(int(r["exact_zero"])+int(r["exact_two"]) for r in rows)/n
        gap = stats.mean(float(r["drop_pp"]) for r in ablation if r["variant"]==v)
        body.append([label(v),f'{distance:.3f}',f'{low:.1f}%',f'{high:.1f}%',f'{at_limit:.1f}%',f'{gap:+.2f}'])
    return table(["版本","Y 离 1 的平均距离","Y ≤ 0.05","Y ≥ 1.95","恰为 0 或 2","关闭后下降（百分点）"],body)


def render(folder):
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    summary = read_data(folder,meta)
    rules = list(NAMES)[2:]
    primary = {v:summary["acc",v] for v in NAMES}
    best = max(rules, key=lambda v:float(primary[v]["accuracy"]))
    r = primary[best]
    stops = [int(row["stop_epoch"]) for row in read(folder/"scores.csv")]
    paired = [[label(v),*primary[v]["unit_by_seed"].split(" / "),
               f'{float(primary[v]["unit_sd_pp"]):.3f}'] for v in rules]
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#182d41;
    font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}
    main{max-width:1080px;margin:auto;padding:28px 16px 60px}header,section{padding:clamp(16px,3vw,30px);
    background:white;margin:0 0 16px;border-radius:14px}header{background:#122f45;color:#f7fbff}
    header small{color:#a1ecd6;letter-spacing:.1em}h1{font-size:clamp(25px,4vw,36px);margin:10px 0}
    h2{margin:0 0 12px;font-size:21px}h3{font-size:16px;margin-bottom:10px}p{margin:10px 0}
    .scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
    th,td{text-align:right;white-space:nowrap;border-bottom:1px solid #e1e9ec;padding:10px 12px}
    td:first-child,th:first-child{text-align:left}th{font-size:14px;background:#edf3f6}
    tr:hover td{background:#f6f9fb}.key{display:inline-block;color:var(--ink);font-weight:600}
    .key:before{content:'';display:inline-block;width:9px;height:9px;background:var(--ink);border-radius:50%;margin-right:7px}
    .good,a,summary{color:#006a59}.bad{color:#a4442b}.note{font-size:14px;color:#51697c}
    summary{cursor:pointer;margin:14px 0 8px}.legend{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:14px}
    svg{display:block;min-width:590px;width:100%;height:auto}circle:hover{fill-opacity:1}text{font-size:12px;fill:#425e72}
    code{font-family:Consolas,monospace;font-size:15px}a{margin-right:1em}
    @media print{body{background:white}main{padding:0}section{break-inside:avoid}}
    """
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>三种动态 Y 的收敛对照</title><style>{css}</style><main>',
            '<header><small>TRANSFORMER　/　下一个字符预测　/　4 个配对种子</small>'
            '<h1>保留旧 Z 后，三种 Y 哪种更有效？</h1>'
            f'<p>三种动态规则里，{NAMES[best][2:]}的平均测试准确率最高，为 {float(r["accuracy"]):.3f}%。'
            f'它比同结构固定 Y 版高 {float(r["unit_pp"]):.3f} 个百分点，'
            f'相对普通版的差值为 {float(r["plain_pp"]):+.3f} 个百分点。</p></header>'
            if float(r["unit_pp"])>0 else
            '<header><small>TRANSFORMER　/　下一个字符预测　/　4 个配对种子</small>'
            '<h1>三种动态 Y 均未超过同结构固定 Y 对照</h1>'
            f'<p>三种动态规则里，{NAMES[best][2:]}的平均测试准确率最高，为 {float(r["accuracy"]):.3f}%。'
            f'相对同结构固定 Y 版的差值为 {float(r["unit_pp"]):+.3f} 个百分点，'
            f'相对普通版的差值为 {float(r["plain_pp"]):+.3f} 个百分点。</p></header>',
            '<section><h2>01　收敛后的预测表现</h2>'
            '<p>普通版沿用原有 Transformer。另四版都把旧 Z 加回线性计算结果，'
            '其中一版把 Y 固定为 1，用来单独检验动态调节的收益。</p>',
            score_table(summary,"acc"),
            '<p class="note">主结果采用验证准确率最高的轮次，同分时取验证损失较低者。差值单位为百分点，'
            '正数表示高于列名中的对照。胜场按同种子配对，比固定 Y 更准计一胜。困惑度越低越好。</p>',
            '<h3>四次配对相对固定 Y 的差值</h3>',
            table(["规则",*[f"种子 {s}" for s in meta["seeds"]],"差值标准差"],paired),
            '<details><summary>改用验证损失最低的轮次，结果如何？</summary>',
            score_table(summary,"loss"),
            '<p class="note">两种选模规则使用同一训练轨迹，不能视为两次独立重复。</p></details></section>',
            '<section><h2>02　时间和显存</h2>',costs(folder,summary),
            f'<p class="note">20 次训练均在第 {min(stops)}～{max(stops)} 轮之间达到停止条件。'
            '训练秒数包含训练、验证和保存。训练显存为独立复测值，使用种子 42、批量 64，按相同顺序复跑前两轮，'
            '取 PyTorch 分配峰值减加载语料后的基线。包含模型、梯度和优化器，第二轮还保留第一轮的参数和优化器快照。'
            '不计验证、驱动及分配器空闲缓存。推理用 64 字符窗口完整前向，输入已在显卡。每组预热 20 次后连续执行 100 次，'
            '表中给出四组均摊推理耗时的中位数，以及 64 条整批推理最高额外显存。显存含输出和临时工作区。</p></section>',
            '<section><h2>03　训练后的模型有没有用到 Y？</h2>',activity(folder),
            '<p class="note">前四项统计来自验证集前 64 个窗口的所有内部输出，按 Y 元素数量加权，不含最终字符分类层。'
            '最后一列保留已训练的权重，在完整验证集临时将 Y 固定为 1，计算关闭前减关闭后的准确率。'
            '下降大表示模型依赖 Y，实际收益仍要看第一张表中与重新训练的固定 Y 版的比较。</p></section>',
            '<section><h2>04　逐轮验证准确率</h2><div class="legend">',
            *(label(v) for v in NAMES),'</div><p class="note">横轴为轮次，实心点标记入选轮次。'
            '鼠标移到曲线上可看每轮成绩，各曲线在模型停止训练时结束。</p>',
            curves(folder,meta),'</section>',
            '<section><h2>05　计算规则与控制条件</h2>'
            '<p>每个神经元先用上游 Y 算出 <code>D = W(X ⊙ Y入) + b</code>，'
            '再取 <code>Z新 = Z旧 + D</code>，同时输出 Z新 和 Y新。新 Y 交给下游使用。'
            '下面的 ε 为 0.000001，输入端 Y 默认为 1。</p>'
            '<p>① 新旧一致性　<code>Y新 = 1 + 2 Z旧 D / (Z旧² + D² + ε)</code></p>'
            '<p>② 相对活跃度　<code>Y新 = 1 + (Z新² − E) / (Z新² + E + ε)</code>。'
            'E 是当前位置各输出通道 Z新² 的平均值，Q、K、V 分别计算。</p>'
            '<p>③ 历史 Y　<code>Y新 = clip(Y旧 + (Z新 − Z旧) / (|Z新| + |Z旧| + ε), 0, 2)</code></p>'
            '<p>旧状态来自同一位置的上游通道。Q/K/V 和前馈扩宽层把输入分别复制 3 和 4 份。'
            '注意力输出和前馈收缩层使用各自子层入口的旧 Z、旧 Y。层间投影保留输入状态。'
            '字符输出层没有与隐藏层一一对应的旧状态，因此从 (0, 1) 开始，预测只读最终 Z。'
            '所有版本均保留相同的线性偏置。</p>'
            f'<p>各版使用 {meta["bytes"]["transformer"]//4:,} 个 FP32 参数，Y 无新增参数。'
            '两层、宽度 96、4 个注意力头。Tiny Shakespeare 文本顺序划分为 80% 训练、10% 验证、10% 测试。'
            '批量 64，主干初值和数据顺序配对。每次测试 111,488 个字符位置。</p>'
            '<p>验证准确率上升至少 0.05 个百分点或交叉熵下降至少 0.002 视为改善。连续 4 轮未改善则恢复最佳验证准确率'
            '时的参数和 AdamW 状态，学习率由 0.002 降至 0.0005，第二次降至 0.000125，再连续 6 轮未改善则停止。'
            '结果仅覆盖一份语料划分和小型模型，同一测试集也用于此前实验。</p>'
            '<p><a href="summary.csv">配对汇总</a><a href="scores.csv">各次成绩</a>'
            '<a href="train_memory.csv">训练显存</a><a href="inference.csv">推理记录</a><a href="gains.csv">各层 Y</a>'
            '<a href="ablation.csv">关闭 Y</a><a href="config.json">设置</a></p></section></main></html>']
    (folder/"State.html").write_text("\n".join(page),encoding="utf-8")
    print(folder/"State.html")


if __name__=="__main__":
    root = Path(__file__).resolve().parent
    render(Path(sys.argv[1]) if len(sys.argv)>1 else max((root/"results").glob("state_*")))
