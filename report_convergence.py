"""读取已评分的结果，生成离线收敛曲线和逐种子成绩。"""
import json
import math
import sys
from pathlib import Path

from report_abc import table
from summarize_time import read

LABELS = {"rnn":"RNN", "lstm":"LSTM", "transformer":"Transformer"}


def chart(folder, arch, seed):
    series = [read(folder / f"{arch}_{v}_{seed}.csv") for v in ("plain","compact")]
    last = max(map(len, series))
    start = max(1, min(len(t) for t in series)//2)
    tail = [float(r["val_accuracy"]) for t in series for r in t[start-1:]]
    lo, hi = math.floor(min(tail)*2)/2, math.ceil(max(tail)*2)/2
    def xy(row):
        x = 48 + 392*(int(row["epoch"])-start)/(last-start)
        y = 154 - 128*(float(row["val_accuracy"])-lo)/(hi-lo)
        return x,y
    parts = [f'<figure><figcaption>种子 {seed}</figcaption>'
             '<svg viewBox="0 0 464 192" role="img" aria-label="训练后段逐轮验证准确率">']
    for level in (lo, (hi+lo)/2, hi):
        y = 154 - 128*(level-lo)/(hi-lo)
        parts.append(f'<path d="M48 {y} H440" stroke="#dce5e9"/><text x="40" y="{y+4}" text-anchor="end">{level:g}%</text>')
    for step in (start,(start+last)//2,last):
        x = 48 + 392*(step-start)/(last-start)
        parts.append(f'<text x="{x}" y="178" text-anchor="middle">{step}轮</text>')
    for name,t,color in zip(("普通版","等大小 C"),series,("#115d95","#b35813")):
        points = [xy(r) for r in t[start-1:]]
        coords = " ".join(f"{x:.2f},{y:.2f}" for x,y in points)
        parts.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="2" fill="none"/>')
        for row,(x,y) in zip(t[start-1:],points):
            chosen = row["epoch"] == t[-1]["best_acc_epoch"]
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{4.2 if chosen else 3.2}" fill="{color}" '
                         f'fill-opacity="{1 if chosen else 0.03}"><title>{name} · 第 {row["epoch"]} 轮 · '
                         f'{float(row["val_accuracy"]):.3f}%</title></circle>')
    return "".join(parts) + "</svg></figure>"


def render(folder):
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    records = read(folder/"scores.csv")
    scores = {(r["arch"],r["variant"],int(r["seed"]),r["selection"]):r for r in records}
    summary = {(r["arch"],r["selection"]):r for r in read(folder/"summary.csv")}
    assert len(scores) == len(records) == 48 and len(summary) == 6
    low, high = min(int(r["stop_epoch"]) for r in records), max(int(r["stop_epoch"]) for r in records)
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#173144;
    font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1100px;margin:auto;padding:28px 16px}
    section,header{padding:clamp(14px,3vw,30px);background:white;border-radius:14px;margin-bottom:18px}
    header{background:#14344a;color:white}small{color:#abebd9;letter-spacing:.08em}
    h1{margin:12px 0;font-size:clamp(23px,4vw,34px)}h2{font-size:21px;margin:0 0 14px}
    p{margin:10px 0}.scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    th,td{padding:9px 12px;text-align:right;border-bottom:1px solid #dde6ec;white-space:nowrap}
    th{font-size:14px;background:#eaf1f5}td:first-child,th:first-child{text-align:left}
    .normal{color:#115d95}.dual{color:#a54909}a,summary{color:#006754}summary{cursor:pointer;margin-top:14px}
    .note{color:#536c7d;font-size:14px}.plots{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
    figure{margin:0;background:#f7f9fb;padding:12px;border-radius:8px}svg{width:100%;display:block}
    figcaption{font-weight:600}text{font-size:12px;fill:#405b6a}circle:hover{fill-opacity:1}
    @media(max-width:680px){.plots{grid-template-columns:1fr}}
    """
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>等大小模型的收敛对照</title>',
            f'<style>{css}</style><main><header><small>下一个字符预测　/　原版与 C　/　同等权重大小</small>'
            f'<h1>充分训练后，C 的预测准确率有提高吗？</h1>'
            f'<p>共 24 次独立训练，全部在第 {low}～{high} 轮达到预设停止条件。'
            '主结果按验证准确率选模，测试集只用于最后评估。</p></header>']
    for pick, title in (("acc","主结果 · 按验证准确率最高选模"),("loss","复核 · 按验证损失最低选模")):
        body = []
        for arch,name in LABELS.items():
            r = summary[arch,pick]
            body.append([name,f'{int(r["bytes"]):,}',f'{float(r["plain_accuracy"]):.3f}%',
                         f'{float(r["compact_accuracy"]):.3f}%',f'{float(r["diff_pp"]):+.3f}',
                         f'{r["wins"]}/4',f'{float(r["plain_ppl"]):.3f} / {float(r["compact_ppl"]):.3f}'])
        page += [f'<section><h2>{title}</h2>',table(["架构","各自字节数","普通版","等大小 C","差值（百分点）","C 胜场","困惑度 · 普通 / C"],body),
                 '<p class="note">准确率和困惑度为四个种子的测试均值。差值为 C 减普通版。困惑度越低越好。</p></section>']
    for a,name in LABELS.items():
        body = []
        for seed in meta["seeds"]:
            p,c = [scores[a,v,seed,"acc"] for v in meta["variants"]]
            body.append([seed, f'{p["stop_epoch"]} / {c["stop_epoch"]}',f'{p["best_epoch"]} / {c["best_epoch"]}',
                         f'{float(p["accuracy"]):.3f}%',f'{float(c["accuracy"]):.3f}%',
                         f'{float(c["accuracy"])-float(p["accuracy"]):+.3f}',
                         f'{float(p["seconds"]):.1f} / {float(c["seconds"]):.1f}'])
        page += [f'<section><h2>{name} · 主结果逐次对照</h2>',
                 table(["种子","停止轮次","最佳轮次","普通版测试","C 测试","差值（百分点）","用时（秒）"],body),
                 '<p class="note">斜线左为普通版，右为 C。用时包括训练、验证、备份及写盘。</p>'
                 '<details open><summary>训练后段的验证准确率曲线</summary>'
                 '<p class="note"><b class="normal">蓝线为普通版</b>，<b class="dual">橙线为等大小 C</b>。'
                 '实心点标记入选轮次，鼠标移至曲线上可查看读数。各图按后段数值范围单独缩放。</p><div class="plots">',
                 *(chart(folder,a,s) for s in meta["seeds"]), '</div></details></section>']
    page += ['<section><h2>训练与停止规则</h2>'
             '<p>沿用 Tiny Shakespeare 语料、相同划分、每批 64 条、上下文长度 64，测试目标 111,488 个。'
             '每种架构用四个种子配对，两侧使用相同主干初值和打乱顺序。C 将层间投影的每行固定去掉 4 个连接，'
             '用腾出的 384 个权重训练调节系数。C 的前半输出乘 Y，后半除以 Y，Y 的下限为 0.25。</p>'
             '<p>每轮在验证集计算准确率和交叉熵。准确率累计提升至少 0.05 个百分点，或交叉熵累计下降至少 0.002，'
             '即重置等待计数。连续 4 轮无明显改善时回到验证准确率最高的参数和优化器状态，'
             '学习率从 0.002 降至 0.0005，再次达到条件时降至 0.000125。最后连续 6 轮无明显改善则结束。'
             '选模保留真实最佳值，准确率相同取交叉熵更低的轮次。</p>'
             '<p>两种选模规则使用相同的训练轨迹。各次重复共用同一语料划分，测试集也曾用于先前对照。'
             '结果描述这组训练条件下的表现，无法给出理论上限。</p>'
             '<p><a href="summary.csv">配对汇总</a>　<a href="scores.csv">逐次成绩</a>　'
             '<a href="config.json">实验设置</a></p></section></main></html>']
    (folder/"Convergence.html").write_text("\n".join(page), encoding="utf-8")
    print(folder/"Convergence.html")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    render(Path(sys.argv[1]) if len(sys.argv)>1 else max((root/"results").glob("converge_*")))
