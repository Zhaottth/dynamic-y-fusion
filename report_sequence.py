"""只需标准库。复核每次训练轨迹和推理记录，生成汇总与本地 HTML。"""
import csv
import json
import math
import statistics as stats
import sys
from pathlib import Path

from report_abc import table
from summarize_time import read

NAMES = {"rnn": "RNN", "lstm": "LSTM", "transformer": "Transformer"}
METHOD = {"plain": "普通", "dynamic": "A 逐个乘", "shared": "B 整层乘", "split": "C 分组乘除"}


def check(folder, meta):
    data = read(folder / "runs.csv")
    speeds = read(folder / "inference.csv")
    key = lambda r: (r["arch"], r["mode"], int(r["seed"]))
    runs = {(*key(r), r["budget"]): r for r in data}
    timing = {(*key(r), int(r["batch"])): r for r in speeds}
    epochs, seconds, seeds = meta["epochs"], meta["seconds"], meta["seeds"]
    budgets = [f"{seconds}s", f"{epochs}epochs"]
    length, batch = meta["config"]["length"], meta["batch"]
    train, _, test = meta["windows"]
    epoch = math.ceil(train/batch)
    assert len(data) == len(runs) == len(timing) == len(speeds) == len(seeds)*len(NAMES)*len(METHOD)*2
    result = {}
    for arch in NAMES:
        for mode in METHOD:
            for seed in seeds:
                trace = read(folder / f"{arch}_{mode}_{seed}.csv")
                assert int(trace[-1]["step"]) >= epoch*epochs and float(trace[-1]["seconds"]) >= seconds
                last_step = 0
                for point in trace:
                    step = int(point["step"])
                    assert last_step < step <= last_step+meta["check"]
                    turns, extra = divmod(step, epoch)
                    assert int(point["tokens"]) == length*(turns*train+extra*batch)
                    last_step = step
                for budget in budgets:
                    if budget.endswith("epochs"):
                        choices = [p for p in trace if int(p["step"]) <= epoch*epochs]
                        assert int(choices[-1]["step"]) == epoch*epochs
                    else:
                        choices = [p for p in trace if float(p["seconds"]) <= seconds]
                    r = runs[arch, mode, seed, budget]
                    best = min(choices, key=lambda p: float(p["val_loss"]))
                    assert [r[k] for k in ("best_step","best_time","val_loss")] == [
                        best[k] for k in ("step","seconds","val_loss")]
                    assert [r[k] for k in ("steps","seconds","tokens")] == [
                        choices[-1][k] for k in ("step","seconds","tokens")]
                    assert int(r["total"]) == test*length
                    assert math.isclose(100*int(r["hits"])/int(r["total"]), float(r["accuracy"]))
                    assert math.isclose(math.exp(float(r["loss"])), float(r["ppl"]))
                    if budget.endswith("epochs"):
                        for b in (1, 64):
                            assert timing[arch,mode,seed,b]["checked_hits"] == r["hits"]
            for budget in budgets:
                group = [runs[arch,mode,s,budget] for s in seeds]
                assert sorted(int(r["position"]) for r in group) == [1,2,3,4]
                diff = [float(r["accuracy"])-float(runs[arch,"plain",s,budget]["accuracy"])
                        for s,r in zip(seeds,group)]
                row = dict(arch=arch, mode=mode, budget=budget, parameters=meta["parameters"][arch][mode])
                for metric in ("accuracy", "ppl", "loss", "steps", "tokens", "seconds"):
                    row[metric] = stats.mean(float(r[metric]) for r in group)
                row.update(delta_pp=stats.mean(diff), sd_pp=stats.stdev(diff), wins=sum(x>0 for x in diff),
                           ties=diff.count(0), by_seed_pp=" / ".join(f"{x:+.3f}" for x in diff))
                result[arch,mode,budget] = row
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=next(iter(result.values())))
        writer.writeheader()
        writer.writerows(result.values())
    print("已核对", len(data), "条训练读数，", len(speeds), "条推理记录。")
    return result, timing, budgets


def render(folder, meta, data, timing, budgets):
    seconds, fixed = budgets
    style = """
    *{box-sizing:border-box}body{background:#f1f4f7;color:#152c42;margin:0;
    font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:26px 16px}
    section,header{padding:clamp(16px,3vw,30px);background:white;border-radius:14px;margin:0 0 18px}
    header{background:#163654;color:white}small{color:#9ae2d0;letter-spacing:.08em}
    h1{font-size:clamp(25px,4vw,36px);margin:10px 0}h2{margin:0 0 12px;font-size:21px}
    p{margin:10px 0}a,b,summary{color:#006856}summary{margin-top:16px;cursor:pointer}
    .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    td,th{padding:9px 11px;text-align:right;white-space:nowrap;border-bottom:1px solid #e6edf2}
    td:first-child,th:first-child{text-align:left}th{background:#eef3f7;font-size:14px}
    tr:hover{background:#f5f9fb}.hint{color:#50677b;font-size:14px}tr:nth-child(4n+1) td{border-top:2px solid #cddce9}
    @media print{section{break-inside:avoid}main{padding:0}body{background:white}}
    """
    counts = sum(data[a,m,seconds]["delta_pp"]>0 for a in NAMES for m in list(METHOD)[1:])
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>双权重 · 下一个字符预测</title>',
            f'<style>{style}</style><main><header><small>字符预测实验　/　3 种架构　×　4 种方式　×　4 个种子</small>'
            f'<h1>双权重能提高下一个字符的预测准确率吗？</h1>'
            f'<p>训练时间限制为 5 秒时，9 组双权重对照中有 {counts} 组的平均准确率高于同架构普通版。'
            f'每个模型在保留文本中预测 {meta["windows"][-1]*64:,} 个字符。</p></header>']
    for budget, title in ((seconds, "相同时间 · 5 秒"), (fixed, "相同数据量 · 3 轮")):
        body, detail = [], []
        for arch, label in NAMES.items():
            scores = [data[arch,m,budget]["accuracy"] for m in METHOD]
            body.append([label] + [f"<b>{v:.2f}%</b>" if v == max(scores) else f"{v:.2f}%" for v in scores])
            for m, name in METHOD.items():
                r = data[arch,m,budget]
                diff = f'{r["delta_pp"]:+.3f}' if m != "plain" else "—"
                wins = f'{r["wins"]}/4' if m != "plain" else "—"
                detail.append([label, name, diff, wins, f'{r["ppl"]:.3f}', f'{r["steps"]:,.1f}', f'{r["seconds"]:.2f}'])
        html += [f"<section><h2>{title}</h2>", table(["架构", *METHOD.values()], body),
                 '<p class="hint">绿色为各行最高平均准确率，越高越好。每次预测都使用真实上文。</p>',
                 '<details open><summary>查看准确率差值、胜场与困惑度</summary>',
                 table(["架构","方式","差值（百分点）","胜场","困惑度 ↓","更新步数","耗时（秒）"], detail),
                 '<p class="hint">差值和胜场均对照同架构普通版。字符困惑度越低，模型平均给正确字符的概率越高。</p></details></section>']
    body = []
    for a, label in NAMES.items():
        for m, name in METHOD.items():
            item = [label, name, f'{meta["parameters"][a][m]:,}']
            for b in (1,64):
                samples = [timing[a,m,s,b] for s in meta["seeds"]]
                us = stats.median(float(r["us_per_batch"]) for r in samples)
                peak = max(int(r["forward_extra_bytes"]) for r in samples)/2**20
                item += [f"{us:.1f}", f"{peak:.2f}"]
            body.append(item)
    html += ['<section><h2>推理开销 · 每条输入 64 个字符</h2>',
             table(["架构","方式","参数量","单条 μs","峰值 MiB","64 条整批 μs","峰值 MiB"], body),
             '<p class="hint">使用 3 轮预算选出的权重，输入已在显存。每组预热 20 次后连续前向 100 次，'
             '取四组均摊耗时的中位数。峰值为单次前向额外分配的显存，含输出和临时工作区。'
             '前向覆盖整个窗口，未测试增量解码或 KV 缓存。</p></section>',
             '<section><h2>怎样读这组结果</h2><p>每个模型有两个宽度为 96 的序列层。'
             '在第一层到第二层之间放置相同的线性投影，第二层后接字符预测层。A、B、C 在这两个位置调节权重。'
             'RNN 和 LSTM 的循环权重、Transformer 内部注意力权重保持原有计算方式。</p>'
             '<p>A 为当前时刻每个隐藏单元生成一个 Y。B 根据当前隐藏向量生成一个共享 Y。'
             'C 按 A 生成 Y，前半输出乘、后半输出除，Y 下限 0.25。三者均从 Y=1 开始，原始参数不被临时值覆盖。</p>'
             '<p>按文本顺序划分 80% / 10% / 10%，窗口不跨分区。每个种子配对相同主干初值和训练批次，'
             '轮换运行次序。FP32，AdamW，学习率 0.002，批量 64，梯度范数上限 1。每轮内每 50 步和轮末验证。'
             '计时含验证、检查点复制与同步，取预算内验证交叉熵最低的模型，测试不计时。</p>'
             '<p>四次重复共用一个语料划分，每种架构的参数量不同。实验只反映本机、短上下文、短训练预算下的小模型表现。</p>'
             '<p><a href="summary.csv">对比汇总</a>　<a href="runs.csv">逐次成绩</a>　'
             '<a href="inference.csv">推理记录</a>　<a href="config.json">训练配置</a>　'
             '<a href="https://github.com/karpathy/char-rnn/blob/master/data/tinyshakespeare/input.txt">Tiny Shakespeare 语料</a></p></section></main></html>']
    (folder / "Sequence.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else max((root / "results").glob("sequence_*"))
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    render(folder, meta, *check(folder, meta))
    print(folder / "Sequence.html")
