"""复查 ABC 对照实验，生成 summary.csv 和可离线打开的 ABC.html。仅用标准库。"""
import csv
import json
import math
import statistics as stats
import sys
from html import escape
from pathlib import Path

from summarize_time import read

LABELS = {"plain": "普通", "dynamic": "A 逐个乘", "shared": "B 整层乘", "split": "C 分组乘除"}


def summarize(folder, meta):
    seeds, sizes, modes = meta["seeds"], meta["sizes"], meta["modes"]
    budgets = [f"{s}s" for s in meta["seconds"]] + [f'{meta["epochs"]}epochs']
    rows = read(folder / "runs.csv")
    records = {(int(r["size"]), int(r["seed"]), r["mode"], r["budget"]): r for r in rows}
    assert len(records) == len(rows) == len(sizes)*len(seeds)*len(modes)*len(budgets)
    summary = []
    for n in sizes:
        per_epoch = math.ceil(n/meta["batch"])
        for seed in seeds:
            for mode in modes:
                trace = read(folder / f"{n}_{seed}_{mode}.csv")
                assert float(trace[-1]["seconds"]) >= max(meta["seconds"])
                assert int(trace[-1]["step"]) >= per_epoch*meta["epochs"]
                for budget in budgets:
                    r = records[n, seed, mode, budget]
                    if budget.endswith("epochs"):
                        ok = [x for x in trace if int(x["step"]) % per_epoch == 0
                              and int(x["step"]) <= per_epoch*meta["epochs"]]
                        assert int(r["steps"]) == per_epoch*meta["epochs"]
                        assert int(r["samples_seen"]) == n*meta["epochs"]
                    else:
                        ok = [x for x in trace if float(x["seconds"]) <= float(budget[:-1])]
                    best = min(ok, key=lambda x: float(x["val_loss"]))
                    assert (best["step"], best["seconds"], best["val_loss"]) == (
                        r["best_step"], r["best_time"], r["val_loss"])
                    assert (ok[-1]["step"], ok[-1]["seconds"], ok[-1]["samples_seen"]) == (
                        r["steps"], r["elapsed"], r["samples_seen"])
                    assert int(r["total"]) == 2668
                    assert math.isclose(float(r["accuracy_pct"]), 100*int(r["hits"])/2668)
        for budget in budgets:
            for mode in modes:
                group = [records[n, seed, mode, budget] for seed in seeds]
                assert sorted(int(r["position"]) for r in group) == list(range(1, len(modes)+1))
                diffs = [100*(int(r["hits"])-int(records[n, seed, "plain", budget]["hits"]))/2668
                         for seed, r in zip(seeds, group)]
                row = dict(size=n, budget=budget, mode=mode, parameters=meta["parameters"][mode])
                for col in ("accuracy_pct", "elapsed", "steps", "test_loss"):
                    row[col] = stats.mean(float(r[col]) for r in group)
                row.update(diff_plain_pp=stats.mean(diffs), sd_diff_pp=stats.stdev(diffs),
                           wins_plain=sum(d>0 for d in diffs), ties_plain=diffs.count(0),
                           diff_by_seed_pp=" / ".join(f"{d:+.3f}" for d in diffs))
                summary.append(row)
    with (folder / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)
    print(f"{len(rows)} 条读数均已复核。")
    return {(r["size"], r["budget"], r["mode"]): r for r in summary}


def inference(folder):
    rows = read(folder / "inference_runs.csv")
    result = {}
    for r in read(folder / "inference.csv"):
        key = (r["case"], int(r["batch"]), r["mode"])
        group = [x for x in rows if (x["case"], int(x["batch"]), x["mode"]) == key]
        assert len(group) == len(set((x["seed"], x["repeat"]) for x in group)) == 8
        assert stats.median(float(x["us_per_batch"]) for x in group) == float(r["median_us"])
        assert max(int(x["forward_extra_bytes"]) for x in group) == int(r["forward_extra_bytes"])
        result[key] = r
    assert len(rows) == 128 and len(result) == 16
    return result


def table(head, body):
    def line(cells, tag):
        return "<tr>" + "".join(f"<{tag}>{v}</{tag}>" for v in cells) + "</tr>"
    return ('<div class="scroll"><table><thead>' + line(head, "th") + "</thead><tbody>" +
            "".join(line(cells, "td") for cells in body) + "</tbody></table></div>")


def render(folder, meta, data, speed):
    n = max(meta["sizes"])
    fixed = f'{meta["epochs"]}epochs'
    sec = f'{max(meta["seconds"])}s'
    modes = meta["modes"]
    title = "双权重的准确率与运行成本"
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f4f6f4;color:#162d32;
    font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1060px;margin:auto;padding:32px 18px}
    header,section{padding:clamp(16px,3vw,32px);margin-bottom:20px;border-radius:16px;background:white}
    header{background:#13383a;color:#fff}h1{font-size:clamp(24px,4vw,36px);margin:12px 0}
    header small{color:#aee4d3;letter-spacing:.1em}h2{font-size:21px;margin:0 0 14px}
    h3{font-size:17px;margin:22px 0 8px}p{margin:12px 0 0}a,b,summary{color:#006b54}
    .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    th,td{padding:10px 12px;white-space:nowrap;text-align:right;border-bottom:1px solid #e1e8e6}
    td:first-child,th:first-child{text-align:left}th{background:#edf4f0;font-size:14px}
    tr:hover td{background:#f4f8f6}.note{font-size:14px;color:#506569}summary{cursor:pointer;margin-top:14px}
    .bar{background:#e7efed;display:inline-block;vertical-align:middle;width:86px;height:9px;margin-left:12px}
    i{display:block;height:100%;background:#24856d}tr:last-child i{background:#c26c24}
    @media print{body{background:white}main{padding:0}section{break-inside:avoid}.scroll{overflow:visible}}
    """
    a = data[n, fixed, "dynamic"]["elapsed"]
    c = data[n, fixed, "split"]["elapsed"]
    delta = data[n, sec, "split"]["accuracy_pct"] - data[n, sec, "dynamic"]["accuracy_pct"]
    html = [f'<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width,initial-scale=1"><title>{title}</title><style>{css}</style><main>',
            f'<header><small>英文字母识别　/　{escape(meta["gpu"])}　/　4 个配对种子</small><h1>{title}</h1>'
            f'<p>用 {n:,} 条样本训练 20 轮，C 的耗时是 A 的 {c/a:.2f} 倍。'
            f'限时 5 秒时，C 相对 A 的平均测试准确率差为 {delta:+.2f} 个百分点。</p></header>']
    html.append(f'<section><h2>{n:,} 条训练数据的结果</h2>')
    main = []
    longest = max(data[n, fixed, m]["elapsed"] for m in modes)
    for m in modes:
        r, t = data[n, fixed, m], data[n, sec, m]
        bar = f'<span class="bar"><i style="width:{100*r["elapsed"]/longest:.2f}%"></i></span>'
        main.append([LABELS[m], f'{r["parameters"]:,}', f'{r["accuracy_pct"]:.2f}%',
                     f'{r["elapsed"]:.2f} 秒{bar}', f'{t["accuracy_pct"]:.2f}%', f'{t["steps"]:,.1f}'])
    html.append(table(["模型", "参数量", "20 轮准确率", "20 轮耗时", "5 秒准确率", "5 秒内更新数"], main))
    html.append('<details><summary>5 秒内各次相对普通网络的差值（百分点）</summary>')
    paired = []
    for size in reversed(meta["sizes"]):
        for mode in modes[1:]:
            r = data[size, sec, mode]
            paired.append([f"{size:,}", LABELS[mode], *r["diff_by_seed_pp"].split(" / "),
                           f'{r["diff_plain_pp"]:+.3f}', f'{r["wins_plain"]} / {len(meta["seeds"])}'])
    html.append(table(["训练条数", "模式", *[f"种子 {s}" for s in meta["seeds"]], "均值", "胜场"], paired))
    html.append('<p class="note">差值按两者测试集命中数之差计算，正数表示该模式更高。</p></details>')
    html.append('<p>A 每个神经元生成一个 Y。B 根据整层信息为当前样本生成一个 Y。'
                'C 与 A 使用同样数量的 Y，下一层前半输出乘 Y，后半输出除以 Y。'
                'C 将 Y 的下限设为 0.25，避免除法放大超过 4 倍。</p>')
    clips = read(folder / "clipping.csv")
    clipped = sum(int(r["clipped"]) for r in clips)
    total = sum(int(r["total"]) for r in clips)
    html.append(f'<p class="note">四个 20 轮内选出的 C 模型在测试集上共生成 {total:,} 个 Y，'
                f'其中 {clipped:,} 个触及下限。分组固定，输出层 A～M 乘，N～Z 除。</p></section>')
    html.append('<section><h2>推理耗时与显存</h2>')
    for case, name in [("letters_fp32","字母分类网络 · FP32"), ("projection4096_bf16","4096 × 4096 单层模拟 · BF16")]:
        body = []
        keys = ["模型", "单条耗时", "128 条整批耗时", "参数大小", "单条临时峰值", "128 条临时峰值"]
        if case == "letters_fp32":
            keys.append("训练单步峰值")
        for m in modes:
            one, many = speed[case, 1, m], speed[case, 128, m]
            vals = [LABELS[m], f'{float(one["median_us"]):.1f} μs', f'{float(many["median_us"]):.1f} μs',
                    f'{int(one["parameter_bytes"])/1024:,.1f} KiB',
                    f'{int(one["forward_extra_bytes"])/1024:,.1f} KiB',
                    f'{int(many["forward_extra_bytes"])/1024:,.1f} KiB']
            if case == "letters_fp32":
                vals.append(f'{int(many["train_step_peak_bytes"])/1024:,.1f} KiB')
            body.append(vals)
        html.append(f'<h3>{name}</h3>' + table(keys, body))
    html.append('<p class="note">小网络使用实训权重。单层模拟使用随机输入和权重，含 ReLU、Y 生成和一次投影，'
                '没有注意力、缓存或解码。每组预热后连续推理 300 次，首尾同步，取 8 组均摊耗时的中位数。'
                '临时峰值含输出，排除输入和参数。训练单步含模型、梯度与 Adam 状态，批量 128，排除常驻数据。'
                '显存用 PyTorch 已分配的峰值计算，包含临时计算工作区，不含显卡驱动及缓存池。</p>')
    checks = read(folder / "shared_memory.csv")
    single = [r for r in checks if r["batch"] == "1"]
    results = [r for r in single if r["method"] == "sum"]
    assert len(checks) == 16 and len(results) == len(meta["seeds"])
    def mib(method):
        return max(int(r["forward_extra_bytes"]) for r in single if r["method"] == method)/2**20
    changed = sum(int(r["changed_labels"]) for r in results)
    total_preds = sum(int(r["test_examples"]) for r in results)
    html.append(f'<h3>B 的显存复测</h3><p>同一批字母模型采用两种写法计算点积，单条推理的临时显存峰值'
                f'分别为 {mib("linear"):.2f} MiB（线性层）和 {mib("sum"):.2f} MiB（逐项乘再求和）。'
                f'共比较 {total_preds:,} 次预测，分类变化 {changed:,} 次。浮点运算次序会影响末位数字。'
                '上表和训练均使用原线性层写法。<a href="shared_memory.csv">查看复测记录</a></p></section>')
    html.append('<section><h2>各训练规模的平均测试准确率</h2>')
    for key, label in [(sec, "5 秒"), (fixed, "20 轮"), ("1s", "1 秒"), ("3s", "3 秒")]:
        body = []
        for size in meta["sizes"]:
            vals = [data[size, key, m]["accuracy_pct"] for m in modes]
            body.append([f"{size:,}"] + [f"<b>{v:.2f}%</b>" if v == max(vals) else f"{v:.2f}%" for v in vals])
        if key in ("1s", "3s"):
            html.append(f"<details><summary>查看 {label} 的结果</summary>")
        else:
            html.append(f"<h3>各训练 {label}</h3>")
        html.append(table(["训练条数"] + [LABELS[m] for m in modes], body))
        if key in ("1s", "3s"):
            html.append("</details>")
    html.append('<p class="note">绿色数字为行内最高均值。四档数据互相嵌套，四次训练共用同一数据划分。'
                '这些结果无法证明某种方法在其他数据或完整大模型上也会领先。</p></section>')
    html.append('<section><h2>复核结果</h2><p>每个组合共用相同的主干初值和批次顺序，四种网络轮换先后位置。'
                '网络为 16 → 64 → 64 → 26，ReLU，Adam 学习率 0.001，批量 128。'
                '计时含打乱、更新、验证、权重备份和显卡同步。每轮内每 10 步及轮末验证，'
                '按预算内验证损失最低的检查点选模，20 轮只选轮末。验证集 2,000 条，测试集 2,668 条。</p>'
                '<p><a href="summary.csv">训练汇总</a>　<a href="runs.csv">逐次结果</a>　'
                '<a href="inference.csv">推理与显存</a>　<a href="inference_runs.csv">推理原始读数</a>　'
                '<a href="config.json">实验配置</a></p></section></main></html>')
    (folder / "ABC.html").write_text("\n".join(html), encoding="utf-8")


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else max((Path(__file__).parent / "results").glob("abc_*"))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    render(path, config, summarize(path, config), inference(path))
    print(path / "ABC.html")
