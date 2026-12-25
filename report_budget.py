"""复核 C 与普通版的运行记录并生成离线报告。加 --replay 重新加载全部权重测试。"""
import argparse
import csv
import json
import math
import statistics as stats
from pathlib import Path

from report_abc import table
from summarize_time import read

MIB = 2**20
NAMES = {"rnn": "RNN", "lstm": "LSTM", "transformer": "Transformer"}
TITLES = {"plain": "普通版", "split": "完整 C", "compact": "等大小 C",
          "split_matched": "完整 C · 匹配显存", "compact_matched": "等大小 C · 匹配显存"}


def replay(folder, meta, rows):
    import torch
    from compare_sequence import corpus, evaluate, DIGEST
    from budget_model import build, restore

    assert DIGEST == meta["sha256"]
    test = corpus("cuda")[0][-1]
    for r in rows:
        net = build(r["arch"], r["variant"], meta["config"], 0)
        restore(net, folder / r["file"])
        loss, hits = evaluate(net.cuda(), test, True)
        assert hits == int(r["hits"]) and abs(loss-float(r["loss"])) < 1e-5, r["file"]
    print(f"从磁盘重新加载的 {len(rows)} 份权重均已通过测试集复核。")


def summary(folder, meta, rows):
    seeds, sizes = meta["seeds"], meta["windows"]
    length = meta["config"]["length"]
    groups = {(r["arch"], r["case"], int(r["seed"]), r["budget"]): r for r in rows}
    assert len(rows) == len(groups) == len(seeds)*len(NAMES)*len(TITLES)*2
    assert len({r["file"] for r in rows}) == len(rows)
    results = {}
    for a in NAMES:
        for budget in ("5s", "3epochs"):
            for case in TITLES:
                group = [groups[a,case,s,budget] for s in seeds]
                base = [groups[a,"plain",s,budget] for s in seeds]
                assert stats.mean(int(r["position"]) for r in group) == 3
                batch = meta["batches"][a][case]
                steps = math.ceil(sizes[0]/batch)
                for r, p in zip(group,base):
                    assert int(r["batch"]) == batch and r["variant"] == case.split("_")[0]
                    assert (folder/r["file"]).stat().st_size == int(r["weight_bytes"])
                    assert int(r["weight_bytes"])-int(p["weight_bytes"]) == (
                        16*meta["config"]["width"] if r["variant"] == "split" else 0)
                    assert int(r["peak"]) <= int(r["reserved"]) <= meta["cap_bytes"]
                    assert int(r["total"]) == sizes[2]*length
                    assert math.isclose(float(r["accuracy"]),100*int(r["hits"])/int(r["total"]))
                    assert math.isclose(float(r["ppl"]),math.exp(float(r["loss"])))
                    epochs, extra = divmod(int(r["steps"]),steps)
                    assert int(r["tokens"]) == (epochs*sizes[0]+extra*batch)*length
                    if budget == "5s":
                        assert meta["seconds"]-0.12 <= float(r["seconds"]) <= meta["seconds"]
                    else:
                        assert epochs == meta["epochs"] and not extra
                diffs = [100*(int(r["hits"])-int(p["hits"]))/int(p["total"]) for r,p in zip(group,base)]
                entry = dict(arch=a, case=case, budget=budget, batch=batch,
                             weight_bytes=int(group[0]["weight_bytes"]),
                             peak_mib=max(int(r["peak"]) for r in group)/MIB,
                             reserved_mib=max(int(r["reserved"]) for r in group)/MIB)
                for k in ("accuracy","ppl","seconds","steps","tokens"):
                    entry[k] = stats.mean(float(r[k]) for r in group)
                entry.update(delta_pp=stats.mean(diffs), sd_pp=stats.stdev(diffs),
                             wins=sum(d>0 for d in diffs), ties=diffs.count(0),
                             seed_diffs=" / ".join(f"{x:+.3f}" for x in diffs))
                results[a,case,budget] = entry
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=next(iter(results.values())))
        w.writeheader()
        w.writerows(results.values())
    return results


def render(folder, meta, rows, results):
    css = """
    *{box-sizing:border-box}body{margin:0;background:#f3f5f8;color:#162b40;
    font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1110px;margin:auto;padding:28px 16px}
    header,section{background:white;margin-bottom:18px;padding:clamp(16px,3vw,30px);border-radius:14px}
    header{background:#113047;color:white}small{color:#89e6d8;letter-spacing:.08em}
    h1{font-size:clamp(24px,4vw,34px);margin:10px 0}h2{margin:0 0 12px;font-size:21px}
    p{margin:10px 0}a,b,summary{color:#00685d}summary{cursor:pointer;margin:12px 0}
    td,th{text-align:right;padding:10px 12px;white-space:nowrap;border-bottom:1px solid #e2e9ee}
    td:first-child,th:first-child{text-align:left}th{background:#eaf1f6;font-size:14px}
    .scroll{overflow:auto}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
    tbody tr:hover{background:#f6f9fc}.note{font-size:14px;color:#526677}.neg{color:#a33921}
    @media print{section{break-inside:avoid}main{padding:0}body{background:white}}
    """
    def cell(d):
        return f'<b class="{"neg" if d<0 else "pos"}">{d:+.2f}</b>'
    pair = [(results[a,"plain","5s"],results[a,"compact_matched","5s"]) for a in NAMES]
    ahead = sum(c["delta_pp"]>0 for _,c in pair)
    max_gap = max(abs(c["peak_mib"]/p["peak_mib"]-1) for p,c in pair)*100
    times = [float(r["seconds"]) for r in rows if r["budget"]=="5s"]
    page = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>C 与普通版 · 同预算对照</title>',
            f'<style>{css}</style><main><header><small>字符预测　/　3 种架构　/　4 个配对种子</small>'
            '<h1>训练时间和权重大小相同，C 能提高准确率吗？</h1>'
            f'<p>训练上限 5 秒，配对权重文件字节数相等，训练显存峰值相差最多 {max_gap:.2f}%。'
            f'在 3 种架构里，等大小 C 的平均准确率有 {ahead} 种高于普通版。</p></header>']
    body = []
    for name,(p,c) in zip(NAMES.values(),pair):
        body.append([name, f'{p["weight_bytes"]:,}', f'{p["peak_mib"]:.2f} / {c["peak_mib"]:.2f}',
                     f'{p["accuracy"]:.2f}%',f'{c["accuracy"]:.2f}%',cell(c["delta_pp"]),f'{c["wins"]}/4'])
    page += ['<section><h2>01　同时控制三项预算</h2>',
             table(["架构","各自权重（字节）","峰值 MiB · 普通 / C","普通版","等大小 C","差值（百分点）","C 胜场"],body),
             f'<p class="note">普通版每批 64 条。等大小 C 按训练显存实测选择批量。60 次计时的最后完成更新在 '
             f'{min(times):.4f}～{max(times):.4f} 秒之间。准确率为四次平均，差值均为 C 减同架构普通版。</p>',
             '<details><summary>查看每个种子的差值（百分点）</summary>',
             table(["架构",*[f"种子 {s}" for s in meta["seeds"]]],
                   [[label,*results[a,"compact_matched","5s"]["seed_diffs"].split(" / ")] for a,label in NAMES.items()]),
             '</details></section>']
    for budget,title in (("5s","02　固定训练时间，比较各项调整"),("3epochs","03　固定训练量，比较训练 3 轮的结果")):
        body = []
        for a,label in NAMES.items():
            for case,caption in TITLES.items():
                r = results[a,case,budget]
                body.append([label,caption,r["batch"],f'{r["peak_mib"]:.2f}', f'{r["seconds"]:.3f}',
                             f'{r["tokens"]/1e6:.3f}', f'{r["accuracy"]:.2f}%',
                             cell(r["delta_pp"]) if case!="plain" else "—", f'{r["ppl"]:.3f}'])
        page += [f'<section><h2>{title}</h2>',
                 table(["架构","版本","批量","峰值 MiB","秒","百万字符","准确率","差值（百分点）","困惑度 ↓"],body),
                 '<p class="note">匹配显存会改变每批样本数。相同时间内读过的字符数、相同轮数内的更新步数都可能不同。'
                 '每批均为 64 的三行可单独看固定批量结果。字符困惑度越低越好。</p></section>']
    body = []
    for a,label in NAMES.items():
        p,f,c = (results[a,m,"5s"] for m in ("plain","split","compact"))
        body.append([label,*[f'{r["weight_bytes"]:,}' for r in (p,f,c)],
                     f'{p["batch"]} / {results[a,"compact_matched","5s"]["batch"]}'])
    page += ['<section><h2>04　权重大小与实验条件</h2>',
             table(["架构","普通版（字节）","完整 C（字节）","等大小 C（字节）","匹配显存批量 · 普通 / C"],body),
             '<p>完整 C 每个隐藏单元生成一个 Y，下一层前半输出乘 Y、后半除以 Y，Y 下限 0.25。'
             '两个调节模块共增加 384 个参数。等大小 C 从训练开始把 96×96 层间投影每行循环去掉 4 个权重，'
             '各列也恰少 4 个。它同时改变了连接结构，不能把差异完全归因于乘除规则。</p>'
             '<p>保存和重载连续的 FP32 权重，文件无填充。模型代码、配置、运行时重建的索引、梯度和优化器均不计入权重。'
             '用 PyTorch 统计训练期间峰值分配量，含常驻数据、模型、激活、梯度、优化器和临时工作区，'
             '不含驱动和空闲缓存。所有实验的 PyTorch 显存分配器上限均为 192 MiB。</p>'
             '<p>同一张显卡、同一段 Tiny Shakespeare 训练文本，长度 64，按原文顺序划分。'
             '采用 AdamW，学习率 0.002。共享同一种子的主干初值和样本顺序。预热后计时，'
             '含打乱、更新、同步和期间的权重备份。分别取第 3 轮结束及 5 秒内最后完成更新的权重。'
             '不在训练中验证或按测试成绩选择权重。每个文件重载后在 111,488 个固定目标位置测试。'
             '两个预算来自同一条轨迹。结果仅适用于这组短训练、小模型和语料。</p>'
             '<p><a href="summary.csv">汇总表</a>　<a href="runs.csv">每次训练结果</a>　'
             '<a href="calibration.csv">显存校准</a>　<a href="config.json">实验配置</a></p></section></main></html>']
    (folder / "Budget.html").write_text("\n".join(page), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--replay", action="store_true")
    options = parser.parse_args()
    folder = options.folder or max((Path(__file__).resolve().parent / "results").glob("budget_*"))
    meta = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    rows = read(folder/"runs.csv")
    if options.replay:
        replay(folder, meta, rows)
    render(folder, meta, rows, summary(folder, meta, rows))
    print(folder/"Budget.html")
