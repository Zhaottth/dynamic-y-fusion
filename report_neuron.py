"""重载两种选模规则的权重，评分，跟踪逐层 Y 并生成离线报告。"""
import json
import statistics as stats
import sys
from pathlib import Path

import torch

import compare_sequence as seq
from budget_model import restore
from dual_neuron import DualNeuron, build_neuron
from report_abc import table
from score_convergence import score

NAMES = {"plain": "普通版", "x": "X 版", "z": "Z 版"}


@torch.no_grad()
def inspect_y(folder, meta, scores):
    # 同一组验证输入。分别测跨位置变化和同一位置上的通道差异。
    inputs = seq.corpus("cuda")[0][1][:64,:-1]
    stats_rows = []
    for r in scores:
        if r["variant"] == "plain" or r["selection"] != "acc":
            continue
        net = build_neuron("transformer",r["variant"],meta["config"],0)
        restore(net,folder/r["file"]).cuda().eval()
        def observe(layer, args, pair):
            z,y = pair
            assert z.shape == y.shape and torch.isfinite(y).all()
            for label, part in (zip(("Q","K","V"), y.chunk(3,-1)) if names[layer].endswith(".qkv")
                                else [("",y)]):
                stats_rows.append(dict(variant=r["variant"],seed=r["seed"],layer=names[layer]+label,
                                       mean=part.mean().item(), mean_abs_from_one=(part-1).abs().mean().item(),
                                       across_positions=part.flatten(0,1).std(0,correction=0).mean().item(),
                                       within_position=part.std(-1,correction=0).mean().item()))
        names = {v:k for k,v in net.named_modules() if isinstance(v,DualNeuron)}
        for module in names:
            module.register_forward_hook(observe)
        net.forward_pair(inputs)
    seq.write_csv(folder/"y_stats.csv", stats_rows)
    return stats_rows


def summarize(meta, scores):
    idx = {(r["variant"], r["seed"], r["selection"]):r for r in scores}
    assert len(scores)==len(idx)==len(meta["seeds"])*6
    rows = []
    for pick in ("acc", "loss"):
        plain = [idx["plain",s,pick] for s in meta["seeds"]]
        for variant in meta["variants"]:
            items = [idx[variant,s,pick] for s in meta["seeds"]]
            diffs = [100*(v["hits"]-p["hits"])/p["total"] for v,p in zip(items,plain)]
            row = dict(variant=variant, selection=pick, delta_pp=stats.mean(diffs),
                       wins=sum(d>0 for d in diffs), ties=diffs.count(0), sd_pp=stats.stdev(diffs),
                       by_seed_pp=" / ".join(f"{d:+.4f}" for d in diffs))
            for col in ("accuracy","ppl","test_loss","stop_epoch","best_epoch","seconds"):
                row[col] = stats.mean(float(r[col]) for r in items)
            rows.append(row)
    return rows


def render(folder, meta, summary, diagnostics):
    css = """
    *{box-sizing:border-box}body{background:#f3f5f8;color:#132f43;margin:0;
    font:16px/1.7 "Microsoft YaHei",system-ui,sans-serif}main{max-width:1030px;margin:auto;padding:28px 16px}
    section,header{background:white;border-radius:14px;margin-bottom:16px;padding:clamp(15px,3vw,30px)}
    header{background:#12354c;color:white}h1{font-size:clamp(24px,4vw,34px);margin:10px 0}
    small{color:#91e1db}h2{margin:0 0 16px;font-size:20px}p{margin:10px 0}a,b,summary{color:#00695d}
    .scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
    td,th{border-bottom:1px solid #dce6eb;text-align:right;padding:10px 12px;white-space:nowrap}
    td:first-child,th:first-child{text-align:left}th{background:#edf4f7;font-size:14px}
    .note{color:#4e6578;font-size:14px}code{font-size:16px}summary{cursor:pointer;margin-top:14px}
    """
    html = ['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" '
            'content="width=device-width,initial-scale=1"><title>双输出神经元 · Transformer</title>',
            f'<style>{css}</style><main><header><small>零新增参数　/　Transformer　/　4 个配对种子</small>'
            '<h1>每个神经元输出 Z 和 Y，下一层使用 Y</h1>'
            f'<p>三种模型各有 {meta["bytes"]["transformer"]//4:,} 个参数。每个模型独立训练到验证表现稳定，'
            '再评估下一个字符的预测准确率。</p></header>',
            '<section><h2>从一条连接看两种规则</h2>'
            '<p><code>Z = W · (X ⊙ Y<sub>入</sub>) + b</code>。第一层的输入 Y 为 1。新 Y 仅向下游传递，'
            '不重复乘回本层 Z。两版都用固定函数 <code>g(s) = 2σ(s)</code>。</p>'
            '<p><b>X 版</b>　只读原始输入，Y = mean(g(X))。同一位置的各个输出神经元共用这个值。</p>'
            '<p><b>Z 版</b>　每个输出神经元计算 Y = g(Z)。Y 没有单独的参数，但受本神经元 W 和 b 影响。</p>'
            '<p class="note">单输入示例中，第一步 X=1，W=2，b=1，第二步 W=3，b=0，直接把第一步的 Z 作为第二步的 X。</p>',
            table(["模型","第一步 Z","第一步 Y","第二步 Z"], [
                ["普通版","3","1","9"],["X 版","3","1.462117","13.159055"],["Z 版","3","1.905148","17.146334"]]),
            '</section>']
    for pick,title in (("acc","主结果 · 验证准确率最高"),("loss","复核 · 验证交叉熵最低")):
        data = [r for r in summary if r["selection"] == pick]
        body = []
        for r in data:
            base = r["variant"] == "plain"
            body.append([NAMES[r["variant"]],f'{r["accuracy"]:.3f}%',"—" if base else f'{r["delta_pp"]:+.3f}',
                         "—" if base else f'{r["wins"]}/4',f'{r["ppl"]:.3f}',f'{r["stop_epoch"]:.1f}',
                         f'{r["seconds"]:.1f}'])
        html.extend([f"<section><h2>{title}</h2>",table(["版本","测试准确率","差值（百分点）","胜场","困惑度 ↓","平均停止轮次","平均秒数"],body),
                     '<p class="note">差值和胜场均相对普通版。两种选模规则来自同一批训练，困惑度越低越好。</p>',
                     '<details><summary>查看各次差值（百分点）</summary>',
                     table(["版本",*[f"种子 {s}" for s in meta["seeds"]]],
                           [[NAMES[r["variant"]],*r["by_seed_pp"].split(" / ")] for r in data[1:]]),
                     '</details></section>'])
    body = []
    for layer in dict.fromkeys(r["layer"] for r in diagnostics):
        row = [layer.replace(".qkv", ".")]
        for variant in ("x","z"):
            items = [r for r in diagnostics if r["variant"] == variant and r["layer"] == layer]
            assert len(items)==len(meta["seeds"])
            row.extend(f"{stats.mean(r[k] for r in items):.4f}" for k in ("mean_abs_from_one","within_position"))
        body.append(row)
    html.extend(['<section><h2>Y 实际变化了多少</h2>',
                 '<p>越接近 1，调节越弱。用验证集前 64 个窗口，统计 Y 离 1 的平均绝对距离，以及同一位置不同神经元之间的标准差。</p>',
                 table(["位置","X 离 1 的距离","X 通道标准差","Z 离 1 的距离","Z 通道标准差"],body),
                 '<p class="note">projections.1 是最后一个字符预测层，输出的 Y 可读，分类只使用 Z。</p></section>',
                 '<section><h2>计算和评估范围</h2><p>Q 和 K 的 Y 进入注意力打分。V 的 Z 和 Y 分别经同一张因果注意力表汇总，'
                 '作为输出投影的两个输入。残差、归一化和 GELU 处理主信号，最新的 Y 传给下一个线性层。</p>'
                 '<p>两层、宽度 96、4 个头、64 字符窗口、批量 64。相同种子使用相同主干初值和批次顺序。'
                 '验证准确率上升 0.05 个百分点或验证交叉熵下降 0.002 视为改善。连续 4 轮无明显改善时回到最佳验证准确率权重，'
                 '学习率降为四分之一。降两次后连续 6 轮无明显改善则停止。耗时包含训练、验证和备份。</p>'
                 '<p>沿用 Tiny Shakespeare 的同一份文本划分，每次测试 111,488 个目标位置。四次训练共用测试集，'
                 '结果只覆盖这个小模型、这套固定函数和当前训练方式。</p>'
                 '<p><a href="summary.csv">配对汇总</a>　<a href="scores.csv">各次成绩</a>　'
                 '<a href="y_stats.csv">各层 Y</a>　<a href="config.json">实验设置</a></p></section></main></html>'])
    (folder/"Neurons.html").write_text("\n".join(html),encoding="utf-8")


def main(folder):
    meta = json.loads((folder/"config.json").read_text(encoding="utf-8"))
    records = score(folder, meta, factory=build_neuron)
    summary = summarize(meta, records)
    seq.write_csv(folder/"summary.csv",summary)
    for row in summary:
        print(row)
    render(folder,meta,summary,inspect_y(folder,meta,records))
    print(folder/"Neurons.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else max((seq.ROOT/"results").glob("neurons_*")))
