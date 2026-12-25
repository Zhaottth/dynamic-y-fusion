"""仅依赖标准库，用实验产生的原始 CSV 生成报告和便携推理包。"""
import json
from pathlib import Path
import statistics as st
import sys
import zipfile

from report_abc import table
from report_memory import CSS
from summarize_time import read

NAMES={"plain":"原版","delta":"只调节 H−V","a":"A · 九处调节","plain_drop":"原版 + Dropout",
       "delta_drop":"调节 H−V + Dropout","scale_drop":"调节整个 H + Dropout","a_drop":"A + Dropout"}
ORDER=["plain","a","delta","plain_drop","a_drop","scale_drop","delta_drop"]


def display(v):
    if v=="delta_drop":
        return f'<strong class="pos">{NAMES[v]}</strong>'
    return NAMES[v]


def better(delta):
    return f'<b class="{"pos" if delta<0 else "neg"}">{delta:+.4f}</b>'


def check(folder,meta):
    scores=read(folder/"scores.csv")
    idx={(r["variant"],int(r["seed"])):r for r in scores}
    sm={r["variant"]:r for r in read(folder/"summary.csv")}
    assert len(scores)==len(idx)==28 and len(sm)==7
    for v in ORDER:
        r=sm[v]
        for key in ("ppl","adjusted_ppl","accuracy","temperature","seconds"):
            values=[float(idx[v,s][key]) for s in meta["seeds"]]
            assert abs(st.mean(values)-float(r[key]))<1e-9
        for key in ("ppl","adjusted_ppl"):
            diffs=[float(idx[v,s][key])-float(idx[r["reference"],s][key]) for s in meta["seeds"]]
            assert abs(st.mean(diffs)-float(r[key+"_diff"]))<1e-8
            assert sum(d<0 for d in diffs)==int(r[key+"_wins"])
        assert all(int(idx[v,s]["total"])==meta["config"]["length"]*meta["windows"][-1] for s in meta["seeds"])
    return sm,scores


def metric_table(sm):
    rows=[]
    for v in ORDER:
        r=sm[v]
        rows.append([display(v),f'{float(r["accuracy"]):.3f}%',f'{float(r["ppl"]):.4f}',
                     f'{float(r["temperature"]):.3f}',f'{float(r["adjusted_ppl"]):.4f}',
                     "—" if v==r["reference"] else better(float(r["adjusted_ppl_diff"])),
                     "—" if v==r["reference"] else r["adjusted_ppl_wins"]+"/4"])
    return table(["变体","准确率","原始 PPL ↓","平均 T","校准 PPL ↓","校准后差值","胜场"],rows)


def paired(meta,sm):
    rows=[]
    for v in ("delta","a","delta_drop","scale_drop","a_drop"):
        for k,name in (("ppl","原始"),("adjusted_ppl","校准后")):
            r=sm[v]
            vals=[float(i) for i in r[k+"_paired"].split(" / ")]
            rows.append([display(v),name,*[better(x) for x in vals],better(float(r[k+"_diff"])),
                         r[k+"_wins"]+"/4"])
    return table(["变体","指标",*[f"种子 {s}" for s in meta["seeds"]],"平均","胜场"],rows)


def prior(folder):
    if not (folder/"previous.csv").is_file():
        return ""
    old=read(folder/"previous.csv")
    body=[]
    for pick,pick_name in (("acc","最高验证准确率"),("loss","最低验证损失")):
        for v,name in (("plain","原版"),("match_current","等量 A")):
            group=[r for r in old if r["selection"]==pick and r["variant"]==v]
            assert len(group)==4
            acc,ppl,temp,adj=[st.mean(float(x[k]) for x in group) for k in ("accuracy","ppl","temperature","adjusted_ppl")]
            body.append([name,pick_name,f"{acc:.3f}%",f"{ppl:.4f}",f"{temp:.3f}",f"{adj:.4f}",f"{100*(1-adj/ppl):.2f}%"])
    return ('<section><h2>已有的 A 模型能直接改善吗？</h2>'
            '<p>本表重新加载上一轮权重。只在验证集调整温度，不更新原网络。每个种子有自己的温度，表里展示平均值。</p>'+
            table(["版本","上一轮选模方式","准确率","原始 PPL","平均 T","校准 PPL","降低"],body)+
            '<p class="note">上一轮训练在降学习率时恢复最高验证准确率的权重。本轮始终恢复最低验证交叉熵的权重。两轮不要混作同一组配对实验。</p></section>')


def costs(folder,sm):
    timings=read(folder/"inference.csv")
    mem=read(folder/"train_memory.csv")
    assert len(timings)==56 and len(mem)==14
    rows=[]
    for v in ORDER:
        r=sm[v]
        peak=max(int(k["extra_bytes"]) for k in mem if k["variant"]==v)
        times=[st.median(float(k["us_per_batch"]) for k in timings if k["variant"]==v and int(k["batch"])==b) for b in (1,64)]
        rows.append([display(v),f'{float(r["epoch"]):.1f}',f'{float(r["stopped"]):.1f}',
                     f'{float(r["seconds"]):.2f}',f'{peak/2**20:.1f}',*[f'{t:,.0f}' for t in times]])
    return table(["版本","入选轮次","停止轮次","训练秒数","训练 MiB","单条 μs","64 条 μs"],rows)


def gates(folder):
    data=read(folder/"gates.csv")
    assert len(data)==96
    rows=[]
    for v in ("delta","delta_drop","scale_drop"):
        part=[r for r in data if r["variant"]==v]
        vals=[st.mean(float(r[k]) for r in part) for k in ("mean_y","mean_distance","low_fraction","high_fraction","val_loss_increase")]
        avg,dist,low,high,gap=vals
        rows.append([display(v),f"{avg:.3f}",f"{dist:.3f}",f"{low:.1%}",f"{high:.1%}",f"{gap:+.4f}"])
    return table(["方案","平均 Y","平均 |Y−1|","Y < 0.5","Y > 1.5","关闭后损失增量"],rows)


DEMO="""
<section><h2>每个头只调节从上下文读到的变化</h2>
<p>记 V 为该位置自身的值向量，H 为因果注意力汇总结果。每个头分别根据当前位置的查询 Q 计算一个标量。</p>
<p><code>Y = 1 + tanh(Q · U)</code>　　<code>输出 = V + Y × (H − V)</code></p>
<div class="demo">
<label for="gain"><b>拖动 Y 观察单个特征</b>　V = 0.20，H = 0.80</label>
<div><input type="range" id="gain" min="0" max="2" value="1" step="0.01">
<output id="gaintext" for="gain">1.00</output></div>
<svg viewBox="0 0 720 102" aria-label="从当前位置的值到注意力结果，再到调节后的输出">
<path d="M45 48H675" stroke="#b1c1cf" stroke-width="4"/>
<path d="M45 48H360" stroke="#137963" stroke-width="7" id="segment"/>
<circle cx="45" cy="48" r="5" fill="#1d384e"/><circle cx="360" cy="48" r="5" fill="#1d384e"/>
<circle id="point" cx="360" cy="48" r="9" fill="#d27519"/>
<text x="45" y="80" text-anchor="middle">V = 0.20</text><text x="360" y="80" text-anchor="middle">H = 0.80</text>
<text x="675" y="80" text-anchor="middle">1.40</text>
<text id="outtext" x="360" y="23" text-anchor="middle">输出 0.80</text>
</svg></div>
<p>Y = 0 时保留当前位置的 V，Y = 1 时恢复原版 H，Y 大于 1 时沿 H−V 方向再走一段。
滑块展示缩放边界，实际由模型学习。只调节 H 的对照直接输出 Y × H。</p>
<p class="note">U 复用原版 K 的偏置位置。给所有键加相同偏置只会给同一查询的打分加相同常数，softmax 后抵消。
新实现将 K 偏置置零，原参数改作 U，初始值为 0。前馈层和两条残差路径沿用原版。每层 4 个头，每头有 24 个 U 系数。</p>
<script>
const $=id=>document.getElementById(id),slider=$('gain');
slider.oninput=()=>{
  const y=Number(slider.value), x=45+315*y;
  $('gaintext').value=y.toFixed(2);
  $('segment').setAttribute('d','M45 48H'+x);
  $('point').setAttribute('cx',x);
  $('outtext').setAttribute('x',x);
  $('outtext').textContent='输出 '+(0.2+0.6*y).toFixed(2);
};
</script></section>
"""


def render(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    manifest=json.loads((folder/"models"/"models.json").read_text(encoding="utf8"))
    sm,scores=check(folder,meta)
    d=sm["delta_drop"]
    best=min(ORDER,key=lambda v:float(sm[v]["adjusted_ppl"]))
    best_raw=min(ORDER,key=lambda v:float(sm[v]["ppl"]))
    fp=max(abs(int(r["hit_difference"])) for r in scores)
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">',
          '<meta name="viewport" content="width=device-width, initial-scale=1">',
          f'<title>降低字符困惑度 · 注意力头实验</title><style>{CSS}',
          '.demo{border-radius:12px;background:#f4f8fa;padding:16px;overflow:auto}'
          '.demo input{width:clamp(150px,64%,570px);vertical-align:middle;accent-color:#08745f}'
          '.demo output{font-weight:700;color:#086d58;margin-left:14px}'
          '.demo svg{max-width:780px;min-width:480px} .demo text{font-size:15px}'
          '</style><main><header><small>TINY SHAKESPEARE　/　28 次训练　/　251,681 个参数</small>'
          '<h1>怎样让下一个字符的概率更准确？</h1>',
          f'<p>原始测试困惑度最低的是 {NAMES[best_raw]}，为 {float(sm[best_raw]["ppl"]):.4f}。'
          f'分别校准后，{NAMES[best]} 的平均测试困惑度最低，为 {float(sm[best]["adjusted_ppl"]):.4f}。</p>'
          f'<p>主对照采用相同的 Dropout。只调节 H−V 相对原版的原始困惑度差为 {float(d["ppl_diff"]):+.4f}，'
          f'校准后的差为 {float(d["adjusted_ppl_diff"]):+.4f}。负数表示改善。</p></header>',
          '<section><h2>等参数量的测试结果</h2>'
          '<p>准确率只看第一名猜对多少次。困惑度 PPL 考察模型给正确字符分配了多少概率，算式为 exp(平均交叉熵)，越低越好。'
          '对预测很有把握却猜错时，损失会很高。</p>',metric_table(sm),
          '<p class="note">每行是四个种子的均值。差值和胜场对比同一训练条件下的原版，使用未四舍五入的数值。'
          'A 在九处调节通道并删减等量前馈连接。Dropout 仅在训练时用于注意力和前馈输出进入残差加法之前，概率为 0.10。</p>'
          '<details><summary>展开四次配对差值</summary>',paired(meta,sm),'</details></section>',
          prior(folder),DEMO,
          '<section><h2>训练后 Y 如何变化？</h2>',gates(folder),
          '<p class="note">Y 的统计覆盖验证集前 64 个窗口、两层全部注意力头。最后一列是完整验证集上强制 Y=1 后，'
          '未校准交叉熵的变化。关闭训练好的门测量模型依赖，实际收益见独立训练的对照。</p></section>',
          '<section><h2>训练与推理开销</h2>',costs(folder,sm),
          f'<p class="note">显卡为 {meta["gpu"]}。计时含训练、验证、保存。训练显存用种子 42 单独复跑前两轮，'
          '取 PyTorch 分配峰值减加载语料后的基线，含优化器、梯度和第二轮保留的快照，排除验证、驱动和空闲缓存。'
          '推理计时为 64 字符完整前向，预热 20 次，再计时 100 次，取四次每批均摊耗时的中位数。</p></section>',
          '<section><h2>怎样复现实验</h2>'
          '<p>两层因果 Transformer，宽度 96，4 头。Tiny Shakespeare 按顺序分为 80% 训练、10% 验证、10% 测试。'
          '窗口长度 64，批量 64，验证和测试各 111,488 个目标字符。种子 42、11、22、33。同种子数据顺序一致。'
          'AdamW 初始学习率 0.002。验证损失连续 4 轮没有累计改善至少 0.002 就恢复最小验证损失的参数及优化器状态，'
          '先降至 0.0005，再次停滞降至 0.000125，最后连续 6 轮停滞则结束。选择实际验证损失最低的轮次。</p>'
          '<p>温度校准将全部类别的分数除以同一个正数 T，然后做 softmax。每份权重单独用验证集交叉熵拟合 T，范围为 0.25 到 4。'
          '正温度保留分数排序。表中用双精度计算校准结果，推理时已将温度合入最后一层的 FP32 权重和偏置。'
          f'28 份权重合并前后的测试命中数最大相差 {fp} 个字符。</p>'
          f'<p>每个版本按校准后的验证损失保留一个推理模型。默认载入 {NAMES[manifest["default"]]}。'
          '在推理包中运行 <code>python predict_ppl.py --model scale_drop</code> 可直接使用缩放整个注意力头输出的版本。'
          '以上表格报告四次训练的均值，单份模型的分数会与均值不同。验证区间兼用于选模和拟合温度。'
          '测试区间在先前实验中已多次评估。当前结果限于同一小模型和一份语料，不代表在独立新语料上的收益。</p>'
          '<p>方法参考 <a href="https://proceedings.mlr.press/v70/guo17a.html">温度校准</a> 和 '
          '<a href="https://arxiv.org/abs/2505.06708">注意力输出门控</a>。本实验另行设计了对 H−V 的缩放，未核定学术首创性。</p><nav>']
    for name,label in (("summary.csv","配对摘要"),("scores.csv","逐次成绩"),("previous.csv","上轮校准"),
                       ("gates.csv","逐头统计"),("train_memory.csv","显存"),("inference.csv","推理记录"),
                       ("config.json","训练配置"),("models/models.json","推理模型清单")):
        if (folder/name).is_file():
            page.append(f'<a href="{name}">{label}</a>')
    page.append('</nav></section></main></html>')
    (folder/"PPL.html").write_text("\n".join(page),encoding="utf8")
    print(folder/"PPL.html")


def package(folder):
    root=Path(__file__).resolve().parent
    path=folder/"Transformer-PPL.zip"
    info="""中文说明
解压后打开 PPL.html 查看实验。需要已安装 PyTorch 的 Python 环境。推理可用 CPU，不需要下载数据。
运行 python predict_ppl.py 查看按校准后验证损失选择的模型预测结果。
运行 python predict_ppl.py --model scale_drop --text "To be, or not to be" 测试缩放整个注意力头输出的模型。
运行 python predict_ppl.py --model delta_drop --text "To be, or not to be" 测试只调节 H−V 的模型。
输入限训练字符表中的英文字符，超过 64 个字符时只使用末尾 64 个。输出是下一个字符的候选概率。
models/models.json 记录可选模型，a_drop 表示以 Dropout 重训的等量 A。若存在 previous_a，它表示上一轮按验证准确率入选后再校准的 A。
模型已经合入验证集拟合的温度，载入后不需要再除以 T。每份模型独立使用。每个版本保存校准后验证损失最低的一份。
本包供推理和查看结果，完整复训入口为原工作区的 run_ppl.cmd。
"""
    with zipfile.ZipFile(path,"w",compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt",info.encode("utf-8-sig"))
        for name in ("model.py","sequence_model.py","memory_neuron.py","memory_scan.py","context_head.py",
                     "budget_model.py","predict_ppl.py"):
            z.write(root/name,name)
        for name in ("summary.csv","scores.csv","previous.csv","gates.csv","inference.csv","train_memory.csv",
                     "PPL.html","config.json","models/models.json"):
            if (folder/name).is_file():
                z.write(folder/name,name)
        manifest=json.loads((folder/"models"/"models.json").read_text(encoding="utf8"))
        for r in manifest["models"].values():
            name="models/"+r["file"]
            assert (folder/name).stat().st_size==1006724
            z.write(folder/name,name)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
    print(path)


if __name__=="__main__":
    root=Path(__file__).resolve().parent/"results"
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else max(root.glob("ppl_*"))
    render(folder)
    package(folder)
