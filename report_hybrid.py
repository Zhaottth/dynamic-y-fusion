"""混合模型实验的离线报告与推理包。只需要 Python 标准库。"""
from pathlib import Path
import json
import statistics as st
import sys
import zipfile

from report_abc import table
from report_memory import CSS
from report_duel import NAMES as OLD
from summarize_time import read

NEW={"half":"固定各半","static":"学出固定比例","dynamic":"逐位置动态 Y","four":"逐位置四组 Y"}
NAMES={**OLD,**NEW}
COLORS={"plain_drop":"#345698","lstm":"#ad5222","dynamic":"#04765d"}


def check(folder,meta):
    sm={q["variant"]:q for q in read(folder/"summary.csv")}
    pairs={(q["variant"],q["reference"]):q for q in read(folder/"pairs.csv")}
    idx={(q["variant"],int(q["seed"])):q for q in read(folder/"scores.csv")}
    assert len(sm)==11 and len(idx)==44 and len(pairs)==90
    for v in NAMES:
        for k in ("accuracy","ppl","adjusted_ppl","seconds"):
            mean=st.mean(float(idx[v,s][k]) for s in meta["seeds"])
            assert abs(mean-float(sm[v][k]))<1e-9
        for s in meta["seeds"]:
            rec=idx[v,s]
            assert int(rec["total"])==111488
            assert abs(float(rec["accuracy"])-100*int(rec["hits"])/111488)<1e-8
    for (v,b),r in pairs.items():
        for k in ("accuracy","ppl","adjusted_ppl"):
            gap=[float(idx[v,s][k])-float(idx[b,s][k]) for s in meta["seeds"]]
            assert abs(st.mean(gap)-float(r[k+"_diff"]))<1e-9
            assert sum((d>0 if k=="accuracy" else d<0) for d in gap)==int(r[k+"_wins"])
    return sm,pairs,idx


def context(folder):
    data=read(folder/"context.csv")
    assert len(data)==84 and {int(k["total"]) for k in data}=={55744}
    lengths=["1","2","4","8","16","32","full"]
    def avg(v,n,k):
        rows=[q for q in data if q["variant"]==v and q["length"]==n]
        assert len(rows)==4
        return st.mean(float(q[k]) for q in rows)
    def tab(key):
        rows=[]
        for n in lengths:
            vals=[avg(v,n,key) for v in COLORS]
            rows.append([n if n!="full" else "全部 33～64",*[f"{v:.3f}"+("%" if key=="accuracy" else "") for v in vals],
                         f'{vals[1]-vals[0]:+.3f}'])
        names=[f'<b style="color:{c}">{NAMES[v]}</b>' for v,c in COLORS.items()]
        return table(["前文字符数",*names,"LSTM 减原版"],rows)
    svg=['<div class="scroll"><svg viewBox="0 0 850 235" role="img" aria-label="普通 LSTM 减原版 Transformer 的准确率差，单位为百分点">']
    for n,y in zip(lengths,range(29,220,30)):
        a=avg("lstm",n,"accuracy")-avg("plain_drop",n,"accuracy")
        w=abs(a)*283
        x=438 if a>=0 else 438-w
        loc=x+w+8 if a>=0 else x-8
        svg.append(f'<text x="4" y="{y+4}">{n+" 个" if n!="full" else "全部前文"}</text>'
                   f'<rect x="{x:.2f}" y="{y-8}" rx="3" width="{w:.2f}" height="16" fill="{COLORS["lstm" if a>=0 else "plain_drop"]}"/>'
                   f'<text x="{loc:.2f}" y="{y+4}" text-anchor="{"start" if a>=0 else "end"}">{a:+.3f}</text>')
    svg.append('<path d="M438 10V224" stroke="#7f97a7"/></svg></div>')
    return ('<section><h2>前文多长时，普通 LSTM 开始占优？</h2>'
            '<p>固定测试集每个窗口的后 32 个目标，共 55,744 个。让每个模型预测完全相同的目标，逐次只保留最近若干个字符。'
            '下面的数值是普通 LSTM 减原版 Transformer 的准确率差，单位为百分点。向右为 LSTM 领先，向左为 Transformer 领先。</p>'+
            "".join(svg)+tab("accuracy")+'<details><summary>同一批目标上的校准困惑度</summary>'+tab("adjusted_ppl")+
            '</details><p class="note">截断时从头初始化记忆与位置编号，整段评测则使用窗口开头以来的全部前文。'
            '测试时改变前文也改变了绝对位置，不能只凭这张表判定模型内部的原因。温度沿用完整验证集估计，不按长度重调。'
            '本表与主表取样范围不同，不能直接比较分数。</p></section>')


def gates(folder):
    rows=read(folder/"gates.csv")
    assert len(rows)==56
    body=[]
    for v,label in NEW.items():
        for layer in (1,2):
            group=[q for q in rows if q["variant"]==v and int(q["layer"])==layer]
            def mean(col):
                return st.mean(float(q[col]) for q in group)
            vals=[f"{mean(k):.1%}" for k in ("lstm_mean","lstm_sd","lstm_early","lstm_late")]
            body.append([label,str(layer),*vals,f"{mean('mean_drop_pp'):+.3f}" if layer==1 else "—"])
    return table(["混合方法","层","LSTM 系数","标准差","前 8 位","后 32 位","改用均值后下降"],body)


def paired(pairs):
    body=[]
    for v in ("dynamic","four"):
        for base in ("half","static","lstm","group","plain_drop","scale_drop"):
            r=pairs[v,base]
            vals=[]
            for metric in ("accuracy","ppl","adjusted_ppl"):
                d=float(r[metric+"_diff"])
                good=d>0 if metric=="accuracy" else d<0
                vals.append(f'<b class="{"pos" if good else "neg"}">{d:+.4f}</b>　{r[metric+"_wins"]}/4')
            body.append([NEW[v],NAMES[base],*vals])
    return table(["版本","比较对象","准确率差与胜场","原始 PPL 差与胜场","校准 PPL 差与胜场"],body)


def render(folder):
    meta=json.loads((folder/"config.json").read_text(encoding="utf8"))
    sm,pairs,idx=check(folder,meta)
    times=read(folder/"inference.csv")
    mem=read(folder/"train_memory.csv")
    assert len(times)==88 and len(mem)==22
    body=[]
    for v,label in NAMES.items():
        cells=[]
        for k in ("accuracy","ppl","adjusted_ppl"):
            val=float(sm[v][k])
            opt=(max if k=="accuracy" else min)(float(row[k]) for row in sm.values())
            text=f"{val:.4f}"+("%" if k=="accuracy" else "")
            cells.append(f'<b class="pos">{text}</b>' if val==opt else text)
        peak=max(int(r["extra_bytes"]) for r in mem if r["variant"]==v)/2**20
        us=st.median(float(r["us_per_batch"]) for r in times if r["variant"]==v and r["batch"]=="1")
        body.append([label,*cells,f'{float(sm[v]["seconds"]):.2f}',f'{peak:.1f}',f'{us:,.0f}'])
    a=sm["dynamic"]
    gap=max(abs(int(k["hit_difference"])) for k in idx.values())
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
          '<meta name="viewport" content="width=device-width, initial-scale=1">'
          f'<title>LSTM、注意力和动态 Y</title><style>{CSS}</style><main>'
          '<header><small>TINY SHAKESPEARE　/　11 种模型　/　每版 251,681 个参数</small>'
          '<h1>让 Y 决定记忆和注意力各占多少</h1>'
          f'<p>逐位置动态 Y 的平均测试准确率为 {float(a["accuracy"]):.4f}%。'
          f'相对等比例混合，准确率变化为 {float(pairs["dynamic","half"]["accuracy_diff"]):+.4f} 个百分点，'
          f'相对普通 LSTM 为 {float(pairs["dynamic","lstm"]["accuracy_diff"]):+.4f} 个百分点。</p></header>'
          '<section><h2>预测结果与开销</h2><p>准确率看第一候选能否命中，困惑度 PPL 考察分给正确字符的概率。'
          '校准只调整概率分布。各列为四个种子的平均值，推理时间用中位数，训练显存用独立测量的峰值。</p>',
          table(["版本","准确率 ↑","原始 PPL ↓","校准 PPL ↓","训练秒数","训练 MiB","单条 μs"],body),
          '<p class="note">前七行沿用上轮相同训练设置下的权重，重新加载、校准、评分和测量推理资源。'
          '末四行是本轮新增的 16 次训练。每版的训练耗时取自它所在的训练轮次。详细设置见文末。</p></section>',
          context(folder),
          '<section><h2>动态分配相对其他方案的收益</h2>'
          '<p>各列列出新模型减比较对象的平均差和四次同种子胜场。准确率差以百分点为单位，正值好。困惑度差为负值时更好。</p>',
          paired(pairs),'</section><section><h2>两条支路各占多少？</h2>'
          '<p>每层把同一输入分别送入 LSTM 和 4 头因果自注意力，对两边的输出各自做无仿射参数的层归一化，得到 L 和 A。'
          '用 <code>α = Y / 2</code> 决定混合系数，再把 <code>α L + (1 − α) A</code> 接入残差与共享前馈层。</p>'
          '<p>固定各半始终令 Y=1。固定比例版每层学习一个截距 b，令 Y=1+tanh(b)。'
          '逐位置版使用 <code>Y = 1 + tanh((U·L + V·A)/√d + b)</code>。'
          '四组版将 80 个通道每 20 个分为一组，分别使用同一形式。d 为每组通道数。</p>',
          gates(folder),'<p class="note">在完整验证集计算。每层每组先跨位置、样本统计，再平均各组和各次结果。'
          '最后一列把两层动态系数同时替换为各自验证均值，列出准确率下降的百分点，每种方法只列一次。'
          '混合系数衡量的是线性加权比例，无法直接解释为对最终预测的贡献率。</p></section>'
          '<section><h2>控制条件与限制</h2>'
          '<p>两层混合网络宽度 80，LSTM 隐藏宽度 80，前馈层宽度 208，保留位置嵌入。'
          '用 LSTM 两组偏置之差的一半生成 U、V 和 b，偏置和仍参与原有门计算。'
          '四种混合方式均从完全相同的参数与预测开始。模型大小相同，计算量和训练时间仍有差别。</p>'
          '<p>语料按顺序分为训练 80%、验证 10%、测试 10%，主表每次评估 111,488 个目标字符。'
          '种子为 42、11、22、33。批量 64，窗口 64。混合版在两处残差相加前使用 10% Dropout。'
          '按验证交叉熵恢复与降学习率，AdamW 依次使用 0.002、0.0005、0.000125，各阶段耐心轮数为 4、4、6，'
          '累计改善门槛为 0.002。选择最低验证交叉熵，温度仅在验证集拟合。多次历史实验已使用同一测试区间。</p>'
          f'<p>设备为 {meta["gpu"]}。显存以种子 42 复跑前两轮，取 PyTorch 分配峰值减语料基线，'
          '含梯度、优化器和第二轮快照。推理为 64 字符单条前向，预热 20 次再连续测量 100 次。'
          f'推理包按校准后验证损失为每个版本保留一份模型，已将温度合入读出层。FP32 舍入最多影响 {gap} 个字符的命中。</p><nav>']
    for f,name in (("summary.csv","汇总"),("scores.csv","逐次成绩"),("pairs.csv","配对结果"),("context.csv","截断实验"),
                   ("positions.csv","分位置结果"),("gates.csv","混合系数"),("inference.csv","推理耗时"),("train_memory.csv","显存"),
                   ("config.json","配置"),("models/models.json","推理模型")):
        page.append(f'<a href="{f}">{name}</a>')
    page.append('</nav></section></main></html>')
    (folder/"Hybrid.html").write_text("\n".join(page),encoding="utf8")
    print(folder/"Hybrid.html")


def package(folder):
    root=Path(__file__).resolve().parent
    out=folder/"Hybrid-Y.zip"
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for f in ("predict_hybrid.py","predict_duel.py","hybrid_y.py","model.py","sequence_model.py","memory_scan.py",
                  "memory_neuron.py","context_head.py","budget_model.py","lstm_gain.py"):
            z.write(root/f,f)
        for f in ("Hybrid.html","summary.csv","scores.csv","pairs.csv","context.csv","positions.csv","gates.csv",
                  "inference.csv","train_memory.csv","config.json","models/models.json",*[f"models/{v}.f32" for v in NAMES]):
            z.write(folder/f,f)
        desc="""打开 Hybrid.html 查看对照报告。推理需要 Python 和 PyTorch，支持离线 CPU。
python predict_hybrid.py --text "To be, or not to be"
python predict_hybrid.py --model dynamic --text "The king"
最多读取末尾 64 个英文字符，输出预测的下一个字符和概率。混合模型会列出最后一个位置的 LSTM 系数。
每种模型按验证集选出一份权重，已合入校准温度。报告给出四个种子的均值。
本包仅供推理，复训入口为原工作区的 run_hybrid.cmd。
"""
        z.writestr("README.txt",(desc+"\n".join(f"{v}  {label}" for v,label in NAMES.items())).encode("utf-8-sig"))
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    print(out)


if __name__=="__main__":
    root=Path(__file__).resolve().parent/"results"
    path=Path(sys.argv[1]) if len(sys.argv)>1 else max(root.glob("hybrid_*"))
    render(path)
    package(path)
