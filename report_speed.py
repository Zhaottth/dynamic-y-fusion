"""检查原始计时，输出离线速度报告和直接可用的模型。"""
from pathlib import Path
import json
import statistics as st
import sys
import zipfile
from report_abc import table
from report_memory import CSS
from summarize_time import read

NAMES={"plain_drop":"原版 Transformer","lstm":"原版 LSTM","half":"混合 · 各半",
       "dynamic":"混合 · 动态 Y","four":"混合 · 四组 Y"}


def render(folder):
    root=Path(__file__).resolve().parent
    cfg=json.loads((folder/"config.json").read_text(encoding="utf8"))
    source=folder.parent/cfg["source"]
    models=json.loads((source/"models"/"models.json").read_text(encoding="utf8"))
    assert all(models["models"][v]==cfg["weights"][v] for v in NAMES)
    models["models"]=cfg["weights"]
    models["default"]="dynamic"
    timing=read(folder/"timings.csv")
    summary={(r["model"],r["scope"],int(r["batch"])):r for r in read(folder/"summary.csv")}
    checks={(r["model"],int(r["batch"])):r for r in read(folder/"checks.csv")}
    assert len(summary)==15 and len(checks)==10 and len(timing)==15*cfg["repeats"]
    assert all(float(r["max_error"])==float(r["prefix_error"])==0 and int(r["positions"])==111488 for r in checks.values())

    def section(scope,batch):
        body=[]
        for v,name in NAMES.items():
            r=summary[v,scope,batch]
            parts=[q for q in timing if q["model"]==v and q["scope"]==scope and int(q["batch"])==batch]
            assert len(parts)==cfg["repeats"]
            for mode in ("eager_us","graph_us"):
                assert st.median(float(q[mode]) for q in parts)==float(r[mode])
            body.append([name,f'{float(r["eager_us"]):,.1f}',f'{float(r["graph_us"]):,.1f}',
                        f'{float(r["speedup"]):.2f}×',f'{float(r["graph_min"]):,.1f}～{float(r["graph_max"]):,.1f}',
                        f'{float(checks[v,batch]["setup_ms"]):.1f}'])
        return table(["模型","原耗时 μs","优化后 μs","加速倍数","优化后各轮范围 μs","建图 ms"],body)

    best=summary["dynamic","text",1]
    desc="""解压后在有 PyTorch 的 Python 环境中运行。无需下载数据。
python fast_hybrid.py --interactive
python fast_hybrid.py --model dynamic --text "To be, or not to be"
连续输入字符表中的英文，空行退出。只读取最后 64 个字符。可选 --model plain_drop、lstm、half、dynamic、four。
首次遇到一个新长度走普通前向，第二次录制 CUDA Graph，以后复用。保留长度 64 和最近三种短长度。
加 --eager 使用普通执行。没有 CUDA 时用 CPU 普通执行。模型输出已合入温度。详见 Speed.html。
"""
    page=['<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
          f'<title>混合模型推理速度</title><style>{CSS}</style><main>'
          f'<header><small>{cfg["device"]}　/　FP32　/　每次 64 个字符</small>'
          '<h1>动态 Y 混合模型的推理速度</h1>'
          f'<p>复用 CUDA Graph 后，连续单条英文输入到返回前五个候选，耗时中位数从 {float(best["eager_us"])/1000:.3f} 毫秒降到 '
          f'{float(best["graph_us"])/1000:.3f} 毫秒，加速 {float(best["speedup"]):.2f} 倍。</p></header>'
          '<section><h2>单条文本从输入到返回结果</h2><p>包括字符编码、数据上传、完整前向、概率计算、候选排序和回传。'
          '不含程序启动、权重加载、建图与终端打印。建图是额外的一次性开销，不能计入每次节省的时间。</p>',
          section("text",1),'</section><section><h2>输入已在 GPU 上时</h2>'
          '<p>测的是连续完整前向的每批均摊耗时。图回放也包括复制新输入和克隆结果，以免后一次调用改变上一次的输出。</p>'
          '<h3>每批 1 条</h3>',section("device",1),'<h3>每批 64 条</h3>',section("device",64),
          '<p class="note">批量 64 列表中的时间是一整批的耗时。测试没有使用跨字符状态或键值缓存，每次都计算完整窗口。</p></section>',
          '<section><h2>复核与使用</h2>'
          f'<p>PyTorch {cfg["torch"]}，CUDA {cfg["cuda"]}。每种配置先预热，交替执行顺序。每轮 {cfg["calls"]} 次，'
          f'共 {cfg["repeats"]} 轮，表中取各轮均摊耗时的中位数。建图耗时为单次记录，含准备缓冲区和预热。</p>'
          '<p>每个版本使用上轮选出的一份原权重。两种批量下各检查 111,488 个测试位置，图回放与相同批量的普通 FP32 输出分数逐项相等。'
          '另对 11 种输入长度逐一比较 65 个候选概率，最大差值为 0。测试只验证同一设备和测试输入的结果。</p>'
          '<p>解压推理包后执行 <code>python fast_hybrid.py --interactive</code>。输入长度第一次出现时普通执行，第二次录制，之后命中缓存才有上表收益。'
          '短输入按原长度计算，保留长度 64 和最近三种短长度。输入更长时只读取最后 64 个字符。仅 CPU 时回退到普通执行。</p>'
          '<nav><a href="summary.csv">速度汇总</a><a href="timings.csv">每轮计时</a><a href="checks.csv">一致性检查</a>'
          '<a href="config.json">环境与配置</a></nav></section></main></html>']
    (folder/"Speed.html").write_text("\n".join(page),encoding="utf8")
    out=folder/"Fast-Hybrid.zip"
    with zipfile.ZipFile(out,"w",compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("fast_hybrid.py","predict_hybrid.py","predict_duel.py","hybrid_y.py","model.py","sequence_model.py",
                     "memory_scan.py","memory_neuron.py","context_head.py","budget_model.py","lstm_gain.py"):
            z.write(root/name,name)
        for name in ("Speed.html","summary.csv","timings.csv","checks.csv","config.json"):
            z.write(folder/name,name)
        z.writestr("models/models.json",json.dumps(models,indent=2))
        for v in NAMES:
            name="models/"+models["models"][v]["file"]
            z.write(source/name,name)
        z.writestr("README.txt",desc.encode("utf-8-sig"))
    print(folder/"Speed.html",out)


if __name__=="__main__":
    root=Path(__file__).resolve().parent/"results"
    render(Path(sys.argv[1]) if len(sys.argv)>1 else max(f.parent for f in root.glob("speed_*/summary.csv")))
