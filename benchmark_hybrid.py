"""比较 fp32 普通执行和图回放，验证每份模型的所有测试位置及若干变长前缀。"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import statistics as st
from time import perf_counter_ns

import torch

from fast_hybrid import Predictor,GraphRunner
from predict_hybrid import folder as model_folder
from predict_duel import predict
from compare_sequence import corpus,write_csv,ROOT,DIGEST

MODELS=("plain_drop","lstm","dynamic","half","four")
REPEATS=7
CALLS=64


def measure(call,samples):
    torch.cuda.synchronize()
    t=perf_counter_ns()
    for x in samples:
        call(x)
    torch.cuda.synchronize()
    return (perf_counter_ns()-t)/1000/len(samples)


@torch.inference_mode()
def verify(model,runner,test,b):
    # 对批 64 的尾批补足行数。只计入真实样本。
    differences=torch.zeros((),dtype=torch.long,device="cuda")
    maxerr=torch.zeros((),device="cuda")
    n=0
    # 逐条覆盖整个测试集，避免只检查同一输入。
    for part in test.split(b):
        x=part[:,:-1].contiguous()
        size=len(part)
        if size<b:
            x=torch.cat((x,test[:b-size,:-1])).contiguous()
        eager=model(x)[:size]
        replay=runner(x)[:size]
        maxerr=torch.maximum(maxerr,(replay-eager).abs().max())
        differences+=(eager.argmax(-1)!=replay.argmax(-1)).sum()
        n+=size*x.shape[1]
    assert n==111488 and int(differences)==0 and float(maxerr)==0
    return dict(positions=n,different=int(differences),max_error=float(maxerr))


def summarize(timings):
    result=[]
    keys=list(dict.fromkeys((r["model"],r["batch"],r["scope"]) for r in timings))
    for v,b,scope in keys:
        rows=[r for r in timings if r["model"]==v and r["batch"]==b and r["scope"]==scope]
        assert len(rows)==REPEATS
        data=dict(model=v,batch=b,scope=scope)
        for method in ("eager","graph"):
            values=[r[method+"_us"] for r in rows]
            data[method+"_us"]=st.median(values)
            data[method+"_min"]=min(values)
            data[method+"_max"]=max(values)
        data["speedup"]=data["eager_us"]/data["graph_us"]
        data["wins"]=sum(r["graph_us"]<r["eager_us"] for r in rows)
        result.append(data)
    return result


@torch.inference_mode()
def run(directory,output):
    torch.set_num_threads(1)
    data,alpha,_=corpus("cuda")
    valid,test=data[1:]
    meta=json.loads((directory/"models.json").read_text(encoding="utf-8"))
    assert meta["alphabet"]==alpha and meta["family"]=="hybrid"
    output.mkdir(exist_ok=False,parents=True)
    config=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
                source=str(directory.parent.name),sha256=DIGEST,repeats=REPEATS,calls=CALLS,
                weights={v:meta["models"][v] for v in MODELS})
    (output/"config.json").write_text(json.dumps(config,indent=2),encoding="utf8")
    prompts=["".join(alpha[k] for k in ids) for ids in valid[:CALLS,:-1].tolist()]
    records=[]
    checks=[]
    for b in (1,64):
        # 每轮对所有版本轮换顺序，固定一条 CUDA 流，计时不含模型加载、图捕获和预热。
        models={}
        for v in MODELS:
            p=Predictor(v,directory,"cuda",False)
            x=valid[:b,:-1].contiguous()
            for _ in range(12):
                p.model(x)
            torch.cuda.synchronize()
            t=perf_counter_ns()
            graph=GraphRunner(p.model,b)
            torch.cuda.synchronize()
            setup_ms=(perf_counter_ns()-t)/1e6
            checked=verify(p.model,graph,test,b)
            prefixerr=0.
            if b==1:
                p.runner=graph
                p.enabled=True
                for n in (1,2,5,8,14,23,32,49,63,64,88):
                    text=(prompts[n%CALLS]+prompts[1])[:n]
                    slow=dict(predict(p.model,alpha,text,65))
                    p.next_char(text,65)
                    fast=dict(p.next_char(text,65))
                    assert isinstance(p.select(min(n,64)),GraphRunner)
                    prefixerr=max(prefixerr,max(abs(slow[c]-fast[c]) for c in alpha))
                    assert next(iter(slow))==next(iter(fast))
                assert prefixerr==0
                p.short.clear()
            checks.append(dict(model=v,batch=b,setup_ms=setup_ms,prefix_error=prefixerr,**checked))
            models[v]=(p,graph)
            print("核验",v,b,checked,round(setup_ms,2),prefixerr,flush=True)
        samples=[valid[i:i+b,:-1].contiguous() for i in range(CALLS)]
        for rep in range(REPEATS):
            order=MODELS[rep%len(MODELS):]+MODELS[:rep%len(MODELS)]
            for j,v in enumerate(order):
                p,graph=models[v]
                for scope in (("device","text") if b==1 else ("device",)):
                    row=dict(model=v,batch=b,scope=scope,repeat=rep+1)
                    order2=("eager","graph") if (rep+j)%2==0 else ("graph","eager")
                    for mode in order2:
                        f=p.model if mode=="eager" else graph
                        p.runner=f
                        p.enabled=mode=="graph"
                        call,inputs=(f,samples) if scope=="device" else (p.next_char,prompts)
                        for x in inputs[:6]:
                            call(x)
                        row[mode+"_us"]=measure(call,inputs)
                    records.append(row)
        del models,p,graph,call,f
        torch.cuda.synchronize()
    summary=summarize(records)
    for filename,rows in [("checks",checks),("timings",records),("summary",summary)]:
        write_csv(output/(filename+".csv"),rows)
    print(output)
    for r in summary:
        print("{model:12s} {batch:2} {scope:6s} {eager_us:.1f} → {graph_us:.1f} μs  {speedup:.2f}x {wins}/7".format(**r))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    output=args.out or ROOT/"results"/f"speed_{datetime.now():%Y%m%d_%H%M%S_%f}"
    print(output,flush=True)
    run(args.models or model_folder(),output)
