"""重复推理专用。使用原模型、原精度与 CUDA Graph，固定窗口，支持 CPU 普通执行。"""
import argparse
from collections import OrderedDict
from pathlib import Path

import torch
from predict_hybrid import load_model


class GraphRunner:
    """每个实例在初始化时的 CUDA 流上串行使用。只读权重，返回独立的完整 logits。"""

    @torch.inference_mode()
    def __init__(self,model,batch=1,length=64):
        device=next(model.parameters()).device
        if device.type!="cuda" or model.training:
            raise ValueError("CUDA Graph 需要在 CUDA 上且已经 eval() 的模型")
        if batch<1 or not 1<=length<=64:
            raise ValueError("批量须为正，字符数须在 1～64")
        self.model=model
        self.stream=torch.cuda.current_stream(device)
        self.tokens=torch.zeros((batch,length),device=device,dtype=torch.long)
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream(device=device)
        stream.wait_stream(self.stream)
        with torch.cuda.device(device),torch.cuda.stream(stream):
            for _ in range(12):
                model(self.tokens)
            stream.synchronize()
            with torch.cuda.graph(self.graph,stream=stream):
                self.result=model(self.tokens)
            self.graph.replay()
        self.stream.wait_stream(stream)

    @torch.inference_mode()
    def __call__(self,tokens):
        if tokens.shape!=self.tokens.shape or tokens.device!=self.tokens.device or tokens.dtype!=torch.long:
            raise ValueError("输入批量、长度、设备或数据类型与录制时不一致")
        if torch.cuda.current_stream(self.tokens.device)!=self.stream:
            raise RuntimeError("请在创建 GraphRunner 的 CUDA 流上调用")
        self.tokens.copy_(tokens)
        self.graph.replay()
        # 不能将下一次执行会覆盖的静态缓冲区直接交给用户。
        return self.result.clone()


class Predictor:
    """以真实前文长度计算，除 64 之外最多缓存三种短长度。"""

    def __init__(self,variant="dynamic",directory=None,device=None,graph=True):
        self.device=torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        model,self.alphabet,self.name=load_model(variant,directory)
        self.model=model.to(self.device).eval()
        self.ids={c:i for i,c in enumerate(self.alphabet)}
        self.runner=self.model
        self.enabled=self.device.type=="cuda" and graph
        self.short=OrderedDict()
        self.seen=set()

    def select(self,length):
        if not self.enabled:
            return self.model
        if length==64 and isinstance(self.runner,GraphRunner):
            return self.runner
        if length in self.short:
            self.short.move_to_end(length)
            return self.short[length]
        if length not in self.seen:
            self.seen.add(length)
            return self.model
        graph=GraphRunner(self.model,length=length)
        if length==64:
            self.runner=graph
        else:
            self.short[length]=graph
            if len(self.short)>3:
                self.seen.remove(self.short.popitem(last=False)[0])
        return graph

    @torch.inference_mode()
    def next_char(self,text,top=5):
        if not text or not 1<=top<=len(self.alphabet):
            raise ValueError("请输入非空英文，候选数须在 1～65")
        text=text[-64:]
        unknown=set(text)-self.ids.keys()
        if unknown:
            raise ValueError("训练字符表中没有 "+repr("".join(sorted(unknown))))
        ids=[self.ids[c] for c in text]
        tokens=torch.tensor([ids],dtype=torch.long,device=self.device)
        scores=self.select(len(ids))(tokens)[0,-1].softmax(-1)
        values,idx=scores.topk(top)
        return [(self.alphabet[k],p) for k,p in zip(idx.tolist(),values.tolist())]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="dynamic")
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--device",choices=("cpu","cuda"))
    parser.add_argument("--eager",action="store_true",help="使用普通 PyTorch 前向")
    parser.add_argument("--interactive",action="store_true",help="连续输入英文前缀，空行退出")
    parser.add_argument("--top",type=int,default=5)
    parser.add_argument("--text",default="To be, or not to be")
    args=parser.parse_args()
    torch.set_num_threads(1)
    net=Predictor(args.model,args.folder,args.device,not args.eager)
    print(net.name,net.device,"CUDA Graph（同一长度第二次录制，之后复用）" if net.enabled else "普通执行")
    def show(text):
        print(repr(text[-64:]),"  ".join(f"{ch!r} {p:.2%}" for ch,p in net.next_char(text,args.top)))
    show(args.text)
    while args.interactive:
        try:
            line=input("英文前缀 > ")
        except EOFError:
            break
        if not line:
            break
        try:
            show(line)
        except ValueError as e:
            print(e)


if __name__=="__main__":
    main()
