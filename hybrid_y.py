"""每层同时读取 LSTM 和记忆窗口中的因果注意力，然后将两条支路送入共享前馈层。"""
import math
import torch
from torch import nn
from torch.nn import functional as F

from lstm_gain import build_duel,VARIANTS as BASELINES,DROP

HYBRIDS=("half","static","dynamic","four")
SHAPE=dict(width=80,heads=4,hidden=80,ff=208,layers=2)


class ParallelBlock(nn.Module):
    def __init__(self,mode,width=80,heads=4,hidden=80,ff=208):
        super().__init__()
        if width!=hidden or width%heads or mode not in HYBRIDS:
            raise ValueError("请检查支路宽度、头数和分配方式")
        self.heads=heads
        self.mode=mode
        self.lstm=nn.LSTM(width,hidden,batch_first=True)
        self.memory_out=nn.Linear(hidden,width,bias=False)
        self.qkv=nn.Linear(width,3*width)
        self.attention_out=nn.Linear(width,width)
        self.norm1=nn.LayerNorm(width)
        self.ff=nn.Sequential(nn.Linear(width,ff),nn.GELU(),nn.Linear(ff,width))
        self.norm2=nn.LayerNorm(width)
        # LSTM 内部只用两个偏置之和。前三段之差的一半分别充当 U、V 和门的截距。
        with torch.no_grad():
            a,b=self.lstm.bias_ih_l0[:3*width],self.lstm.bias_hh_l0[:3*width]
            mean=(a+b)*.5
            a.copy_(mean)
            b.copy_(mean)

    def memory_branch(self,x):
        h,_=self.lstm(x)
        return F.layer_norm(self.memory_out(h),(x.shape[-1],))

    def attention_branch(self,x):
        b,t,w=x.shape
        q,k,v=self.qkv(x).reshape(b,t,3,self.heads,w//self.heads).permute(2,0,3,1,4).unbind()
        att=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        att=self.attention_out(att.transpose(1,2).reshape(b,t,w))
        return F.layer_norm(att,(w,))

    def branches(self,x):
        return self.memory_branch(x),self.attention_branch(x)

    def gain(self,mem,att):
        """Y 的中心为 1。Y/2 是分给 LSTM 的线性混合系数。"""
        if self.mode=="half":
            return mem.new_ones((*mem.shape[:-1],1))
        n=self.heads if self.mode=="four" else 1
        w=mem.shape[-1]
        delta=(self.lstm.bias_ih_l0-self.lstm.bias_hh_l0)*.5
        u,v,c,_=delta.chunk(4)
        bias=c[:n].view(1,1,n)
        if self.mode=="static":
            score=bias.expand(*mem.shape[:-1],n)
        else:
            score=(mem*u+att*v).unflatten(-1,(n,w//n)).sum(-1)/math.sqrt(w//n)+bias
        return 1+torch.tanh(score)

    def forward(self,x,inspect=False,override=None):
        mem,att=self.branches(x)
        y=self.gain(mem,att) if override is None else override
        alpha=y*.5
        if alpha.shape[-1]!=1:
            alpha=alpha.repeat_interleave(x.shape[-1]//alpha.shape[-1],-1)
        mixed=alpha*mem+(1-alpha)*att
        h=self.norm1(x+F.dropout(mixed,p=DROP,training=self.training))
        out=self.norm2(h+F.dropout(self.ff(h),p=DROP,training=self.training))
        return (out,y) if inspect else out


class Hybrid(nn.Module):
    def __init__(self,mode,vocab=65,length=64,width=80,heads=4,hidden=80,ff=208,layers=2):
        super().__init__()
        self.token=nn.Embedding(vocab,width)
        self.position=nn.Parameter(torch.randn(1,length,width)*.02)
        self.blocks=nn.ModuleList(ParallelBlock(mode,width,heads,hidden,ff) for _ in range(layers))
        self.projections=nn.ModuleList([nn.Linear(width,vocab)])

    def forward(self,tokens,inspect=False,overrides=None):
        x=self.token(tokens)+self.position[:,:tokens.shape[1]]
        ys=[]
        for i,block in enumerate(self.blocks):
            x=block(x,inspect,overrides[i] if overrides is not None else None)
            if inspect:
                x,y=x
                ys.append(y)
        z=self.projections[0](x)
        return (z,ys) if inspect else z


def build_hybrid(arch,v,config,seed):
    if v in BASELINES:
        return build_duel("duel",v,config,seed)
    torch.manual_seed(seed)
    return Hybrid(v,config["vocab"],config["length"],**SHAPE)
