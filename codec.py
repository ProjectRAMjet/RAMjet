from driver import *
import numpy as np,statistics,json
from safetensors import safe_open
root=Path(r'C:\AI\Models\Qwen3-0.6B-HF')
def empty(n,d=t.int32):return t.empty(n,device='cuda',dtype=d)
def table(w):
    h=empty(256).zero_()
    launch('hist',512*256,256,w,w.numel(),h)
    a=h.cpu().numpy().astype(float)
    f=np.maximum(np.rint(4096*a/a.sum()).astype(int),(a>0).astype(int))
    while f.sum()!=4096:
        d=int(np.sign(4096-f.sum()))
        v=a*np.log1p(d/np.maximum(f,2 if d<0 else 1))
        v[f+d<1]=-np.inf
        f[v.argmax()]+=d
    if f.max()==4096:
        f[f.argmax()]-=1;f[f.argmin()]=1
    enc=(f<<16)+(f.cumsum()-f)
    dec=np.concatenate([(int(n)<<20)+(np.arange(n,dtype=np.int64)<<8)+i for i,n in enumerate(f) if n])
    return [t.tensor(x.astype(np.int32),device='cuda') for x in [enc,dec]]
PARTS=['raw','states','off','stream','lut']
class Packed:
    """L=0: legacy format. L>0: warp-interleaved format, see codec.cu."""
    def __init__(self,w,L):
        assert w.dtype==t.bfloat16 and w.is_contiguous()
        n=w.numel();span=32*L if L else 1024
        assert n%span==0 and (L==0 or L>=8 and L%4==0)
        enc,lut=table(w);count=empty(n//span);off=raw=states=stream=None
        for flag in [0,1]:
            if L:launch('encode',n//L,128,w,n,L,enc,count,off,stream,states,raw,flag)
            else:launch('oldencode',n//1024,128,w,n,enc,count,off,raw,flag)
            if not flag:
                ends=count.cumsum(0,dtype=t.int32);off=ends-count
                length=int(ends[-1])
                if L:
                    raw=empty(n-2*(n//L),t.uint8);states=empty(n//L);stream=empty(max(length,1),t.int16)
                else:raw=empty(length,t.uint8)
        self.attach(w.shape,L,dict(raw=raw,states=states,off=off,stream=stream,lut=lut))
    @classmethod
    def restore(cls,shape,L,parts):
        """Wrap already compressed CUDA tensors, without encoding."""
        p=cls.__new__(cls);p.attach(t.Size(shape),L,parts);return p
    def attach(self,shape,L,parts):
        self.shape=shape;self.n=n=shape.numel();self.L=L
        for k in PARTS:setattr(self,k,parts[k])
        self.bytes=sum(v.nbytes for v in self.parts().values())
        self.call=None
        if L and L*32==shape[1]:
            self.x=P();self.y=P()
            self.call=Call('fused',n//L,128,self.raw,self.states,self.off,self.stream,self.lut,n,L,self.x,self.y)
    def parts(self):return {k:getattr(self,k) for k in PARTS if getattr(self,k) is not None}
    def get(self,out=None,x=None):
        n=self.n;L=self.L
        if x is None:
            if out is None:out=empty(self.shape,t.bfloat16)
            if L:launch('decode',n//L,128,self.raw,self.states,self.off,self.stream,self.lut,out,n,L)
            else:launch('olddecode',n//1024,128,self.raw,self.off,self.lut,out,n)
            return out
        assert self.call and x.dtype==t.bfloat16 and x.numel()==L*32 and x.is_contiguous()
        y=empty(self.shape[0],t.bfloat16)
        self.x.value=x.data_ptr();self.y.value=y.data_ptr();self.call()
        return y
    def rows(self,ids):
        """Decode selected rows of a 1024-column, L=32 matrix."""
        assert self.L==32 and self.shape[1]==1024
        out=empty((*ids.shape,1024),t.bfloat16)
        launch('lookup',ids.numel()*32,32,self.raw,self.states,self.off,self.stream,self.lut,ids.contiguous(),out,self.n)
        return out
def bench(fn,reps=20):
    for _ in range(3):fn()
    g=t.cuda.CUDAGraph()
    with t.cuda.graph(g,stream=t.cuda.current_stream()):fn()
    for _ in range(5):g.replay()
    times=[]
    for _ in range(7):
        a,b=[t.cuda.Event(enable_timing=True) for _ in range(2)]
        a.record()
        for j in range(reps):g.replay()
        b.record();b.synchronize();times.append(a.elapsed_time(b)/reps)
    return round(statistics.median(times),5)
def micro():
    with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
        for key in ['model.layers.0.mlp.up_proj.weight','model.layers.0.mlp.down_proj.weight','model.embed_tokens.weight']:
            w=f.get_tensor(key).cuda()
            x=t.randn(w.shape[1],device='cuda',dtype=t.bfloat16)
            ref=w@x;out=t.empty_like(w)
            reps=5 if w.numel()>10000000 else 40
            print(key,'native ms',bench(lambda:w@x,reps))
            for L in dict.fromkeys([0,32,64,128,w.shape[1]//32]):
                p=Packed(w,L);assert t.equal(w,p.get(out))
                print('L',L,'bpw',round(p.bytes*8/w.numel(),4),'decode',bench(lambda:p.get(out),reps),'staged',bench(lambda:p.get(out)@x,reps),end=' ')
                if L*32==w.shape[1]:
                    y=p.get(x=x);print('fused',bench(lambda:p.get(x=x),reps),'diff',int((ref!=y).sum()),'max',float((ref-y).abs().max()))
                else:print()
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():micro()
