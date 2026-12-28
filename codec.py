from driver import *
import numpy as np,statistics,json
import torch.nn.functional as F
from safetensors import safe_open
root=Path(os.environ.get('RANS_MODEL',r'C:\AI\Models\Qwen3-0.6B-HF')) # any BF16 Qwen3 with tied embeddings
class Checkpoint:
    """Read tensors by name from root, whether it is one safetensors file or several."""
    def __init__(self):
        index=root/'model.safetensors.index.json'
        names=sorted(set(json.loads(index.read_text())['weight_map'].values())) if index.exists() else ['model.safetensors']
        self.files=[safe_open(root/n,framework='pt',device='cpu') for n in names]
        self.where={k:f for f in self.files for k in f.keys()}
    def keys(self):return self.where.keys()
    def get_tensor(self,k):return self.where[k].get_tensor(k)
def empty(n,d=t.int32):return t.empty(n,device='cuda',dtype=d)
def normalize(a):
    """Counts to frequencies: sum 4096, nonzero where the count is, each at most 4095."""
    f=np.maximum(np.rint(4096*a/a.sum()).astype(int),(a>0).astype(int))
    while f.sum()!=4096:
        d=int(np.sign(4096-f.sum()))
        v=a*np.log1p(d/np.maximum(f,2 if d<0 else 1))
        v[f+d<1]=-np.inf
        f[v.argmax()]+=d
    if f.max()==4096:
        f[f.argmax()]-=1;f[f.argmin()]=1
    return f
def tables(f,*extra):
    enc=(f<<16)+(f.cumsum()-f)
    dec=np.concatenate([(int(n)<<20)+(np.arange(n,dtype=np.int64)<<8)+i for i,n in enumerate(f) if n]+[np.array(extra,dtype=np.int64)])
    return [t.tensor(x.astype(np.int32),device='cuda') for x in [enc,dec]]
def table(w):
    h=empty(256).zero_()
    launch('hist',512*256,256,w,w.numel(),h)
    return tables(normalize(h.cpu().numpy().astype(float)))
ESCAPE=120 # charge per escaped pair in bits when choosing the alphabet: 16 stored, the rest for the slower path
def pairtable(w):
    """Window base, encoder table and decoder LUT for exponent pairs, see codec.cu."""
    h=empty(65536).zero_();launch('hist2',256*1024,256,w,w.numel(),h)
    h=np.pad(h.cpu().numpy().astype(float).reshape(256,256),((1,0),(1,0))) # row and column 0 stand for exponent -1
    at=max(range(242),key=lambda b:h[b:b+16,b:b+16].sum());base=at-1
    a=h[at:at+16,at:at+16].flatten();a[0]=0;order=np.argsort(-a,kind='stable');best=None
    for size in (16,32,48,64,96,128,160,192,255):
        c=a.copy();c[order[size:]]=0;c[0]=w.numel()/2-c.sum()
        f=normalize(c);used=c>0;cost=-(c[used]*np.log2(f[used]/4096)).sum()+ESCAPE*c[0]
        if best is None or cost<best[0]:best=(cost,f)
    return base,*tables(best[1],base*65537)
GROUP=8 # most vectors per fused launch; codec.cu has one kernel per count
# Path choice in Packed.linear, measured on an RTX 4070 Laptop. Matrices above BIG bytes (here the
# output head) never get a full-size scratch copy; smaller ones are cheap to stage.
BIG=16<<20;TILE=4096;FUSED_BIG=8;FUSED_SMALL=4
def tile_rows(rows,tile):return -(-rows//max(1,rows//tile)//32)*32
PARTS=['raw','states','off','stream','lut']
class Packed:
    """L=0: legacy serial format. L>0: warp-interleaved exponent pairs, see codec.cu."""
    def __init__(self,w,L):
        assert w.dtype==t.bfloat16 and w.is_contiguous()
        n=w.numel();span=32*L if L else 1024
        assert n%span==0 and (L==0 or L>=8 and L%4==0)
        if L:base,enc,lut=pairtable(w);escapes=empty(n//span)
        else:enc,lut=table(w)
        count=empty(n//span);off=raw=states=stream=None
        for flag in [0,1]:
            if L:launch('encode',n//L,128,w,n,L,base,enc,count,escapes,off,stream,states,raw,flag)
            else:launch('oldencode',n//1024,128,w,n,enc,count,off,raw,flag)
            if not flag:
                ends=count.cumsum(0,dtype=t.int32);off=ends-count
                length=int(ends[-1])
                if L:
                    off|=escapes<<31
                    raw=empty(n-2*(n//L),t.uint8);states=empty(n//L);stream=empty(length,t.int16)
                else:raw=empty(length,t.uint8)
        self.attach(w.shape,L,dict(raw=raw,states=states,off=off,stream=stream,lut=lut))
    @classmethod
    def restore(cls,shape,L,parts):
        """Wrap already compressed CUDA tensors, without encoding."""
        p=cls.__new__(cls);p.attach(t.Size(shape),L,parts);return p
    def attach(self,shape,L,parts):
        self.shape=t.Size(shape);self.n=self.shape.numel();self.L=L
        for k in PARTS:setattr(self,k,parts.get(k))
        self.bytes=sum(v.nbytes for v in self.parts().values())
        self.calls=self.x=self.y=None # raw pointers, rebuilt on first use after any move or copy
    def __getstate__(self):return {**self.__dict__,'calls':None,'x':None,'y':None}
    def parts(self):return {k:getattr(self,k) for k in PARTS if getattr(self,k) is not None}
    def ready(self,x=None):
        if self.raw.device!=DEVICE:raise RuntimeError('compressed weights are on %s; decoding needs %s'%(self.raw.device,DEVICE))
        if x is None:return
        if x.device!=DEVICE:raise ValueError('input is on %s, expected %s'%(x.device,DEVICE))
        if x.dtype!=t.bfloat16:raise TypeError('input is %s, expected torch.bfloat16'%x.dtype)
        if x.dim()==0 or x.shape[-1]!=self.shape[1]:raise ValueError('input shape %s does not end in %d'%(tuple(x.shape),self.shape[1]))
    def fusable(self):return bool(self.L) and self.shape[1]/(32*self.L) in (1,2,4)
    def build(self):
        self.ready();n=self.n;L=self.L
        if not self.fusable():raise ValueError('fused decoding needs 1, 2 or 4 whole warps per matrix row')
        self.x=P();self.y=P()
        self.calls={T:Call('fused%d'%T,n//L,128,self.raw,self.states,self.off,self.stream,self.lut,n,L,self.shape[1],self.x,self.y) for T in range(1,GROUP+1)}
    def validate(self):
        """Reject data that could make a kernel read out of bounds, and most corrupted streams."""
        n=self.n;L=self.L;self.ready()
        if L<8 or L%4 or n%(32*L):raise ValueError('bad stream length')
        want=dict(raw=n-2*(n//L),states=n//L,off=n//(32*L),lut=4097)
        kinds=dict(raw=t.uint8,states=t.int32,off=t.int32,stream=t.int16,lut=t.int32)
        if any(getattr(self,k) is None or getattr(self,k).dtype!=d or getattr(self,k).numel()!=want.get(k,self.stream.numel()) for k,d in kinds.items()):
            raise ValueError('wrong part sizes or types')
        off=self.off&0x7fffffff;length=self.stream.numel()
        if int(off[0])!=0 or bool((off[1:]<off[:-1]).any()) or int(off[-1])>length:raise ValueError('bad stream offsets')
        if int(self.lut[4096]) not in range(-65537,241*65537,65537):raise ValueError('bad exponent window')
        bad=empty(1).zero_();launch('check',n//L,128,self.states,self.off,self.stream,self.lut,n,L,length,bad)
        if int(bad):raise ValueError('%d corrupt streams'%int(bad))
    def get(self,out=None,x=None):
        n=self.n;L=self.L;self.ready()
        if x is None:
            if out is None:out=empty(self.shape,t.bfloat16)
            if L:launch('decode',n//L,128,self.raw,self.states,self.off,self.stream,self.lut,out,n,L,0,n//(32*L))
            else:launch('olddecode',n//1024,128,self.raw,self.off,self.lut,out,n)
            return out
        return self.fused(x.view(1,-1))[0]
    def fused(self,x):
        """x is N x columns; returns N x rows. Weights are decoded once per group and never stored."""
        rows,cols=self.shape;N=len(x)
        self.ready(x);x=x.contiguous()
        if x.dim()!=2:raise ValueError('expected tokens x columns')
        if not self.calls:self.build()
        y=empty((N,rows),t.bfloat16);at=0
        while at<N:
            T=min(GROUP,N-at)
            self.x.value=x.data_ptr()+2*at*cols;self.y.value=y.data_ptr()+2*at*rows
            self.calls[T]();at+=T
        return y
    def linear(self,x):
        """F.linear for any input shape, by the cheapest path for its token count."""
        self.ready(x);big=2*self.n>BIG;v=x.reshape(-1,self.shape[1]).contiguous()
        if len(v)<=(FUSED_BIG if big else FUSED_SMALL):y=self.fused(v)
        else:y=self.staged(v)
        return y.view(*x.shape[:-1],-1)
    def staged(self,x,first=0,last=None):
        """F.linear on rows first..last-1, decoded to scratch memory; a large range is decoded in tiles."""
        last=self.shape[0] if last is None else last
        return self.tiled(x,TILE if 2*(last-first)*self.shape[1]>BIG else last-first,first,last)
    def tiled(self,x,tile,first=0,last=None):
        """Like F.linear on the whole matrix, but decodes only about tile rows at a time.
        PyTorch's BF16 multiply loses accuracy on matrices under ~1000 rows and on odd row counts, so rows
        are split evenly, without a short leftover, and rounded up to a multiple of 32."""
        self.ready(x);cols=self.shape[1];L=self.L;rows=(self.shape[0] if last is None else last)-first;tile=tile_rows(rows,tile)
        if not L or tile*cols%(32*L) or first*cols%(32*L):raise ValueError('tiles must hold whole streams')
        buf=empty((min(tile,rows),cols),t.bfloat16);y=empty((len(x),rows),t.bfloat16)
        for a in range(0,rows,tile):
            m=min(tile,rows-a);w=(first+a)*cols//(32*L)
            launch('decode',m*cols//L,128,self.raw,self.states,self.off,self.stream,self.lut,buf,self.n,L,w,m*cols//(32*L))
            y[:,a:a+m]=F.linear(x,buf[:m])
        return y
    def rows(self,ids):
        """Decode selected rows of a matrix with L=columns/32. An out-of-range id gives a row of NaN:
        raising would need a GPU sync on every call and is impossible inside a CUDA graph."""
        self.ready()
        cols=self.shape[1]
        if self.L*32!=cols:raise ValueError('row lookup needs one matrix row per warp (L=columns/32)')
        if ids.device!=DEVICE:raise ValueError('token ids are on %s, expected %s'%(ids.device,DEVICE))
        if ids.dtype not in (t.int64,t.int32):raise TypeError('token ids are %s, expected int64 or int32'%ids.dtype)
        ids=ids.long()
        out=empty((*ids.shape,cols),t.bfloat16)
        if ids.numel():launch('lookup',ids.numel()*32,32,self.raw,self.states,self.off,self.stream,self.lut,ids.contiguous(),out,self.n,self.L)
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
    f=Checkpoint()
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
