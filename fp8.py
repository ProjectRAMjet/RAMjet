"""Prototype: FP8 weights with rANS-coded exponents against plain FP8, on Qwen3 matrices rounded to FP8.

    python fp8.py       round trips on awkward data, then speed on five layers; set RANS_MODEL to a Qwen3-4B folder
    fp8_accuracy.py     what rounding the weights costs the whole model
Results and what was tried: fp8.log.
"""
from generate import *
import driver
module=driver.build(Path('codec.cu').read_text()+Path('fp8.cu').read_text());_fn={}
class Kernel(Call):
    """Call into this file's module."""
    def __init__(s,name,n,threads,*a):
        if name not in _fn:_fn[name]=P();check(drv.cuModuleGetFunction(c.byref(_fn[name]),module,name.encode()))
        driver.funcs['fp8.'+name]=_fn[name];super().__init__('fp8.'+name,n,threads,*a)
def quantize(w):
    """BF16 matrix to FP8 bytes and one FP32 scale per row."""
    w=w.float();s=(w.abs().amax(1)/448).clamp_min(1e-30);return (w/s[:,None]).to(t.float8_e4m3fn).view(t.uint8),s
def quantize_blocks(w):
    """BF16 matrix to FP8 bytes and one FP32 scale per 128 x 128 block, the layout of Qwen's FP8 checkpoints."""
    r,c_=w.shape;w=w.float();s=w.abs().view(r//128,128,c_//128,128).amax((1,3))/448;s[s==0]=1;return (w/spread(s)).to(t.float8_e4m3fn).view(t.uint8),s
def spread(s):return s.repeat_interleave(128,0).repeat_interleave(128,1)
def values(q,s):return q.view(t.float8_e4m3fn).float().mul_(s[:,None] if s.dim()==1 else spread(s)) # FP8 to FP32
def packed(lut):
    """Decoder table of codec.tables rearranged as fp8.cu wants it."""
    v=lut.long()&0xffffffff;f=v>>20;n=(f&31)<<27|f>>5|((v>>8)&4095)<<11|(v&15)<<7|((v>>4)&15)<<23;return (n-((n>>31)<<32)).int()
class Plain:
    """x is one BF16 vector; returns one BF16 vector. Set check to reject infinite and NaN inputs, which the kernels hide."""
    check=False
    def __init__(s,q,scale,K=1):
        s.rows,s.cols=q.shape;s.K=K;s.G=s.cols//256//K;assert s.cols==256*s.G*K and K in (1,2,4)
        s.warps=s.rows*K;s.scale=scale;s.b='' if scale.dim()==1 else 'b';assert scale.shape==((s.rows,) if not s.b else (s.rows//128,s.cols//128)) and scale.dtype==t.float32
        s.x=P();s.y=P();s.setup(q)
    def setup(s,q):s.q=q;s.bytes=q.nbytes;s.call=Kernel('fplain'+s.b,s.warps*32,128,q,s.warps,s.G,s.K,s.scale,s.x,s.y)
    def __call__(s,x):
        if s.check and not bool((x.abs()<2.**68).all()):raise ValueError('inputs must be finite and below 2^68')
        y=empty(s.rows,t.bfloat16);s.x.value=x.data_ptr();s.y.value=y.data_ptr();s.call();return y
class Coded(Plain):
    def __init__(s,q,scale,K=1,bits=64):s.bits=bits;super().__init__(q,scale,K)
    def setup(s,q):
        W=s.warps;G=s.G;big=s.bits==64;h=empty(256).zero_();Kernel('fhist',256*1024,256,q,q.numel(),h)()
        enc,lut=tables(normalize(h.cpu().numpy().astype(float)));s.lut=packed(lut);count=empty(W);e=lambda *a:Kernel('enc%d'%s.bits,W*32,128,q,W,G,enc,count,*a)()
        e(None,None,None,None,None,0);end=count.cumsum(0,dtype=t.int32);off=end-count
        s.stream=empty(int(end[-1])+32*big,t.int32 if big else t.int16).zero_();s.states=empty(W*32);s.raw=empty(W*32*(G-1))
        last=empty((W,4)) if big else empty(W*32,t.int16);e(off,s.stream,s.states,s.raw,last,1) # head or tail in fp8.cu
        s.parts=[s.raw,last,s.states,*([] if big else [off]),s.stream,s.lut];s.bytes=sum(v.nbytes for v in s.parts)
        s.call=Kernel('fdot%s%d'%(s.b,s.bits),W*32,128,*s.parts,W,G,s.K,s.scale,s.x,s.y)
    def get(s):
        o=empty((s.rows,s.cols),t.uint8);bad=empty(1).zero_();Kernel('fdec%d'%s.bits,s.warps*32,128,*s.parts,s.warps,s.G,o,bad)();assert int(bad)==0,int(bad);return o
def quantize_to(w,k):
    """BF16 matrix to sign, 4-bit exponent and k mantissa bits: FP8-style bytes, the k-3 lowest bits, row scales."""
    w=w.float();s=(w.abs().amax(1)/((2-2**-k)*256)).clamp_min(1e-30);a=w.abs()/s[:,None]
    e=a.clamp_min(1e-30).log2().floor().clamp(-6,8);m=(a*t.exp2(k-e)).round();up=m>=2**(k+1);m=t.where(up,m/2,m);e=e+up # half to even
    normal=m>=2**k;bits=(((e+7)*normal).long()<<k)|(m.long()-normal.long()*2**k)
    return ((w<0).long()<<7|bits>>(k-3)).to(t.uint8),(bits&(2**(k-3)-1)).to(t.uint8),s
class Wide(Coded):
    """FP8-style coding plus X = 1 or 2 more mantissa bits per weight."""
    def __init__(s,q,extra,scale,X,K=1):s.extra=extra;s.X=X;super().__init__(q,scale,K,64)
    def setup(s,q):
        assert not s.b;super().setup(q);X=s.X;R=4//X;G=s.G;v=s.extra.view(s.warps,G,32,4,2).long();s.extra=None
        z=t.zeros(s.warps,-(-G//R),32,device='cuda',dtype=t.long)
        for g in range(G):
            for j in range(4):
                a=(v[:,g,:,j,0]|v[:,g,:,j,1]<<16)<<(4-X);r=X*(g%R*4+j);z[:,g//R]|=(a<<r|a>>(32-r))&0xffffffff
        s.more=(z-((z>>31)<<32)).to(t.int32).contiguous();s.bytes+=s.more.nbytes
        s.call=Kernel('fdotm%d'%X,s.warps*32,128,*s.parts,s.more,s.warps,G,s.K,s.scale,s.x,s.y)
def test():
    g=t.Generator('cuda').manual_seed(0);R=lambda *a:t.randint(*a,device='cuda',generator=g).to(t.uint8)
    rare=t.full((64,1024),0x5a,device='cuda',dtype=t.uint8);rare.view(-1)[::5003]=3
    normal=(t.randn(1000,2560,device='cuda',generator=g)*20).to(t.float8_e4m3fn).view(t.uint8)
    for name,q in {'normal':normal,'all bytes':R(0,256,(128,1024)),'one value':t.full((4,512),0x3c,device='cuda',dtype=t.uint8),'zeros':R(0,1,(4,512)),'rare':rare,'subnormal':R(0,8,(64,512))}.items():
        fin=q.clone();fin[(fin&127)==127]=0;x=t.randn(q.shape[1],device='cuda',dtype=t.bfloat16);s=t.rand(len(q),device='cuda')+.1
        exact=(fin.view(t.float8_e4m3fn).double()@x.double())*s.double()
        for K in (1,2,4):
            if q.shape[1]%(256*K):continue
            a=Plain(fin,s,K)(x);assert float((a.double()-exact).abs().max())<=.01*float(exact.abs().max()),(name,K)
            for bits in (32,64):assert t.equal(Coded(q,s,K,bits).get(),q) and t.equal(Coded(fin,s,K,bits)(x),a),(name,K,bits) # NaN bytes too
    for rows,cols in ((1024,2560),(2560,4096),(256,9728),(128,512)):
        w=(t.randn(rows,cols,device='cuda',generator=g)*spread(t.exp(2*t.randn(rows//128,cols//128,device='cuda',generator=g)))*.01).bfloat16();w[:128,128:256]=0 # blocks of very different size
        q,s=quantize_blocks(w);x=t.randn(cols,device='cuda',dtype=t.bfloat16);exact=values(q,s).double()@x.double()
        for K in (1,2,4):
            if cols%(256*K):continue
            a=Plain(q,s,K)(x);assert float((a.double()-exact).abs().max())<=.005*float(exact.abs().max()),(rows,cols,K)
            for bits in (32,64):z=Coded(q,s,K,bits);assert t.equal(z.get(),q) and t.equal(z(x),a),(rows,cols,K,bits)
    for kind in range(4): # any byte, subnormals only, inputs of very different size, mostly zeros on both sides
        for rows,cols,K in ((256,2560,2),(256,4096,1),(128,9728,2),(128,1024,4)):
            q=R(0,256,(rows,cols));s=t.exp(3*t.randn(rows//128,cols//128,device='cuda',generator=g))*1e-3;x=t.randn(cols,device='cuda',generator=g)
            if kind==1:q=q&0x87
            if kind==2:x=x*t.exp(6*t.randn(cols,device='cuda',generator=g))
            if kind==3:q=q*(t.rand(rows,cols,device='cuda',generator=g)<.01);x=x*(t.rand(cols,device='cuda',generator=g)<.3)
            q=t.where((q&127)==127,q&0x80,q);x=x.bfloat16();w=values(q,s).double();exact=w@x.double();a=Plain(q,s,K)(x)
            assert bool(((a.double()-exact).abs()<=2**-8*exact.abs()+2**-20*(w.abs()@x.double().abs())).all()),(kind,rows,cols) # BF16 rounding
            for bits in (32,64):z=Coded(q,s,K,bits);assert t.equal(z.get(),q) and t.equal(z(x),a) and not z(x*0).any(),(kind,rows,cols,bits)
    z.check=True
    for bad in (float('nan'),float('inf'),-1e30):
        y=x.clone();y[3]=bad
        try:z(y)
        except ValueError:continue
        raise AssertionError('accepted an input of %s'%bad)
    w=t.randn(512,2560,device='cuda',generator=g).mul(.03).bfloat16();x=t.randn(2560,device='cuda',dtype=t.bfloat16)
    for k in (3,4,5):
        b,e,s=quantize_to(w,k);mag=(b&127).long()<<(k-3)|e;ef=mag>>k;m=(mag&(2**k-1)).double()
        v=t.where(ef>0,(1+m/2**k)*t.exp2(ef.double()-7),m/2**k/64)*t.where(b>127,-1.,1.)*s.double()[:,None];assert float((v-w).norm()/w.double().norm())<.27/2**k
        y=(Wide(b,e,s,k-3) if k>3 else Coded(b,s))(x).double();r=v@x.double();assert float((y-r).abs().mean()/r.abs().mean())<.003,k
    print('round trips ok')
PLAIN='plain FP8'
def race(seconds=45):
    """All matrices of five layers in FP8 with block scales, in 4 mantissa bits with row scales, and in BF16."""
    from model import span
    f=Checkpoint();N=5;X={n:t.randn(n,device='cuda',dtype=t.bfloat16) for n in (2560,4096,9728)};jobs={};size={};count=0
    def add(k,p,x,b):jobs.setdefault(k,[]).append((p,x));size[k]=size.get(k,0)+b
    for i in range(N):
        G=lambda k:t.cat([f.get_tensor(f'model.layers.{i*7}.{n}_proj.weight').cuda() for n in k.split()])
        for w,K in [(G('self_attn.q self_attn.k self_attn.v'),1),(G('self_attn.o'),2),(G('mlp.gate mlp.up'),1),(G('mlp.down'),2)]:
            x=X[w.shape[1]];count+=w.numel();b,s=quantize_blocks(w);p=Plain(b,s,K);add(PLAIN,p,x,b.nbytes+s.nbytes);z=Coded(b,s,K);assert t.equal(z.get(),b) and t.equal(z(x),p(x));add('rANS FP8',z,x,z.bytes+s.nbytes)
            b,e,s=quantize_to(w,4);z=Wide(b,e,s,1,K);add('rANS E4M4',z,x,z.bytes);add('BF16',lambda x,w=w:F.linear(x,w),x,w.nbytes)
            p=Packed(w,span('',w.shape[1],'fused'));add('rANS BF16',lambda x,p=p:p.get(x=x),x,p.bytes)
        del w;gc.collect()
    clocks=Clocks()
    def run(l,n):
        a,b=[t.cuda.Event(enable_timing=True) for _ in range(2)];a.record()
        for _ in range(n):
            for p,x in l:p(x)
        b.record();b.synchronize();return a.elapsed_time(b)/n/N
    # A hot laptop keeps changing its memory clock, so only samples at the same clocks are compared.
    got={};s=time.perf_counter()
    while time.perf_counter()-s<seconds:
        for k,l in jobs.items():
            a=clocks.now();v=run(l,20)
            if clocks.now()==a:got.setdefault(a,{}).setdefault(k,[]).append(v)
    clocks.done.set()
    for (sm,mem),r in sorted(got.items(),reverse=True):
        if set(r)!=set(jobs) or min(map(len,r.values()))<5:continue
        base=statistics.median(r[PLAIN]);print('core %d MHz, memory %d MHz'%(sm,mem))
        for k in jobs:v=statistics.median(r[k]);q=statistics.quantiles(r[k],n=10);print('  %-10s %.4f ms per layer (10-90%%: %.4f-%.4f, %3d samples)  %+6.1f%% vs plain FP8 | %.3f bits per weight'%(k,v,q[0],q[-1],len(r[k]),100*(v/base-1),size[k]*8/count))
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():test();race()
