"""What rounding every weight matrix to 4 exponent bits and N mantissa bits costs the whole model, against exact weights.

    python fp8_accuracy.py FILE 5,4,3,2      FILE from store.py pack; about 40 s per width on Qwen3-4B
    python fp8_accuracy.py FILE blocks       FP8 as Qwen ships it: a scale per 128 x 128 weights, embedding and head left alone
"""
import sys,time;T0=time.time()
from store import *
import codec,pydoc_data.topics as tp
# Rounds every weight matrix as it is decoded, one scale per row, and runs whole 512-token prompts through the 4B model.
K=None
HEAD=False;tiled=Packed.tiled
def watched(s,*a):
    global HEAD
    HEAD=s.shape[0]>100000
    try:return tiled(s,*a)
    finally:HEAD=False
Packed.tiled=watched
def rounded(w):
    if K is None or K=='blocks' and HEAD:return w.float()
    if K=='blocks':
        from fp8 import quantize_blocks,values
        return values(*quantize_blocks(w))
    w=w.float();s=w.abs().amax(1,keepdim=True)/((2-2**-K)*256 if K!=3 else 448);w/=s.clamp_min_(1e-30) # own copy
    c0=1.5*2.**(17-K);small=((w+c0)-c0) # nearest multiple of 2^(-6-K), for values under 2^-6
    b=w.view(t.int32);odd=(b>>(23-K))&1;big=((b+(1<<(22-K))-1+odd)&-(1<<(23-K))).view(t.float32) # K mantissa bits, half to even
    return t.where(w.abs()<2**-6,small,big).mul_(s)
real=F.linear
def linear(x,w,b=None):
    if K is None:return real(x,w)
    return real(x.float(),rounded(w)).bfloat16() # FP32 multiply, to isolate the effect of the weights
class Shim:
    def __getattr__(s,k):return linear if k=='linear' else getattr(t.nn.functional,k)
codec.F=Shim();import model as model_file;model_file.F=codec.F
rows=Packed.rows
Packed.rows=lambda s,ids:rounded(rows(s,ids).view(-1,s.shape[1])).to(t.bfloat16).view(*ids.shape,-1) if K not in (None,'blocks') else rows(s,ids)
def exact(x,w,b=None):return real(x.float(),w.float()).bfloat16()
w0=t.randn(512,2560,device='cuda')*.03
for K in (3,4,5): # the shortcut against PyTorch's FP8 and the codec's own rounding
    from fp8 import quantize,quantize_to
    w1=w0.bfloat16()
    if K==3:q,z=quantize(w1);v=q.view(t.float8_e4m3fn).float()*z[:,None]
    else:
        q,e,z=quantize_to(w1,K);mag=((q&127).long()<<(K-3))|e;ef=mag>>K;m_=(mag&(2**K-1)).float();v=t.where(ef>0,(1+m_/2**K)*t.exp2(ef.float()-7),m_/2**K/64)*t.where(q>127,-1.,1.)*z[:,None]
    assert t.allclose(rounded(w1),v,rtol=1e-6,atol=0),K
K=None
with t.cuda.stream(t.cuda.Stream()),t.inference_mode():
    m=load(started/sys.argv[1])[0];tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    topics=tp.topics;text='\n\n'.join(topics[k] for k in sorted(topics)[::9]);prose=Path('RESEARCH.md').read_text(encoding='utf-8',errors='replace')
    a=tok(text).input_ids[:512*8];b=tok(prose).input_ids[:512*8];ids=t.tensor(a+b,device='cuda');ids=ids[:len(ids)//512*512].view(-1,512);print('tokens',ids.numel(),'load %.0fs'%(time.time()-T0),flush=True)
    def logp():
        return [m(r[None],use_cache=False).logits[0].float().log_softmax(-1).cpu() for r in ids]
    K=None;Shim.__getattr__=lambda s,k:exact if k=='linear' else getattr(t.nn.functional,k);ref=logp() # exact weights, FP32 multiplies
    Shim.__getattr__=lambda s,k:real if k=='linear' else getattr(t.nn.functional,k);runs=[('BF16 as normally run',None,logp())]
    Shim.__getattr__=lambda s,k:linear if k=='linear' else getattr(t.nn.functional,k)
    def report(name,y):
        kl=n=same=loss=l0=0.
        for p,q,r in zip(ref,y,ids):
            p=p.cuda();q=q.cuda();kl+=float((p.exp()*(p-q)).sum());same+=int((p.argmax(-1)==q.argmax(-1)).sum());n+=len(p)
            i=t.arange(511,device='cuda');loss-=float(q[i,r[1:]].sum());l0-=float(p[i,r[1:]].sum())
        c_=len(ids)*511;print('%-22s loss %.4f (%+.4f)  KL %.5f  same top token %.2f%%  [%.0fs]'%(name,loss/c_,(loss-l0)/c_,kl/n,100*same/n,time.time()-T0),flush=True)
    report('exact weights',ref);report(*runs[0][::2]);del runs
    for K in [k if k=='blocks' else int(k) for k in sys.argv[2].split(',')]:y=logp();report('FP8 with block scales' if K=='blocks' else '%d mantissa bits%s'%(K,' (FP8)' if K==3 else ''),y);del y
