"""Prototype: generate text with Qwen3 whose layers are FP8 with 128 x 128 block scales; embedding and output head stay BF16, rANS-coded.

    python fp8_model.py FILE rans|plain [CONTEXTS]             FILE from store.py pack; its BF16 weights are rounded to FP8 here
    python fp8_model.py FILE rans|plain CONTEXTS FOLDER        layers from an official FP8 checkpoint such as Qwen3-4B-FP8;
                                                               FILE still supplies the embedding and head, which must match
"""
from fp8 import *
from fp8 import Kernel
from fast import speed
import model as mf
class Matrix:
    """Stands in for a Packed matrix inside model.Linear and model.Group."""
    def __init__(s,q,scale,kind):
        rows,cols=q.shape;K=1 # as for BF16: at most 2560 weights per warp, but only whole groups of 256
        while K<4 and cols//K>2560 and cols%(512*K)==0:K*=2
        s.shape=q.shape;s.scale=scale;s.m=(Coded if kind=='rans' else Plain)(q,scale,K);s.kind=kind;s.bytes=s.m.bytes+scale.nbytes
    def ready(s,x):
        if x.dtype!=t.bfloat16 or x.shape[-1]!=s.shape[1] or x.device!=DEVICE:raise ValueError('expected BF16 input ending in %d on %s'%(s.shape[1],DEVICE))
    def linear(s,x):
        s.ready(x);v=x.reshape(-1,s.shape[1]).contiguous()
        y=t.stack([s.m(r) for r in v]) if len(v)<=8 else s.staged(v);return y.view(*x.shape[:-1],-1)
    def staged(s,x,first=0,last=None):
        """Long inputs: FP32 multiply on dequantized rows, 1024 at a time."""
        last=s.shape[0] if last is None else last;q=s.m.get() if s.kind=='rans' else s.m.q;x=x.float()
        return t.cat([F.linear(x,values(q[a:min(a+1024,last)],s.scale[a//128:-(-min(a+1024,last)//128)])).bfloat16() for a in range(first,last,1024)],1)
class Official:
    """Layers of a Qwen FP8 checkpoint: weight = FP8 value * weight_scale_inv, one scale per 128 x 128 weights."""
    def __init__(s,folder):
        from pathlib import Path
        folder=Path(folder);c_=json.loads((folder/'config.json').read_text())['quantization_config']
        if (c_['quant_method'],c_['fmt'],c_['weight_block_size'])!=('fp8','e4m3',[128,128]):raise ValueError('unsupported FP8 format %s'%c_)
        files=[safe_open(str(p),framework='pt',device='cpu') for p in sorted(folder.glob('*.safetensors'))];s.where={k:f for f in files for k in f.keys()}
    def get(s,k):return s.where[k].get_tensor(k).cuda()
    def matrix(s,names):
        """The named matrices stacked as in our layout: bytes, FP32 scales."""
        q=[s.get(n+'.weight') for n in names];z=[s.get(n+'.weight_scale_inv').float() for n in names]
        for a,b in zip(q,z):
            if a.dtype!=t.float8_e4m3fn or b.shape!=(a.shape[0]//128,a.shape[1]//128) or a.shape[0]%128 or a.shape[1]%128:raise ValueError('unexpected FP8 tensors in %s'%names)
        return t.cat([a.view(t.uint8) for a in q]),t.cat(z)
def fp8_model(path,kind,folder=None):
    official=Official(folder) if folder else None
    m=load(path)[0];comp=m.compressed;comp.cpu();gc.collect();t.cuda.empty_cache();total=0
    for name,p in comp.packs.items():
        p=Packed.restore(p.shape,p.L,{k:v.cuda() for k,v in p.parts().items()})
        if name=='lm_head':
            if official and not all(t.equal(official.get(k),p.get()) for k in ('model.embed_tokens.weight','lm_head.weight') if k in official.where):raise ValueError('embedding or head differs from FILE')
            m.lm_head.p=m.model.embed_tokens.p=p;total+=p.bytes;continue
        z=Matrix(*(official.matrix(mf.members(name)) if official else quantize_blocks(p.get())),kind);total+=z.bytes;first=m.get_submodule(mf.members(name)[0])
        if '+' in name:first.group.p=z
        else:first.p=z
    if official:
        for k in official.where:
            if 'norm' in k:m.get_parameter(k).copy_(official.get(k))
    del m.compressed,comp;gc.collect();t.cuda.empty_cache();return speed(m),total
def main():
    path=started/sys.argv[1];kind=sys.argv[2];m,size=fp8_model(path,kind,sys.argv[4] if len(sys.argv)>4 else None);print(kind,'FP8 weights %.0f MB, GPU memory %.0f MB'%(size/1e6,t.cuda.memory_allocated()/1e6),flush=True)
    clocks=Clocks()
    for n in map(int,(sys.argv[3] if len(sys.argv)>3 else '128,2048,4096').split(',')):
        g=Generator(m,text(n));g.run(g.graph.replay);s=time.perf_counter();r=[g.run(g.graph.replay) for _ in range(4)];mhz=clocks.since(s);mem=clocks.memory(s);e=g.run(g.step)
        assert all(t.equal(o,e[0]) for o,_ in r)
        print('context %4d  graph GPU %.2f ms per token, %.1f tok/s | eager %.2f ms | core %d-%d, memory %d-%d MHz | tokens %s all %s'%(n,statistics.median(x[2] for _,x in r),1e3/statistics.median(x[0] for _,x in r),e[1][0],min(mhz),max(mhz),min(mem),max(mem),e[0][:8].tolist(),digest(e[0].cpu())[:12]),flush=True);del g;gc.collect();t.cuda.empty_cache()
    clocks.done.set()
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main()
