"""Expert kernels against PyTorch: random ids with repeats and skipped places, rows of 1, 2 and 4 warps, 0, 3 and 16 extra
mantissa bits, one input per token or per slot, small batches and batches decoded whole. Run: python test_experts.py"""
import sys,ctypes as c
from pathlib import Path
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent))
import torch as t,driver
from codec import Packed
P=c.c_void_p;S=c.c_size_t;module=driver.build((here.parent/'codec.cu').read_text()+(here/'rans.cu').read_text());done={}
def run(name,threads,block,*a):
    if name not in done:done[name]=P();driver.check(driver.drv.cuModuleGetFunction(c.byref(done[name]),module,name.encode()))
    v=[x if isinstance(x,(P,S)) else P(x.data_ptr()) if isinstance(x,t.Tensor) else P() if x is None else c.c_int(x) for x in a]
    driver.check(driver.drv.cuLaunchKernel(done[name],-(-threads//block),1,1,block,1,1,0,P(t.cuda.current_stream().cuda_stream),(P*len(v))(*(c.addressof(x) for x in v)),None))
new=lambda n,d=t.int32:t.full((n,),0x55,device='cuda',dtype=d)
def main():
    g=t.Generator('cuda').manual_seed(3);count=0
    for cols,L in((512,16),(768,24),(2048,64),(4096,64),(6144,48)):
        for K in(0,3,16):
            E,rows=(9,40) if cols>2048 else (17,96);R=cols//(32*L)
            w=t.randn(E,rows,cols,device='cuda',generator=g)*.03
            w=w.bfloat16().float() if K==0 else w.half().float() if K==3 else w;n=w.numel();z=w.view(t.int32)
            top=(z>>16).to(t.int16);p=Packed(top.view(t.bfloat16).view(E*rows,cols),L);d=(p.raw,p.states,p.off,p.stream,p.lut);warps=n//(32*L)
            low=new(warps*32*(L//2 if K==16 else 3*L//32+1)) if K else None
            if K:run('plane',warps*32,128,w,2,n,L,0,warps,K,low)
            for tokens,slots,across in((1,8,1),(1,3,3),(2,4,1),(7,3,3),(40,4,1),(40,4,4),(300,5,1)):
                ids=t.randint(-1,E,(tokens,E+3),device='cuda',generator=g,dtype=t.int32) # stored with a longer stride, as llama.cpp does
                if tokens==40:ids[:,0]=2 # one expert that everyone picks
                x=t.randn(tokens,across,cols,device='cuda',generator=g);places=tokens*slots
                pick=ids[:,:slots].long();want=t.einsum('psrc,psc->psr',w.double()[pick.clamp(0)],x.double().expand(tokens,slots,cols)) if places<200 else None
                if want is None:want=t.stack([t.einsum('src,sc->sr',w.double()[pick[i].clamp(0)],x[i].double().expand(slots,cols)) for i in range(tokens)])
                want[pick<0]=0;scale=want.abs().max()
                common=(cols,rows);results=[]
                def product(name,work,items):
                    out=new(places*rows,t.float32);run(name+'_%d'%K,items*rows*R*32,128,*d,low,n,L,*common,work,items,E+3,x,S(across*cols),S(cols),across,slots,out);results.append(out.view(tokens,slots,rows))
                product('expert1',ids,places)
                kinds=min(E+1,places);items=min(places,(places+7*kinds)//8);work=new(items*10+places)
                run('group',1024,1024,ids,E+3,slots,tokens,E,items,work,work[items*10:]);product('expert8',work,items)
                for r in results:
                    e=float((r.double()-want).abs().max()/scale);assert e<2e-6,(cols,K,tokens,e);assert not r[pick<0].any()
                assert t.equal(results[0],results[1]) # sharing a decode never changes a result
                used=new(E);run('needed',1024,1024,ids,E+3,slots,tokens,E,used);assert t.equal(used>0,t.bincount(pick[pick>=0].flatten(),minlength=E)>0)
                whole=t.zeros(n,device='cuda');run('restore_needed',warps*32,128,*d,low,K,2,whole,n,L,rows*R,used);assert t.equal(whole.view(t.int32).view(E,-1),z.view(E,-1)*(used>0)[:,None])
                count+=1
    print(count,'cases passed');marks(g)
def marks(g):
    """No needed expert may be missed while other work of uneven length fills the GPU, so that blocks start at different times."""
    f=P();other=driver.build('extern "C" __global__ void busy(int n,int* out){unsigned v=blockIdx.x*2654435761u+n;v^=v>>13;v*=1540483477u;v^=v>>15;float x=threadIdx.x;for(unsigned i=0;i<v%64*300;i++)x=x*1.0001f+.5f;if(x==-1)*out=1;}')
    driver.check(driver.drv.cuModuleGetFunction(c.byref(f),other,b'busy'));side=t.cuda.Stream();junk=new(4)
    for E in(128,896):
        used=new(E);lost=t.zeros((),dtype=t.int64,device='cuda');wide=(t.arange(1,E+1,device='cuda')**-1.2).log();sets=[]
        for _ in range(20):sets.append((wide-(-t.rand(512,E,device='cuda',generator=g).log()).log()).topk(8,1).indices.int()) # some experts are picked only a few times
        want=[t.bincount(i.flatten(),minlength=E)>0 for i in sets]
        for n in range(400):
            for k in range(3):a=[c.c_int(n),P(junk.data_ptr())];driver.check(driver.drv.cuLaunchKernel(f,4000,1,1,256,1,1,0,P(side.cuda_stream),(P*2)(*(c.addressof(x) for x in a)),None))
            for i in range(20):run('needed',1024,1024,sets[i],8,8,512,E,used);lost+=(want[i]!=(used!=0)).any()
            t.cuda.synchronize()
        assert not lost,(E,int(lost),'of 8000 runs marked the wrong experts')
    print('16000 runs on a busy GPU marked the right experts')
if __name__=='__main__':main()
