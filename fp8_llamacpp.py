"""Matrix-vector work of five Qwen3-4B-FP8 layers: llama.cpp's FP8 kernel, called through its own DLLs, against ours.

    python fp8_llamacpp.py FP8_FOLDER LLAMA_FOLDER [SECONDS]     LLAMA_FOLDER holds the ggml DLLs of a
                                                                 Windows CUDA build with FP8 support (tested with b13043)
llama.cpp has no 128 x 128 block scales, so it gets one scale per matrix: the same weights and reads, slightly less work.
"""
import os
from fp8_model import *
class Ggml:
    F32=0
    def __init__(s,folder):
        os.add_dll_directory(folder);b=s.b=c.CDLL(os.path.join(folder,'ggml-base.dll'));g=c.CDLL(os.path.join(folder,'ggml.dll'));V=c.c_void_p;I=c.c_int64
        class Init(c.Structure):_fields_=[('size',c.c_size_t),('buf',V),('no_alloc',c.c_bool)]
        def f(lib,name,res,*a):x=getattr(lib,name);x.restype=res;x.argtypes=list(a);return x
        name=f(b,'ggml_type_name',c.c_char_p,c.c_int);s.FP8=next((i for i in range(43,60) if name(i)==b'f8_e4m3'),None)
        if s.FP8 is None:raise RuntimeError('this llama.cpp build has no FP8 tensors')
        f(g,'ggml_backend_load',V,c.c_char_p)(os.path.join(folder,'ggml-cuda.dll').encode());s.dev=f(g,'ggml_backend_dev_by_name',V,c.c_char_p)(b'CUDA0');assert s.dev
        s.be=f(b,'ggml_backend_dev_init',V,V,c.c_char_p)(s.dev,None);s.ctx=f(b,'ggml_init',V,Init)(Init(64<<20,None,True));s.new=f(b,'ggml_new_tensor_2d',V,V,c.c_int,I,I);s.mul=f(b,'ggml_mul_mat_ext',V,V,V,V,V,V)
        s.alloc=f(b,'ggml_backend_alloc_ctx_tensors',V,V,V);s.set=f(b,'ggml_backend_tensor_set',None,V,V,c.c_size_t,c.c_size_t);s.fetch=f(b,'ggml_backend_tensor_get',None,V,V,c.c_size_t,c.c_size_t)
        s.newgraph=f(b,'ggml_new_graph_custom',V,V,c.c_size_t,c.c_bool);s.expand=f(b,'ggml_build_forward_expand',None,V,V);s.go=f(b,'ggml_backend_graph_compute',c.c_int,V,V);s.ok=f(b,'ggml_backend_dev_supports_op',c.c_bool,V,V)
    def build(s,mats,xs,repeat):
        """mats: FP8 byte matrices. One graph runs all of them repeat times."""
        w=[s.new(s.ctx,s.FP8,m.shape[1],m.shape[0]) for m in mats];x={n:s.new(s.ctx,s.F32,n,1) for n in xs};one=s.new(s.ctx,s.F32,1,1);graph=s.newgraph(s.ctx,len(mats)*repeat*3+64,False);out=[]
        for r in range(repeat):
            for a,m in zip(w,mats):y=s.mul(s.ctx,a,x[m.shape[1]],one,None);assert s.ok(s.dev,y);s.expand(graph,y);out.append(y)
        assert s.alloc(s.ctx,s.be)
        for a,m in zip(w,mats):h=m.cpu().contiguous();s.set(a,h.data_ptr(),0,h.numel())
        h=t.tensor([.5]);s.set(one,h.data_ptr(),0,4) # one scale per matrix, the simplest case it supports
        for n,v in xs.items():h=v.float().cpu();s.set(x[n],h.data_ptr(),0,4*n)
        s.out=out[:len(mats)];s.graph=graph
    def run(s):assert s.go(s.be,s.graph)==0
    def result(s,i,rows):h=t.empty(rows,dtype=t.float32);s.fetch(s.out[i],h.data_ptr(),0,4*rows);return h.cuda()
def main():
    o=Official(sys.argv[1]);seconds=float(sys.argv[3]) if len(sys.argv)>3 else 40;R=10;N=5;Q=[];n=0
    X={k:t.randn(k,device='cuda',dtype=t.bfloat16) for k in(2560,4096,9728)}
    for i in range(N):
        L='model.layers.%d.'%(i*7)
        for names,K in((['self_attn.%s_proj'%k for k in 'qkv'],1),(['self_attn.o_proj'],2),(['mlp.gate_proj','mlp.up_proj'],1),(['mlp.down_proj'],2)):Q.append((*o.matrix([L+k for k in names]),K))
    g=Ggml(sys.argv[2]);g.build([q for q,_,_ in Q],X,R);g.run();worst=0
    for i,(q,s,K) in enumerate(Q):
        e=q.view(t.float8_e4m3fn).double()@X[q.shape[1]].double()*.5;worst=max(worst,float((g.result(i,q.shape[0]).double()-e).abs().max()/e.abs().max()))
    print('llama.cpp FP8 results against double precision: largest relative error %.1e'%worst)
    plain=[Plain(q,s,K) for q,s,K in Q];coded=[Coded(q,s,K) for q,s,K in Q];assert all(t.equal(a(X[q.shape[1]]),b(X[q.shape[1]])) for a,b,(q,_,_) in zip(plain,coded,Q));weights=sum(q.numel() for q,_,_ in Q)
    def ours(l):
        for _ in range(R):
            for m,(q,_,_) in zip(l,Q):m(X[q.shape[1]])
        t.cuda.synchronize()
    jobs={'llama.cpp FP8':g.run,'our plain FP8':lambda:ours(plain),'our rANS FP8':lambda:ours(coded)};k=Clocks();time.sleep(.3);got={};s0=time.perf_counter()
    while time.perf_counter()-s0<seconds:
        for name,fn in jobs.items():
            t.cuda.synchronize();a=k.now();s=time.perf_counter();fn();v=(time.perf_counter()-s)*1e3/R/N
            if k.now()==a:got.setdefault(a,{}).setdefault(name,[]).append(v)
    k.done.set()
    for (sm,mem),r in sorted(got.items(),reverse=True):
        if set(r)!=set(jobs) or min(map(len,r.values()))<8:continue
        base=statistics.median(r['llama.cpp FP8']);print('core %d MHz, memory %d MHz'%(sm,mem))
        for name in jobs:v=statistics.median(r[name]);d=statistics.quantiles(r[name],n=10);print('  %-14s %.4f ms per layer (10-90%%: %.4f-%.4f, %d samples) %+6.1f%%  %.0f G weights/s'%(name,v,d[0],d[-1],len(r[name]),100*(v/base-1),weights/N/v/1e6))
with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main()
