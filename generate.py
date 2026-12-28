"""Greedy generation with a static KV cache that really advances, eager and as one replayed CUDA graph.

    python generate.py FILE [--dfloat11 DIR]      FILE from store.py pack; DIR from the official dfloat11 compressor

For a model too large to run natively: --layers N compares only its first N layers, --no-native runs rANS alone.
--fast applies fast.py to the native and the rANS model.
Set RANS_MODEL to the checkpoint folder that FILE was packed from.

Every model gets the same prompts, cache size, stream and step function. Rounds alternate the model order.
A laptop GPU throttles after some seconds of load, so results depend on temperature. The default loads
the GPU for --warm seconds first and measures sustained speed; --rest SECONDS idles, then runs once untimed, before each graph run to measure a cooler GPU (one eager
round only, as a token check; ignore its times).
  graph GPU    CUDA event time per step while replaying: GPU execution only
  graph wall   host time per step for the same replays, until the GPU is idle
  graph host   host time spent just issuing replays
  eager wall   the same step run from Python; eager issue is the part spent before waiting for the GPU
"""
from store import *
from fast import speed
from transformers import StaticCache
import argparse,contextlib,threading
STEPS=64
class Clocks:
    """Samples the GPU core and memory clocks. Decoding depends on the core, native inference on memory, and a
    hot laptop lowers both: a core clock lock does not stop the memory from dropping to 7001 or 6001 MHz.
    Reads NVML from a thread of this process, so nothing is left running however the process ends."""
    def __init__(self):
        self.seen=[];self.nv=c.CDLL('nvml.dll');self.gpu=P();self.done=threading.Event()
        uuid='GPU-'+str(t.cuda.get_device_properties(DEVICE).uuid)
        if self.nv.nvmlInit_v2() or self.nv.nvmlDeviceGetHandleByUUID(uuid.encode(),c.byref(self.gpu)):raise RuntimeError('NVML cannot find '+uuid)
        threading.Thread(target=self.read,daemon=True).start()
    def now(self):
        """(core MHz, memory MHz)"""
        a,b=U(),U()
        if self.nv.nvmlDeviceGetClockInfo(self.gpu,1,c.byref(a)) or self.nv.nvmlDeviceGetClockInfo(self.gpu,2,c.byref(b)):raise RuntimeError('NVML cannot read the clocks')
        return a.value,b.value
    def read(self):
        while not self.done.wait(.1):self.seen.append((time.perf_counter(),*self.now()))
    def since(self,start):return [v for at,v,_ in list(self.seen) if at>=start]
    def memory(self,start):return [v for at,_,v in list(self.seen) if at>=start]
class Generator:
    """One model at one context length. The graph reads and updates token and position in place."""
    def __init__(self,m,ids):
        self.m=m;self.ids=ids;n=ids.shape[1];self.n=n
        self.cache=StaticCache(config=m.config,max_cache_len=n+STEPS+1)
        self.token=t.zeros((1,1),device='cuda',dtype=t.long);self.pos=t.zeros(1,device='cuda',dtype=t.long)
        self.out=t.zeros(STEPS+1,device='cuda',dtype=t.long)
        self.start();self.step();self.step()
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=t.cuda.current_stream()):self.step()
    def start(self):
        """Prefill in chunks of 512, so long prompts do not dominate peak memory."""
        self.cache.reset()
        for a in range(0,self.n,512):
            part=self.ids[:,a:a+512]
            y=self.m(part,past_key_values=self.cache,use_cache=True,logits_to_keep=1,cache_position=t.arange(a,a+part.shape[1],device='cuda')).logits
        self.token.copy_(y[:,-1:].argmax(-1));self.pos.fill_(self.n);self.out.zero_();self.out[0]=self.token[0,0]
    def step(self):
        y=self.m(self.token,past_key_values=self.cache,use_cache=True,logits_to_keep=1,cache_position=self.pos).logits
        self.token.copy_(y[:,-1:].argmax(-1));self.pos.add_(1)
        self.out.index_copy_(0,self.pos-self.n,self.token[0])
    def run(self,fn):
        """Prefill, then STEPS timed steps. Returns tokens and per-step ms: wall, host issue, GPU."""
        self.start();a,b=[t.cuda.Event(enable_timing=True) for _ in range(2)]
        t.cuda.synchronize();s=time.perf_counter();a.record()
        for _ in range(STEPS):fn()
        b.record();issue=time.perf_counter()-s;b.synchronize();wall=time.perf_counter()-s
        return self.out.clone(),[1e3*wall/STEPS,1e3*issue/STEPS,a.elapsed_time(b)/STEPS]
def text(n):
    """Real prose from this folder's README, repeated to length."""
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    ids=tok(Path('README.md').read_text(encoding='utf-8')).input_ids
    return t.tensor([(ids*(n//len(ids)+1))[:n]],device='cuda')
def dfloat11(path):
    from dfloat11 import DFloat11Model
    import cupy
    m=DFloat11Model.from_pretrained(str(path),device='cuda:0',attn_implementation='sdpa')
    # The package launches on CuPy's current stream. Without this a torch graph would silently omit decoding.
    return m,cupy.cuda.ExternalStream(t.cuda.current_stream().cuda_stream)
def main():
    a=argparse.ArgumentParser();a.add_argument('file');a.add_argument('--dfloat11');a.add_argument('--layers',type=int);a.add_argument('--no-native',action='store_true');a.add_argument('--fast',action='store_true');a.add_argument('--contexts',default='128,512,2048,4096')
    a.add_argument('--rest',type=float,default=0);a.add_argument('--warm',type=float,default=25);a.add_argument('--rounds',type=int,default=9);a=a.parse_args()
    models={};mb={};ctx=contextlib.nullcontext()
    def add(name,fn):
        gc.collect();t.cuda.empty_cache();b=t.cuda.memory_allocated();m=fn();m=speed(m) if a.fast and name!='dfloat11' else m;gc.collect();models[name]=m;mb[name]=(t.cuda.memory_allocated()-b)/1e6
    if not a.no_native:add('native',lambda:model(a.layers))
    add('rans',lambda:load(started/a.file,a.layers)[0]);base=next(iter(models))
    if a.dfloat11:
        def df():
            nonlocal ctx
            m,ctx=dfloat11(started/a.dfloat11);return m
        add('dfloat11',df)
    print('weights MB',{k:round(v,1) for k,v in mb.items()})
    clocks=Clocks()
    with ctx:
        for n in map(int,a.contexts.split(',')):
            ids=text(n);gen={};peak={}
            for k,m in models.items():
                gen[k]=Generator(m,ids);gc.collect();b=t.cuda.memory_allocated();t.cuda.reset_peak_memory_stats()
                gen[k].run(gen[k].step);peak[k]=(t.cuda.max_memory_allocated()-b)/1e6
            s=time.perf_counter()
            while not a.rest and time.perf_counter()-s<a.warm:
                for k in gen:gen[k].run(gen[k].graph.replay)
            mhz={};mem={};rows={(k,h):[] for k in gen for h in ('eager','graph')};tokens={}
            for h,rounds in (('graph',a.rounds),('eager',0 if a.rest else min(a.rounds,3))): # apart, so slow eager runs do not idle the GPU
                for r in range(rounds+1): # first round is warmup
                    order=list(gen);order=order[r%len(order):]+order[:r%len(order)]
                    for k in order:
                        if a.rest and h=='graph':time.sleep(a.rest);gen[k].run(gen[k].graph.replay) # untimed: leave the idle clock
                        s0=time.perf_counter();o,times=gen[k].run(gen[k].step if h=='eager' else gen[k].graph.replay)
                        tokens.setdefault((k,h),o);assert t.equal(tokens[k,h],o),'run to run difference'
                        if r or rounds==0:rows[k,h].append(times);mhz.setdefault((k,h),[]).extend(clocks.since(s0+.1));mem.setdefault((k,h),[]).extend(clocks.memory(s0))
            for k in gen:
                e,g=[np.median(np.array(rows[k,h]),0) for h in ('eager','graph')]
                a0,b0=tokens[k,'eager'],tokens[base,'eager'];same='none' if t.equal(a0,b0) else int((a0!=b0).nonzero()[0])
                wins=sum(x[2]<y[2] for x,y in zip(rows[k,'graph'],rows[base,'graph']))
                print(f"context {n:5} {k:9} graph GPU {g[2]:7.3f} ms  wall {g[0]:7.3f}  host {g[1]:6.3f} | SM {statistics.median(mhz[k,'graph'] or [0]):4.0f} memory {min(mem[k,'graph'],default=0)}-{max(mem[k,'graph'],default=0)} MHz | eager wall {e[0]:7.3f} ms  issue {e[1]:7.3f} | tok/s graph {1e3/g[0]:6.1f} eager {1e3/e[0]:5.1f} | scratch MB {peak[k]:6.1f} | GPU rounds beating {base} {wins}/{a.rounds} | graph=eager tokens {t.equal(tokens[k,'graph'],tokens[k,'eager'])}, first difference from {base} {same}",flush=True)
            del gen;gc.collect();t.cuda.empty_cache()
    clocks.done.set()
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main()
