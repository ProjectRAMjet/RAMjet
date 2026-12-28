from codec import *
from transformers import AutoConfig,AutoModelForCausalLM,AutoTokenizer,DynamicCache
import gc
class Linear(t.nn.Module):
    def __init__(self,p,mode):
        super().__init__();self.p=p;self.mode=mode
    def forward(self,x):
        if self.mode=='fused':return self.p.linear(x)
        return F.linear(x,self.p.get()) # 64 and 32 stay bit-exact with native, at full scratch cost
class Group:
    """Matrices stacked into one because they multiply the same input: Q/K/V, and the MLP's gate/up. For a few
    tokens one launch serves all of them: the first member called computes every result, the others pick theirs
    up if they get the same tensor. Longer inputs decode each member's rows on their own."""
    def __init__(self,p,rows):
        self.p=p;self.ends=np.cumsum(rows).tolist();self.starts=[0]+self.ends[:-1];self.x=None;self.left={}
    def __getstate__(self):return {**self.__dict__,'x':None,'left':{}}
    def __call__(self,i,x):
        if x.shape[:-1].numel()>FUSED_BIG:
            self.p.ready(x);return self.p.staged(x.reshape(-1,x.shape[-1]).contiguous(),self.starts[i],self.ends[i]).view(*x.shape[:-1],-1)
        if self.x is not x or i not in self.left:
            y=self.p.linear(x);self.x=x;self.left={j:y[...,a:b] for j,(a,b) in enumerate(zip(self.starts,self.ends))}
        y=self.left.pop(i)
        if not self.left:self.x=None
        return y
class Member(t.nn.Module):
    def __init__(self,group,i):super().__init__();self.group=group;self.i=i
    def forward(self,x):return self.group(self.i,x)
JOIN=[('self_attn.',['q_proj','k_proj','v_proj']),('mlp.',['gate_proj','up_proj'])]
def joined(names,mode):
    """Names of the matrices to store, 'a.b.x+y' for a group, in the order of the first member."""
    names=list(names);out={}
    for n in names:
        head,_,leaf=n.rpartition('.')
        for at,g in JOIN:
            if mode=='fused' and leaf in g and (head+'.').endswith(at) and all(head+'.'+x in names for x in g):n=head+'.'+'+'.join(g)
        out[n]=None
    return list(out)
def members(name):
    head,_,leaf=name.rpartition('.');return [head+'.'+x if head else x for x in leaf.split('+')]
class Embed(t.nn.Module):
    def __init__(self,p):super().__init__();self.p=p
    def forward(self,ids):
        return self.p.rows(ids)
class Compressed(t.nn.Module):
    """Owns every compressed matrix in one buffer, so state_dict, .to() and copies see it.
    layout: name -> dict(shape, L, parts: part -> [byte offset, count, dtype name])."""
    @staticmethod
    def plan(items):
        """items: (name, shape, L, {part: (count, dtype)}) -> layout, total bytes"""
        at=0;layout={}
        for name,shape,L,parts in items:
            d={}
            for k,(count,dtype) in parts.items():
                d[k]=[at,count,str(dtype).removeprefix('torch.')];at+=(count*dtype.itemsize+511)//512*512
            layout[name]=dict(shape=list(shape),L=L,parts=d)
        return layout,at
    @staticmethod
    def views(entry,arena):
        out={}
        for k,(at,count,dtype) in entry['parts'].items():
            d=getattr(t,dtype);out[k]=arena[at:at+count*d.itemsize].view(d)
        return out
    def __init__(self,layout,arena):
        super().__init__();self.layout=layout;self.register_buffer('arena',arena)
        self.packs={name:Packed.restore(e['shape'],e['L'],self.views(e,arena)) for name,e in layout.items()}
        self.register_load_state_dict_post_hook(lambda m,_:m.rebind(True))
    @classmethod
    def gather(cls,packs):
        """Move separately allocated matrices into one arena, freeing each as it goes."""
        layout,size=cls.plan((n,p.shape,p.L,{k:(v.numel(),v.dtype) for k,v in p.parts().items()}) for n,p in packs.items())
        arena=empty(size,t.uint8)
        for n in list(packs):
            p=packs.pop(n)
            for k,v in cls.views(layout[n],arena).items():v.copy_(getattr(p,k))
        return cls(layout,arena)
    def rebind(self,validate=False):
        for n,p in self.packs.items():
            p.attach(p.shape,p.L,self.views(self.layout[n],self.arena))
            if validate and self.arena.device==DEVICE:p.validate()
    def _apply(self,fn,recurse=True):
        super()._apply(fn,recurse);self.rebind();return self
    def get_extra_state(self):return self.layout
    def set_extra_state(self,state):pass # compared below, before anything is overwritten
    def _load_from_state_dict(self,state,prefix,meta,strict,missing,unexpected,errors):
        other=state.get(prefix+'_extra_state')
        if other is not None and other!=self.layout:
            errors.append('compressed layout differs; use store.load for another checkpoint');return
        super()._load_from_state_dict(state,prefix,meta,strict,missing,unexpected,errors)
def install(m,comp,mode):
    """Swap the native matrices for compressed ones. The embedding shares the output matrix."""
    for name,p in comp.packs.items():
        if name=='lm_head':m.model.embed_tokens=Embed(p)
        parts=members(name)
        if len(parts)==1:m.set_submodule(name,Linear(p,mode));continue
        group=Group(p,[m.get_submodule(n).out_features for n in parts])
        for i,n in enumerate(parts):m.set_submodule(n,Member(group,i))
    m.compressed=comp
def shorten(cfg,layers):
    """Keep only the first layers, to compare models that do not fit whole."""
    if layers:
        cfg.num_hidden_layers=layers
        if getattr(cfg,'layer_types',None):cfg.layer_types=cfg.layer_types[:layers]
    return cfg
def model(layers=None):
    cfg=shorten(AutoConfig.from_pretrained(root,local_files_only=True),layers)
    return AutoModelForCausalLM.from_pretrained(root,config=cfg,dtype=t.bfloat16,local_files_only=True,attn_implementation='sdpa').cuda().eval()
WARP=2560 # most weights per warp in fused mode; longer rows are shared by 2 or 4 warps. Best on Qwen3-4B
def span(name,cols,mode):
    if name=='lm_head':return cols//32 # row lookup needs one row per warp
    if mode!='fused':return int(mode)
    k=1
    while k<4 and cols//k>WARP and cols%(256*k)==0:k*=2
    return cols//(32*k)
def convert(m,mode):
    total=0;num=0;packs={}
    with t.inference_mode(False),t.no_grad(): # ordinary tensors, so the model can be updated later
        for name in joined((n for n,x in m.named_modules() if isinstance(x,t.nn.Linear)),mode):
            layers=[m.get_submodule(n) for n in members(name)]
            w=layers[0].weight.data if len(layers)==1 else t.cat([x.weight.data for x in layers])
            p=Packed(w,span(name,w.shape[1],mode))
            assert t.equal(w,p.get()),name
            total+=p.bytes;num+=w.numel();packs[name]=p
            if name=='lm_head':
                assert w.data_ptr()==m.model.embed_tokens.weight.data_ptr()
                assert t.equal(p.rows(t.arange(w.shape[0],device='cuda')),w)
            for x in layers:x.weight=None # free the native copy (tied embedding goes in install)
            del w,p
        m.model.embed_tokens=None
        install(m,Compressed.gather(packs),mode)
    print('verified',mode,total,'bytes',total*8/num,'bpw')
def trial(m,tokens,mode):
    print('resident MB',mode,t.cuda.memory_allocated()/1e6)
    pref=tokens[:,:127].contiguous()
    prev=m(pref,use_cache=True,logits_to_keep=1).past_key_values.to_legacy_cache()
    last=tokens[:,127:128].contiguous()
    def step():
        kv=DynamicCache.from_legacy_cache(prev)
        return m(last,past_key_values=kv,use_cache=True,logits_to_keep=1).logits
    def prompt():return m(tokens[:,:128],use_cache=False,logits_to_keep=1).logits
    out=step().clone()
    t.cuda.synchronize()
    for fn in [step,prompt,step]:
        t.cuda.reset_peak_memory_stats()
        ms=bench(fn,5)
        print(mode,fn.__name__,ms,'ms',round((1 if fn==step else 128)*1000/ms,2),'tok/s','peak MB',round(t.cuda.max_memory_allocated()/1e6,2))
    return out
def sample():
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    text=('A wing generates lift by changing the momentum of the air flowing around it. ')*20
    tokens=tok(text,return_tensors='pt').input_ids[:,:128].contiguous().cuda()
    return tokens
def main():
    tokens=sample()
    for mode in ['native','fused','64','32','native']:
        m=model()
        if mode!='native':convert(m,mode)
        gc.collect();t.cuda.empty_cache()
        out=trial(m,tokens,mode)
        if mode=='native':ref=out
        print('logits',mode,'exact',t.equal(ref,out),'max diff',float((ref-out).abs().max()),'top matches',int(ref.argmax())==int(out.argmax()))
        del m,out
        gc.collect();t.cuda.empty_cache()
if __name__=='__main__':
    print(t.cuda.get_device_name(),t.__version__)
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main()
