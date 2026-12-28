from codec import *
from transformers import AutoModelForCausalLM,AutoTokenizer,DynamicCache
import torch.nn.functional as F
import gc
class Linear(t.nn.Module):
    def __init__(self,p,mode):
        super().__init__();self.p=p;self.mode=mode
    def forward(self,x):
        if self.mode=='fused' and x.numel()==self.p.shape[1]:
            return self.p.get(x=x.contiguous()).view(*x.shape[:-1],-1)
        return F.linear(x,self.p.get())
class Embed(t.nn.Module):
    def __init__(self,p):super().__init__();self.p=p
    def forward(self,ids):
        p=self.p;out=empty((*ids.shape,1024),t.bfloat16)
        launch('lookup',ids.numel()*32,32,p.raw,p.states,p.off,p.stream,p.lut,ids.contiguous(),out)
        return out
def model():
    return AutoModelForCausalLM.from_pretrained(root,dtype=t.bfloat16,local_files_only=True,attn_implementation='sdpa').cuda().eval()
def convert(m,mode):
    total=0;num=0;diff=0
    for name,layer in list(m.named_modules()):
        if not isinstance(layer,t.nn.Linear):continue
        w=layer.weight
        L=w.shape[1]//32 if mode=='fused' or name=='lm_head' else int(mode)
        p=Packed(w,L)
        assert t.equal(w,p.get()),name
        total+=p.bytes;num+=w.numel()
        if name=='lm_head':
            assert w.data_ptr()==m.model.embed_tokens.weight.data_ptr()
            m.model.embed_tokens=Embed(p)
            ids=t.arange(w.shape[0],device='cuda')
            assert t.equal(m.model.embed_tokens(ids),w)
        m.set_submodule(name,Linear(p,mode))
    assert num==595984384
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
def main():
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    text=('A wing generates lift by changing the momentum of the air flowing around it. ')*20
    tokens=tok(text,return_tensors='pt').input_ids[:,:128].contiguous().cuda()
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
