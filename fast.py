"""Optional speedups outside the weight matrices, for native and compressed Qwen3 alike: speed(model).

- Each RMS normalization is one kernel instead of seven.
- Attention no longer copies the KV cache once per query head group. The query heads that share a key/value
  head become extra query positions of that head, which is the same computation on the original cache.
Weights are unchanged. Results can differ from stock PyTorch by rounding."""
from codec import *
from transformers import AttentionInterface
from transformers.masking_utils import AttentionMaskInterface,sdpa_mask
from transformers.integrations.sdpa_attention import sdpa_attention_forward
class Norm(t.nn.Module):
    def __init__(self,old):super().__init__();self.weight=old.weight;self.eps=old.variance_epsilon
    def forward(self,x):
        D=x.shape[-1];x=x.contiguous();y=t.empty_like(x);threads=min(256,D)
        if x.dtype!=t.bfloat16 or self.weight.dtype!=t.bfloat16 or D%threads or threads%32:raise ValueError('expected BF16 and a width that is a multiple of 256, or 32 to 224 in steps of 32')
        if x.numel():launch('rmsnorm',x.numel()//D*threads,threads,x,self.weight,y,D,c.c_float(self.eps))
        return y
def attention(module,q,k,v,mask,dropout=0.,scaling=None,**kw):
    B,H,T,D=q.shape;G=k.shape[1];R=H//G
    if R==1 or mask is not None and (mask.dim()!=4 or mask.shape[1]!=1) or mask is None and T>1:
        return sdpa_attention_forward(module,q,k,v,mask,dropout=dropout,scaling=scaling,**kw)
    if mask is not None:mask=mask[:,:,:,:k.shape[-2]].repeat(1,1,R,1)
    y=F.scaled_dot_product_attention(q.reshape(B,G,R*T,D),k,v,attn_mask=mask,dropout_p=dropout,scale=scaling)
    return y.reshape(B,H,T,D).transpose(1,2).contiguous(),None
AttentionInterface.register('shared_kv',attention);AttentionMaskInterface.register('shared_kv',sdpa_mask)
def speed(m):
    for name,x in list(m.named_modules()):
        if type(x).__name__=='Qwen3RMSNorm':m.set_submodule(name,Norm(x))
    m.set_attn_implementation('shared_kv');return m
