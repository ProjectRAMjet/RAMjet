"""Compressed model as a PyTorch module, and rejection of damaged files. Run: python test_model.py FILE [OLDFILE]
OLDFILE: the same model in an earlier format; it must load to the same weights."""
from store import *
import copy,tempfile
BLOCK='model.layers.3.mlp.gate_proj+up_proj'
from safetensors.torch import load_file
def raises(kind,fn):
    try:fn()
    except kind as e:return str(e)
    raise AssertionError('no '+kind.__name__)
def parts():
    """Grouped matrices give each member's own rows, whatever the call order, and forget their input afterwards."""
    ws=[t.randn(r,2560,device='cuda',dtype=t.bfloat16)*.03 for r in (4096,1024,1024)];p=Packed(t.cat(ws),80);g=Group(p,[len(w) for w in ws])
    a,b=[t.randn(1,2,2560,device='cuda',dtype=t.bfloat16) for _ in range(2)];whole={id(x):p.linear(x).split([4096,1024,1024],-1) for x in (a,b)}
    for i,x in [(0,a),(1,a),(2,a),(2,b),(0,b),(0,b),(1,a),(1,b),(0,a),(2,a),(1,a)]:assert t.equal(g(i,x),whole[id(x)][i])
    assert g.x is None and not g.left
    long=t.randn(1,40,2560,device='cuda',dtype=t.bfloat16)
    for i,w in enumerate(ws):assert t.equal(g(i,long),F.linear(long,w))
def extras():
    """fast.py against stock transformers: the norm to within one BF16 rounding step, attention against FP64."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    from fast import Norm,attention
    from transformers.integrations.sdpa_attention import sdpa_attention_forward as stock
    for shape in [(1,1,2560),(2,300,1024),(1,5,32,128)]:
        old=Qwen3RMSNorm(shape[-1],1e-6).cuda().bfloat16();old.weight.data=t.randn(shape[-1],device='cuda',dtype=t.bfloat16);x=t.randn(shape,device='cuda',dtype=t.bfloat16)*7
        a,b=old(x),Norm(old)(x);step=(a.view(t.int16).int()-b.view(t.int16).int()).abs();assert int(step.max())<=1 and float((step>0).float().mean())<.02,(shape,int(step.max()),float((step>0).float().mean()))
    module=type('M',(),dict(num_key_value_groups=4,is_causal=True))()
    for T in (1,3):
        q=t.randn(2,32,T,128,device='cuda',dtype=t.bfloat16);k,v=[t.randn(2,8,200,128,device='cuda',dtype=t.bfloat16) for _ in range(2)]
        mask=t.ones(2,1,T,200,device='cuda',dtype=t.bool);mask[0,:,:,150:]=False;mask[1,:,:,90:]=False
        exact=F.scaled_dot_product_attention(q.double(),k.double().repeat_interleave(4,1),v.double().repeat_interleave(4,1),attn_mask=mask).transpose(1,2)
        a,b=[f(module,q,k,v,mask,scaling=128**-.5)[0].double() for f in (stock,attention)];ea,eb=[float((z-exact).abs().mean()) for z in (a,b)]
        assert a.shape==b.shape and eb<=ea*1.05,(T,ea,eb)
def main(path):
    m,mode=load(path);ids=sample()[:,:6];pair=sample()[:,:8].view(2,4)
    run=lambda m:[m(ids[:,:1]).logits,m(pair).logits,m(ids,logits_to_keep=1).logits]
    ref=run(m);same=lambda m:all(t.equal(a,b) for a,b in zip(ref,run(m)))
    state=m.state_dict();got=sum(v.nbytes for v in state.values() if isinstance(v,t.Tensor))
    assert got>8e8;print('state_dict MB',round(got/1e6,1));del state
    before=t.cuda.memory_allocated();m.cpu();gc.collect();left=t.cuda.memory_allocated()
    assert left<before-got+1e6;print('moved to CPU |',raises(Exception,lambda:m(ids.cpu())))
    m.cuda();assert same(m) and t.cuda.memory_allocated()<before+1e6
    with tempfile.TemporaryDirectory() as d:
        t.save(m.state_dict(),d+'/s.pt');state=t.load(d+'/s.pt',map_location='cpu',weights_only=True)
    m.compressed.arena.zero_();m.load_state_dict(state);assert same(m)
    m.load_state_dict({k:v.cuda() if isinstance(v,t.Tensor) else v for k,v in state.items()},assign=True);assert same(m)
    n=copy.deepcopy(m);m.compressed.arena.zero_();assert same(n);del m;gc.collect();t.cuda.empty_cache();assert same(n)
    p=n.lm_head.p;print('state, moves and copies ok')
    print(raises(TypeError,lambda:p.rows(ids.float())),'|',raises(ValueError,lambda:p.rows(ids.cpu())))
    print(raises(TypeError,lambda:p.linear(t.zeros(1,1024,device='cuda'))),'|',raises(ValueError,lambda:p.linear(t.zeros(1,7,device='cuda',dtype=t.bfloat16))))
    v=p.rows(t.tensor([5,-1,151936,2**40],device='cuda'));assert not v[0].isnan().any() and v[1:].isnan().all()
    assert t.equal(p.rows(ids.int()),p.rows(ids)) and p.rows(ids[:,:0]).shape==(1,0,1024)
    # damage: a wrong stream word, state, offset or table entry must be caught even without checksums
    q=n.compressed.packs[BLOCK];q.validate();flagged=int((q.off<0).nonzero()[1]);plain=int((q.off>0).nonzero()[1])
    for part,at,to in [('stream',1000,0x1234),('states',5,2**31-1),('states',9,0),('off',7,0),('off',flagged,int(q.off[flagged])&0x7fffffff),('off',plain,int(q.off[plain])-2**31),('lut',4096,7),('off',-1,2**31-1),('lut',2000,-1)]:
        v=getattr(q,part);old=v[at].clone();v[at]=to
        print('damaged',part,'->',raises(ValueError,q.validate));v[at]=old
    q.validate();del n,p,q;gc.collect();t.cuda.empty_cache()
    with safe_open(path,framework='pt') as f:meta=f.metadata()
    d=load_file(path);k=BLOCK+'.raw';d[k][123]^=1
    with tempfile.TemporaryDirectory() as tmp:
        save_file(d,tmp+'/bad.safetensors',metadata=meta);print('damaged file ->',raises(ValueError,lambda:load(tmp+'/bad.safetensors')))
    print('ok')
if __name__=='__main__':
    path=str(started/sys.argv[1])
    with t.cuda.stream(t.cuda.Stream()),t.no_grad():
        parts();extras();main(path)
        for old in sys.argv[2:]:
            a,_=load(path);b,_=load(started/old);ids=sample();t.cuda.empty_cache()
            def each(m):return {q:v for n,p in m.compressed.packs.items() for q,v in zip(members(n),p.get().split([m.get_submodule(q).group.ends[i]-m.get_submodule(q).group.starts[i] for i,q in enumerate(members(n))] if '+' in n else p.shape[0]))}
            x,y=each(a),each(b);assert x.keys()==y.keys() and all(t.equal(x[k],y[k]) for k in x);del x,y;p=None
            assert t.equal(a(ids).logits,b(ids).logits);print('old file matches:',Path(old).name);del a,b,p;gc.collect()
