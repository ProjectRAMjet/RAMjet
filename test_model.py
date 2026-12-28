"""Compressed model as a PyTorch module, and rejection of damaged files. Run: python test_model.py FILE [OLDFILE]
OLDFILE: the same model in an earlier format; it must load to the same weights."""
from store import *
import copy,tempfile
from safetensors.torch import load_file
def raises(kind,fn):
    try:fn()
    except kind as e:return str(e)
    raise AssertionError('no '+kind.__name__)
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
    q=n.get_submodule('model.layers.3.mlp.up_proj').p;q.validate();flagged=int((q.off<0).nonzero()[1]);plain=int((q.off>0).nonzero()[1])
    for part,at,to in [('stream',1000,0x1234),('states',5,2**31-1),('states',9,0),('off',7,0),('off',flagged,int(q.off[flagged])&0x7fffffff),('off',plain,int(q.off[plain])-2**31),('lut',4096,7),('off',-1,2**31-1),('lut',2000,-1)]:
        v=getattr(q,part);old=v[at].clone();v[at]=to
        print('damaged',part,'->',raises(ValueError,q.validate));v[at]=old
    q.validate();del n,p,q;gc.collect();t.cuda.empty_cache()
    with safe_open(path,framework='pt') as f:meta=f.metadata()
    d=load_file(path);k='model.layers.3.mlp.up_proj.raw';d[k][123]^=1
    with tempfile.TemporaryDirectory() as tmp:
        save_file(d,tmp+'/bad.safetensors',metadata=meta);print('damaged file ->',raises(ValueError,lambda:load(tmp+'/bad.safetensors')))
    print('ok')
if __name__=='__main__':
    path=str(started/sys.argv[1])
    with t.cuda.stream(t.cuda.Stream()),t.no_grad():
        main(path)
        for old in sys.argv[2:]:
            a,_=load(path);b,_=load(started/old);ids=sample();t.cuda.empty_cache()
            for n,p in a.compressed.packs.items():assert t.equal(p.get(),b.compressed.packs[n].get()),n
            assert t.equal(a(ids).logits,b(ids).logits);print('old file matches:',Path(old).name);del a,b,p;gc.collect()
