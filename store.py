"""Compressed checkpoint: pack once, then load to the GPU without ever expanding the full model.

    python store.py pack  OUT.safetensors [fused|64|32]
    python store.py check OUT.safetensors      compare logits with the native model, then benchmark
"""
from model import *
from transformers import GenerationConfig
import hashlib
from safetensors.torch import save_file
FORMAT='qwen3-rans-bf16-4' # matrices that share an input are stacked, and long rows are split
SAME=(FORMAT,'qwen3-rans-bf16-3') # same streams, but 3 keeps every matrix apart; it loads as it is and runs slower
# Older formats code one exponent per symbol; load converts them. The first has no checksums or codec description.
OLD={'qwen3-rans-bf16-1':None,'qwen3-rans-bf16-2':dict(symbol='bf16 exponent',symbol_bits=8,literal='bf16 sign+mantissa',literal_bits=8,table_log2=12,seeded_literals=2,lanes=32)}
# What the kernels in codec.cu decode. A new symbol split gets its own description and kernels.
CODEC=dict(symbol='pair of bf16 exponents',symbol_bits=8,window=16,escape=0,literal='bf16 sign+mantissa',literal_bits=8,table_log2=12,seeded_literals=2,lanes=32)
def digest(v):return hashlib.sha256(v.contiguous().view(t.uint8).numpy()).hexdigest()
def pack(path,mode='fused'):
    """Compress root/model.safetensors one tensor at a time. Every matrix is decoded and compared."""
    cfg=AutoConfig.from_pretrained(root,local_files_only=True);assert cfg.tie_word_embeddings
    gen=GenerationConfig.from_pretrained(root,local_files_only=True)
    host={};info={};total=num=0
    f=Checkpoint()
    big=[]
    for key in f.keys():
        if key=='lm_head.weight':continue # tied copy of the embedding
        w=f.get_tensor(key)
        assert w.dtype==t.bfloat16,key
        if w.dim()!=2:host[key]=w.clone()
        else:big.append('lm_head' if key=='model.embed_tokens.weight' else key.removesuffix('.weight'))
    for name in joined(big,mode):
        w=t.cat([f.get_tensor('model.embed_tokens.weight' if n=='lm_head' else n+'.weight').cuda() for n in members(name)])
        p=Packed(w,span(name,w.shape[1],mode))
        assert t.equal(w,p.get()),name
        info[name]=[*w.shape,p.L];total+=p.bytes;num+=w.numel()
        for k,v in p.parts().items():host[name+'.'+k]=v.cpu()
        del w,p
    meta=dict(format=FORMAT,mode=mode,matrices=json.dumps(info),config=cfg.to_json_string(use_diff=False),generation=gen.to_json_string(),
              codec=json.dumps(CODEC),sha256=json.dumps({k:digest(v) for k,v in host.items()}))
    save_file(host,str(path),metadata=meta)
    print('verified',mode,total,'bytes',total*8/num,'bpw')
def decodeold(name,e,parts):
    """Expand one matrix from an older file, with the same structure and stream checks as Packed.validate."""
    L=e['L'];shape=e['shape'];n=shape[0]*shape[1];off=parts['off'];length=parts['stream'].numel()
    want=dict(raw=(n-2*(n//max(L,1)),t.uint8),states=(n//max(L,1),t.int32),off=(n//(32*max(L,1)),t.int32),stream=(length,t.int16),lut=(4096,t.int32))
    if L<8 or L%4 or n%(32*L) or any((parts[k].numel(),parts[k].dtype)!=v for k,v in want.items()) \
       or int(off[0])!=0 or bool((off[1:]<off[:-1]).any()) or int(off[-1])>length:raise ValueError(name+': inconsistent data')
    w=empty(shape,t.bfloat16);bad=empty(1).zero_()
    launch('decodeold',n//L,128,*(parts[k] for k in PARTS),w,n,L,length,bad)
    if int(bad):raise ValueError('%s: %d corrupt streams'%(name,int(bad)))
    return w
def load(path,layers=None):
    """Build the model with all compressed data in one CUDA allocation. Damaged files are rejected:
    checksums cover every tensor, and each stream is walked with bounds checks before use."""
    with safe_open(str(path),framework='pt',device='cpu') as f,t.inference_mode(False),t.no_grad():
        meta=f.metadata() or {};form=meta.get('format')
        if form not in SAME and form not in OLD:raise ValueError('not a '+FORMAT+' file')
        codec=CODEC if form in SAME else OLD[form]
        if codec and json.loads(meta['codec'])!=codec:raise ValueError('unsupported codec '+meta['codec'])
        sums=json.loads(meta['sha256']) if codec else None
        cut=lambda k:layers is not None and k.startswith('model.layers.') and int(k.split('.')[2])>=layers
        keys=set(f.keys());kinds={'U8':t.uint8,'I16':t.int16,'I32':t.int32}
        if sums is not None and set(sums)!=keys:raise ValueError('tensor list does not match checksums')
        keys={k for k in keys if not cut(k)}
        def read(k):
            v=f.get_tensor(k)
            if sums is not None and digest(v)!=sums[k]:raise ValueError('checksum mismatch in '+k)
            return v
        def describe():
            for name,(rows,cols,L) in json.loads(meta['matrices']).items():
                if cut(name):continue
                parts={}
                for k in PARTS:
                    s=f.get_slice(name+'.'+k);shape=s.get_shape()
                    if len(shape)!=1 or s.get_dtype() not in kinds:raise ValueError('bad tensor '+name+'.'+k)
                    parts[k]=(shape[0],kinds[s.get_dtype()])
                yield name,(rows,cols),L,parts
        layout,size=Compressed.plan(describe())
        cfg=shorten(AutoConfig.for_model(**json.loads(meta['config'])),layers)
        with t.device('meta'):m=AutoModelForCausalLM.from_config(cfg,dtype=t.bfloat16,attn_implementation='sdpa')
        m.generation_config=GenerationConfig.from_dict(json.loads(meta['generation']))
        linear={n for n,x in m.named_modules() if isinstance(x,t.nn.Linear)}
        if sorted(n for name in layout for n in members(name))!=sorted(linear):raise ValueError('file and model have different matrices')
        for name,e in layout.items():
            shapes=[m.get_submodule(n).weight.shape for n in members(name)]
            if any(v[1]!=e['shape'][1] for v in shapes) or sum(v[0] for v in shapes)!=e['shape'][0]:raise ValueError('wrong shape for '+name)
        keys-={name+'.'+k for name in layout for k in PARTS}
        if form in SAME:
            arena=empty(size,t.uint8)
            for name,e in layout.items():
                for k,v in Compressed.views(e,arena).items():v.copy_(read(name+'.'+k))
            comp=Compressed(layout,arena)
            for name,p in comp.packs.items():
                try:p.validate()
                except ValueError as x:raise ValueError(name+': '+str(x)) from None
        else:
            print('converting from',form,'- run store.py pack again to load faster')
            comp=Compressed.gather({name:Packed(decodeold(name,e,{k:read(name+'.'+k).cuda() for k in PARTS}),e['L']) for name,e in layout.items()})
        install(m,comp,meta['mode'])
        for k in keys:
            mod,leaf=k.rsplit('.',1);v=read(k)
            if getattr(m.get_submodule(mod),leaf).shape!=v.shape:raise ValueError('wrong shape for '+k)
            setattr(m.get_submodule(mod),leaf,t.nn.Parameter(v.cuda(),requires_grad=False))
        m.model.rotary_emb=type(m.model.rotary_emb)(cfg).cuda() # computed, not stored
    left=[k for k,v in [*m.named_parameters(),*m.named_buffers()] if v.is_meta]
    if left:raise ValueError('missing tensors: '+', '.join(left))
    return m.eval(),meta['mode']
def check_file(path):
    t.cuda.reset_peak_memory_stats();start=time.perf_counter()
    m,mode=load(path);t.cuda.synchronize()
    print('load s',round(time.perf_counter()-start,2),'peak MB while loading',round(t.cuda.max_memory_allocated()/1e6,2))
    tokens=sample();out=trial(m,tokens,'file '+mode)
    del m;gc.collect();t.cuda.empty_cache()
    m=model();ref=trial(m,tokens,'native')
    print('logits exact',t.equal(ref,out),'max diff',float((ref-out).abs().max()),'top matches',int(ref.argmax())==int(out.argmax()))
if __name__=='__main__':
    if len(sys.argv)<3 or sys.argv[1] not in ('pack','check'):sys.exit(__doc__)
    path=Path(started/sys.argv[2])
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():
        if sys.argv[1]=='pack':pack(path,*sys.argv[3:4])
        else:check_file(path)
