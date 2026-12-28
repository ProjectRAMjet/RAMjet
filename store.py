"""Compressed checkpoint: pack once, then load to the GPU without ever expanding the full model.

    python store.py pack  OUT.safetensors [fused|64|32]
    python store.py check OUT.safetensors      compare logits with the native model, then benchmark
"""
from model import *
from transformers import AutoConfig,GenerationConfig
import hashlib
from safetensors.torch import save_file
FORMAT='qwen3-rans-bf16-2';OLD='qwen3-rans-bf16-1' # old: no checksums or codec description
# What the kernels in codec.cu decode. A new symbol split gets its own description and kernels.
CODEC=dict(symbol='bf16 exponent',symbol_bits=8,literal='bf16 sign+mantissa',literal_bits=8,table_log2=12,seeded_literals=2,lanes=32)
def digest(v):return hashlib.sha256(v.contiguous().view(t.uint8).numpy()).hexdigest()
def pack(path,mode='fused'):
    """Compress root/model.safetensors one tensor at a time. Every matrix is decoded and compared."""
    cfg=AutoConfig.from_pretrained(root,local_files_only=True);assert cfg.tie_word_embeddings
    gen=GenerationConfig.from_pretrained(root,local_files_only=True)
    host={};info={};total=num=0
    with safe_open(root/'model.safetensors',framework='pt',device='cpu') as f:
        for key in f.keys():
            if key=='lm_head.weight':continue # tied copy of the embedding
            w=f.get_tensor(key)
            assert w.dtype==t.bfloat16,key
            if w.dim()!=2:host[key]=w.clone();continue
            w=w.cuda();name='lm_head' if key=='model.embed_tokens.weight' else key.removesuffix('.weight')
            p=Packed(w,span(name,w.shape[1],mode))
            assert t.equal(w,p.get()),name
            info[name]=[*w.shape,p.L];total+=p.bytes;num+=w.numel()
            for k,v in p.parts().items():host[name+'.'+k]=v.cpu()
            del w,p
    meta=dict(format=FORMAT,mode=mode,matrices=json.dumps(info),config=cfg.to_json_string(use_diff=False),generation=gen.to_json_string(),
              codec=json.dumps(CODEC),sha256=json.dumps({k:digest(v) for k,v in host.items()}))
    save_file(host,str(path),metadata=meta)
    print('verified',mode,total,'bytes',total*8/num,'bpw')
def load(path):
    """Build the model with all compressed data in one CUDA allocation. Damaged files are rejected:
    checksums cover every tensor, and each stream is walked with bounds checks before use."""
    with safe_open(str(path),framework='pt',device='cpu') as f,t.inference_mode(False),t.no_grad():
        meta=f.metadata() or {};form=meta.get('format')
        if form not in (FORMAT,OLD):raise ValueError('not a '+FORMAT+' file')
        if form==FORMAT and json.loads(meta['codec'])!=CODEC:raise ValueError('unsupported codec '+meta['codec'])
        sums=json.loads(meta['sha256']) if form==FORMAT else None
        keys=set(f.keys());kinds={'U8':t.uint8,'I16':t.int16,'I32':t.int32}
        if sums is not None and set(sums)!=keys:raise ValueError('tensor list does not match checksums')
        def read(k):
            v=f.get_tensor(k)
            if sums is not None and digest(v)!=sums[k]:raise ValueError('checksum mismatch in '+k)
            return v
        def describe():
            for name,(rows,cols,L) in json.loads(meta['matrices']).items():
                parts={}
                for k in PARTS:
                    s=f.get_slice(name+'.'+k);shape=s.get_shape()
                    if len(shape)!=1 or s.get_dtype() not in kinds:raise ValueError('bad tensor '+name+'.'+k)
                    parts[k]=(shape[0],kinds[s.get_dtype()])
                yield name,(rows,cols),L,parts
        layout,size=Compressed.plan(describe())
        cfg=AutoConfig.for_model(**json.loads(meta['config']))
        with t.device('meta'):m=AutoModelForCausalLM.from_config(cfg,dtype=t.bfloat16,attn_implementation='sdpa')
        m.generation_config=GenerationConfig.from_dict(json.loads(meta['generation']))
        linear={n for n,x in m.named_modules() if isinstance(x,t.nn.Linear)}
        if set(layout)!=linear:raise ValueError('file and model have different matrices')
        arena=empty(size,t.uint8)
        for name,e in layout.items():
            if tuple(m.get_submodule(name).weight.shape)!=tuple(e['shape']):raise ValueError('wrong shape for '+name)
            for k,v in Compressed.views(e,arena).items():v.copy_(read(name+'.'+k));keys.discard(name+'.'+k)
        comp=Compressed(layout,arena)
        for name,p in comp.packs.items():
            try:p.validate()
            except ValueError as x:raise ValueError(name+': '+str(x)) from None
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
