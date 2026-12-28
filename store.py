"""Compressed checkpoint: pack once, then load to the GPU without ever expanding the full model.

    python store.py pack  OUT.safetensors [fused|64|32]
    python store.py check OUT.safetensors      compare logits with the native model, then benchmark
"""
from model import *
from transformers import AutoConfig,GenerationConfig
from safetensors.torch import save_file
FORMAT='qwen3-rans-bf16-1'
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
    meta=dict(format=FORMAT,mode=mode,matrices=json.dumps(info),config=cfg.to_json_string(use_diff=False),generation=gen.to_json_string())
    save_file(host,str(path),metadata=meta)
    print('verified',mode,total,'bytes',total*8/num,'bpw')
def sizes(rows,cols,L):
    n=rows*cols;assert L>=8 and L%4==0 and n%(32*L)==0
    return dict(raw=n-2*(n//L),states=n//L,off=n//(32*L),lut=4096)
def load(path):
    """Build the model with all tensors in one CUDA allocation. Checks structure, not stream contents: trusted files only."""
    with safe_open(str(path),framework='pt',device='cpu') as f:
        meta=f.metadata() or {}
        if meta.get('format')!=FORMAT:raise ValueError('not a '+FORMAT+' file')
        pad=lambda b:(b+511)//512*512
        width={'U8':1,'I16':2,'BF16':2,'I32':4}
        keys=list(f.keys());bytes_=0
        for k in keys:
            s=f.get_slice(k);bytes_+=pad(int(np.prod(s.get_shape()))*width[s.get_dtype()])
        arena=empty(bytes_,t.uint8);at=0;dev={}
        for k in keys:
            v=f.get_tensor(k)
            d=arena[at:at+v.nbytes].view(v.dtype).view(v.shape);d.copy_(v);dev[k]=d;at+=pad(v.nbytes)
    cfg=AutoConfig.for_model(**json.loads(meta['config']))
    with t.device('meta'):m=AutoModelForCausalLM.from_config(cfg,dtype=t.bfloat16,attn_implementation='sdpa')
    m.generation_config=GenerationConfig.from_dict(json.loads(meta['generation']))
    for name,(rows,cols,L) in json.loads(meta['matrices']).items():
        parts={k:dev.pop(name+'.'+k) for k in PARTS}
        off=parts['off']
        if any(parts[k].numel()!=v for k,v in sizes(rows,cols,L).items()) or tuple(m.get_submodule(name).weight.shape)!=(rows,cols) \
           or int(off[0])!=0 or bool((off.diff()<0).any()) or int(off[-1])>parts['stream'].numel():
            raise ValueError('inconsistent data for '+name)
        p=Packed.restore((rows,cols),L,parts)
        if name=='lm_head':m.model.embed_tokens=Embed(p)
        m.set_submodule(name,Linear(p,meta['mode']))
    for k,v in dev.items():
        mod,leaf=k.rsplit('.',1);setattr(m.get_submodule(mod),leaf,t.nn.Parameter(v,requires_grad=False))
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
