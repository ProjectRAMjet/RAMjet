"""Mixture-of-experts test files (qwen3moe) from a BF16 Qwen3 .gguf.
python make_moe.py IN.gguf OUT.gguf working EXPERTS USED   every expert is the layer's own MLP with its neurons shuffled and 1% noise,
                                                           so the model still writes sensible text whichever experts are picked
python make_moe.py IN.gguf OUT.gguf shapes LAYERS          shapes of Qwen3-30B-A3B filled with pieces of real weights: for speed, writes nonsense"""
import sys,re,gguf,numpy as np,torch as t
src,out,mode=sys.argv[1:4];Q=gguf.GGMLQuantizationType;V=gguf.GGUFValueType;t.manual_seed(1)
r=gguf.GGUFReader(src);X={x.name:x for x in r.tensors};f=lambda k:r.fields['qwen3.'+k].contents();layers=f('block_count')
def get(name):x=X[name];return t.from_numpy(np.array(x.data)).view(t.bfloat16).view(*[int(i) for i in x.shape][::-1]).cuda().float()
if mode=='working':E,used,D,F,N=int(sys.argv[4]),int(sys.argv[5]),f('embedding_length'),f('feed_forward_length'),layers
else:E,used,D,F,N=128,8,2048,768,int(sys.argv[4])
w=gguf.GGUFWriter(out,'qwen3moe')
for x in r.fields.values():
    if x.name.startswith('GGUF.') or x.name=='general.architecture':continue
    k=x.types[0];v={'qwen3.block_count':N,'qwen3.embedding_length':D,'qwen3.attention.head_count':D//128 if mode=='shapes' else f('attention.head_count')}.get(x.name,x.contents())
    w.add_key_value(x.name.replace('qwen3.','qwen3moe.'),v,k,x.types[-1] if k==V.ARRAY else None)
for k,v in(('expert_count',E),('expert_used_count',used),('expert_feed_forward_length',F)):w.add_key_value('qwen3moe.'+k,v,V.UINT32)
def experts(l,kind):
    if mode=='working':
        x=get('blk.%d.ffn_%s.weight'%(l,kind));o=[]
        for e in range(E):
            g=t.Generator().manual_seed(l*1000+e);p=t.randperm(F,generator=g).cuda();y=x[:,p] if kind=='down' else x[p];o.append(y*(1+.01*t.randn_like(y)))
        return t.stack(o)
    per=f('feed_forward_length')//F;o=[]
    for e in range(l*E,l*E+E):
        x=get('blk.%d.ffn_%s.weight'%(e//per%layers,kind));a=e%per*F;o.append(x[:D,a:a+F] if kind=='down' else x[a:a+F,:D])
    return t.stack(o)
def shape(name):
    m=re.match(r'blk\.\d+\.ffn_(up|gate|down)\.weight',name)
    if m:return (E,D,F) if m[1]=='down' else (E,F,D)
    s=[int(i) for i in X[name].shape][::-1]
    if mode=='working':return tuple(s)
    if len(s)==1:return (D,) if s[0]==f('embedding_length') else tuple(s)
    heads=128*f('attention.head_count_kv')
    return {'token_embd':(s[0],D),'output':(s[0],D),'attn_q':(D,D),'attn_k':(heads,D),'attn_v':(heads,D),'attn_output':(D,D)}[name.split('.')[-2]]
L=[]
for n in X:
    l=int(n.split('.')[1]) if n.startswith('blk.') else 0
    if l>=N:continue
    m=re.match(r'blk\.\d+\.ffn_(up|gate|down)\.weight',n)
    if m:L.append((n.replace('ffn_'+m[1],'ffn_%s_exps'%m[1]),shape(n),lambda l=l,k=m[1]:experts(l,k)))
    else:L.append((n,shape(n),lambda n=n:(lambda x:x[tuple(slice(0,i) for i in shape(n))])(get(n) if X[n].tensor_type==Q.BF16 else t.from_numpy(np.array(X[n].data)))))
    if m and m[1]=='up':L.append(('blk.%d.ffn_gate_inp.weight'%l,(E,D),lambda:t.randn(E,D).cuda()*.02))
for n,s,_ in L:
    big=len(s)>1;w.add_tensor_info(n,s if big else list(s),np.dtype(np.float16) if big else np.dtype(np.float32),int(np.prod(s))*(2 if big else 4),Q.BF16 if big else Q.F32)
w.write_header_to_file();w.write_kv_data_to_file();w.write_ti_data_to_file()
for n,s,go in L:
    v=go();assert tuple(v.shape)==tuple(s),(n,v.shape,s)
    w.write_tensor_data(v.bfloat16().contiguous().cpu().view(t.int16).numpy() if len(s)>1 else v.float().cpu().numpy())
w.close();print(out,'%.2f GB'%(sum(int(np.prod(s))*(2 if len(s)>1 else 4) for _,s,_ in L)/1e9))
