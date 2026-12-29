"""Test files whose label and content differ, from a BF16 .gguf: python make_test.py IN.gguf OUT.gguf FORMAT CONTENT [LAYERS]
FORMAT is f16 or f32. CONTENT is bf16 (converted only), f16 or f32: the extra mantissa bits are filled with noise.
LAYERS keeps only the first ones."""
import sys,re,gguf,numpy as np,torch as t
src,out,form,content=sys.argv[1:5];N=int(sys.argv[5]) if len(sys.argv)>5 else 10**6;Q=gguf.GGMLQuantizationType;t.manual_seed(1)
assert form in('f16','f32') and content in('bf16','f16','f32') and (form,content)!=('f16','f32')
r=gguf.GGUFReader(src);w=gguf.GGUFWriter(out,r.fields['general.architecture'].contents())
for f in r.fields.values():
    if f.name.startswith('GGUF.') or f.name=='general.architecture':continue
    k=f.types[0];v=f.contents()
    if f.name.endswith('block_count'):v=min(v,N)
    if f.name=='general.file_type':v=int(gguf.LlamaFileType.MOSTLY_F16 if form=='f16' else gguf.LlamaFileType.ALL_F32)
    w.add_key_value(f.name,v,k,f.types[-1] if k==gguf.GGUFValueType.ARRAY else None)
def noise(v,bits,kind):z=v.view(kind);z^=t.randint(0,1<<bits,z.shape,dtype=kind,device=z.device);return v
def convert(x):
    v=t.from_numpy(np.array(x.data)).view(t.bfloat16).view(*[int(i) for i in x.shape][::-1]).cuda().float()
    if content=='f32':v=noise(v,16,t.int32)
    if form=='f16' or content=='f16':v=v.half()
    if content=='f16':v=noise(v,3,t.int16)
    return (v if form=='f16' else v.float()).cpu().numpy()
keep=[x for x in r.tensors if not((m:=re.match(r'blk\.(\d+)',x.name)) and int(m[1])>=N)]
D={'f16':(np.float16,Q.F16,2),'f32':(np.float32,Q.F32,4)}[form]
for x in keep:
    big=x.tensor_type==Q.BF16;w.add_tensor_info(x.name,[int(i) for i in x.shape][::-1],D[0] if big else x.data.dtype,int(x.n_elements)*D[2] if big else x.data.nbytes,D[1] if big else x.tensor_type)
w.write_header_to_file();w.write_kv_data_to_file();w.write_ti_data_to_file()
for x in keep:w.write_tensor_data(convert(x) if x.tensor_type==Q.BF16 else np.array(x.data))
w.close()
