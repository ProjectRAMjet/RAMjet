"""Qwen3 folder from Hugging Face to a BF16 .gguf, as llama.cpp's own converter lays it out."""
import sys,json,numpy as np,torch as t,time
from pathlib import Path
from safetensors import safe_open
import gguf
src=Path(sys.argv[1]);out=Path(sys.argv[2]);c=json.loads((src/'config.json').read_text());Q=gguf.GGMLQuantizationType
assert not out.exists();out.parent.mkdir(parents=True,exist_ok=True);w=gguf.GGUFWriter(str(out),'qwen3')
w.add_type('model');w.add_name(src.name.replace('-HF',''));w.add_block_count(c['num_hidden_layers']);w.add_context_length(c['max_position_embeddings']);w.add_embedding_length(c['hidden_size']);w.add_feed_forward_length(c['intermediate_size'])
w.add_head_count(c['num_attention_heads']);w.add_head_count_kv(c['num_key_value_heads']);w.add_rope_freq_base(float(c['rope_theta']));w.add_layer_norm_rms_eps(c['rms_norm_eps']);w.add_key_length(c['head_dim']);w.add_value_length(c['head_dim']);w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16);w.add_quantization_version(gguf.GGML_QUANT_VERSION)
j=json.loads((src/'tokenizer.json').read_text(encoding='utf-8'));vocab={v:k for k,v in j['model']['vocab'].items()};added={a['id']:a for a in j['added_tokens']};toks=[];types=[]
for i in range(c['vocab_size']):
    if i in added:toks.append(added[i]['content']);types.append(gguf.TokenType.CONTROL if added[i]['special'] else gguf.TokenType.USER_DEFINED)
    elif i in vocab:toks.append(vocab[i]);types.append(gguf.TokenType.NORMAL)
    else:toks.append('[PAD%d]'%i);types.append(gguf.TokenType.UNUSED)
w.add_tokenizer_model('gpt2');w.add_tokenizer_pre('qwen2');w.add_token_list(toks);w.add_token_types(types);gguf.SpecialVocab(src,load_merges=True).add_to_gguf(w)
m=gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3,c['num_hidden_layers']);n=0
for f in sorted(src.glob('*.safetensors')):
    s=safe_open(str(f),'pt')
    for k in s.keys():
        if k=='lm_head.weight' and c['tie_word_embeddings']:continue
        v=s.get_tensor(k);name=m.get_name(k,try_suffixes=('.weight','.bias'));assert name,k
        if v.dim()==1:w.add_tensor(name,v.float().numpy())
        else:assert v.dtype==t.bfloat16;w.add_tensor(name,v.contiguous().view(t.uint8).numpy(),raw_dtype=Q.BF16)
        n+=1
a=time.time();w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close();print('%d tensors, %.2f GB in %.0f s'%(n,out.stat().st_size/1e9,time.time()-a))
