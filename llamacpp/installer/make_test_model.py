"""Tiny mixture-of-experts model (random BF16 weights) with which the installer checks the plugin on the user's machine.
python make_test_model.py OUT.gguf [SEED]
llama.cpp rounds differently with and without the plugin, which can tip a close choice between two tokens. With seed 56 no
choice is close for the prompts in install.ps1: the best token leads by 0.17 or more (in log probability), while rounding
moved them by 0.04 at most."""
import sys,gguf,numpy as np
Q=gguf.GGMLQuantizationType;rng=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 56);D,E,LAYERS=256,4,2
words=['<unk>','<s>','</s>',*('<0x%02X>'%i for i in range(256)),'\u2581',*(chr(97+i) for i in range(26)),*('\u2581'+chr(97+i) for i in range(26))];V=len(words)
w=gguf.GGUFWriter(sys.argv[1],'qwen3moe');w.add_name('RAMjet test')
w.add_context_length(4096);w.add_embedding_length(D);w.add_block_count(LAYERS);w.add_feed_forward_length(D);w.add_head_count(4);w.add_head_count_kv(4)
w.add_key_length(64);w.add_value_length(64);w.add_layer_norm_rms_eps(1e-6);w.add_rope_freq_base(1e4);w.add_expert_count(E);w.add_expert_used_count(2);w.add_expert_feed_forward_length(D)
w.add_tokenizer_model('llama');w.add_token_list(words);w.add_token_scores([0.]*3+[0.]*256+[-float(i) for i in range(V-259)]);w.add_token_types([2,3,3]+[6]*256+[1]*(V-259))
w.add_bos_token_id(1);w.add_eos_token_id(2);w.add_unk_token_id(0);w.add_add_bos_token(False)
def matrix(name,*shape,scale=1/16):
    x=rng.normal(0,scale,shape).astype(np.float32).view(np.uint32)>>16
    w.add_tensor(name,x.astype(np.uint16).view(np.uint8).reshape(*shape[:-1],-1),raw_dtype=Q.BF16)
def ones(name,n):w.add_tensor(name,np.ones(n,np.float32))
matrix('token_embd.weight',V,D,scale=1);ones('output_norm.weight',D);matrix('output.weight',V,D,scale=.3)
for l in range(LAYERS):
    b='blk.%d.'%l;ones(b+'attn_norm.weight',D);ones(b+'ffn_norm.weight',D);ones(b+'attn_q_norm.weight',64);ones(b+'attn_k_norm.weight',64)
    for k in 'q','k','v','output':matrix(b+'attn_%s.weight'%k,D,D)
    matrix(b+'ffn_gate_inp.weight',E,D,scale=.3)
    for k in 'gate','up','down':matrix(b+'ffn_%s_exps.weight'%k,E,D,D,scale=.1)
w.write_header_to_file();w.write_kv_data_to_file();w.write_tensors_to_file();w.close()
