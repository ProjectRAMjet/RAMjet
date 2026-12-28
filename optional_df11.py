"""Compress the local checkpoint with the official dfloat11 package, for generate.py --dfloat11 OUT.

    python optional_df11.py OUT [FIRST LAST]

DFloat11 publishes no Qwen3-0.6B checkpoint, so this uses its own compressor with the grouping of its published
Qwen3-4B model: the seven matrices of each layer together, the tied embedding left as plain BF16.
The compressor is a Python loop, 12 to 14 s per layer. To split the work, run layer ranges in parallel, for
example "OUT 0 14" and "OUT 14 28"; the range ending at 28 also writes the config and remaining tensors.
Tested with dfloat11 0.5.0, dahuffman 0.4.2, cupy-cuda12x 13.6.0 and fastrlock 0.8.4, installed with
pip --no-deps --target into a separate folder on PYTHONPATH. Set PYTHONIOENCODING=utf8 on Windows.
"""
import sys,io,contextlib,time
import torch as t
from pathlib import Path
from transformers import AutoModelForCausalLM
import dfloat11.dfloat11_utils as utils
from dfloat11.dfloat11 import compress_model
root=Path(r'C:\AI\Models\Qwen3-0.6B-HF') # as in codec.py
LAYER={r'model\.layers\.\d+':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','self_attn.o_proj','mlp.gate_proj','mlp.up_proj','mlp.down_proj']}
if __name__=='__main__':
    if len(sys.argv) not in (2,4):sys.exit(__doc__)
    first,last=map(int,sys.argv[2:4] or (0,28))
    utils.tqdm=lambda x:x
    utils.HuffmanCodec.print_code_table=lambda *a,**k:None
    m=AutoModelForCausalLM.from_pretrained(root,dtype=t.bfloat16,local_files_only=True);start=time.time()
    with contextlib.redirect_stdout(io.StringIO()) as log:
        compress_model(m,LAYER,sys.argv[1],[first,last],save_single_file=False)
    passed=log.getvalue().count('Correctness check passed')
    print('layers',first,'to',last,'compressed and verified',passed,'in',round(time.time()-start),'s')
    assert passed==last-first
