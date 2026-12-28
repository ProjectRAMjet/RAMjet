"""Optional official DF11 comparison. Needs a matching precompressed checkpoint."""
import sys
from pathlib import Path
checkpoint=Path(sys.argv[1]).resolve()
from sequence import *
from dfloat11 import DFloat11Model
with t.cuda.stream(t.cuda.Stream()),t.inference_mode():
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    df=DFloat11Model.from_pretrained(str(checkpoint),device_map={'':'cuda:0'}).eval()
    assert df.config.model_type=='qwen3' and df.config.num_hidden_layers==28 and df.config.hidden_size==1024
    times=[]
    for x in prompts:
        p=tok.apply_chat_template([{'role':'user','content':x}],add_generation_prompt=True,enable_thinking=False,return_tensors='pt').cuda()
        times.append(sequence(df,p)[0])
    print('DF11 eager greedy steps/s',times,'median',statistics.median(times))
    tokens=tok(('A wing generates lift by changing the momentum of the air flowing around it. ')*20,return_tensors='pt').input_ids[:,:128].contiguous().cuda()
    trial(df,tokens,'DF11')
