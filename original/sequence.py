"""Independent check on cached autoregressive steps, with and without teacher forcing."""
from model import *
prompts=['What is the purpose of a wing spar?','Explain why leaves change color.','Find 17 * 24.','Write a Python function that adds two numbers.']
def sequence(m,prompt,targets=None):
    y=m(prompt,use_cache=True,logits_to_keep=1)
    kv=y.past_key_values
    token=y.logits[:,-1].argmax(-1,keepdim=True)
    logits=[];ids=[]
    t.cuda.synchronize();start=time.perf_counter()
    for i in range(64):
        if targets is not None:token=targets[i]
        ids.append(token)
        y=m(token,past_key_values=kv,use_cache=True,logits_to_keep=1)
        kv=y.past_key_values
        logits.append(y.logits[0,0])
        token=y.logits[:,-1].argmax(-1,keepdim=True)
    t.cuda.synchronize()
    return 64/(time.perf_counter()-start),t.stack(ids),t.stack(logits).float().log_softmax(-1)
def main2():
    tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    inputs=[tok.apply_chat_template([{'role':'user','content':x}],add_generation_prompt=True,enable_thinking=False,return_tensors='pt').cuda() for x in prompts]
    refs=[]
    for mode in ['native','fused','64']:
        m=model()
        if mode!='native':convert(m,mode)
        times=[]
        for i,prompt in enumerate(inputs):
            speed,ids,lp=sequence(m,prompt);times.append(speed)
            if mode=='native':refs.append((ids,lp))
            else:
                ri,rp=refs[i]
                _,_,alt=sequence(m,prompt,ri)
                diff=(ri.flatten()!=ids.flatten()).nonzero()
                print(mode,i,'first greedy difference (zero based)',int(diff[0]) if diff.numel() else 'none','matched argmax',int((rp.argmax(-1)==alt.argmax(-1)).sum()),'KL',float((rp.exp()*(rp-alt)).sum(-1).mean()),'identical',t.equal(rp,alt))
                del alt
            del lp,ids
        print(mode,'greedy steps/s',times,'median',statistics.median(times))
        del m
        gc.collect();t.cuda.empty_cache()
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()),t.inference_mode():main2()
