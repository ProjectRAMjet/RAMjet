"""Same prompts through normal llama.cpp (CUDA0) and the plugin (RAMjet): text, speed and GPU memory.
python compare.py LLAMA_BIN MODEL.gguf [TOKENS] [llama-server arguments]
Without arguments llama.cpp picks the context and what goes on the GPU. The logs were measured with -c 4096."""
import subprocess,sys,os,time,json,urllib.request
from pathlib import Path
here=Path(__file__).resolve().parent;binary,model=Path(sys.argv[1]),sys.argv[2];n=int(sys.argv[3]) if len(sys.argv)>3 else 96;PORT=8431;windows=os.name=='nt'
PROMPTS=['The history of the Roman Empire begins','def quicksort(items):\n','Explain in simple terms how a refrigerator keeps food cold.\n',(here.parent/'RESEARCH.md').read_text(encoding='utf-8')[:6000]]
def ask(path,body=None):
    q=urllib.request.Request('http://127.0.0.1:%d%s'%(PORT,path),json.dumps(body).encode() if body else None,{'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(q,timeout=120))
def serve(device):
    log=here/'build'/('%s.log'%device)
    with open(log,'w') as f:p=subprocess.Popen([str(binary/('llama-server.exe' if windows else 'llama-server')),'-m',model,'--device',device,'--host','127.0.0.1','--port',str(PORT),'-np','1','--no-webui','-lv','4',*sys.argv[4:]],stdout=f,stderr=subprocess.STDOUT,env={**os.environ,'GGML_BACKEND_PATH':str(here/'build'/('rans.dll' if windows else 'librans.so'))})
    try:
        start=time.time()
        while 1:
            if p.poll() is not None or time.time()-start>120:sys.exit('%s did not start, see %s'%(device,log))
            try:
                if ask('/health')['status']=='ok':break
            except OSError:time.sleep(.2)
        load=time.time()-start;used=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader'],capture_output=True,text=True).stdout.strip()
        out=[ask('/completion',dict(prompt=q,n_predict=n,temperature=0,top_k=1,cache_prompt=False,ignore_eos=True)) for q in PROMPTS]
    finally:p.kill();p.wait()
    print('%s: loaded in %.0f s, GPU memory %s, %s tokens/s, %d-token prompt at %.0f tokens/s'%(device,load,used,' '.join('%.1f'%o['timings']['predicted_per_second'] for o in out),out[-1]['timings']['prompt_n'],out[-1]['timings']['prompt_per_second']))
    for l in open(log,errors='ignore'):
        if 'layers to GPU' in l or 'RAMjet:' in l:print('   ',l.split(' I ')[-1].strip())
    return [o['content'] for o in out]
a,b=serve('CUDA0'),serve('RAMjet');print('same text:',[x==y for x,y in zip(a,b)])
