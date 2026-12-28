"""What the matrices of a .gguf really hold, whatever format they are stored in. Reads a few small slices of each file.
python contents.py FILE [FILE ...] [-n MATRICES] [-v]
FILE is a local path or "owner/repo|path/in/repo.gguf" on Hugging Face; remote slices stay in memory."""
import struct,sys,re,urllib.request,urllib.parse,time,threading
import torch as t
from concurrent.futures import ThreadPoolExecutor
got=[0];lock=threading.Lock()
def reader(src):
    if '|' not in src:
        f=open(src,'rb')
        def local(a,b):f.seek(a);return f.read(b-a)
        return local
    r,f=src.split('|');u='https://huggingface.co/%s/resolve/main/%s'%(r,urllib.parse.quote(f))
    def remote(a,b):
        for k in range(3):
            try:
                d=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':'bytes=%d-%d'%(a,b-1)}),timeout=40).read(b-a+1);break
            except Exception as e:
                if k==2 or getattr(e,'code',0) in(401,403,404):raise
        with lock:got[0]+=len(d)
        return d[:b-a]
    return remote
S={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
NAME={0:'F32',1:'F16',28:'F64',30:'BF16',43:'FP8',39:'MXFP4',8:'Q8_0'};SIZE={0:4,1:2,28:8,30:2}
def header(rd):
    buf=bytearray(rd(0,3<<20));p=[0]
    def need(n):
        while p[0]+n>len(buf):
            more=rd(len(buf),len(buf)+(6<<20))
            if not more:raise EOFError
            buf.extend(more)
    def u(f,n):need(n);v=struct.unpack_from(f,buf,p[0])[0];p[0]+=n;return v
    def s():n=u('<Q',8);need(n);v=bytes(buf[p[0]:p[0]+n]);p[0]+=n;return v.decode('utf-8','replace')
    def val(k):
        if k==8:return s()
        if k==9:
            e=u('<I',4);n=u('<Q',8)
            if e in S:need(S[e]*n);p[0]+=S[e]*n
            else:
                for _ in range(n):val(e)
            return None
        need(S[k]);v=bytes(buf[p[0]:p[0]+S[k]]);p[0]+=S[k];return int.from_bytes(v,'little') if k in(4,5,10) else v
    assert u('<I',4)==0x46554747,'not a GGUF';u('<I',4);n=u('<Q',8);k=u('<Q',8);meta={}
    for _ in range(k):name=s();meta[name]=val(u('<I',4))
    T_=[]
    for _ in range(n):
        name=s();d=u('<I',4);ne=[u('<Q',8) for _ in range(d)];ty=u('<I',4);T_.append((name,ne,ty,u('<Q',8)))
    a=meta.get('general.alignment') or 32;return meta,T_,(p[0]+a-1)//a*a
def H(x):c=t.unique(x,return_counts=True)[1].double();c=c/c.sum();return float(-(c*c.log2()).sum())
def distinct(m,r,c): # median number of different magnitudes in blocks of r rows x c columns
    R,C=m.shape[0]//r*r,m.shape[1]//c*c
    if not R or not C:return None
    b=m[:R,:C].reshape(R//r,r,C//c,c).transpose(1,2).reshape(-1,r*c)[:4096].sort(1)[0];return int(((b[:,1:]!=b[:,:-1]).sum(1)+1).median())
def mantissas(f,r,c): # median number of different 7-bit mantissas in aligned blocks, zeros left out
    R,C=f.shape[0]//r*r,f.shape[1]//c*c
    if not R or not C:return None
    b=f[:R,:C].reshape(R//r,r,C//c,c).transpose(1,2).reshape(-1,r*c)[:4096];m=(b.contiguous().view(t.int32)>>16)&127;m=t.where(b==0,128,m).long();seen=t.zeros(len(m),129,dtype=t.bool,device=m.device).scatter_(1,m,True);return int(seen[:,:128].sum(1).median())
def kind(a):
    if a['kmax']>10:return 'true FP32'
    if a['kmax']>7:return 'F16 precision'
    if a['m32'] is not None and a['m32']<=4 and a['d32']<=9:return '4-bit inside'
    if a['m128'] is not None and a['m128']<=8 or a['mrow']<=8:return 'FP8 inside'
    if a['m128'] is not None and a['m128']<=80:return 'reduced (%d mantissas)'%a['m128']
    return 'BF16'
def analyse(raw,ty,cols):
    z=t.frombuffer(bytearray(raw),dtype={0:t.float32,1:t.float16,28:t.float64,30:t.bfloat16}[ty]).view(-1,cols).cuda()
    f=z.float();bits=f.contiguous().view(t.int32);mant=bits&0x7fffff;ex=(bits>>23)&255
    low=mant&-mant;need=t.where(mant==0,0,23-(low.float().log2().round().int())) # mantissa bits each weight uses
    q=[int((need>k).sum())/need.numel() for k in range(24)];kmax=next(k for k in range(24) if q[k]==0);k999=next(k for k in range(24) if q[k]<=.001)
    n=ex.shape[1]//64*64;pr=ex[:,:n].reshape(ex.shape[0],-1,2,32);pe=H(pr[:,:,0]*256+pr[:,:,1])/2;mag=bits&0x7fffffff
    r=dict(kmax=kmax,k999=k999,need7=q[7],need10=q[10],pair=pe,zero=float((f==0).float().mean()),d32=distinct(mag,1,32),d256=distinct(mag,1,256),d128=distinct(mag,128,128),drow=distinct(mag,1,cols),mag=H(mag),inexact64=bool(ty==28 and (z!=f.double()).any()),dneg=int(((ex==0)&(mant!=0)).sum()))
    r.update(m32=mantissas(f,1,32),m128=mantissas(f,128,128),mrow=mantissas(f,1,cols),mall=mantissas(f,f.shape[0],cols));r['ideal']=pe+1+max(kmax,0);r['kind']=kind(r);return r
def look(src,n=4,piece=1<<20):
    try:
        rd=reader(src);meta,ts,base=header(rd);out=[];cnt={}
        for nm,ne,ty,o in ts:cnt[NAME.get(ty,'t%d'%ty)]=cnt.get(NAME.get(ty,'t%d'%ty),0)+1
        W=[x for x in ts if x[2] in SIZE and len(x[1])>=2 and x[1][0]>=256 and x[1][1]>=128 and x[1][0]*x[1][1]>=1<<18 and 'embd' not in x[0]]
        big=sum(x[1][0]*x[1][1]*(x[1][2] if len(x[1])>2 else 1) for x in W)
        pick=[W[len(W)*(2*i+1)//(2*n)] for i in range(n)] if len(W)>n else W
        for nm,ne,ty,o in pick:
            row=ne[0]*SIZE[ty];rows=min(ne[1],max(128,piece//row));mid=(ne[1]-rows)//256*128;d=rd(base+o+mid*row,base+o+(mid+rows)*row);out.append((nm,ne,NAME[ty],analyse(d,ty,ne[0])))
        return src,dict(counts=cnt,arch=meta.get('general.architecture'),tensors=out,weights=big)
    except Exception as e:return src,dict(error='%s: %s'%(type(e).__name__,str(e)[:90]))
def brief(src,r):
    if 'error' in r:return print('%-62s %s'%(src.split('|')[0][-62:],r['error']))
    k={}
    for nm,ne,ty,a in r['tensors']:k.setdefault((ty,a['kind']),[]).append(a['ideal'])
    print('%-62s %s'%(src.split('|')[0][-62:],'; '.join('%s holds %s x%d'%(ty,q,len(v)) for (ty,q),v in k.items()) or 'no full-precision matrices '+str(r['counts'])))
def show(src,r):
    print(src.split('/')[-1][:70],'|',r.get('error') or '%s %s'%(r['arch'],r['counts']))
    for nm,ne,ty,a in r.get('tensors',[]):print('    %-34s %-4s mantissa bits used: max %2d, 99.9%% %2d | exponent %.2f | different values per 32: %s, per row: %s, per 128x128: %s | bits: exponent+sign+mantissa %.2f, value entropy %.2f%s'%(nm[-34:],ty,a['kmax'],a['k999'],a['pair'],a['d32'],a['drow'],a['d128'],a['ideal'],a['mag']+1,' | zeros %.1f%%'%(100*a['zero']) if a['zero']>.001 else ''))
if __name__=='__main__':
    a=sys.argv[1:];v='-v' in a;n=int(a[a.index('-n')+1]) if '-n' in a else 4;L=[x for i,x in enumerate(a) if x not in('-v','-n') and (i==0 or a[i-1]!='-n')]
    if not L:sys.exit(__doc__)
    with ThreadPoolExecutor(6) as p:
        for x,r in p.map(lambda x:look(x,n),L):(show if v else brief)(x,r)
    print('read %.0f MB'%(got[0]/1e6))
