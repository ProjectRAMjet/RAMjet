"""Compile codec.cu and rans.cu to PTX and write it as a C array."""
import sys,re,ctypes as c
from pathlib import Path
codec,extra,out=map(Path,sys.argv[1:4]);import torch
nv=c.WinDLL(str(Path(torch.__file__).parent/'lib'/'nvrtc64_120_0.dll'));p=c.c_void_p();src=codec.read_text()+'\n'+extra.read_text()
assert not nv.nvrtcCreateProgram(c.byref(p),src.encode(),b'rans.cu',0,None,None)
o=[b'--gpu-architecture=compute_75',b'-std=c++17'];rc=nv.nvrtcCompileProgram(p,len(o),(c.c_char_p*len(o))(*o));s=c.c_size_t()
nv.nvrtcGetProgramLogSize(p,c.byref(s));l=c.create_string_buffer(s.value);nv.nvrtcGetProgramLog(p,l);print(l.value.decode()[-1500:]);assert not rc
nv.nvrtcGetPTXSize(p,c.byref(s));l=c.create_string_buffer(s.value);assert not nv.nvrtcGetPTX(p,l)
# Nothing here needs a newer PTX version, and drivers refuse those they do not know: 8.0 is CUDA 12.0.
d=re.sub(rb'\.version \d+\.\d+',b'.version 8.0',l.raw,count=1)
out.write_text('static const unsigned char PTX[]={'+','.join(map(str,d))+'};\n');print('PTX %d KB'%(len(d)//1024))
