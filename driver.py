import torch as t,ctypes as c,os,sys,time
from pathlib import Path
started=Path.cwd() # relative command-line paths refer to this
os.chdir(Path(__file__).parent)
P=c.c_void_p;I=c.c_int;U=c.c_uint
t.cuda.init(); t.empty(1,device='cuda')
DEVICE=t.device('cuda',t.cuda.current_device()) # kernels are loaded for this device only
drv=c.WinDLL('nvcuda.dll')
lib=Path(t.__file__).parent/'lib'
nv=c.WinDLL(str(lib/'nvrtc64_120_0.dll'))
class Throttling(c.Structure):_fields_=[('version',U),('control',U),('state',U)]
def full_speed():
    """Opt this process out of Windows efficiency mode, which slows background Python about 4x and
    ruins eager timings. Affects this process only."""
    k=c.WinDLL('kernel32');k.GetCurrentProcess.restype=P;s=Throttling(1,1,0)
    k.SetProcessInformation(P(k.GetCurrentProcess()),4,c.byref(s),c.sizeof(s))
full_speed()
def check(v):
    if v:raise RuntimeError('CUDA status '+str(v))
def build(src):
    prog=P()
    check(nv.nvrtcCreateProgram(c.byref(prog),src.encode(),b'codec.cu',0,None,None))
    opts=[('---gpu-architecture=sm_%d%d'%t.cuda.get_device_capability()).lstrip('-').encode(),b'-std=c++17']
    opts[0]=b'--'+opts[0]
    rc=nv.nvrtcCompileProgram(prog,len(opts),(c.c_char_p*len(opts))(*opts))
    sz=c.c_size_t()
    nv.nvrtcGetProgramLogSize(prog,c.byref(sz))
    log=c.create_string_buffer(sz.value);nv.nvrtcGetProgramLog(prog,log)
    if log.value:print(log.value.decode())
    check(rc);check(nv.nvrtcGetCUBINSize(prog,c.byref(sz)))
    blob=c.create_string_buffer(sz.value);check(nv.nvrtcGetCUBIN(prog,blob))
    nv.nvrtcDestroyProgram(c.byref(prog))
    mod=P();check(drv.cuModuleLoadData(c.byref(mod),blob))
    return mod
module=build(Path('codec.cu').read_text())
funcs={}
class Call:
    """Prebuilt kernel launch. Tensors and None are pointers, ints are 32-bit.
    Pass P() for a pointer that changes per call and set its .value before calling.
    Keep the tensors alive, and do not share one Call between threads."""
    def __init__(self,name,n,threads,*args):
        if name not in funcs:
            f=P();check(drv.cuModuleGetFunction(c.byref(f),module,name.encode()));funcs[name]=f
        self.f=funcs[name];self.blocks=(n+threads-1)//threads;self.threads=threads
        self.values=[x if isinstance(x,(P,c.c_float)) else P(x.data_ptr()) if isinstance(x,t.Tensor) else P() if x is None else I(x) for x in args]
        self.params=(P*len(args))(*(c.addressof(v) for v in self.values))
    def __call__(self):
        check(drv.cuLaunchKernel(self.f,self.blocks,1,1,self.threads,1,1,0,P(t.cuda.current_stream().cuda_stream),self.params,None))
def launch(name,n,threads,*args):Call(name,n,threads,*args)()
