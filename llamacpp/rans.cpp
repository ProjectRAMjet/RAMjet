// RAMjet, a llama.cpp backend plugin: keeps BF16, F16 and FP32 weights rANS-compressed in GPU memory and multiplies straight from them.
// Everything else goes to llama.cpp's own CUDA backend, which this device wraps.
// Turn on with --device RAMjet. llama.cpp finds this library by itself when it lies next to it as ggml-metal-ramjet.dll
// or libggml-metal-ramjet.so, or anywhere through GGML_BACKEND_PATH. Built against ggml backend API 3 (b13043).
#include "ggml-backend-impl.h"
#include <cuda.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "gguf.h"
#include "ptx.h"
typedef unsigned int u32;typedef long long i64;
extern "C" { GGML_API void ggml_log_internal(enum ggml_log_level level,const char* format,...); }
#ifdef _WIN32
extern "C" { int _fltused=0x9875;long _InterlockedExchange(volatile long* at,long value);
 __declspec(dllimport) void __stdcall Sleep(u32 ms);__declspec(dllimport) const wchar_t* __stdcall GetCommandLineW();
 __declspec(dllimport) int __stdcall WideCharToMultiByte(u32 page,u32 flags,const wchar_t* w,int nw,char* c,int nc,const char*,int*); }
#pragma intrinsic(_InterlockedExchange)
#define EXPORT extern "C" __declspec(dllexport)
#define seek _fseeki64
#else
#include <stdio.h>
#include <unistd.h>
static long _InterlockedExchange(volatile long* at,long value){return __atomic_exchange_n(at,value,__ATOMIC_SEQ_CST);}
static void Sleep(u32 ms){usleep(ms*1000);}
#define EXPORT extern "C" __attribute__((visibility("default")))
#define seek fseeko
#endif
// As warnings, because llama-server hides what backends say at lower levels, and whoever asked for RAMjet should see what it did.
#define SAY(...) WARN(__VA_ARGS__)
#define WARN(...) ggml_log_internal(GGML_LOG_LEVEL_WARN,__VA_ARGS__)
#define FULL "RAMjet: GPU memory is full. Put less on the GPU (lower -ngl, or higher --n-cpu-moe for expert models), or leave the split to llama.cpp"
#define OTHER "RAMjet: this llama.cpp (ggml %s) works differently inside than the ones this plugin was made for. Get a newer plugin, or run without RAMjet\n"
#define CU(x) do{CUresult r_=(x);if(r_){const char* m_="";cuGetErrorString(r_,&m_);if(r_==CUDA_ERROR_OUT_OF_MEMORY)GGML_ABORT(FULL);GGML_ABORT("RAMjet: %s failed: %s",#x,m_);}}while(0)

// Same layout as ggml-impl.h; only used to hand slices of a graph to the CUDA backend.
struct ggml_hash_set{size_t size;u32* used;ggml_tensor** keys;};
struct ggml_cgraph{int size,n_nodes,n_leafs;ggml_tensor **nodes,**grads,**grad_accs,**leafs;int32_t* use_counts;ggml_hash_set visited_hash_set;int order;uint64_t uid;};

static const int GROUP=8;                    // most input vectors per decoding pass
static const size_t STAGED=64u<<20;          // matrices up to this size are decoded whole for larger batches
static const size_t STAGED_EXPERTS=640u<<20; // the same for whole stacks of experts
static ggml_backend_dev_t inner;             // llama.cpp's CUDA0
static CUdevice gpu;
static CUcontext ctx;static CUmodule module_;
static CUfunction f_hist2,f_encode,f_restore,f_verify,f_upper,f_plane,f_dots[3][GROUP+1],f_group,f_needed,f_restore_needed,f_expert[2][3]; // last index or [0], [1], [2]: 0, 3 and 16 more mantissa bits than BF16
static bool found;                           // has any matrix been given to us?
extern ggml_backend_buffer_type buft_;extern ggml_backend_device device_;extern ggml_backend_reg reg_;

struct Weight{int n,rows,cols,experts,L,format,more;CUdeviceptr plain,raw,states,off,stream,lut,low;size_t bytes;char* pending;size_t received;};
struct Store{Store* next;CUdeviceptr base;size_t reserved,mapped,used,plain,staged;Weight* weights;int count,kept,holds[3];i64 weights_total;CUmemGenericAllocationHandle* chunks;int n_chunks;bool full;};
static const size_t CHUNK=16u<<20,PIECE=64u<<20;
static Store* stores;                        // the models in memory now
static volatile long stores_busy,tables_busy; // programs may load models from several threads; planning and compressing share static tables
struct Hold{volatile long* at;Hold(volatile long* a=&stores_busy){at=a;while(_InterlockedExchange(at,1))Sleep(0);}~Hold(){_InterlockedExchange(at,0);}};
static size_t largest_staged(){Hold h;size_t most=0;for(Store* s=stores;s;s=s->next)if(s->staged>most)most=s->staged;return most;} // bytes of the largest matrix that may need the scratch copy

static void start(){
    if(ctx)return;
    CU(cuInit(0));CU(cuDeviceGet(&gpu,0));CU(cuDevicePrimaryCtxRetain(&ctx,gpu));CU(cuCtxSetCurrent(ctx));
    CU(cuModuleLoadData(&module_,PTX));
    CU(cuModuleGetFunction(&f_hist2,module_,"hist2"));CU(cuModuleGetFunction(&f_encode,module_,"encode"));
    CU(cuModuleGetFunction(&f_restore,module_,"restore"));CU(cuModuleGetFunction(&f_upper,module_,"upper"));CU(cuModuleGetFunction(&f_plane,module_,"plane"));CU(cuModuleGetFunction(&f_verify,module_,"verify"));
    const char* names[]={"dots1_0","dots1_3","dots1_16"};char name[16];
    for(int m=0;m<3;m++)for(int t=1;t<=GROUP;t++){memcpy(name,names[m],m<2?8:9);name[4]='0'+t;CU(cuModuleGetFunction(f_dots[m]+t,module_,name));}
    const char* experts[2][3]={{"expert1_0","expert1_3","expert1_16"},{"expert8_0","expert8_3","expert8_16"}};
    CU(cuModuleGetFunction(&f_group,module_,"group"));CU(cuModuleGetFunction(&f_needed,module_,"needed"));CU(cuModuleGetFunction(&f_restore_needed,module_,"restore_needed"));for(int i=0;i<2;i++)for(int m=0;m<3;m++)CU(cuModuleGetFunction(&f_expert[i][m],module_,experts[i][m]));
}
static void use(){start();CU(cuCtxSetCurrent(ctx));}
template<class... A> static void launch(CUfunction f,CUstream s,i64 threads,int block,A... a){
    void* p[]={(void*)&a...};CU(cuLaunchKernel(f,(u32)((threads+block-1)/block),1,1,block,1,1,0,s,p,NULL));
}

// ---- which weights: BF16, F16 and FP32 matrices, or stacks of experts, whose rows split into 1, 2 or 4 whole warps.
// Returns words per lane, or 0.
static int format_of(const ggml_tensor* t){return t->type==GGML_TYPE_BF16?0:t->type==GGML_TYPE_F16?1:t->type==GGML_TYPE_F32?2:-1;}
static int lane_words(const ggml_tensor* t){
    if(format_of(t)<0||t->ne[2]>1024||t->ne[3]!=1||t->view_src||!ggml_is_contiguous(t))return 0;
    i64 c=t->ne[0];if(ggml_nelements(t)>0x7fffffff)return 0;
    int k=1;while(k<4&&c/k>2560&&c%(256*k)==0)k*=2;
    if(c%(32*k))return 0;
    i64 L=c/(32*k);return L>=8&&L%4==0?(int)L:0;
}
static bool product(const ggml_tensor* t){return t->op==GGML_OP_MUL_MAT||t->op==GGML_OP_MUL_MAT_ID;}
static bool can_multiply(const ggml_tensor* t){ // can our kernels do this product, whatever memory its parts are in?
    const bool id=t->op==GGML_OP_MUL_MAT_ID;const ggml_tensor *w=t->src[0],*x=t->src[1];
    if(!product(t)||!lane_words(w)||(!id&&w->ne[2]!=1)||x->type!=GGML_TYPE_F32||t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))return false;
    for(int i=id?3:2;i<GGML_MAX_SRC;i++)if(t->src[i])return false; // scales
    return id?x->nb[0]==4&&x->nb[1]%4==0&&x->nb[2]%4==0&&x->ne[3]==1&&t->src[2]->type==GGML_TYPE_I32&&t->src[2]->nb[0]==4&&t->src[2]->ne[2]==1:ggml_is_contiguous(x);
}

// ---- frequency tables, as codec.py builds them
static void normalize(const double* a,int* f,int size){
    double total=0;int sum=0;for(int i=0;i<size;i++)total+=a[i];
    for(int i=0;i<size;i++){f[i]=(int)rint(4096*a[i]/total);if(!f[i]&&a[i]>0)f[i]=1;sum+=f[i];}
    while(sum!=4096){
        int d=sum<4096?1:-1,at=-1;double best=0;
        for(int i=0;i<size;i++){if(f[i]+d<1)continue;int m=d<0?2:1;double v=a[i]*log1p((double)d/(f[i]>m?f[i]:m));if(at<0||v>best){best=v;at=i;}}
        f[at]+=d;sum+=d;
    }
    int hi=0,lo=0;for(int i=1;i<size;i++){if(f[i]>f[hi])hi=i;if(f[i]<f[lo])lo=i;}
    if(f[hi]==4096){f[hi]--;f[lo]=1;}
}
static int pair_tables(const u32* h,i64 n,u32* enc,u32* dec){
    // Row and column 0 of the padded histogram stand for exponent -1.
    int at=0;double most=-1;
    for(int b=0;b<242;b++){double s=0;for(int i=b?b:1;i<b+16;i++)for(int j=b?b:1;j<b+16;j++)s+=h[(i-1)*256+j-1];if(s>most){most=s;at=b;}}
    double a[256],c[256];int order[256],f[256],best[256];double cost=-1;
    for(int i=0;i<16;i++)for(int j=0;j<16;j++)a[i*16+j]=at+i&&at+j?h[(at+i-1)*256+at+j-1]:0;
    a[0]=0;
    for(int i=0;i<256;i++){int j=i;while(j&&a[order[j-1]]<a[i]){order[j]=order[j-1];j--;}order[j]=i;}
    const int sizes[]={16,32,48,64,96,128,160,192,255};
    for(int s:sizes){
        double left=(double)(n/2);memcpy(c,a,sizeof c);for(int i=s;i<256;i++)c[order[i]]=0;c[0]=0;
        for(int i=0;i<256;i++)left-=c[i];
        c[0]=left;normalize(c,f,256);
        double v=120*c[0];for(int i=0;i<256;i++)if(c[i]>0)v-=c[i]*log(f[i]/4096.0)/0.6931471805599453;
        if(cost<0||v<cost){cost=v;memcpy(best,f,sizeof f);}
    }
    int sum=0,k=0;
    for(int i=0;i<256;i++){enc[i]=(u32)best[i]<<16|(u32)sum;sum+=best[i];for(int j=0;j<best[i];j++)dec[k++]=(u32)best[i]<<20|(u32)j<<8|(u32)i;}
    dec[4096]=(u32)((at-1)*65537);return at-1;
}

// ---- compressed storage: reserve addresses for the full size, back only what the compressed data needs
static CUdeviceptr take(Store* s,size_t bytes){
    size_t at=(s->used+255)&~(size_t)255;
    if(at+bytes>s->reserved)GGML_ABORT("RAMjet: compressed weights larger than the originals");
    while(at+bytes>s->mapped){
        CUmemAllocationProp p;memset(&p,0,sizeof p);p.type=CU_MEM_ALLOCATION_TYPE_PINNED;p.location.type=CU_MEM_LOCATION_TYPE_DEVICE;p.location.id=0;
        CUmemAccessDesc d;memset(&d,0,sizeof d);d.location=p.location;d.flags=CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CUmemGenericAllocationHandle c;CUresult r;
        for(int i=0;;i++){
            CU(cuMemCreate(&c,CHUNK,&p,0));CU(cuMemMap(s->base+s->mapped,CHUNK,0,c,0));r=cuMemSetAccess(s->base+s->mapped,CHUNK,&d,1);
            if(!r||i==20)break;
            // The GPU is full. Windows (also below WSL) then moves other data to normal memory, but the chunk it refused stays unusable: get another.
            if(!i&&!s->full){s->full=true;WARN("RAMjet: GPU memory is full, so part of the model may end up in normal memory, which is slow. Consider putting less on the GPU.\n");}
            CU(cuMemUnmap(s->base+s->mapped,CHUNK));CU(cuMemRelease(c));Sleep(50);
        }
        if(r)GGML_ABORT(FULL);
        s->chunks[s->n_chunks++]=c;s->mapped+=CHUNK;
    }
    s->used=at+bytes;return s->base+at;
}
static void compress(Store* s,Weight* w,const void* data){
    Hold h(&tables_busy);use();
    int n=w->n,L=w->L,warps=n/(32*L),width=w->format==2?4:2;size_t size=(size_t)n*width,used=s->used;CUdeviceptr in,tmp,piece;const CUstream q=NULL;
    CU(cuMemAlloc(&tmp,65536*4+(size_t)warps*8+4096));CU(cuMemAlloc(&in,(size_t)n*2));
    // The matrix visits the GPU in pieces, so loading needs little more room than its BF16 part.
    int step=(int)(PIECE/((size_t)32*L*width));if(step>warps)step=warps;
    const size_t warp_bytes=(size_t)32*L*width;CU(cuMemAlloc(&piece,step*warp_bytes));
    auto pieces=[&](auto work){for(int at=0;at<warps;at+=step){int m=warps-at<step?warps-at:step;CU(cuMemcpyHtoD(piece,(const char*)data+at*warp_bytes,m*warp_bytes));work(at,m);}};
    u32 low=0;CU(cuMemsetD32(tmp,0,1));
    pieces([&](int at,int m){launch(f_upper,q,256*1024,256,piece,w->format,m*32*L,in+(size_t)at*64*L,tmp);CU(cuCtxSynchronize());});
    CU(cuMemcpyDtoH(&low,tmp,4));w->more=!low?0:low&0x1fff?16:3;
    if(w->more){
        w->low=take(s,(size_t)warps*32*(w->more==16?2*L:3*L/32*4+(3*L%32>16?4:3*L%32?2:0)));
        pieces([&](int at,int m){launch(f_plane,q,(i64)m*32,128,piece,w->format,n,L,at,m,w->more,w->low);CU(cuCtxSynchronize());});
    }
    CUdeviceptr counts=tmp+65536*4,escapes=counts+(size_t)warps*4,enc=escapes+(size_t)warps*4,none=0;
    CU(cuMemsetD32(tmp,0,65536));launch(f_hist2,q,256*1024,256,in,n,tmp);
    u32* host=(u32*)malloc(65536*4);u32 e[256];static u32 dec[4097];
    CU(cuMemcpyDtoH(host,tmp,65536*4));int base=pair_tables(host,n,e,dec);free(host);
    CU(cuMemcpyHtoD(enc,e,sizeof e));int flag=0;
    launch(f_encode,q,n/L,128,in,n,L,base,enc,counts,escapes,none,none,none,none,flag);
    int* off=(int*)malloc((size_t)warps*8);CU(cuMemcpyDtoH(off,counts,(size_t)warps*8));
    i64 length=0;for(int i=0;i<warps;i++){int c=off[i];off[i]=(int)((u32)length|(u32)off[warps+i]<<31);length+=c;}
    if(length>0x7fffffff)GGML_ABORT("RAMjet: matrix too large");
    // Not worth decoding for less than this saving, in percent: keep the matrix as it is.
    const char* least=getenv("RAMJET_MIN_SAVING");int floor=least?atoi(least):3;
    if((s->used-used+(size_t)n+2*(size_t)(n/L)+(size_t)warps*4+(size_t)length*2)*100>size*(100-floor)){
        s->used=used;w->low=0;w->more=0;w->plain=take(s,size);w->bytes=size;CU(cuMemcpyHtoD(w->plain,data,size));s->kept++;
    }else{
        w->raw=take(s,(size_t)n-2*(size_t)(n/L));w->states=take(s,(size_t)(n/L)*4);w->off=take(s,(size_t)warps*4);w->lut=take(s,sizeof dec);w->stream=take(s,(size_t)length*2+2);
        w->bytes=s->used-used;
        CU(cuMemcpyHtoD(w->off,off,(size_t)warps*4));CU(cuMemcpyHtoD(w->lut,dec,sizeof dec));flag=1;
        launch(f_encode,q,n/L,128,in,n,L,base,enc,counts,escapes,w->off,w->stream,w->states,w->raw,flag);
        int bad=0;CU(cuMemsetD32(tmp,0,1));
        pieces([&](int at,int m){launch(f_verify,q,(i64)m*32,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->more,piece,w->format,n,L,at,m,tmp);CU(cuCtxSynchronize());});
        CU(cuMemcpyDtoH(&bad,tmp,4));if(bad)GGML_ABORT("RAMjet: %d weights did not survive compression",bad);
        s->holds[w->more==16?2:w->more?1:0]++;if((size_t)n*2<=(w->experts==1?STAGED:STAGED_EXPERTS)&&size>s->staged)s->staged=size;
    }
    free(off);CU(cuMemFree(in));CU(cuMemFree(tmp));CU(cuMemFree(piece));s->plain+=size;s->weights_total+=n;
}

// ---- buffer
static Weight* weight(const ggml_tensor* t){return (Weight*)t->extra;}
static void buffer_free(ggml_backend_buffer_t b){
    Store* s=(Store*)b->context;use();
    {Hold h;for(Store** p=&stores;*p;p=&(*p)->next)if(*p==s){*p=s->next;break;}}
    for(int i=0;i<s->n_chunks;i++){CU(cuMemUnmap(s->base+CHUNK*i,CHUNK));CU(cuMemRelease(s->chunks[i]));}
    CU(cuMemAddressFree(s->base,s->reserved));free(s->chunks);free(s->weights);free(s);
}
static void* buffer_base(ggml_backend_buffer_t b){return (void*)((Store*)b->context)->base;}
static void buffer_set(ggml_backend_buffer_t b,ggml_tensor* t,const void* data,size_t offset,size_t size){
    Store* s=(Store*)b->context;Weight* w=weight(t);size_t all=ggml_nbytes(t);
    if(w->bytes)GGML_ABORT("RAMjet: %s was already compressed",t->name);
    if(size==all)compress(s,w,data);
    else{ // the loader may send a tensor in pieces
        if(!w->pending)w->pending=(char*)malloc(all);
        memcpy(w->pending+offset,data,size);w->received+=size;
        if(w->received<all)return;
        compress(s,w,w->pending);free(w->pending);w->pending=NULL;
    }
    b->size=s->mapped;
    for(int i=0;i<s->count;i++)if(!s->weights[i].bytes)return;
    SAY("RAMjet: %d matrices compressed and checked: %d hold BF16 data, %d F16, %d FP32; %d kept as they were. %.0f MB -> %.0f MB (%.2f bits per weight)\n",s->count-s->kept,s->holds[0],s->holds[1],s->holds[2],s->kept,s->plain/1e6,s->used/1e6,8.0*s->used/s->weights_total);
    if(s->holds[1]>s->count/2)SAY("RAMjet: these weights have true F16 precision. If the model also fits on the GPU without RAMjet, it is usually 5 to 15%% faster without it\n");
}
static void buffer_get(ggml_backend_buffer_t b,const ggml_tensor* t,void* data,size_t offset,size_t size){
    (void)b;Weight* w=weight(t);use();CUdeviceptr out;if(w->plain){CU(cuMemcpyDtoH(data,w->plain+offset,size));return;}
    CU(cuMemAlloc(&out,ggml_nbytes(t)));launch(f_restore,(CUstream)NULL,w->n/w->L,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->more,w->format,out,w->n,w->L);
    CU(cuMemcpyDtoH(data,out+offset,size));CU(cuMemFree(out));
}
static void buffer_clear(ggml_backend_buffer_t,uint8_t){}
static const ggml_backend_buffer_i buffer_i={buffer_free,buffer_base,NULL,NULL,buffer_set,buffer_get,NULL,NULL,NULL,buffer_clear,NULL,NULL,NULL,NULL};

// ---- memory planning: llama.cpp asks how much room the weights need before it hands over any data
// Bits per weight this part of a matrix would compress to, found with the encoder's own tables.
static double sample(const u32* raw,int n,int format,int L){
    static u32 h[65536],v[32768],enc[256],dec[4097];int more=0;double bits=0;memset(h,0,sizeof h);
    if(format==1)ggml_fp16_to_fp32_row((const ggml_fp16_t*)raw,(float*)v,n);
    else for(int i=0;i<n;i++)v[i]=format==2?raw[i]:(u32)((const unsigned short*)raw)[i]<<16;
    for(int i=0;i<n;i++){int b=!(v[i]&0xffff)?0:v[i]&0x1fff?16:3;if(b>more)more=b;v[i]=(v[i]+0x7fff+((v[i]>>16)&1))>>23&255;}
    for(int i=0;i<n;i++)if(!(i&32)&&i+32<n)h[v[i]<<8|v[i+32]]++;
    i64 pairs=0,coded=0;for(int i=0;i<65536;i++)pairs+=h[i];
    int base=pair_tables(h,2*pairs,enc,dec);
    for(int i=1;i<256;i++){int a=base+i/16,b=base+i%16,f=enc[i]>>16;if(!f||a<0||b<0)continue;u32 c=h[a<<8|b];coded+=c;bits+=c*(12-log(f)/0.6931471805599453);}
    if(pairs>coded)bits+=(pairs-coded)*(28-log(enc[0]>>16)/0.6931471805599453); // the others are stored as they are
    bits=8+bits/(2*pairs)+10.0/L+more; // a stream of L weights ends with a state and shares an offset: about 10 bits more
    const int plain=format==2?32:16;return bits>plain*.97?plain:bits;
}
struct Guess{double bits[3];}; // per weight, for BF16, F16 and FP32
static double bytes(const Guess* g,const size_t* weights){return (weights[0]*g->bits[0]+weights[1]*g->bits[1]+weights[2]*g->bits[2])/8;}
// Looks into up to 32 of these matrices in the file. Returns whether it has them.
static bool peek(const char* path,ggml_tensor** t,int n,Guess* g){
    FILE* f=ggml_fopen(path,"rb");if(!f)return false;
    gguf_init_params p={true,NULL};gguf_context* c=gguf_init_from_file(path,p);double sum[3]={0,0,0},seen[3]={0,0,0};
    static u32 v[16384];
    for(int j=0;c&&j<32&&j<n;j++){
        int i=n<=32?j:(int)((u32)j*2654435769u/4294967296.0*n); // spread out, but in no rhythm that the layers could share
        int format=format_of(t[i]),width=format==2?4:2;i64 k=gguf_find_tensor(c,t[i]->name);size_t size=ggml_nbytes(t[i]);
        if(k<0||gguf_get_tensor_type(c,k)!=t[i]->type||gguf_get_tensor_size(c,k)!=size)continue;
        if(seek(f,(i64)(gguf_get_data_offset(c)+gguf_get_tensor_offset(c,k)+(size>sizeof v*2?size/8*4:0)),0))continue;
        size_t got=fread(v,1,size<sizeof v?size:sizeof v,f)/width;if(got<64)continue;
        sum[format]+=sample(v,(int)got,format,lane_words(t[i]))*ggml_nelements(t[i]);seen[format]+=ggml_nelements(t[i]);
    }
    if(c)gguf_free(c);
    fclose(f);for(int i=0;i<3;i++)if(seen[i])g->bits[i]=sum[i]/seen[i]*1.005; // samples were right to 0.5%
    return seen[0]+seen[1]+seen[2]>0;
}
static char words[98304];
// Puts the arguments of this program into words, one after the other, each ended by a 0. Returns their length together.
static int arguments(){
    int to=0;
#ifdef _WIN32
    int len=WideCharToMultiByte(65001,0,GetCommandLineW(),-1,words,sizeof words,NULL,NULL);
    for(int i=0;i<len-1;){
        while(words[i]==' '||words[i]=='\t')i++;
        bool quoted=false; // quotes are dropped by moving the rest of the word down
        for(;i<len-1&&(quoted||(words[i]!=' '&&words[i]!='\t'));i++)if(words[i]=='"')quoted=!quoted;else words[to++]=words[i];
        if(i<len)i++;
        words[to++]=0;
    }
#else
    FILE* f=fopen("/proc/self/cmdline","rb");if(!f)return 0;
    to=(int)fread(words,1,sizeof words-1,f);fclose(f);if(to&&words[to-1])words[to++]=0;
#endif
    return to;
}
static const Guess WORST={{11,14,27}}; // without a file to look into
// The backend interface does not name the file, so look for these matrices in every .gguf on the command line, then in
// LLAMA_ARG_MODEL. If several files have them, expect the one that needs most.
static Guess find_and_peek(ggml_tensor** t,int n,const size_t* weights){
    Guess most=WORST;bool any=false;
    auto look=[&](const char* path){Guess g=WORST;if(peek(path,t,n,&g)&&(!any||bytes(&g,weights)>bytes(&most,weights))){most=g;any=true;}};
    for(int i=0,end=arguments();i<end;){
        int len=(int)strlen(words+i);
        if(len>5&&!strcmp(words+i+len-5,".gguf"))look(words+i);
        i+=len+1;
    }
    const char* m=getenv("LLAMA_ARG_MODEL");if(!any&&m)look(m);
    return most;
}
static const char* buft_name(ggml_backend_buffer_type_t){return "RAMjet";}
static size_t buft_align(ggml_backend_buffer_type_t){return 256;}
static size_t buft_size(ggml_backend_buffer_type_t,const ggml_tensor* t){return ggml_nbytes(t);}
static bool staged_size(const ggml_tensor* t){return (size_t)ggml_nelements(t)*2<=(t->ne[2]==1?STAGED:STAGED_EXPERTS);}
static ggml_tensor peeked;static int peeked_n;static Guess guess; // llama.cpp asks many times while it plans one model
// What the weights are expected to need, and the scratch copy, which this backend allocates later.
static size_t buft_size_n(ggml_backend_buffer_type_t,ggml_tensor** t,int n){
    Hold h(&tables_busy);size_t weights[3]={0,0,0},scratch=0;
    for(int i=0;i<n;i++){weights[format_of(t[i])]+=ggml_nelements(t[i]);if(staged_size(t[i])&&ggml_nbytes(t[i])>scratch)scratch=ggml_nbytes(t[i]);}
    if(n&&(n!=peeked_n||strcmp(peeked.name,t[0]->name)||peeked.type!=t[0]->type||!ggml_are_same_shape(&peeked,t[0]))){guess=find_and_peek(t,n,weights);peeked=*t[0];peeked_n=n;}
    return (size_t)bytes(&guess,weights)+n*(size_t)17500+CHUNK+scratch; // with a table and some padding for each
}
static ggml_backend_buffer_t buft_alloc(ggml_backend_buffer_type_t,size_t){return NULL;} // only whole lists of weights
static ggml_backend_buffer_t buft_alloc_n(ggml_backend_buffer_type_t bt,ggml_tensor** t,int n){
    use();size_t total=0;for(int i=0;i<n;i++){if(!lane_words(t[i]))return NULL;total+=(ggml_nbytes(t[i])+255)&~(size_t)255;}
    Store* s=(Store*)malloc(sizeof(Store));memset(s,0,sizeof *s);found=true;{Hold h;s->next=stores;stores=s;}
    s->reserved=(total+total/8+2*CHUNK-1)/CHUNK*CHUNK;CU(cuMemAddressReserve(&s->base,s->reserved,0,0,0));
    s->chunks=(CUmemGenericAllocationHandle*)malloc(s->reserved/CHUNK*sizeof(CUmemGenericAllocationHandle));
    s->weights=(Weight*)malloc(n*sizeof(Weight));memset(s->weights,0,n*sizeof(Weight));s->count=n;
    ggml_backend_buffer_t b=ggml_backend_buffer_init(bt,buffer_i,s,s->reserved);
    // Tensor addresses are only labels inside the reserved range; the compressed parts live elsewhere in it.
    size_t at=0;
    for(int i=0;i<n;i++){
        Weight* w=s->weights+i;w->cols=(int)t[i]->ne[0];w->rows=(int)t[i]->ne[1];w->experts=(int)t[i]->ne[2];w->n=w->cols*w->rows*w->experts;w->L=lane_words(t[i]);w->format=format_of(t[i]);
        if(ggml_backend_tensor_alloc(b,t[i],(char*)s->base+at)!=GGML_STATUS_SUCCESS){ggml_backend_buffer_free(b);return NULL;}
        t[i]->extra=w;at+=(ggml_nbytes(t[i])+255)&~(size_t)255;
    }
    b->size=buft_size_n(bt,t,n);peeked_n=0;return b; // the next model may use the same names
}
ggml_backend_buffer_type buft_={{buft_name,buft_alloc,buft_alloc_n,buft_align,NULL,buft_size,buft_size_n,NULL},&device_,NULL};
// Everything else lives in ordinary CUDA memory. It needs a buffer type of this device, because llama.cpp counts memory by
// device when it plans what fits. What it allocates are buffers of CUDA0: the CUDA backend insists on its own.
static const char* plain_name(ggml_backend_buffer_type_t){return "RAMjet_plain";}
static ggml_backend_buffer_t plain_alloc(ggml_backend_buffer_type_t,size_t n){return ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(inner),n);}
static size_t plain_align(ggml_backend_buffer_type_t){return ggml_backend_buft_get_alignment(ggml_backend_dev_buffer_type(inner));}
static size_t plain_max(ggml_backend_buffer_type_t){return ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(inner));}
static size_t plain_size(ggml_backend_buffer_type_t,const ggml_tensor* t){return ggml_backend_buft_get_alloc_size(ggml_backend_dev_buffer_type(inner),t);}
static ggml_backend_buffer_type plain_={{plain_name,plain_alloc,NULL,plain_align,plain_max,plain_size,NULL,NULL},&device_,NULL};

// ---- running graphs
// Repeated graphs (one per generated token) are recorded once and replayed, as the CUDA backend does by itself. Its
// stream joins our recording when it waits for an event recorded on ours, so one CUDA graph holds the work of both
// and the hand-overs between them cost nothing when it is replayed.
struct Recording{uint64_t key,used;CUgraphExec exec;int nodes;};
struct Seen{uint64_t uid,key,at;};
// When experts run on the CPU, every token takes at least one graph per layer, in turns. A recording takes some 7 KB of GPU
// memory per node, so their nodes together are limited. Graphs that come back only after more than that are not recorded:
// each would push out the next.
static const int RECORDINGS=128,NODES=12288;
struct Work{CUdeviceptr at;size_t bytes;Work* older;};    // room for grouping expert ids; recordings keep using older ones
struct Runner{ggml_backend_t in;Work* work;const ggml_tensor *grouped,*marked;CUstream q;ggml_backend_event_t ev,outside,inside;ggml_backend_buffer_t scratch;bool ours;
 uint64_t clock,nodes;Recording kept[RECORDINGS];Seen seen[RECORDINGS];int next,held;};
static Runner* runner(ggml_backend_t b){return (Runner*)b->context;}
static bool ours(const ggml_tensor* t){return product(t)&&t->src[0]->buffer&&t->src[0]->buffer->buft==&buft_;}
// The CUDA backend may stop to read the expert ids of its own products, which cannot be part of a recording. When it does
// differs between versions, so graphs in which it multiplies experts are never recorded.
static bool staged_experts(const Weight* w,const ggml_tensor* t);
static bool pauses(const ggml_tensor* t){return t->op==GGML_OP_MUL_MAT_ID&&!(ours(t)&&!weight(t->src[0])->plain&&!staged_experts(weight(t->src[0]),t));}
static void to_ours(Runner* r){ // our stream continues after everything queued on the CUDA backend's stream
    if(r->ours)return;
    ggml_backend_event_record(r->ev,r->in);CU(cuStreamWaitEvent(r->q,(CUevent)r->ev->context,0));r->ours=true;
}
static void to_inner(Runner* r){
    if(!r->ours)return;
    CU(cuEventRecord((CUevent)r->ev->context,r->q));ggml_backend_event_wait(r->in,r->ev);r->ours=false;
}
// The CUDA backend starts a recording of its own when it sees the same nodes twice, which would fail inside ours.
// A number that never repeats, in unused bytes of the first node, makes every slice look new to it. Counting up in
// place is not enough: llama.cpp may build the same graph again at the same address, with those bytes back at 0.
static void unseen(ggml_tensor* t){static uint64_t turn;turn++;static_assert(sizeof t->padding>=sizeof turn,"no room");memcpy(t->padding,&turn,sizeof turn);}
static ggml_status run(Runner* r,ggml_cgraph* g,int from,int to){
    ggml_cgraph v=*g;v.size=0;v.n_leafs=0;v.nodes=g->nodes+from;v.n_nodes=to-from;v.grads=NULL;v.grad_accs=NULL;v.leafs=NULL;v.uid=0;unseen(v.nodes[0]);
    return r->in->iface.graph_compute(r->in,&v);
}
// The CUDA backend's own product, with the weights at another address.
static ggml_status multiply_plain(Runner* r,ggml_cgraph* g,const ggml_tensor* t,CUdeviceptr weights){
    to_inner(r);
    ggml_tensor m=*t->src[0],p=*t,*node=&p;m.buffer=r->scratch;m.data=(void*)weights;m.extra=NULL;p.src[0]=&m;unseen(&p);
    ggml_cgraph v=*g;v.size=0;v.n_leafs=0;v.nodes=&node;v.n_nodes=1;v.grads=NULL;v.grad_accs=NULL;v.leafs=NULL;v.uid=0;
    return r->in->iface.graph_compute(r->in,&v);
}
static CUdeviceptr scratch(Runner* r,const ggml_tensor* weights){
    if(ggml_nbytes(weights)>r->scratch->size)GGML_ABORT("RAMjet: %s does not fit into the scratch space",weights->name);
    return (CUdeviceptr)ggml_backend_buffer_get_base(r->scratch);
}
static void room(Runner* r,size_t bytes){
    if(r->work&&r->work->bytes>=bytes)return;
    Work* k=(Work*)malloc(sizeof(Work));k->bytes=bytes*2;k->older=r->work;CU(cuMemAlloc(&k->at,k->bytes));r->work=k;r->grouped=r->marked=NULL;
}
// Decode the needed experts once for the whole batch, or again for every group of 8 vectors? The first wins from about 8
// vectors per expert (measured with 40 experts of 0.8 million weights and with 128 of 1.6 million).
static bool staged_experts(const Weight* w,const ggml_tensor* t){return (size_t)w->n*2<=STAGED_EXPERTS&&ggml_nelements(t->src[2])>=(i64)GROUP*w->experts&&t->src[2]->ne[1]>1;}
static ggml_status multiply_experts(Runner* r,ggml_cgraph* g,ggml_tensor* t){
    const Weight* w=weight(t->src[0]);const ggml_tensor *x=t->src[1],*ids=t->src[2];
    if(w->plain)return multiply_plain(r,g,t,w->plain);
    to_ours(r);
    const int slots=(int)ids->ne[0],tokens=(int)ids->ne[1],stride=(int)(ids->nb[1]/4),places=slots*tokens,m=w->more==16?2:w->more?1:0;
    const i64 per=(i64)w->rows*(w->cols/(32*w->L))*32;const size_t token=x->nb[2]/4,slot=x->nb[1]/4;const int across=(int)x->ne[1];
    CUdeviceptr work=(CUdeviceptr)ids->data;int items=places;
    if(staged_experts(w,t)){
        CUdeviceptr out=scratch(r,t->src[0]);room(r,(size_t)w->experts*4);
        if(r->marked!=ids){launch(f_needed,r->q,1024,1024,(CUdeviceptr)ids->data,stride,slots,tokens,w->experts,r->work->at);r->marked=ids;r->grouped=NULL;}
        launch(f_restore_needed,r->q,w->n/w->L,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->more,w->format,out,w->n,w->L,(int)(per/32),r->work->at);
        return multiply_plain(r,g,t,out);
    }
    const bool grouped=places>w->experts; // with fewer, vectors rarely share an expert and decoding one by one is faster
    if(grouped){
        const int kinds=w->experts+1<places?w->experts+1:places;items=(places+(GROUP-1)*kinds)/GROUP;if(items>places)items=places; // the most that can be needed
        room(r,((size_t)items*(GROUP+2)+places)*4);
        work=r->work->at;
        // The matrices of one layer share their ids, so they are grouped once.
        if(r->grouped!=ids){launch(f_group,r->q,1024,1024,(CUdeviceptr)ids->data,stride,slots,tokens,w->experts,items,work,work+(size_t)items*(GROUP+2)*4);r->grouped=ids;r->marked=NULL;}
    }
    const int most=(int)((1<<30)/per);
    for(int at=0;at<items;at+=most){
        const int now=items-at<most?items-at:most;
        if(!grouped&&at)GGML_ABORT("RAMjet: too many experts at once");
        launch(f_expert[grouped][m],r->q,now*per,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->n,w->L,w->cols,w->rows,work+(size_t)at*(GROUP+2)*4,now,stride,(CUdeviceptr)x->data,token,slot,across,slots,(CUdeviceptr)t->data);
    }
    return GGML_STATUS_SUCCESS;
}
static ggml_status multiply(Runner* r,ggml_cgraph* g,ggml_tensor* t){
    if(t->op==GGML_OP_MUL_MAT_ID)return multiply_experts(r,g,t);
    const Weight* w=weight(t->src[0]);const ggml_tensor* x=t->src[1];i64 N=x->ne[1]*x->ne[2]*x->ne[3];
    if(w->plain)return multiply_plain(r,g,t,w->plain);
    to_ours(r);
    if(N>GROUP&&(size_t)w->n*2<=STAGED){ // decode once, then the CUDA backend's own batched product
        CUdeviceptr out=scratch(r,t->src[0]);
        launch(f_restore,r->q,w->n/w->L,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->more,w->format,out,w->n,w->L);
        return multiply_plain(r,g,t,out);
    }
    for(i64 at=0;at<N;at+=GROUP){
        int T=(int)(N-at<GROUP?N-at:GROUP);CUdeviceptr in=(CUdeviceptr)x->data+at*w->cols*4,out=(CUdeviceptr)t->data+at*w->rows*4;
        launch(f_dots[w->more==16?2:w->more?1:0][T],r->q,w->n/w->L,128,w->raw,w->states,w->off,w->stream,w->lut,w->low,w->n,w->L,w->cols,in,out);
    }
    return GGML_STATUS_SUCCESS;
}
static ggml_status walk(Runner* r,ggml_cgraph* g){
    int from=0;r->grouped=r->marked=NULL;
    for(int i=0;i<=g->n_nodes;i++){
        if(i<g->n_nodes&&!ours(g->nodes[i]))continue;
        if(i>from){to_inner(r);ggml_status s=run(r,g,from,i);if(s!=GGML_STATUS_SUCCESS)return s;}
        from=i+1;
        if(i<g->n_nodes&&(g->nodes[i]->flags&GGML_TENSOR_FLAG_COMPUTE)){ggml_status s=multiply(r,g,g->nodes[i]);if(s!=GGML_STATUS_SUCCESS)return s;}
    }
    return GGML_STATUS_SUCCESS;
}
// Everything that decides what the GPU would do: operations, sizes, addresses and settings.
static uint64_t fingerprint(const ggml_cgraph* g){
    uint64_t h=1469598103934665603ull;
    auto add=[&](const void* p,size_t n){const uint64_t* v=(const uint64_t*)p;for(size_t i=0;i<n/8;i++){h=(h^v[i])*0x9e3779b97f4a7c15ull;h^=h>>29;}};
    for(int i=0;i<g->n_nodes;i++){
        const ggml_tensor* t=g->nodes[i];uint64_t k[3]={(uint64_t)t->op|(uint64_t)t->type<<32,(uint64_t)t->flags,(uint64_t)t->data};
        add(k,sizeof k);add(t->ne,sizeof t->ne);add(t->nb,sizeof t->nb);add(t->op_params,sizeof t->op_params);
        for(int j=0;j<GGML_MAX_SRC;j++){const ggml_tensor* x=t->src[j];if(!x)continue;uint64_t q[3]={(uint64_t)j|(uint64_t)x->type<<32,(uint64_t)x->data,(uint64_t)x->buffer};add(q,sizeof q);add(x->ne,sizeof x->ne);add(x->nb,sizeof x->nb);}
    }
    return h?h:1;
}
static ggml_status b_compute(ggml_backend_t b,ggml_cgraph* g){
    Runner* r=runner(b);use();static const bool replay=!getenv("RAMJET_NO_GRAPHS");
    bool any=false,pause=false;for(int i=0;i<g->n_nodes;i++){any|=ours(g->nodes[i]);pause|=pauses(g->nodes[i]);}
    if(!found){found=true;SAY("RAMjet: nothing to compress: no BF16, F16 or FP32 matrices of this model are on the GPU. It runs as it would without RAMjet\n");}
    if(!any){ggml_backend_t in=r->in;return in->iface.graph_compute(in,g);} // nothing of ours: exactly as without us
    if(!replay||pause){r->ev=r->outside;ggml_status s=walk(r,g);to_inner(r);return s;}
    uint64_t key=0;if(g->uid)for(Seen& x:r->seen)if(x.uid==g->uid)key=x.key;
    if(!key)key=fingerprint(g);
    Recording* k=NULL;for(Recording& x:r->kept)if(x.key==key)k=&x;
    Seen* known=NULL;for(Seen& x:r->seen)if(x.key==key)known=&x;
    r->clock++;const int n=g->n_nodes;const uint64_t between=known?r->nodes-known->at:NODES;const bool again=!between||between+n<=NODES;r->nodes+=n;
    if(!known){known=r->seen+r->next;r->next=(r->next+1)%RECORDINGS;}
    *known={g->uid,key,r->nodes};
    if(!k&&!again){r->ev=r->outside;ggml_status s=walk(r,g);to_inner(r);return s;} // record on second sight
    if(!k){
        for(;;){ // make room
            Recording* oldest=NULL;for(Recording& x:r->kept)if(!x.key)k=&x;else if(!oldest||x.used<oldest->used)oldest=&x;
            if(!oldest||(k&&r->held+n<=NODES))break;
            ggml_backend_synchronize(r->in);CU(cuGraphExecDestroy(oldest->exec));oldest->key=0;r->held-=oldest->nodes;
        }
        CUgraph graph;r->ev=r->inside;r->ours=true;CU(cuStreamBeginCapture(r->q,CU_STREAM_CAPTURE_MODE_RELAXED));
        ggml_status s=walk(r,g);to_ours(r);r->ours=false;CU(cuStreamEndCapture(r->q,&graph));
        if(s!=GGML_STATUS_SUCCESS){cuGraphDestroy(graph);return s;}
        CU(cuGraphInstantiate(&k->exec,graph,0));CU(cuGraphDestroy(graph));k->key=key;k->nodes=n;r->held+=n;
    }
    k->used=r->clock;r->ev=r->outside;to_ours(r);CU(cuGraphLaunch(k->exec,r->q));to_inner(r);return GGML_STATUS_SUCCESS;
}
static const ggml_tensor* root(const ggml_tensor* t){return t->view_src?t->view_src:t;}
static void b_optimize(ggml_backend_t b,ggml_cgraph* g,ggml_backend_graph_optimize_params* p){
    // Bring our products next to each other where nothing between them matters, so fewer hand-overs are needed.
    for(int i=0;i<g->n_nodes;i++){
        if(!ours(g->nodes[i]))continue;
        int at=i+1;
        for(int j=at;j<g->n_nodes&&j<i+32;j++){
            ggml_tensor* t=g->nodes[j];if(!ours(t))continue;
            bool free_=true;for(int k=at;k<j&&free_;k++)for(int n=1;n<3;n++){const ggml_tensor *m=g->nodes[k],*x=t->src[n];if(x)free_&=m!=x&&m!=root(x)&&root(m)!=root(x);}
            if(!free_)continue;
            for(int k=j;k>at;k--)g->nodes[k]=g->nodes[k-1];
            g->nodes[at++]=t;
        }
        i=at-1;
    }
    ggml_backend_t in=runner(b)->in;if(in->iface.graph_optimize)in->iface.graph_optimize(in,g,p);
}
static const char* b_name(ggml_backend_t){return "RAMjet";}
static void b_free(ggml_backend_t b){
    Runner* r=runner(b);use();ggml_backend_synchronize(r->in);
    ggml_backend_buffer_free(r->scratch);
    while(r->work){Work* k=r->work;r->work=k->older;CU(cuMemFree(k->at));free(k);}
    for(Recording& x:r->kept)if(x.key)CU(cuGraphExecDestroy(x.exec));
    ggml_backend_event_free(r->outside);ggml_backend_event_free(r->inside);CU(cuStreamDestroy(r->q));ggml_backend_free(r->in);free(r);free(b);
}
#define IN runner(b)->in
static void b_set(ggml_backend_t b,ggml_tensor* t,const void* d,size_t o,size_t s){IN->iface.set_tensor_async(IN,t,d,o,s);}
static void b_get(ggml_backend_t b,const ggml_tensor* t,void* d,size_t o,size_t s){IN->iface.get_tensor_async(IN,t,d,o,s);}
static void b_set2(ggml_backend_t b,ggml_tensor* t,const void* d,size_t o,size_t s,size_t n,size_t st,size_t sd){IN->iface.set_tensor_2d_async(IN,t,d,o,s,n,st,sd);}
static void b_get2(ggml_backend_t b,const ggml_tensor* t,void* d,size_t o,size_t s,size_t n,size_t st,size_t sd){IN->iface.get_tensor_2d_async(IN,t,d,o,s,n,st,sd);}
static ggml_backend_t open_(ggml_backend_t b){return b->iface.get_name==b_name?IN:b;}
static bool b_copy(ggml_backend_t from,ggml_backend_t to,const ggml_tensor* s,ggml_tensor* d){ggml_backend_t f=open_(from),t=open_(to);return t->iface.cpy_tensor_async&&t->iface.cpy_tensor_async(f,t,s,d);}
static void b_sync(ggml_backend_t b){IN->iface.synchronize(IN);}
static void b_record(ggml_backend_t b,ggml_backend_event_t e){IN->iface.event_record(IN,e);}
static void b_wait(ggml_backend_t b,ggml_backend_event_t e){IN->iface.event_wait(IN,e);}
static ggml_guid guid_={0x72,0x41,0x4e,0x53,0x1c,0x5e,0x4b,0x0d,0x9a,0x37,0x66,0x02,0xe1,0x8f,0x20,0x26};

// ---- device: CUDA0 with one more buffer type
static const char* d_name(ggml_backend_dev_t){return "RAMjet";}
static const char* d_about(ggml_backend_dev_t){return ggml_backend_dev_description(inner);}
static void d_memory(ggml_backend_dev_t,size_t* f,size_t* t){ggml_backend_dev_memory(inner,f,t);}
static enum ggml_backend_dev_type d_type(ggml_backend_dev_t){return ggml_backend_dev_type(inner);}
static void d_props(ggml_backend_dev_t,ggml_backend_dev_props* p){ggml_backend_dev_get_props(inner,p);p->name="RAMjet";}
static ggml_backend_t d_init(ggml_backend_dev_t,const char* params){
    use();ggml_backend_t in=ggml_backend_dev_init(inner,params);if(!in)return NULL;
    const size_t staged=largest_staged();
    Runner* r=(Runner*)malloc(sizeof(Runner));memset(r,0,sizeof *r);r->in=in;CU(cuStreamCreate(&r->q,0));r->ev=r->outside=ggml_backend_event_new(inner);r->inside=ggml_backend_event_new(inner);
    r->scratch=ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(inner),staged?staged:256);if(!r->scratch)GGML_ABORT("RAMjet: no memory for %zu bytes of scratch space",staged);
    ggml_backend_t b=(ggml_backend_t)malloc(sizeof(ggml_backend));memset(b,0,sizeof *b);b->guid=&guid_;b->device=&device_;b->context=r;
    const ggml_backend_i& i=in->iface;ggml_backend_i& o=b->iface;o.get_name=b_name;o.free=b_free;
    if(i.set_tensor_async)o.set_tensor_async=b_set;
    if(i.get_tensor_async)o.get_tensor_async=b_get;
    if(i.set_tensor_2d_async)o.set_tensor_2d_async=b_set2;
    if(i.get_tensor_2d_async)o.get_tensor_2d_async=b_get2;
    if(i.cpy_tensor_async)o.cpy_tensor_async=b_copy;
    if(i.synchronize)o.synchronize=b_sync;
    if(i.event_record)o.event_record=b_record;
    if(i.event_wait)o.event_wait=b_wait;
    o.graph_compute=b_compute;o.graph_optimize=b_optimize;
    if(ggml_backend_get_device(b)!=&device_||ggml_backend_get_device(in)!=in->device)GGML_ABORT(OTHER,ggml_version());
    return b;
}
static ggml_backend_buffer_type_t d_buft(ggml_backend_dev_t){return &plain_;}
static ggml_backend_buffer_type_t d_host(ggml_backend_dev_t){return ggml_backend_dev_host_buffer_type(inner);}
static bool d_op(ggml_backend_dev_t,const ggml_tensor* t){
    for(int i=0;i<GGML_MAX_SRC;i++){
        const ggml_tensor* s=t->src[i];if(!s||!s->buffer||s->buffer->buft!=&buft_)continue;
        return i==0&&can_multiply(t);
    }
    // While choosing where a weight goes, llama.cpp tries each buffer type with an empty buffer, the default one
    // first. Declining it there for matrices we can compress makes it pick ours.
    if(product(t)&&t->src[0]->buffer&&t->src[0]->buffer->size==0&&!t->src[0]->data&&can_multiply(t)&&!getenv("RAMJET_OFF"))return false;
    return ggml_backend_dev_supports_op(inner,t);
}
static bool d_supports(ggml_backend_dev_t,ggml_backend_buffer_type_t b){return b==&buft_||b==&plain_||ggml_backend_dev_supports_buft(inner,b);}
static bool d_offload(ggml_backend_dev_t,const ggml_tensor* t){return ggml_backend_dev_offload_op(inner,t);}
static ggml_backend_event_t d_event(ggml_backend_dev_t){return ggml_backend_event_new(inner);}
static void d_event_free(ggml_backend_dev_t,ggml_backend_event_t e){ggml_backend_event_free(e);}
static void d_event_sync(ggml_backend_dev_t,ggml_backend_event_t e){ggml_backend_event_synchronize(e);}
ggml_backend_device device_={{d_name,d_about,d_memory,d_type,d_props,d_init,d_buft,d_host,NULL,d_op,d_supports,d_offload,d_event,d_event_free,d_event_sync},&reg_,NULL};

static ggml_backend_buffer_type_t* extra(ggml_backend_dev_t){static ggml_backend_buffer_type_t list[]={&buft_,NULL};return list;}
static const char* r_name(ggml_backend_reg_t){return "RAMjet";}
static size_t r_count(ggml_backend_reg_t){return inner?1:0;}
static ggml_backend_dev_t r_device(ggml_backend_reg_t,size_t){return &device_;}
static void* r_proc(ggml_backend_reg_t,const char* name){
    if(!strcmp(name,"ggml_backend_dev_get_extra_bufts"))return (void*)extra;
    return ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(inner),name);
}
ggml_backend_reg reg_={GGML_BACKEND_API_VERSION,{r_name,r_count,r_device,r_proc},NULL};

// ---- being loaded
// The plugin reads structures that llama.cpp keeps to itself and may change. Compare them with what its functions say.
static bool fits(){
    if(ggml_tensor_overhead()!=32+sizeof(ggml_tensor)||strcmp(ggml_op_name(GGML_OP_MUL_MAT),"MUL_MAT")||strcmp(ggml_op_name(GGML_OP_MUL_MAT_ID),"MUL_MAT_ID"))return false;
    ggml_init_params p={ggml_tensor_overhead()*8+ggml_graph_overhead(),NULL,true};ggml_context* c=ggml_init(p);if(!c)return false;
    ggml_tensor *w=ggml_new_tensor_3d(c,GGML_TYPE_BF16,256,64,2),*x=ggml_new_tensor_3d(c,GGML_TYPE_F32,256,1,3),*ids=ggml_new_tensor_2d(c,GGML_TYPE_I32,1,3);
    ggml_tensor *m=ggml_mul_mat_id(c,w,x,ids),*v=ggml_view_1d(c,x,8,0);ggml_set_name(w,"rans");
    ggml_cgraph* g=ggml_new_graph(c);ggml_build_forward_expand(g,m);
    bool ok=w->type==GGML_TYPE_BF16&&w->ne[0]==256&&w->ne[1]==64&&w->ne[2]==2&&w->ne[3]==1&&w->nb[1]==512&&!strcmp(w->name,"rans")
        &&m->op==GGML_OP_MUL_MAT_ID&&m->src[0]==w&&m->src[1]==x&&m->src[2]==ids&&!m->src[3]&&(m->flags&GGML_TENSOR_FLAG_COMPUTE)&&v->view_src==x
        &&g->n_nodes==1&&g->size==ggml_graph_size(g)&&g->nodes==ggml_graph_nodes(g)&&(char*)g->nodes==(char*)(g+1)&&g->nodes[0]==m;
    ggml_free(c);
    ok=ok&&ggml_backend_buft_get_device(&buft_)==&device_&&ggml_backend_dev_backend_reg(&device_)==&reg_&&ggml_backend_dev_backend_reg(inner)==inner->reg;
    if(!ok)return false;
    ggml_backend_buffer_i none;memset(&none,0,sizeof none);ggml_backend_buffer_t b=ggml_backend_buffer_init(&buft_,none,NULL,12345);
    ok=b->buft==ggml_backend_buffer_get_type(b)&&b->size==ggml_backend_buffer_get_size(b)&&b->size==12345;ggml_backend_buffer_free(b);return ok;
}
// Is the word in s as a word of its own, in small letters or capitals? Device lists use , and = and, in llama-bench, also /.
static bool contains(const char* s,const char* word,bool slash=true){
    auto between=[&](char c){return !c||c==','||c=='='||(slash&&c=='/');};bool start=true;
    for(;*s;start=between(*s++)){
        int i=0;while(start&&word[i]&&(s[i]==word[i]||(s[i]>='A'&&s[i]<='Z'&&s[i]+32==word[i])))i++;
        if(!word[i]&&between(s[i]))return true;
    }
    return false;
}
static bool asked(){
    const char *e=getenv("LLAMA_ARG_DEVICE"),*before="";if((e&&contains(e,"ramjet"))||getenv("GGML_BACKEND_PATH"))return true;
    for(int i=0,end=arguments();i<end;i+=(int)strlen(words+i)+1){ // a / may also be part of a folder's name, except after -dev and the like
        if(i&&(contains(words+i,"ramjet",!strncmp(before,"-dev",4)||!strncmp(before,"--dev",5))||!strcmp(words+i,"--list-devices")))return true;
        before=words+i;
    }
    return false;
}
// llama.cpp loads what this rates above 0. Unless RAMjet is asked for, stay away, so nothing changes for normal use.
EXPORT int ggml_backend_score(void){
    if(!asked())return 0;
    if(ggml_backend_dev_by_name("RAMjet"))return 0; // found both by its file name and through GGML_BACKEND_PATH
    inner=ggml_backend_dev_by_name("CUDA0");if(!inner){WARN("RAMjet: RAMjet needs llama.cpp's CUDA backend and an NVIDIA GPU\n");return 0;}
    if(!fits()){WARN(OTHER,ggml_version());return 0;}
    int major=0,minor=0;if(cuInit(0)||cuDeviceGet(&gpu,0)||cuDeviceGetAttribute(&major,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,gpu)||cuDeviceGetAttribute(&minor,CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,gpu))return 0;
    if(major*10+minor<75){WARN("RAMjet: RAMjet needs a GTX 16, RTX 20 or newer GPU\n");return 0;}
    return 1;
}
EXPORT ggml_backend_reg_t ggml_backend_init(void){inner=ggml_backend_dev_by_name("CUDA0");return inner?&reg_:NULL;}
