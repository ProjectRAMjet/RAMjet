// Kernels for the llama.cpp plugin, appended to codec.cu: ggml's inputs and results are FP32.
// A matrix is stored by what it holds, not by the format it comes in: as BF16, plus a plane with K more mantissa bits
// per weight if any weight needs them. K=0 for BF16 data, also when it was converted to F16 or FP32 (every BF16 value
// stays exact in both); K=3 for F16 precision; K=16 for true FP32.
__device__ u f16bits(u v){ // F16 to FP32 bits; keeps NaN payloads
 u s=(v&0x8000)<<16,e=(v>>10)&31,m=v&1023;
 if(e==31)return s|0x7f800000|m<<13;
 if(e)return s|(e+112)<<23|m<<13;
 if(!m)return s;
 int k=__clz(m)-21;return s|(113-k)<<23|((m<<k)&1023)<<13;
}
__device__ u tof16(u z){ // back again; exact for every value f16bits returns
 u s=(z>>16)&0x8000,m=(z>>13)&1023;int e=(z>>23)&255;
 if(e==255)return s|0x7c00|m;
 if(e>112)return s|(e-112)<<10|m;
 return e<103?s:s|(1024|m)>>(113-e);
}
// The file's own format: 0 BF16, 1 F16, 2 FP32.
__device__ __forceinline__ u read(const void* w,size_t i,int format){return format==2?((const u*)w)[i]:format?f16bits(((const h*)w)[i]):u(((const h*)w)[i])<<16;}
// The plane, one lane after another in words of 32 bits. K=16: two weights per word. K=3: packed, and a last 16-bit
// piece per lane goes to the tails when that is enough.
__device__ int planewords(int L,int K){return K==16?L/2:3*L/32+(3*L%32>16);}
__device__ h* planetails(const u* low,int n,int L){return (h*)(low+n/(32*L)*planewords(L,3)*32);}
template<int K> struct Low{
 __device__ __forceinline__ Low(const u*,int,int,int,int){}
 __device__ __forceinline__ u next(int){return 0;} // the bits of word i, in FP32 position; call in order
};
template<> struct Low<3>{
 const u* p;const h* tail;unsigned long long buf;int have,left;
 __device__ __forceinline__ Low(const u* low,int n,int L,int warp,int lane):p(low+warp*planewords(L,3)*32+lane),tail(planetails(low,n,L)+warp*32+lane),buf(0),have(0),left(planewords(L,3)){}
 __device__ __forceinline__ u next(int i){
    if(!(i&3)&&have<12){if(left){buf|=(unsigned long long)*p<<have;p+=32;have+=32;left--;}else{buf|=(unsigned long long)*tail<<have;have+=16;}}
    u v=(u)buf&7;buf>>=3;have-=3;return v<<13;
 }
};
template<> struct Low<16>{
 const u* p;u buf;
 __device__ __forceinline__ Low(const u* low,int n,int L,int warp,int lane):p(low+warp*(L/2)*32+lane),buf(0){}
 __device__ __forceinline__ u next(int i){if(!(i&1)){buf=*p;p+=32;}u v=buf&0xffff;buf>>=16;return v;}
};
// Loading works on pieces of a matrix. First: its BF16 part, and which of the lower 16 bits occur anywhere.
extern "C" __global__ void upper(const void* w,int format,int n,h* out,u* used){
 u any=0;for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x){u z=read(w,i,format);out[i]=z>>16;any|=z&0xffff;}
 if(any)atomicOr(used,any);
}
// Then the plane, for warps first..first+warps-1; w starts at the first of them.
extern "C" __global__ void plane(const void* w,int format,int n,int L,int first,int warps,int K,u* low){
 LANE;if(warp>=warps)return;
 size_t at=(size_t)warp*L*32+lane;warp+=first;u* p=low+warp*planewords(L,K)*32+lane;unsigned long long buf=0;int have=0;
 for(int i=0;i<L;i++){
    u z=read(w,at+i*32,format)&0xffff;buf|=(unsigned long long)(K==16?z:z>>13)<<have;have+=K;
    if(have>=32){*p=(u)buf;p+=32;buf>>=32;have-=32;}
 }
 if(have>16)*p=(u)buf;else if(have)planetails(low,n,L)[warp*32+lane]=(h)buf;
}
template<int T,int K> __device__ __forceinline__ void dotsf(DATA,const u* low,int n,int L,int cols,const float* vec,float* results){
 __shared__ float part[4*T];
 LANE,all=n/(32*L),R=cols/(32*L),col=warp%R*L,rows=all/R,mine=threadIdx.x/32;if(warp>=all)return; // R warps per row
 float sum[T];Low<K> rest(low,n,L,warp,lane);
 #pragma unroll
 for(int t=0;t<T;t++)sum[t]=0;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){
    f|=rest.next(i);
    #pragma unroll
    for(int t=0;t<T;t++)sum[t]=fmaf(__uint_as_float(f),vec[t*cols+32*(col+i)+lane],sum[t]);
 });
 #pragma unroll
 for(int t=0;t<T;t++){
    for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if(!lane){if(R==1)results[t*rows+warp]=sum[t];else part[mine*T+t]=sum[t];}
 }
 if(R==1)return;
 __syncthreads();
 if(!lane&&mine%R==0)for(int t=0;t<T;t++){
    for(int j=1;j<R;j++)sum[t]+=part[(mine+j)*T+t];
    results[t*rows+warp/R]=sum[t];
 }
}
#define DOTSK(T,K) extern "C" __global__ void dots##T##_##K(DATA,const u* low,int n,int L,int cols,const float* vec,float* results){dotsf<T,K>(raw,states,off,stream,lut,low,n,L,cols,vec,results);}
#define DOTS(K) DOTSK(1,K) DOTSK(2,K) DOTSK(3,K) DOTSK(4,K) DOTSK(5,K) DOTSK(6,K) DOTSK(7,K) DOTSK(8,K)
DOTS(0) DOTS(3) DOTS(16)
// Every weight of a lane, as FP32 bits.
template<class Put> __device__ __forceinline__ void whole(DATA,const u* low,int K,int n,int L,int warp,int lane,Put put){
 if(!K)readlane(raw,states,off,stream,lut,n,L,warp,lane,put);
 else if(K==3){Low<3> rest(low,n,L,warp,lane);readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){put(i,f|rest.next(i));});}
 else{Low<16> rest(low,n,L,warp,lane);readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){put(i,f|rest.next(i));});}
}
extern "C" __global__ void restore(DATA,const u* low,int K,int format,void* out,int n,int L){
 LANE;if(warp>=n/(32*L))return;
 size_t at=(size_t)warp*L*32+lane;
 whole(raw,states,off,stream,lut,low,K,n,L,warp,lane,[&](int i,u f){if(format==2)((u*)out)[at+i*32]=f;else ((h*)out)[at+i*32]=format?tof16(f):f>>16;});
}
// Decode and compare with the original, so nothing is trusted that was not read back exactly.
extern "C" __global__ void verify(DATA,const u* low,int K,const void* w,int format,int n,int L,int first,int warps,int* bad){
 LANE;if(warp>=warps)return;
 size_t at=(size_t)warp*L*32+lane;int wrong=0;
 whole(raw,states,off,stream,lut,low,K,n,L,first+warp,lane,[&](int i,u f){wrong+=read(w,at+i*32,format)!=f;});
 if(wrong)atomicAdd(bad,wrong);
}
// Mixture of experts: the matrix is a stack of experts, one after another, and ids says which expert each vector goes
// through: tokens x slots, known only on the GPU. A place is token*slots+slot; id -1 means a result of zeros.
// Vectors for the same expert share one decode, 8 at a time. group turns the ids into items of work:
// expert, number of vectors, their places. Runs as one block of 1024 threads; items not needed get 0 vectors.
#define ITEM 10
extern "C" __global__ void group(const int* ids,int stride,int slots,int tokens,int experts,int items,int* work,int* turn){
 __shared__ int count[1025],start[1025]; // the last one collects ids of -1
 int me=threadIdx.x,places=slots*tokens;
 count[me]=0;if(!me)count[1024]=0;
 for(int i=me;i<items;i+=1024)work[i*ITEM+1]=0;
 __syncthreads();
 for(int p=me;p<places;p+=1024){int e=ids[p/slots*stride+p%slots];turn[p]=atomicAdd(count+(e<0?1024:e),1);}
 __syncthreads();
 for(int e=me;e<1025;e+=1024){
    int at=0;for(int i=0;i<(e<experts?e:e==1024?experts:0);i++)at+=(count[i]+7)/8;
    start[e]=at;
    for(int c=count[e];c>0;c-=8,at++){work[at*ITEM]=e<1024?e:-1;work[at*ITEM+1]=c<8?c:8;}
 }
 __syncthreads();
 for(int p=me;p<places;p+=1024){int e=ids[p/slots*stride+p%slots];work[(start[e<0?1024:e]+turn[p]/8)*ITEM+2+turn[p]%8]=p;}
}
struct Vectors{const float* x;size_t token,slot;int across,slots; // x holds one vector per token, or one per slot of each
 __device__ __forceinline__ const float* at(int p) const{return x+p/slots*token+p%slots%across*slot;}};
// One row's share of one warp with T vectors; the sums go to part.
template<int T,int K> __device__ __forceinline__ void rowdots(DATA,const u* low,int n,int L,int warp,int lane,int col,const Vectors& in,const int* places,float* part){
 float sum[T];const float* v[T];Low<K> rest(low,n,L,warp,lane);
 #pragma unroll
 for(int t=0;t<T;t++){sum[t]=0;v[t]=in.at(places[t])+col+lane;}
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){
    f|=rest.next(i);
    #pragma unroll
    for(int t=0;t<T;t++)sum[t]=fmaf(__uint_as_float(f),v[t][32*i],sum[t]);
 });
 #pragma unroll
 for(int t=0;t<T;t++){
    for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if(!lane)part[t]=sum[t];
 }
}
#define EXPERTS const u* low,int n,int L,int cols,int rows,const int* work,int items,int stride,const float* x,size_t token,size_t slot,int across,int slots,float* results
template<int K,bool GROUPED> __device__ __forceinline__ void expertdots(DATA,EXPERTS){
 __shared__ float part[4][8];
 LANE,R=cols/(32*L),per=rows*R,item=warp/per,mine=threadIdx.x/32;if(item>=items)return;
 warp%=per;const int row=warp/R,col=warp%R*L*32;int one=item;
 const int* places=GROUPED?work+item*ITEM+2:&one;
 int e=GROUPED?work[item*ITEM]:work[item/slots*stride+item%slots],T=GROUPED?work[item*ITEM+1]:1;if(!T)return;
 Vectors in={x,token,slot,across,slots};float* mypart=part[mine];
 #define GO(N) rowdots<N,K>(raw,states,off,stream,lut,low,n,L,e*per+warp,lane,col,in,places,mypart)
 if(e<0){if(!lane)for(int t=0;t<T;t++)mypart[t]=0;}
 else if(!GROUPED)GO(1);
 else switch(T){case 1:GO(1);break;case 2:GO(2);break;case 3:GO(3);break;case 4:GO(4);break;case 5:GO(5);break;case 6:GO(6);break;case 7:GO(7);break;default:GO(8);}
 #undef GO
 if(R>1)__syncthreads();
 if(!lane&&mine%R==0)for(int t=0;t<T;t++){
    float s=mypart[t];for(int j=1;j<R;j++)s+=part[mine+j][t];
    results[(size_t)places[t]*rows+row]=s;
 }
}
// For larger batches: which experts are needed at all, and those decoded whole, for the CUDA backend's own product.
// Runs as one block of 1024 threads, so that every flag is cleared before any is set: __syncthreads only waits within a block.
extern "C" __global__ void needed(const int* ids,int stride,int slots,int tokens,int experts,int* flags){
 int me=threadIdx.x;if(me<experts)flags[me]=0;
 __syncthreads();
 for(int p=me;p<slots*tokens;p+=1024){int e=ids[p/slots*stride+p%slots];if(e>=0)flags[e]=1;}
}
extern "C" __global__ void restore_needed(DATA,const u* low,int K,int format,void* out,int n,int L,int per,const int* flags){
 LANE;if(warp>=n/(32*L)||!flags[warp/per])return;
 size_t at=(size_t)warp*L*32+lane;
 whole(raw,states,off,stream,lut,low,K,n,L,warp,lane,[&](int i,u f){if(format==2)((u*)out)[at+i*32]=f;else ((h*)out)[at+i*32]=format?tof16(f):f>>16;});
}
// expert1: work is ids itself, every place decodes its own expert. expert8: work comes from group.
#define EXPERTDOTS(K) \
extern "C" __global__ void expert1_##K(DATA,EXPERTS){expertdots<K,false>(raw,states,off,stream,lut,low,n,L,cols,rows,work,items,stride,x,token,slot,across,slots,results);} \
extern "C" __global__ void expert8_##K(DATA,EXPERTS){expertdots<K,true>(raw,states,off,stream,lut,low,n,L,cols,rows,work,items,stride,x,token,slot,across,slots,results);}
EXPERTDOTS(0) EXPERTDOTS(3) EXPERTDOTS(16)
