using u=unsigned;using h=unsigned short;using b=unsigned char;
extern "C" __global__ void hist(const h* w,int n,int* out){
  __shared__ u bin[256];bin[threadIdx.x]=0;__syncthreads();
  for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)atomicAdd(bin+((w[i]>>7)&255),1u);
  __syncthreads();atomicAdd(out+threadIdx.x,int(bin[threadIdx.x]));
}
// Each stream spans L symbols. Lanes in a warp read consecutive BF16 words.
// Two passes count, then emit a compact variable-length sequence of 16-bit refills.
extern "C" __global__ void encode(const h* w,int n,int L,const u* table,int* count,const int* off,h* stream,u* states,b* raw,int write){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32;
 if(warp>=n/(32*L))return;
 int end=write?off[warp]+count[warp]:0,k=end;u x=32768;
 for(int i=L-1;i>=0;i--){
    int j=(warp*L+i)*32+lane;u v=w[j],sym=(v>>7)&255;
    if(write)raw[j]=(v&127)|((v>>8)&128);
    u p=table[sym],f=p>>16,c=p&65535;
    bool emit=x>=(f<<19);
    u mask=__ballot_sync(0xffffffff,emit);
    k-=__popc(mask);
    if(emit){if(write)stream[k+__popc(mask&((1u<<lane)-1))]=x;x>>=16;}
    x=((x/f)<<12)+x%f+c;
 }
 if(write)states[tid]=x;else if(!lane)count[warp]=-k;
}
// Fused path computes a dot product one row per warp; L=columns/32.
template<bool dot> __device__ void readwarp(const b* raw,const u* states,const int* off,const h* stream,const u* lut,h* out,int n,int L,const h* vec,float* results){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32;
 if(warp>=n/(32*L))return;
 u x=states[tid];int k=off[warp];float sum=0;
 #pragma unroll 4
 for(int i=0;i<L;i++){
    int j=(warp*L+i)*32+lane;
    u v=lut[x&4095],r=raw[j];
    x=(v>>20)*(x>>12)+((v>>8)&4095);
    u mask=__ballot_sync(0xffffffff,x<32768);
    if(x<32768)x=(x<<16)|stream[k+__popc(mask&((1u<<lane)-1))];
    k+=__popc(mask);
    u word=((v&255)<<7)|(r&127)|((r&128)<<8);
    if(dot) sum=fmaf(__uint_as_float(word<<16),__uint_as_float(u(vec[32*i+lane])<<16),sum);
    else out[j]=word;
 }
 if(dot){
    for(int d=16;d;d>>=1)sum+=__shfl_down_sync(0xffffffff,sum,d);
    if(!lane)results[warp]=sum;
 }
}
#define ARGS const b* raw,const u* states,const int* off,const h* stream,const u* lut,h* out,int n,int L,const h* vec,float* results
extern "C" __global__ void decode(ARGS){readwarp<false>(raw,states,off,stream,lut,out,n,L,vec,results);}
extern "C" __global__ void fused(ARGS){readwarp<true>(raw,states,off,stream,lut,out,n,L,vec,results);}
// Original format: [1024 literals][uint32 initial state][byte refill stream].
extern "C" __global__ void oldencode(const h* w,int n,const u* table,int* counts,const int* off,b* buf,int write){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=n/1024)return;
 u x=1<<23;int base=write?off[tid]:0,k=write?base+counts[tid]:0;
 for(int i=1023;i>=0;i--){
    u v=w[tid*1024+i],p=table[(v>>7)&255],f=p>>16;
    if(write)buf[base+i]=(v&127)|((v>>8)&128);
    while(x>=(f<<19)){--k;if(write)buf[k]=x;x>>=8;}
    x=((x/f)<<12)+x%f+(p&65535);
 }
 if(write){for(int d=0;d<4;d++)buf[base+1024+d]=x>>(d*8);}
 else counts[tid]=1028-k;
}
extern "C" __global__ void olddecode(const b* buf,const int* off,const u* lut,h* out,int n){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;if(tid>=n/1024)return;
 int base=off[tid],k=base+1024;u x=0;
 for(int d=0;d<4;d++)x|=u(buf[k++])<<(8*d);
 for(int i=0;i<1024;i++){
   u v=lut[x&4095],r=buf[base+i];
   x=(v>>20)*(x>>12)+((v>>8)&4095);
   while(x<(1<<23))x=(x<<8)|buf[k++];
   out[tid*1024+i]=((v&255)<<7)|(r&127)|((r&128)<<8);
 }
}
extern "C" __global__ void lookup(const b* raw,const u* states,const int* off,const h* stream,const u* lut,const long long* ids,h* out){
 int lane=threadIdx.x,warp=ids[blockIdx.x];u x=states[warp*32+lane];int k=off[warp];
 for(int i=0;i<32;i++){
   int j=i*32+lane;u v=lut[x&4095],r=raw[warp*1024+j];
   x=(v>>20)*(x>>12)+((v>>8)&4095);
   u mask=__ballot_sync(0xffffffff,x<32768);
   if(x<32768)x=(x<<16)|stream[k+__popc(mask&((1u<<lane)-1))];
   k+=__popc(mask);
   out[blockIdx.x*1024+j]=((v&255)<<7)|(r&127)|((r&128)<<8);
 }
}
