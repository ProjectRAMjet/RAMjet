// Kernels for the llama.cpp plugin, appended to codec.cu: ggml's inputs and results are FP32.
template<int T> __device__ __forceinline__ void dotsf(DATA,int n,int L,int cols,const float* vec,float* results){
 __shared__ float part[4*T];
 LANE,all=n/(32*L),K=cols/(32*L),col=warp%K*L,rows=all/K,mine=threadIdx.x/32;if(warp>=all)return;
 float sum[T];
 #pragma unroll
 for(int t=0;t<T;t++)sum[t]=0;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){
    #pragma unroll
    for(int t=0;t<T;t++)sum[t]=fmaf(__uint_as_float(f),vec[t*cols+32*(col+i)+lane],sum[t]);
 });
 #pragma unroll
 for(int t=0;t<T;t++){
    for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if(!lane){if(K==1)results[t*rows+warp]=sum[t];else part[mine*T+t]=sum[t];}
 }
 if(K==1)return;
 __syncthreads();
 if(!lane&&mine%K==0)for(int t=0;t<T;t++){
    for(int j=1;j<K;j++)sum[t]+=part[(mine+j)*T+t];
    results[t*rows+warp/K]=sum[t];
 }
}
#define DOTSF(T) extern "C" __global__ void dotsf##T(DATA,int n,int L,int cols,const float* vec,float* results){dotsf<T>(raw,states,off,stream,lut,n,L,cols,vec,results);}
DOTSF(1) DOTSF(2) DOTSF(3) DOTSF(4) DOTSF(5) DOTSF(6) DOTSF(7) DOTSF(8)
// Decode and compare with the original, so nothing is trusted that was not read back exactly.
extern "C" __global__ void verify(DATA,const h* w,int n,int L,int* bad){
 LANE;if(warp>=n/(32*L))return;
 const h* o=w+warp*L*32+lane;int wrong=0;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){wrong+=o[i*32]!=f>>16;});
 if(wrong)atomicAdd(bad,wrong);
}
