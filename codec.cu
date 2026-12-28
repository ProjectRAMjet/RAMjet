using u=unsigned;using h=unsigned short;using b=unsigned char;
extern "C" __global__ void hist(const h* w,int n,int* out){
  __shared__ u bin[256];bin[threadIdx.x]=0;__syncthreads();
  for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)atomicAdd(bin+((w[i]>>7)&255),1u);
  __syncthreads();atomicAdd(out+threadIdx.x,int(bin[threadIdx.x]));
}
// Each stream spans L words per lane (L%4==0, L>=8). Lanes in a warp read consecutive BF16 words.
// One rANS symbol covers two consecutive words of a lane. Its 8-bit code is (e0-base)<<4|(e1-base), so both
// exponents come from a 16-value window chosen per matrix. Code 0 is an escape: both raw exponents follow as one
// 16-bit unit in the refill stream. Bit 31 of a warp's offset says it contains escapes; only those warps check.
// lut: 4096 entries of code, slot minus CDF, frequency (8/12/12 bits), then base*65537.
// Literals: 4 per 32-bit lane word, L/4-1 words per lane for all warps, then one 16-bit tail per lane.
// The tail holds literals L-4 and L-3. The last two (L-2, L-1) seed the initial encoder state, so the
// decoder recovers them from the state left after the final symbol.
#define DATA const u* raw,const u* states,const int* off,const h* stream,const u* lut
#define LANE int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32
__device__ u literal(u v){return (v&127)|((v>>8)&128);}
__device__ float bf(u v){return __uint_as_float(v<<16);}
__device__ int rank(u mask,int lane){return __popc(mask&((1u<<lane)-1));}
// FP32 to BF16, nearest even; same result as torch.
__device__ h tobf(float f){u z=__float_as_uint(f);return f!=f?0x7fc0:(z+0x7fff+((z>>16)&1))>>16;}
__device__ const h* tails(const u* raw,int n,int L){return (const h*)(raw+n/(32*L)*(L/4-1)*32);}
// Joint histogram of the exponent pairs above; independent of L.
extern "C" __global__ void hist2(const h* w,int n,u* out){
 int tid=blockIdx.x*blockDim.x+threadIdx.x;
 for(int p=tid;p<n/2;p+=gridDim.x*blockDim.x){int j=p/32*64+p%32;atomicAdd(out+(((w[j]>>7)&255)<<8|((w[j+32]>>7)&255)),1u);}
}
// Two passes count, then emit a compact variable-length sequence of 16-bit units, in reverse of decoding order.
extern "C" __global__ void encode(const h* w,int n,int L,int base,const u* table,int* count,int* escapes,const int* off,h* stream,u* states,u* raw,int write){
 LANE;if(warp>=n/(32*L))return;
 int k=write?(off[warp]&0x7fffffff)+count[warp]:0,M=L/4-1;u any=0;
 const h* p=w+warp*L*32+lane;
 u x=32768+literal(p[(L-2)*32])+(literal(p[(L-1)*32])<<8);
 for(int i=L-2;i>=0;i-=2){
    u a=(p[i*32]>>7)&255,b=(p[(i+1)*32]>>7)&255,da=a-base,db=b-base,code=da<16&&db<16?da<<4|db:0;
    if(!(table[code]>>16))code=0;
    u mask=__ballot_sync(0xffffffff,code==0);
    any|=mask;k-=__popc(mask);
    if(write&&!code)stream[k+rank(mask,lane)]=a<<8|b;
    u t=table[code],f=t>>16;bool emit=x>=(f<<19);
    mask=__ballot_sync(0xffffffff,emit);
    k-=__popc(mask);
    if(emit){if(write)stream[k+rank(mask,lane)]=x;x>>=16;}
    x=((x/f)<<12)+x%f+(t&65535);
 }
 if(!write){if(!lane){count[warp]=-k;escapes[warp]=any!=0;}return;}
 states[tid]=x;
 for(int g=0;g<M;g++){
    u q=0;for(int j=0;j<4;j++)q|=literal(p[(g*4+j)*32])<<(8*j);
    raw[(warp*M+g)*32+lane]=q;
 }
 ((h*)tails(raw,n,L))[tid]=literal(p[(L-4)*32])|literal(p[(L-3)*32])<<8;
}
// Decode one pair. Returns both exponents in BF16 position, first in the low half, second in the high half.
template<bool esc> __device__ __forceinline__ u step(u& x,int& k,int lane,const h* stream,const u* lut,u base){
 u v=lut[x&4095];
 x=(v>>20)*(x>>12)+((v>>8)&4095);
 u mask=__ballot_sync(0xffffffff,x<32768);
 if(x<32768)x=(x<<16)|stream[k+rank(mask,lane)];
 k+=__popc(mask);
 u e=(((v>>4)&15)|((v&15)<<16))+base;
 if(esc){
    bool z=!(v&255);mask=__ballot_sync(0xffffffff,z);
    if(z){u r=stream[k+rank(mask,lane)];e=r>>8|(r&255)<<16;}
    k+=__popc(mask);
 }
 return e<<7;
}
// Join two exponents with the two literals in the low 16 bits of q; pass each word as FP32 bits.
template<class Put> __device__ __forceinline__ void join(int i,u e,u q,Put put){
 u l=(q&255)|((q&0xff00)<<8);
 u w=e|(l&0x007f007f)|((l&0x00800080)<<8);
 put(i,w<<16);put(i+1,w&0xffff0000);
}
template<bool esc,class Put> __device__ __forceinline__ void lanepairs(DATA,int n,int L,int warp,int lane,int k,Put put){
 u x=states[warp*32+lane],base=lut[4096];int M=L/4-1;
 const u* r=raw+warp*M*32+lane;
 for(int g=0;g<M;g++,r+=32){
    u q=*r;
    join(g*4,step<esc>(x,k,lane,stream,lut,base),q,put);
    join(g*4+2,step<esc>(x,k,lane,stream,lut,base),q>>16,put);
 }
 u a=step<esc>(x,k,lane,stream,lut,base),b=step<esc>(x,k,lane,stream,lut,base);
 u q=tails(raw,n,L)[warp*32+lane]|((x-32768)<<16);
 join(M*4,a,q,put);join(M*4+2,b,q>>16,put);
}
// Decode one lane, passing (word index, FP32 bits) to put in order.
template<class Put> __device__ __forceinline__ void readlane(DATA,int n,int L,int warp,int lane,Put put){
 int o=off[warp];
 if(o<0)lanepairs<true>(raw,states,off,stream,lut,n,L,warp,lane,o&0x7fffffff,put);
 else lanepairs<false>(raw,states,off,stream,lut,n,L,warp,lane,o,put);
}
// Decode warps first..first+warps-1 into a buffer that starts at the first of them.
extern "C" __global__ void decode(DATA,h* out,int n,int L,int first,int warps){
 LANE;if(warp>=warps)return;
 h* o=out+warp*L*32+lane;
 readlane(raw,states,off,stream,lut,n,L,first+warp,lane,[&](int i,u f){o[i*32]=f>>16;});
}
// Walk every stream with bounds checks. Counts warps that read past their segment, do not consume it exactly,
// have a wrong escape flag, or end in a state no encoder starts from. Offsets must already be known to be ordered.
extern "C" __global__ void check(const u* states,const int* off,const h* stream,const u* lut,int n,int L,int length,int* bad){
 LANE;int W=n/(32*L);if(warp>=W)return;
 u x=states[tid],any=0;int k=off[warp]&0x7fffffff,end=warp+1<W?off[warp+1]&0x7fffffff:length;bool ok=true;
 for(int i=0;i<L&&ok;i+=2){
    u v=lut[x&4095];x=(v>>20)*(x>>12)+((v>>8)&4095);
    u mask=__ballot_sync(0xffffffff,x<32768);
    ok=k+__popc(mask)<=end;
    if(ok&&x<32768)x=(x<<16)|stream[k+rank(mask,lane)];
    k+=__popc(mask);
    mask=__ballot_sync(0xffffffff,!(v&255)); // an escape reads one more unit
    any|=mask;k+=__popc(mask);ok=ok&&k<=end;
 }
 u good=__ballot_sync(0xffffffff,ok&&k==end&&x-32768<65536&&(any!=0)==(off[warp]<0));
 if(!lane&&good!=0xffffffff)atomicAdd(bad,1);
}
// Fused path computes dot products with BF16 results. A matrix row is K warps, K=columns/(32L)=1, 2 or 4, so a
// matrix with few long rows still gives the GPU enough warps; their partial sums meet in shared memory.
// Each weight is decoded once and applied to T input vectors: vec is T x columns, results T x rows.
template<int T> __device__ __forceinline__ void dots(DATA,int n,int L,int cols,const h* vec,h* results){
 __shared__ float part[4*T];
 LANE,all=n/(32*L),K=cols/(32*L),col=warp%K*L,rows=all/K,mine=threadIdx.x/32;if(warp>=all)return;
 float sum[T];
 #pragma unroll
 for(int t=0;t<T;t++)sum[t]=0;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,u f){
    #pragma unroll
    for(int t=0;t<T;t++)sum[t]=fmaf(__uint_as_float(f),bf(vec[t*cols+32*(col+i)+lane]),sum[t]);
 });
 #pragma unroll
 for(int t=0;t<T;t++){
    for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if(!lane){if(K==1)results[t*rows+warp]=tobf(sum[t]);else part[mine*T+t]=sum[t];}
 }
 if(K==1)return;
 __syncthreads();
 if(!lane&&mine%K==0)for(int t=0;t<T;t++){
    for(int j=1;j<K;j++)sum[t]+=part[(mine+j)*T+t];
    results[t*rows+warp/K]=tobf(sum[t]);
 }
}
#define FUSED(T) extern "C" __global__ void fused##T(DATA,int n,int L,int cols,const h* vec,h* results){dots<T>(raw,states,off,stream,lut,n,L,cols,vec,results);}
FUSED(1) FUSED(2) FUSED(3) FUSED(4) FUSED(5) FUSED(6) FUSED(7) FUSED(8)
// Embedding rows: L=columns/32, one warp per requested id.
extern "C" __global__ void lookup(DATA,const long long* ids,h* out,int n,int L){
 int lane=threadIdx.x;h* o=out+(size_t)blockIdx.x*32*L+lane;long long id=ids[blockIdx.x];
 if(id<0||id>=n/(32*L)){for(int i=0;i<L;i++)o[i*32]=0x7fff;return;} // NaN row, not a wild read
 readlane(raw,states,off,stream,lut,n,L,(int)id,lane,[&](int i,u f){o[i*32]=f>>16;});
}
// Files from before the pair format: one symbol per word, 8-bit exponent code. Decoded once on load, with the
// same checks as above.
extern "C" __global__ void decodeold(DATA,h* out,int n,int L,int length,int* bad){
 LANE;int W=n/(32*L);if(warp>=W)return;
 u x=states[tid],q=0,s[2];int k=off[warp],end=warp+1<W?off[warp+1]:length,M=L/4-1;bool ok=true;
 h* o=out+warp*L*32+lane;
 for(int i=0;i<L&&ok;i++){
    u v=lut[x&4095];x=(v>>20)*(x>>12)+((v>>8)&4095);
    u mask=__ballot_sync(0xffffffff,x<32768);
    ok=k+__popc(mask)<=end;
    if(ok&&x<32768)x=(x<<16)|stream[k+rank(mask,lane)];
    k+=__popc(mask);
    if(i%4==0)q=i<M*4?raw[(warp*M+i/4)*32+lane]:tails(raw,n,L)[tid];
    if(i<L-2)o[i*32]=((v&255)<<7)|(q&127)|((q&128)<<8);else s[i-L+2]=(v&255)<<7;
    q>>=8;
 }
 u good=__ballot_sync(0xffffffff,ok&&k==end&&x-32768<65536);
 if(good==0xffffffff)for(int i=0;i<2;i++){q=(x-32768)>>(8*i);o[(L-2+i)*32]=s[i]|(q&127)|((q&128)<<8);}
 else if(!lane)atomicAdd(bad,1);
}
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
// RMS normalization as Qwen3RMSNorm computes it, one row of D per block: BF16(weight * BF16(x / rms)).
extern "C" __global__ void rmsnorm(const h* x,const h* weight,h* out,int D,float eps){
 __shared__ float part[8];int tid=threadIdx.x,B=blockDim.x;x+=(size_t)blockIdx.x*D;out+=(size_t)blockIdx.x*D;float s=0;
 for(int i=tid;i<D;i+=B){float v=bf(x[i]);s+=v*v;}
 for(int d=16;d;d>>=1)s+=__shfl_down_sync(0xffffffff,s,d);
 if(!(tid&31))part[tid>>5]=s;
 __syncthreads();s=0;for(int j=0;j<B/32;j++)s+=part[j];
 s=rsqrtf(s/D+eps);
 for(int i=tid;i<D;i+=B)out[i]=tobf(bf(weight[i])*bf(tobf(bf(x[i])*s)));
}
