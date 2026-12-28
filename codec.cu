using u=unsigned;using h=unsigned short;using b=unsigned char;
extern "C" __global__ void hist(const h* w,int n,int* out){
  __shared__ u bin[256];bin[threadIdx.x]=0;__syncthreads();
  for(int i=blockIdx.x*256+threadIdx.x;i<n;i+=gridDim.x*256)atomicAdd(bin+((w[i]>>7)&255),1u);
  __syncthreads();atomicAdd(out+threadIdx.x,int(bin[threadIdx.x]));
}
// Each stream spans L symbols (L%4==0, L>=8). Lanes in a warp read consecutive BF16 words.
// Literals: 4 per 32-bit lane word, L/4-1 words per lane for all warps, then one 16-bit tail per lane.
// The tail holds literals L-4 and L-3. The last two (L-2, L-1) seed the initial encoder state, so the
// decoder recovers them from the state left after the final symbol.
__device__ u literal(u v){return (v&127)|((v>>8)&128);}
__device__ h word(u sym,u lit){return ((sym&255)<<7)|(lit&127)|((lit&128)<<8);}
__device__ float bf(u v){return __uint_as_float(v<<16);}
// FP32 to BF16, nearest even; same result as torch.
__device__ h tobf(float f){u z=__float_as_uint(f);return f!=f?0x7fc0:(z+0x7fff+((z>>16)&1))>>16;}
__device__ const h* tails(const u* raw,int n,int L){return (const h*)(raw+n/(32*L)*(L/4-1)*32);}
// Two passes count, then emit a compact variable-length sequence of 16-bit refills.
extern "C" __global__ void encode(const h* w,int n,int L,const u* table,int* count,const int* off,h* stream,u* states,u* raw,int write){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32;
 if(warp>=n/(32*L))return;
 int k=write?off[warp]+count[warp]:0,M=L/4-1;u q=0;
 u x=32768+literal(w[(warp*L+L-2)*32+lane])+(literal(w[(warp*L+L-1)*32+lane])<<8);
 for(int i=L-1;i>=0;i--){
    u v=w[(warp*L+i)*32+lane],p=table[(v>>7)&255],f=p>>16,c=p&65535;
    if(write&&i<L-2){
      q=(q<<8)|literal(v);
      if(i==L-4){((h*)tails(raw,n,L))[tid]=q;q=0;}
      else if(i%4==0){raw[(warp*M+i/4)*32+lane]=q;q=0;}
    }
    bool emit=x>=(f<<19);
    u mask=__ballot_sync(0xffffffff,emit);
    k-=__popc(mask);
    if(emit){if(write)stream[k+__popc(mask&((1u<<lane)-1))]=x;x>>=16;}
    x=((x/f)<<12)+x%f+c;
 }
 if(write)states[tid]=x;else if(!lane)count[warp]=-k;
}
// Advance one symbol. Returns the LUT entry; its low 8 bits are the exponent.
__device__ __forceinline__ u step(u& x,int& k,int lane,const h* stream,const u* lut){
 u v=lut[x&4095];
 x=(v>>20)*(x>>12)+((v>>8)&4095);
 u mask=__ballot_sync(0xffffffff,x<32768);
 if(x<32768)x=(x<<16)|stream[k+__popc(mask&((1u<<lane)-1))];
 k+=__popc(mask);
 return v;
}
// Decode one lane, passing (symbol index, BF16 bits) to put in order.
template<class Put> __device__ __forceinline__ void readlane(const u* raw,const u* states,const int* off,const h* stream,const u* lut,int n,int L,int warp,int lane,Put put){
 u x=states[warp*32+lane];int k=off[warp],M=L/4-1;
 const u* r=raw+warp*M*32+lane;
 for(int g=0;g<M;g++,r+=32){
    u q=*r;
    #pragma unroll
    for(int j=0;j<4;j++,q>>=8)put(g*4+j,word(step(x,k,lane,stream,lut),q));
 }
 u s[4];
 #pragma unroll
 for(int j=0;j<4;j++)s[j]=step(x,k,lane,stream,lut);
 u q=tails(raw,n,L)[warp*32+lane]|((x-32768)<<16);
 #pragma unroll
 for(int j=0;j<4;j++,q>>=8)put(M*4+j,word(s[j],q));
}
extern "C" __global__ void decode(const u* raw,const u* states,const int* off,const h* stream,const u* lut,h* out,int n,int L){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32;
 if(warp>=n/(32*L))return;
 h* o=out+warp*L*32+lane;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,h v){o[i*32]=v;});
}
// Decode warps first..first+warps-1 only, into a buffer that starts at the first of them.
extern "C" __global__ void tile(const u* raw,const u* states,const int* off,const h* stream,const u* lut,h* out,int n,int L,int first,int warps){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32;
 if(warp>=warps)return;
 h* o=out+warp*L*32+lane;
 readlane(raw,states,off,stream,lut,n,L,first+warp,lane,[&](int i,h v){o[i*32]=v;});
}
// Walk every stream with bounds checks. Counts warps that read past their segment, do not consume it
// exactly, or end in a state no encoder starts from. Offsets must already be known to be ordered.
extern "C" __global__ void check(const u* states,const int* off,const h* stream,const u* lut,int n,int L,int length,int* bad){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32,W=n/(32*L);
 if(warp>=W)return;
 u x=states[tid];int k=off[warp],end=warp+1<W?off[warp+1]:length;bool ok=true;
 for(int i=0;i<L&&ok;i++){
    u v=lut[x&4095];x=(v>>20)*(x>>12)+((v>>8)&4095);
    u mask=__ballot_sync(0xffffffff,x<32768);
    ok=k+__popc(mask)<=end;
    if(ok&&x<32768)x=(x<<16)|stream[k+__popc(mask&((1u<<lane)-1))];
    k+=__popc(mask);
 }
 u good=__ballot_sync(0xffffffff,ok&&k==end&&x-32768<65536);
 if(!lane&&good!=0xffffffff)atomicAdd(bad,1);
}
// Fused path computes dot products, one row per warp; L=columns/32. BF16 results.
// Each weight is decoded once and applied to T input vectors: vec is T x columns, results T x rows.
template<int T> __device__ __forceinline__ void dots(const u* raw,const u* states,const int* off,const h* stream,const u* lut,int n,int L,const h* vec,h* results){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32,rows=n/(32*L);
 if(warp>=rows)return;
 float sum[T];
 #pragma unroll
 for(int t=0;t<T;t++)sum[t]=0;
 readlane(raw,states,off,stream,lut,n,L,warp,lane,[&](int i,h v){
    #pragma unroll
    for(int t=0;t<T;t++)sum[t]=fmaf(bf(v),bf(vec[32*(t*L+i)+lane]),sum[t]);
 });
 #pragma unroll
 for(int t=0;t<T;t++){
    for(int d=16;d;d>>=1)sum[t]+=__shfl_down_sync(0xffffffff,sum[t],d);
    if(!lane)results[t*rows+warp]=tobf(sum[t]);
 }
}
#define FUSED(T) extern "C" __global__ void fused##T(const u* raw,const u* states,const int* off,const h* stream,const u* lut,int n,int L,const h* vec,h* results){dots<T>(raw,states,off,stream,lut,n,L,vec,results);}
FUSED(1) FUSED(2) FUSED(3) FUSED(4) FUSED(5) FUSED(6) FUSED(7) FUSED(8)
// Embedding rows: 1024 columns, L=32, one warp per requested id.
extern "C" __global__ void lookup(const u* raw,const u* states,const int* off,const h* stream,const u* lut,const long long* ids,h* out,int n){
 int lane=threadIdx.x;h* o=out+blockIdx.x*1024+lane;long long id=ids[blockIdx.x];
 if(id<0||id>=n/1024){for(int i=0;i<32;i++)o[i*32]=0x7fff;return;} // NaN row, not a wild read
 readlane(raw,states,off,stream,lut,n,32,(int)id,lane,[&](int i,h v){o[i*32]=v;});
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
