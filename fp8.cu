// Prototype: FP8 (E4M3) weights with rANS-coded exponents. Compiled after codec.cu, whose helpers it uses.
// A row is K warps (1, 2 or 4) of G groups. In group g a lane owns 8 adjacent columns, 256g+8*lane+0..7, so one
// 16-byte load fetches their BF16 inputs. Groups hold 4 exponent pairs; a pair is one 8-bit symbol, e0|e1<<4, which
// covers every FP8 pair, so there are no escapes. lut: 4096 entries with e0 in
// bits 7-10 and e1 in bits 23-26, already where the half floats need them, slot-CDF in bits 11-22 and the frequency in
// bits 27-31 (low 5 bits) and 0-6.
// A decoded pair is two half floats in one word: sign 15, exponent 10-7, mantissa 6-4 in each half. As FP32 bits this
// is the FP8 value times 2^-120, also for FP8 subnormals.
typedef unsigned long long U;
#define ROTR(q,r) __funnelshift_r(q,q,r)
// The 8 literals of a group share one word: rotations by 0, 4, 8 and 12 put two of them in place each.
#define LITS(q,p) (ROTR(q,4*(p))&0x80708070u)
#define FREQ(v) (__funnelshift_l(v,v,5)&4095)
#define BIAS(v) (((v)>>11)&4095)
#define PAIR(v) ((v)&0x07800780u)
#define FLANE int tid=blockIdx.x*blockDim.x+threadIdx.x,warp=tid/32,lane=tid%32
#define STEP32(e) {u v=lut[x&4095];x=FREQ(v)*(x>>12)+BIAS(v);u m=__ballot_sync(0xffffffff,x<32768);\
 if(x<32768)x=(x<<16)|stream[k+rank(m,lane)];k+=__popc(m);e=PAIR(v);}
// 32-bit state, 16-bit refills after every pair. The last 16 literal bits of a lane are its final state.
struct S32{
 template<class Put> static __device__ __forceinline__ bool run(const u* raw,const h* tail,const u* states,const int* off,const h* stream,const u* lut,int G,int warp,int lane,Put put){
  u x=states[warp*32+lane];int k=off[warp];const u* r=raw+warp*(G-1)*32+lane;u a,b,c,d;
  for(int g=0;g<G-1;g++,r+=32){u q=*r;STEP32(a) put(g,0,a|LITS(q,0));STEP32(a) put(g,1,a|LITS(q,1));STEP32(a) put(g,2,a|LITS(q,2));STEP32(a) put(g,3,a|LITS(q,3));}
  STEP32(a) STEP32(b) STEP32(c) STEP32(d) u q=(x-32768)<<16|tail[warp*32+lane];
  put(G-1,0,a|LITS(q,0));put(G-1,1,b|LITS(q,1));put(G-1,2,c|LITS(q,2));put(G-1,3,d|LITS(q,3));return x-32768<65536;
 }};
// 64-bit state, 32-bit refills after every second pair. The last literal word is the final state minus 2^32.
#define STEP64(e) {u v=lut[lo&4095],f=FREQ(v);U y=(U)__funnelshift_r(lo,hi,12)*f+BIAS(v);lo=(u)y;hi=(hi>>12)*f+(u)(y>>32);e=PAIR(v);}
#define REFILL64 {u m=__ballot_sync(0xffffffff,!hi);if(!hi){hi=lo;lo=stream[k+rank(m,lane)];}k+=__popc(m);}
struct S64{
 template<class Put> static __device__ __forceinline__ bool run(const u* raw,const h*,const U* states,const int* off,const u* stream,const u* lut,int G,int warp,int lane,Put put){
  U s=states[warp*32+lane];u lo=(u)s,hi=(u)(s>>32);int k=off[warp];const u* r=raw+warp*(G-1)*32+lane;u a,b,c,d;
  for(int g=0;g<G-1;g++,r+=32){u q=*r;STEP64(a) put(g,0,a|LITS(q,0));STEP64(a) put(g,1,a|LITS(q,1));REFILL64 STEP64(a) put(g,2,a|LITS(q,2));STEP64(a) put(g,3,a|LITS(q,3));REFILL64}
  STEP64(a) STEP64(b) REFILL64 STEP64(c) STEP64(d) REFILL64
  put(G-1,0,a|LITS(lo,0));put(G-1,1,b|LITS(lo,1));put(G-1,2,c|LITS(lo,2));put(G-1,3,d|LITS(lo,3));return hi==1;
 }};
// Weights enter the encoders as bytes, rows x columns.
__device__ u fsym(const b* p,int j){return ((p[2*j]>>3)&15)|((p[2*j+1]>>3)&15)<<4;}
__device__ u flit(const b* p){u q=0;for(int j=0;j<4;j++){u a=p[2*j],c=p[2*j+1];u w=(a>>7)<<15|(a&7)<<4|(c>>7)<<31|(c&7)<<20;q|=ROTR(w,(32-4*j)&31);}return q;}
extern "C" __global__ void fhist(const b* w,int n,int* out){
 __shared__ u bin[256];bin[threadIdx.x]=0;__syncthreads();
 for(int i=blockIdx.x*256+threadIdx.x;i<n/2;i+=gridDim.x*256)atomicAdd(bin+fsym(w+2*i,0),1u);
 __syncthreads();atomicAdd(out+threadIdx.x,int(bin[threadIdx.x]));
}
extern "C" __global__ void enc32(const b* w,int warps,int G,const u* table,int* count,const int* off,h* stream,u* states,u* raw,h* tail,int write){
 FLANE;if(warp>=warps)return;int k=write?off[warp]+count[warp]:0;const b* p=w+(size_t)warp*G*256+8*lane;
 u last=flit(p+(G-1)*256),x=32768+(last>>16);
 for(int g=G-1;g>=0;g--)for(int j=3;j>=0;j--){
  u t=table[fsym(p+g*256,j)],f=t>>16;bool out=x>=f<<19;u m=__ballot_sync(0xffffffff,out);k-=__popc(m);
  if(write&&out)stream[k+rank(m,lane)]=x;if(out)x>>=16;x=(x/f<<12)+x%f+(t&65535);}
 if(!write){if(!lane)count[warp]=-k;return;}
 states[tid]=x;tail[tid]=last;for(int g=0;g<G-1;g++)raw[(warp*(G-1)+g)*32+lane]=flit(p+g*256);
}
extern "C" __global__ void enc64(const b* w,int warps,int G,const u* table,int* count,const int* off,u* stream,U* states,u* raw,h* tail,int write){
 FLANE;if(warp>=warps)return;int k=write?off[warp]+count[warp]:0;const b* p=w+(size_t)warp*G*256+8*lane;
 U x=(1ull<<32)+flit(p+(G-1)*256);
 for(int g=G-1;g>=0;g--)for(int j=2;j>=0;j-=2){
  u a=table[fsym(p+g*256,j)],c=table[fsym(p+g*256,j+1)],fa=a>>16,fc=c>>16;bool out=x>=(U)(fa*fc)<<40;u m=__ballot_sync(0xffffffff,out);k-=__popc(m);
  if(write&&out)stream[k+rank(m,lane)]=(u)x;if(out)x>>=32;
  x=(x/fc<<12)+x%fc+(c&65535);x=(x/fa<<12)+x%fa+(a&65535);}
 if(!write){if(!lane)count[warp]=-k;return;}
 states[tid]=x;for(int g=0;g<G-1;g++)raw[(warp*(G-1)+g)*32+lane]=flit(p+g*256);
}
#define ARGS(ST,WD) const u* raw,const h* tail,const ST* states,const int* off,const WD* stream,const u* lut
template<class C,class ST,class WD> __device__ __forceinline__ void fdecode(ARGS(ST,WD),int warps,int G,b* out,int* bad){
 FLANE;if(warp>=warps)return;b* p=out+(size_t)warp*G*256+8*lane;
 if(!C::run(raw,tail,states,off,stream,lut,G,warp,lane,[&](int g,int j,u w){b* z=p+g*256+2*j;z[0]=(w>>15&1)<<7|(w>>4&127);z[1]=(w>>31)<<7|(w>>20&127);}))atomicAdd(bad,1);
}
// Inputs are scaled by 2^60 so products of small weights and small inputs stay normal, by adding 60 to both BF16 exponents
// of a word; finish undoes it. Inputs must be finite and below 2^68: infinity and NaN would wrap into ordinary numbers
// instead of showing up in the output (Plain.check in fp8.py tests for them). An input of 0 becomes 2^-67, which vanishes.
#define UP 0x1p60f
#define UPX 0x1e001e00u
#define MAC(s,w,y) {u z_=(y)+UPX,w_=w;s=fmaf(__uint_as_float(w_<<16),__uint_as_float(z_<<16),s);s=fmaf(__uint_as_float(w_&0xffff0000u),__uint_as_float(z_&0xffff0000u),s);}
// BLK=0: one scale per row, applied to the sum. BLK=1: one per 128 x 128 weights, as in Qwen's FP8 checkpoints. The
// 8 columns a lane reads in a group are always in one block, so its scale is applied to the sum p of their products.
// All kernels add in the same order, so plain and rANS-coded weights give the same bits.
#define BLOCKS const float* bs=scale+warp/K/128*(K*G*2)+warp%K*G*2+lane/16
template<int BLK=0> __device__ __forceinline__ void finish(float s,int warp,int lane,int K,const float* scale,h* y){
 __shared__ float part[4];int mine=threadIdx.x/32;for(int d=16;d;d>>=1)s+=__shfl_down_sync(0xffffffff,s,d);
 if(K>1){if(!lane)part[mine]=s;__syncthreads();if(lane||mine%K)return;for(int j=1;j<K;j++)s+=part[mine+j];}
 if(!lane)y[warp/K]=tobf(BLK?s*UP:s*UP*scale[warp/K]);
}
template<int BLK,class C,class ST,class WD> __device__ __forceinline__ void fdot(ARGS(ST,WD),int warps,int G,int K,const float* scale,const uint4* x,h* y){
 FLANE;if(warp>=warps)return;const uint4* v=x+warp%K*G*32+lane;float s=0,p=0,m=0;uint4 a;BLOCKS;
 C::run(raw,tail,states,off,stream,lut,G,warp,lane,[&](int g,int j,u w){
  if(!j){a=v[g*32];if(BLK){s=fmaf(p,m,s);p=0;m=bs[2*g];}}
  u z=j==0?a.x:j==1?a.y:j==2?a.z:a.w;if(BLK)MAC(p,w,z)else MAC(s,w,z)});
 if(BLK)s=fmaf(p,m,s);finish<BLK>(s,warp,lane,K,scale,y);
}
// The 64-bit decoder fused with the dot product. Literals, inputs and scale of a group are requested one group early:
// otherwise every group waits for them, which leaves the GPU half idle at the end of each launch.
template<int BLK> __device__ __forceinline__ void dot64(ARGS(U,u),int warps,int G,int K,const float* scale,const uint4* x,h* y){
 FLANE;if(warp>=warps)return;const uint4* v=x+warp%K*G*32+lane;BLOCKS;const u* r=raw+warp*(G-1)*32+lane;
 U i=states[tid];int k=off[warp];uint4 an=v[0];float mn=BLK?bs[0]:0;u qn=G>1?*r:0,lo=(u)i,hi=(u)(i>>32),b,c,d,e;float s=0,p=0;
 for(int g=0;g<G-1;g++){
  uint4 a=an;float m=mn;u q=qn;an=v[(g+1)*32];if(BLK)mn=bs[2*(g+1)];if(g+2<G)qn=r[(g+1)*32];
  if(BLK)p=0;
  STEP64(b) MAC(p,b|LITS(q,0),a.x) STEP64(b) MAC(p,b|LITS(q,1),a.y) REFILL64 STEP64(b) MAC(p,b|LITS(q,2),a.z) STEP64(b) MAC(p,b|LITS(q,3),a.w) REFILL64
  if(BLK)s=fmaf(p,m,s);
 }
 uint4 a=an;float m=mn;STEP64(b) STEP64(c) REFILL64 STEP64(d) STEP64(e) REFILL64
 if(BLK)p=0;MAC(p,b|LITS(lo,0),a.x) MAC(p,c|LITS(lo,1),a.y) MAC(p,d|LITS(lo,2),a.z) MAC(p,e|LITS(lo,3),a.w)
 finish<BLK>(BLK?fmaf(p,m,s):p,warp,lane,K,scale,y);
}
#define DOT(NAME,CALL,ST,WD) extern "C" __global__ void NAME(ARGS(ST,WD),int warps,int G,int K,const float* scale,const uint4* x,h* y){CALL(raw,tail,states,off,stream,lut,warps,G,K,scale,x,y);}
#define COMMA ,
DOT(fdot32,fdot<0 COMMA S32>,u,h) DOT(fdotb32,fdot<1 COMMA S32>,u,h) DOT(fdot64,dot64<0>,U,u) DOT(fdotb64,dot64<1>,U,u)
#define DEC(N,ST,WD) extern "C" __global__ void fdec##N(ARGS(ST,WD),int warps,int G,b* out,int* bad){fdecode<S##N>(raw,tail,states,off,stream,lut,warps,G,out,bad);}
DEC(32,u,h) DEC(64,U,u)
// Baseline: the same dot product on plain FP8 bytes, 8 weights per load.
template<int BLK> __device__ __forceinline__ void plain(const uint2* w,int warps,int G,int K,const float* scale,const uint4* x,h* y){
 FLANE;if(warp>=warps)return;const uint4* v=x+warp%K*G*32+lane;const uint2* r=w+(size_t)warp*G*32+lane;float s=0;BLOCKS;
 #define FP8F(a,i) __uint_as_float((((a)<<(24-8*(i)))&0x80000000u)|((((a)>>(8*(i)))&127)<<20))
 #define MACB(a,i,y) p=fmaf(FP8F(a,i),__uint_as_float((i)&1?((y)+UPX)&0xffff0000u:((y)+UPX)<<16),p);
 for(int g=0;g<G;g++){uint2 a=r[g*32];uint4 z=v[g*32];float m=BLK?bs[2*g]:0,p=BLK?0:s;MACB(a.x,0,z.x) MACB(a.x,1,z.x) MACB(a.x,2,z.y) MACB(a.x,3,z.y) MACB(a.y,0,z.z) MACB(a.y,1,z.z) MACB(a.y,2,z.w) MACB(a.y,3,z.w) s=BLK?fmaf(p,m,s):p;}
 finish<BLK>(s,warp,lane,K,scale,y);
}
extern "C" __global__ void fplain(const uint2* w,int warps,int G,int K,const float* scale,const uint4* x,h* y){plain<0>(w,warps,G,K,scale,x,y);}
extern "C" __global__ void fplainb(const uint2* w,int warps,int G,int K,const float* scale,const uint4* x,h* y){plain<1>(w,warps,G,K,scale,x,y);}
// ---- E4M4 and E4M5: the FP8 layout above plus a plane with X more mantissa bits per weight, 16/X pairs per lane word.
template<int X> __device__ __forceinline__ void fdotm(const u* raw,const h* tail,const U* states,const int* off,const u* stream,const u* lut,const u* more,int warps,int G,int K,const float* scale,const uint4* x,h* y){
 FLANE;if(warp>=warps)return;const int R=4/X;const uint4* v=x+warp%K*G*32+lane;const u* e=more+warp*((G+R-1)/R)*32+lane;float s=0;uint4 a;u q;
 S64::run(raw,tail,states,off,stream,lut,G,warp,lane,[&](int g,int j,u w){
  if(!j){a=v[g*32];if(g%R==0)q=e[g/R*32];}
  w|=ROTR(q,X*(g%R*4+j))&(X==1?0x00080008u:0x000c000cu);u z=j==0?a.x:j==1?a.y:j==2?a.z:a.w;MAC(s,w,z)});
 finish(s,warp,lane,K,scale,y);
}
#define FM(X) extern "C" __global__ void fdotm##X(const u* raw,const h* tail,const U* states,const int* off,const u* stream,const u* lut,const u* more,int warps,int G,int K,const float* scale,const uint4* x,h* y){fdotm<X>(raw,tail,states,off,stream,lut,more,warps,G,K,scale,x,y);}
FM(1) FM(2)
