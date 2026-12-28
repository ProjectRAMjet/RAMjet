// Prototype: FP8 (E4M3) weights with rANS-coded exponents. Compiled after codec.cu, whose helpers it uses.
// A row is K warps (1, 2 or 4) of G groups. In group g a lane owns 8 adjacent columns, 256g+8*lane+0..7, so one
// 16-byte load fetches their BF16 inputs. Groups hold 4 exponent pairs; a pair is one 8-bit symbol, e0|e1<<4, which
// covers every FP8 pair, so there are no escapes. lut: 4096 entries with e0 in bits 7-10 and e1 in bits 23-26, already where
// the half floats need them, slot-CDF in bits 11-22 and the frequency in bits 27-31 (low 5 bits) and 0-6.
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
// A decoder hands group g to its caller as begin(g,last), four put(j,w) with pair j as half floats, end(). begin is where
// callers request what group g+1 needs, so that no group waits for its own loads. run returns whether the state ended well.
// 32-bit state, 16-bit refills after every pair. The last 16 literal bits of a lane are its final state.
struct S32{
 const u* raw;const h* tail;const u* states;const int* off;const h* stream;const u* lut;
 template<class Begin,class Put,class End> __device__ __forceinline__ bool run(int G,int warp,int lane,Begin begin,Put put,End end)const{
  u x=states[warp*32+lane];int k=off[warp];const u* r=raw+warp*(G-1)*32+lane;u a,b,c,d;
  for(int g=0;g<G-1;g++,r+=32){u q=*r;begin(g,false);STEP32(a) put(0,a|LITS(q,0));STEP32(a) put(1,a|LITS(q,1));STEP32(a) put(2,a|LITS(q,2));STEP32(a) put(3,a|LITS(q,3));end();}
  STEP32(a) STEP32(b) STEP32(c) STEP32(d) u q=(x-32768)<<16|tail[warp*32+lane];
  begin(G-1,true);put(0,a|LITS(q,0));put(1,b|LITS(q,1));put(2,c|LITS(q,2));put(3,d|LITS(q,3));end();return x-32768<65536;
 }};
// 64-bit state hi:lo, 32-bit refills after every second pair. The last literal word is the final state minus 2^32.
// Two pairs are decoded at once: both slots, and everything below 2^32, follow from lo alone. r1 = f1*(lo>>12)+b1 and
// r2 = f2*(r1>>12)+b2 stay below 2^32, and the new state is f1*f2*2^8*hi + r2. A and B run as soon as each pair is known.
#define PAIRS_LO(a,A,b,B) u v_=lut[lo&4095],f_=FREQ(v_),r_=(lo>>12)*f_+BIAS(v_);a=PAIR(v_);A v_=lut[r_&4095];{u f2_=FREQ(v_);r_=(r_>>12)*f2_+BIAS(v_);f_=f_*f2_<<8;}b=PAIR(v_);B
#define PAIRS_HI {U y_=(U)f_*hi+r_;lo=(u)y_;hi=(u)(y_>>32);}
#define PAIRS(a,A,b,B) {PAIRS_LO(a,A,b,B) PAIRS_HI}
#define REFILL(W) {u m_=__ballot_sync(0xffffffff,!hi);int i_=rank(m_,lane);W;if(!hi){hi=lo;lo=w_;}k+=__popc(m_);}
#define REFILL64 {u m_=__ballot_sync(0xffffffff,!hi);if(!hi){hi=lo;lo=stream[k+rank(m_,lane)];}k+=__popc(m_);}
// lo starts whole in states. hi is mostly leading zeros, so only its 1 to 8 hex digits are stored: those of lane 0 end where
// the refill words of the warp begin, those of lane 1 end where lane 0's begin, and so on. head holds the offset of the
// first refill word and three masks with the bits of each lane's number of digits minus 1. The first two pairs do not
// need hi, so they decode while the digits and the first 32 refill words are on their way.
struct S64{
 const u* raw;const uint4* head;const u* states;const u* stream;const u* lut;
 template<class Begin,class Put,class End> __device__ __forceinline__ bool run(int G,int warp,int lane,Begin begin,Put put,End end)const{
  uint4 o=head[warp];u lo=states[warp*32+lane],hi,a,b,c,d,q;const u* r=raw+warp*(G-1)*32+lane;u qn=G>1?*r:0;int k=o.x;
  u n=(o.y>>lane&1)|(o.z>>lane&1)<<1|(o.w>>lane&1)<<2,upto=(2u<<lane)-1;int at=8*k-(int)(lane+1+__popc(o.y&upto)+2*__popc(o.z&upto)+4*__popc(o.w&upto));
  u t0=stream[at>>3],t1=stream[(at>>3)+1],w0=stream[k+lane];
  #define FIRST hi=__funnelshift_r(t0,t1,4*at)&(0xffffffffu>>(28-4*n));PAIRS_HI REFILL(u w_=__shfl_sync(0xffffffff,w0,i_))
  #define GROUP(g) begin(g,false);q=qn;if((g)+2<G)qn=r[((g)+1)*32];
  #define PUT(j,e) put(j,e|LITS(q,j));
  if(G>1){
   GROUP(0) {PAIRS_LO(a,PUT(0,a),b,PUT(1,b)) FIRST} PAIRS(c,PUT(2,c),d,PUT(3,d)) REFILL64 end();
   for(int g=1;g<G-1;g++){GROUP(g) PAIRS(a,PUT(0,a),b,PUT(1,b)) REFILL64 PAIRS(c,PUT(2,c),d,PUT(3,d)) REFILL64 end();}
   PAIRS(a,,b,) REFILL64
  }else{PAIRS_LO(a,,b,) FIRST}
  PAIRS(c,,d,) REFILL64
  q=lo;begin(G-1,true);PUT(0,a) PUT(1,b) PUT(2,c) PUT(3,d) end();return hi==1;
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
extern "C" __global__ void enc64(const b* w,int warps,int G,const u* table,int* count,const int* off,u* stream,u* states,u* raw,uint4* head,int write){
 FLANE;if(warp>=warps)return;int k=write?off[warp]+count[warp]:0;const b* p=w+(size_t)warp*G*256+8*lane;
 U x=(1ull<<32)+flit(p+(G-1)*256);
 for(int g=G-1;g>=0;g--)for(int j=2;j>=0;j-=2){
  u a=table[fsym(p+g*256,j)],c=table[fsym(p+g*256,j+1)],fa=a>>16,fc=c>>16;bool out=x>=(U)(fa*fc)<<40;u m=__ballot_sync(0xffffffff,out);k-=__popc(m);
  if(write&&out)stream[k+rank(m,lane)]=(u)x;if(out)x>>=32;
  x=(x/fc<<12)+x%fc+(c&65535);x=(x/fa<<12)+x%fa+(a&65535);}
 // The digits of hi, right before the refill words. The stream must start out as zeros and have 32 spare words at the end.
 u hi=(u)(x>>32),n=(31-__clz(hi))/4,A=__ballot_sync(0xffffffff,n&1),B=__ballot_sync(0xffffffff,n&2),C=__ballot_sync(0xffffffff,n&4);
 if(!write){if(!lane)count[warp]=((39+__popc(A)+2*__popc(B)+4*__popc(C))>>3)-k;return;}
 u at=8*k-(lane+1+n+rank(A,lane)+2*rank(B,lane)+4*rank(C,lane)),z=4*(at&7);atomicOr(stream+(at>>3),hi<<z);if(z+4*n+4>32)atomicOr(stream+(at>>3)+1,hi>>(32-z));
 if(!lane)head[warp]=make_uint4(k,A,B,C);
 states[tid]=(u)x;for(int g=0;g<G-1;g++)raw[(warp*(G-1)+g)*32+lane]=flit(p+g*256);
}
// Kernel arguments of the coders and of the dot products.
#define A32 const u* raw,const h* tail,const u* states,const int* off,const h* stream,const u* lut
#define A64 const u* raw,const uint4* head,const u* states,const u* stream,const u* lut
#define C32 S32{raw,tail,states,off,stream,lut}
#define C64 S64{raw,head,states,stream,lut}
#define ROWS int warps,int G,int K,const float* scale,const uint4* x,h* y
template<class C> __device__ __forceinline__ void fdecode(C code,int warps,int G,b* out,int* bad){
 FLANE;if(warp>=warps)return;b* p=out+(size_t)warp*G*256+8*lane;
 if(!code.run(G,warp,lane,[](int,bool){},[&](int j,u w){b* z=p+2*j;z[0]=(w>>15&1)<<7|(w>>4&127);z[1]=(w>>31)<<7|(w>>20&127);},[&]{p+=256;}))atomicAdd(bad,1);
}
extern "C" __global__ void fdec32(A32,int warps,int G,b* out,int* bad){fdecode(C32,warps,G,out,bad);}
extern "C" __global__ void fdec64(A64,int warps,int G,b* out,int* bad){fdecode(C64,warps,G,out,bad);}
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
template<int BLK,class C> __device__ __forceinline__ void fdot(C code,ROWS){
 FLANE;if(warp>=warps)return;const uint4* v=x+warp%K*G*32+lane;BLOCKS;uint4 a,an=v[0];float s=0,p=0,m=0,mn=BLK?bs[0]:0;
 code.run(G,warp,lane,[&](int g,bool last){a=an;m=mn;if(BLK)p=0;if(!last){an=v[(g+1)*32];if(BLK)mn=bs[2*(g+1)];}},
  [&](int j,u w){MAC(p,w,j==0?a.x:j==1?a.y:j==2?a.z:a.w)},[&]{if(BLK)s=fmaf(p,m,s);});
 finish<BLK>(BLK?s:p,warp,lane,K,scale,y);
}
#define PASS warps,G,K,scale,x,y
extern "C" __global__ void fdot32(A32,ROWS){fdot<0>(C32,PASS);}
extern "C" __global__ void fdotb32(A32,ROWS){fdot<1>(C32,PASS);}
extern "C" __global__ void fdot64(A64,ROWS){fdot<0>(C64,PASS);}
extern "C" __global__ void fdotb64(A64,ROWS){fdot<1>(C64,PASS);}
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
template<int X> __device__ __forceinline__ void fdotm(S64 code,const u* more,ROWS){
 FLANE;if(warp>=warps)return;const int R=4/X;const uint4* v=x+warp%K*G*32+lane;const u* e=more+warp*((G+R-1)/R)*32+lane;float s=0;uint4 a,an=v[0];u q,qn=e[0];int r=0;
 code.run(G,warp,lane,[&](int g,bool last){a=an;r=g%R;if(!r)q=qn;if(!last){an=v[(g+1)*32];if(r==R-1)qn=e[(g+1)/R*32];}},
  [&](int j,u w){w|=ROTR(q,X*(r*4+j))&(X==1?0x00080008u:0x000c000cu);MAC(s,w,j==0?a.x:j==1?a.y:j==2?a.z:a.w)},[]{});
 finish(s,warp,lane,K,scale,y);
}
extern "C" __global__ void fdotm1(A64,const u* more,ROWS){fdotm<1>(C64,more,PASS);}
extern "C" __global__ void fdotm2(A64,const u* more,ROWS){fdotm<2>(C64,more,PASS);}
