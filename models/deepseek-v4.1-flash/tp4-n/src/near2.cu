// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <cstdint>
// Heterogeneous 4 x SM80. Exchange only the replicated A projection.
// Buffer: 32 aligned u64 counters followed by 4 * 8 * 448 tagged pairs.
// A launch on one stream owns its TX and RX slots. The other rank is at
// most one launch ahead, since it must receive us before starting the next
// one. No data bit pattern is a signal. Each packet is a single aligned
// 64-bit system-scope word with its generation in the upper half.
namespace near {
constexpr int CTAS=28, PITCH=448, NSLOT=4, FIRST=32;
using Word=unsigned long long;
struct Mail {
  Word* mine;
  Word* peer;
  int parity;
};
__device__ __forceinline__ void send(Mail a, unsigned seq, int col2, int row,
                                     unsigned bits) {
  Word* dst=a.peer+FIRST+(seq%NSLOT)*PITCH*8+row*PITCH+col2;
  Word w=(Word(seq)<<32)|bits;
  asm volatile("st.relaxed.sys.global.u64 [%0], %1;"::"l"(dst),"l"(w):"memory");
}
__global__ void receive(Mail a, __nv_bfloat16* out, int m) {
  constexpr int NW=128;
  const int bx=blockIdx.x;
  unsigned seq=(unsigned)a.mine[bx]+1u;
  const int offset=bx*NW+threadIdx.x;
  if (offset<m*PITCH) {
    Word* src=a.mine+FIRST+(seq%NSLOT)*PITCH*8+offset;
    Word x;
    do {
      asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(x):"l"(src):"memory");
    } while(unsigned(x>>32)!=seq);
    const int j=(offset/PITCH)*896+(a.parity^1)*PITCH+offset%PITCH;
    reinterpret_cast<unsigned*>(out)[j]=unsigned(x);
  }
  __syncthreads();
  if (threadIdx.x==0) a.mine[bx]=seq;
}
} // namespace near
#include <algorithm>
#include <cstdint>

// Receive a peer's projection during normalisation. Exact 8-lane BF16 loads
// and reduction order of the pinned 8-warp RMSNorm (see rms_schedule.py).
namespace near {
using BF=__nv_bfloat16;
struct Norm { const BF *qg,*kg; BF *qo,*ko; float eps; };
template<int POLICY>
__device__ __forceinline__ uint4 get_fragment(Word* p,unsigned seq) {
  Word w[4];
  if constexpr(POLICY==1) {
    do {
      #pragma unroll
      for(int j=0;j<4;++j)
        asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(w[j]):"l"(p+j):"memory");
    } while( (unsigned(w[0]>>32)^seq) | (unsigned(w[1]>>32)^seq) |
             (unsigned(w[2]>>32)^seq) | (unsigned(w[3]>>32)^seq) );
  } else {
    #pragma unroll
    for(int j=0;j<4;++j) {
      do {asm volatile("ld.relaxed.sys.global.u64 %0, [%1];":"=l"(w[j]):"l"(p+j):"memory");}
      while(unsigned(w[j]>>32)!=seq);
    }
  }
  return make_uint4(unsigned(w[0]),unsigned(w[1]),unsigned(w[2]),unsigned(w[3]));
}
template<int POLICY,int PARITY>
__global__ void receive_norm(Mail a,const BF* in,int m,Norm r) {
  // Every slot advances on every launch, even when not all rows are used.
  const int row=blockIdx.x;
  const bool kv=blockIdx.y!=0;
  const int counter=row+8*blockIdx.y;
  const int tid=threadIdx.x;
  if(row>=m){
    if constexpr(POLICY>0) if(tid==0)a.mine[counter]++;
    return;
  }
  const int cols=kv?512:1280;
  const int idx=tid*8, y=(kv?1280:0)+idx;
  const bool real=idx<cols;
  const int parity=PARITY<0?a.parity:PARITY;
  unsigned seq=POLICY?(unsigned)a.mine[counter]+1u:0;
  uint4 gamma={0,0,0,0}, val={0,0,0,0};
  if(real){
    gamma=*reinterpret_cast<const uint4*>((kv?r.kg:r.qg)+idx);
    if(!POLICY||int(y>=896)==parity){
      val=*reinterpret_cast<const uint4*>(in+row*1792+y);
    } else {
      const int pc=(y-896*(parity^1))/2;
      Word* p=a.mine+FIRST+((seq%NSLOT)*8+row)*PITCH+pc;
      val=get_fragment<POLICY>(p,seq);
    }
  }
  BF u[8],g[8];
  __builtin_memcpy(u,&val,16);__builtin_memcpy(g,&gamma,16);
  float z[8],part[4];
  #pragma unroll
  for(int i=0;i<8;++i)z[i]=__bfloat162float(u[i]);
  #pragma unroll
  for(int i=0;i<4;++i)part[i]=__fmaf_rn(z[2*i],z[2*i],__fmul_rn(z[2*i+1],z[2*i+1]));
  float sum=(part[0]+part[1])+(part[2]+part[3]);
  #pragma unroll
  for (int i=16;i>0;i/=2)sum+=__shfl_xor_sync(0xffffffff,sum,i);
  __shared__ float partial[8];
  if(!(tid&31))partial[tid/32]=sum;
  __syncthreads();
  if constexpr(POLICY) if(!tid)a.mine[counter]=seq;
  sum=partial[tid&7];
  #pragma unroll
  for (int i=4;i>0;i/=2)sum+=__shfl_xor_sync(0xffffffff,sum,i);
  float variance,rr;
  asm("div.full.f32 %0,%1,%2;":"=f"(variance):"f"(sum),"f"(float(cols)));
  asm("rsqrt.approx.ftz.f32 %0,%1;":"=f"(rr):"f"(variance+r.eps));
  if(real) {
    #pragma unroll
    for (int i=0;i<8;++i)u[i]=__float2bfloat16_rn((z[i]*rr)*__bfloat162float(g[i]));
    __builtin_memcpy(&val,u,16);
    *reinterpret_cast<uint4*>((kv?r.ko:r.qo)+row*cols+idx)=val;
  }
}
template<int R,int P>
void launch(Mail a,const BF* in,int m,Norm n,cudaStream_t s) {
  receive_norm<R,P><<<dim3(8,2),256,0,s>>>(a,in,m,n);
}
inline void norm(Mail a,const BF* in,int m,Norm n,cudaStream_t s,int policy){
  switch(policy) {
    case 0:launch<0,-1>(a,in,m,n,s);break;
    case 1:launch<1,-1>(a,in,m,n,s);break;
    case 2:launch<2,-1>(a,in,m,n,s);break;
    case 3:if(a.parity) launch<1,1>(a,in,m,n,s); else launch<1,0>(a,in,m,n,s);break;
    case 4:if(a.parity) launch<2,1>(a,in,m,n,s); else launch<2,0>(a,in,m,n,s);break;
  }
}
}

namespace tp4_near {

__device__ __forceinline__ uint32_t lop3_or_and(uint32_t a, uint32_t m, uint32_t b) {
  uint32_t r;  // (a & m) | b
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
  return r;
}
// bytes 0 and 2 of w -> bf16x2 (v * 2^-120): 2 IMAD.SHL + 2 LOP3
__device__ __forceinline__ uint32_t fp8_lo(uint32_t w) {
  return lop3_or_and(w << 8, 0x80008000u, (w << 4) & 0x07F007F0u);
}
// bytes 1 and 3 of w -> bf16x2 (v * 2^-120)
template <int HIV>
__device__ __forceinline__ uint32_t fp8_hi(uint32_t w) {
  if (HIV == 0) return lop3_or_and(w, 0x80008000u, (w >> 4) & 0x07F007F0u);  // SHF + 2 LOP3
  // (w & 0x7f007f00) >> 4 on the FMA pipe (IMAD.HI)
  return lop3_or_and(w, 0x80008000u, __umulhi(w & 0x7F007F00u, 1u << 28));
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  uint32_t r;  // bf16x2 a*b (+ -0): HFMA2.BF16_V2, exact for power-of-two b
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n)
               : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr)
               : "memory");
}
__device__ __forceinline__ unsigned long long gtime() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

struct Params {
  const __nv_bfloat16* x;
  int64_t lda;
  int M;
  const uint4* w;
  const uint8_t* s;
  int K, N;
  __nv_bfloat16* out;
  int64_t ldo;
  float* part;
  int* cnt;
  unsigned long long* dbg;  // optional per-warp timestamps [T][4] (ns)
  int sync;  // experiment: ticket synchronisation variant
  int64_t part_n;  // scratch floats available
  __nv_bfloat16* out2 = nullptr;  // optional second contiguous output for cols >= n0
  int64_t ldo2 = 0;
  int n0 = 0;  // split column (multiple of 64) when SPLIT == true
};

__device__ __forceinline__ float swiglu_clamp_bf16(float g, float u, float limit) {
  g = __bfloat162float(__float2bfloat16(g));
  u = __bfloat162float(__float2bfloat16(u));
  if (limit > 0.f) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  return (g / (1.f + expf(-g))) * u;
}
template <bool SHARE, int KK, int NN, int MODE, int F, int W, int T_PER_CTA, int ST, int GPU, int S, bool SPLIT = false, int TB = 1>
__global__ void __launch_bounds__(W * F * 32) near0(const Params p, near::Mail mail) {
  static_assert(W % T_PER_CTA == 0);
  constexpr int WPT = W / T_PER_CTA;
  constexpr int TOK = TB * 8;
  static_assert(F==2 || F==4);
  static_assert(TB==1);
  constexpr int UG=8/F, J=4/F;
  constexpr int SW=GPU*(128/F+4+32*TB);
  constexpr int OFF_S = 128/F * GPU;
  constexpr int OFF_X = (128/F+4)*GPU;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, pw = tid >> 5;
  const int slice=(MODE&4)?pw%F:pw/W;
  const int warp=(MODE&4)?pw/F:pw%W;
  const int g = lane >> 2, c4 = lane & 3;
  const int wt_idx = warp / WPT;
  const int wk_idx = warp % WPT;
  const int cs = MODE&2 ? S-1-blockIdx.x : blockIdx.x;
  const int y=blockIdx.y;
  const int tile = (y>>0) + mail.parity*14;
  const unsigned seq=SHARE ? (unsigned)mail.mine[0]+1u : 0u;
  static_assert(NN==1792 && KK==5120 && T_PER_CTA==1 && S==4 && W==4);

  constexpr int N=NN; const int M=p.M;
  constexpr int GU = (KK >> 5) / GPU;
  const int tot_k = S * WPT;
  const int my_k = cs * WPT + wk_idx;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  constexpr bool DIV = (GU%(S*WPT)==0);
  int l_left = DIV ? GU/(S*WPT) : u1-u0;

  uint4* const wring = smem + pw * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_w = (lane ^ ((lane >> 3) & 1)) * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const int band=g/UG, gm=g%UG;
  const int r=(gm*4+c4)*2 + (band*J)/2;
  const int r_w=r^((r>>3)&1);
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN = N;
  const uint4* l_pw = p.w + (int64_t)u0 * (2 * GPU) * rowN + tile * 64 + slice*(64/F) + lane%(64/F);
  const uint8_t* l_ps = p.s + (int64_t)u0 * GPU * N + tile * 64 + slice*(64/F) + lane%(4/F)*16;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; b++) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = p.x + (int64_t)(row < M ? row : 0) * p.lda + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int gi=0;gi<GPU;gi++) {
        if constexpr(F==2) {
          cp16(dst+gi*1024+d_w, l_pw + 2*gi*rowN);
          cp16(dst+gi*1024+512+d_w, l_pw + (2*gi+1)*rowN);
        } else {
          cp16(dst+gi*512+d_w,l_pw+(2*gi+(lane>>4))*rowN);
        }
      }
      if (lane < 4/F) {
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) cp16(dst + d_s + gi * 64, l_ps + gi * N);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; gi++)
#pragma unroll
        for (int b = 0; b < TB; b++)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN;
      l_ps += GPU * N;
#pragma unroll
      for (int b = 0; b < TB; b++) l_px[b] += GPU * 32;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) issue(s);

  float acc[TB][J][4];
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[bb][j][v] = 0.f;

  int n = DIV ? GU/(S*WPT) : u1-u0;
#pragma unroll
  for (int outer=0;outer<(GU+S*WPT*ST-1)/(S*WPT*ST);++outer) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((s + ST - 1) % ST);
        const uint4* stp = wring + s * SW;
        const uint32_t st = ring + s * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) {
          const uint32_t sv = reinterpret_cast<const uint32_t*>(stp + OFF_S + gi * 4)[gm*2+(band*J)/2];
          uint32_t sd[2*J];
          constexpr uint32_t sel[4] = {0x4040u, 0x4242u, 0x4141u, 0x4343u};
#pragma unroll
          for (int j=0;j<2*J;j++)
            sd[j] = __byte_perm(sv,0,sel[(band*J*2+j)%4])*128u+0x3c003c00u;
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; bb++)
            ldsm4(st + r_x + (gi * TB + bb) * 512, xb[bb]);
          uint4 wv[2];
#pragma unroll
          for (int i=0;i<2;i++) wv[i]=stp[(gi*2+i)*(64/F)+r_w];
#pragma unroll
          for (int i=0;i<2;i++) {
            const uint32_t wd[4]={wv[i].x,wv[i].y,wv[i].z,wv[i].w};
#pragma unroll
            for(int jj=0;jj<J;jj++) {
              const int j=(band*J+jj)%2;
              const uint32_t qa=wd[2*j],qb=wd[2*j+1];
              const uint32_t a0 = hmul2u(fp8_lo(qa), sd[2 * jj]);
              const uint32_t a2 = hmul2u(fp8_hi<MODE & 1>(qa), sd[2 * jj]);
              const uint32_t a1 = hmul2u(fp8_lo(qb), sd[2 * jj + 1]);
              const uint32_t a3 = hmul2u(fp8_hi<MODE & 1>(qb), sd[2 * jj + 1]);
#pragma unroll
              for (int bb = 0; bb < TB; bb++)
                mma_bf16(acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
            }
          }
        }
        n--;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 68;
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int jj = 0; jj < J; jj++)
#pragma unroll
      for (int v = 0; v < 4; v++) {
        const int col = 16 * (band*J+jj) + 8*(v>>1) + slice*UG+gm, tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* tile_base = reinterpret_cast<float*>(smem) + (wt_idx * WPT) * TOK * 68;
  __nv_bfloat16* out_t = p.out + tile * 64;
  int64_t ldo_t = p.ldo;
  {
    if (cs > 0) {
      float* p_dst = p.part + (int64_t)(tile * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = wk_idx+slice*WPT; row < M; row += F*WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2* dst2 = reinterpret_cast<uint2*>(p_dst + row * 64) + lane;
        const uint32_t sx = __float_as_uint(sum.x), sy = __float_as_uint(sum.y);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                     ::"l"(dst2), "r"(sx), "r"(sy) : "memory");
      }
    } else {
      for (int row = wk_idx+slice*WPT; row < M; row += F*WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; k++) {
            const uint2* src = reinterpret_cast<const uint2*>(
                p.part + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; k++) {
          sum.x += __uint_as_float(u[k].x);
          sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              p.part + (int64_t)(tile * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                       ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        const int dst_col=2 * lane;
        const auto val=__floats2bfloat162_rn(sum.x,sum.y);
        *reinterpret_cast<__nv_bfloat162*>(out_t + row * 1792 + dst_col)=val;
        if constexpr (SHARE) {
          unsigned bits;
          static_assert(sizeof(val)==sizeof(bits));
          __builtin_memcpy(&bits,&val,sizeof(bits));
          near::send(mail,seq,(tile-mail.parity*14)*32+(dst_col>>1),row,bits);
        }
      }
    }
  }
}
template <bool SHARE, int KK, int NN, int MODE, int F, int W, int T_PER_CTA, int ST, int GPU, int S, bool SPLIT = false, int TB = 1>
__global__ void __launch_bounds__(W * (F/2) * 32) near1(const Params p, near::Mail mail) {
  static_assert(W % T_PER_CTA == 0);
  constexpr int WPT = W / T_PER_CTA;
  constexpr int TOK = TB * 8;
  static_assert(F==2 || F==4);
  static_assert(TB==1);
  constexpr int UG=8/F, J=4/F;
  constexpr int SW=GPU*(128/F+4+32*TB);
  constexpr int OFF_S = 128/F * GPU;
  constexpr int OFF_X = (128/F+4)*GPU;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, pw = tid >> 5;
  constexpr int NF=F/2;
  const int part=blockIdx.y&1;
  const int ls=pw/W;
  const int slice=ls+part*NF;
  const int warp=pw%W;
  const int g = lane >> 2, c4 = lane & 3;
  const int wt_idx = warp / WPT;
  const int wk_idx = warp % WPT;
  const int cs = MODE&2 ? S-1-blockIdx.x : blockIdx.x;
  const int y=blockIdx.y;
  const int tile = (y>>1) + mail.parity*14;
  const unsigned seq=SHARE ? (unsigned)mail.mine[0]+1u : 0u;
  static_assert(NN==1792 && KK==5120 && T_PER_CTA==1 && S==4 && W==4);

  constexpr int N=NN; const int M=p.M;
  constexpr int GU = (KK >> 5) / GPU;
  const int tot_k = S * WPT;
  const int my_k = cs * WPT + wk_idx;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  constexpr bool DIV = (GU%(S*WPT)==0);
  int l_left = DIV ? GU/(S*WPT) : u1-u0;

  uint4* const wring = smem + pw * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const uint32_t d_w = (lane ^ ((lane >> 3) & 1)) * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g * 4 + (c4 ^ ((g >> 1) & 3))) * 16;
  const int band=g/UG, gm=g%UG;
  const int r=(gm*4+c4)*2 + (band*J)/2;
  const int r_w=r^((r>>3)&1);
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  const int64_t rowN = N;
  const uint4* l_pw = p.w + (int64_t)u0 * (2 * GPU) * rowN + tile * 64 + slice*(64/F) + lane%(64/F);
  const uint8_t* l_ps = p.s + (int64_t)u0 * GPU * N + tile * 64 + slice*(64/F) + lane%(4/F)*16;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int b = 0; b < TB; b++) {
    const int row = b * 8 + g;
    xb_n[b] = row < M ? 16 : 0;
    l_px[b] = p.x + (int64_t)(row < M ? row : 0) * p.lda + u0 * GPU * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int gi=0;gi<GPU;gi++) {
        if constexpr(F==2) {
          cp16(dst+gi*1024+d_w, l_pw + 2*gi*rowN);
          cp16(dst+gi*1024+512+d_w, l_pw + (2*gi+1)*rowN);
        } else {
          cp16(dst+gi*512+d_w,l_pw+(2*gi+(lane>>4))*rowN);
        }
      }
      if (lane < 4/F) {
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) cp16(dst + d_s + gi * 64, l_ps + gi * N);
      }
#pragma unroll
      for (int gi = 0; gi < GPU; gi++)
#pragma unroll
        for (int b = 0; b < TB; b++)
          cp16z(dst + d_x + (gi * TB + b) * 512, l_px[b] + gi * 32, xb_n[b]);
      l_left--;
      l_pw += 2 * GPU * rowN;
      l_ps += GPU * N;
#pragma unroll
      for (int b = 0; b < TB; b++) l_px[b] += GPU * 32;
    }
    cp_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) issue(s);

  float acc[TB][J][4];
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int j = 0; j < J; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[bb][j][v] = 0.f;

  int n = DIV ? GU/(S*WPT) : u1-u0;
#pragma unroll
  for (int outer=0;outer<(GU+S*WPT*ST-1)/(S*WPT*ST);++outer) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      if (n > 0) {
        cp_wait<ST - 2>();
        __syncwarp();
        issue((s + ST - 1) % ST);
        const uint4* stp = wring + s * SW;
        const uint32_t st = ring + s * SW * 16;
#pragma unroll
        for (int gi = 0; gi < GPU; gi++) {
          const uint32_t sv = reinterpret_cast<const uint32_t*>(stp + OFF_S + gi * 4)[gm*2+(band*J)/2];
          uint32_t sd[2*J];
          constexpr uint32_t sel[4] = {0x4040u, 0x4242u, 0x4141u, 0x4343u};
#pragma unroll
          for (int j=0;j<2*J;j++)
            sd[j] = __byte_perm(sv,0,sel[(band*J*2+j)%4])*128u+0x3c003c00u;
          uint32_t xb[TB][4];
#pragma unroll
          for (int bb = 0; bb < TB; bb++)
            ldsm4(st + r_x + (gi * TB + bb) * 512, xb[bb]);
          uint4 wv[2];
#pragma unroll
          for (int i=0;i<2;i++) wv[i]=stp[(gi*2+i)*(64/F)+r_w];
#pragma unroll
          for (int i=0;i<2;i++) {
            const uint32_t wd[4]={wv[i].x,wv[i].y,wv[i].z,wv[i].w};
#pragma unroll
            for(int jj=0;jj<J;jj++) {
              const int j=(band*J+jj)%2;
              const uint32_t qa=wd[2*j],qb=wd[2*j+1];
              const uint32_t a0 = hmul2u(fp8_lo(qa), sd[2 * jj]);
              const uint32_t a2 = hmul2u(fp8_hi<MODE & 1>(qa), sd[2 * jj]);
              const uint32_t a1 = hmul2u(fp8_lo(qb), sd[2 * jj + 1]);
              const uint32_t a3 = hmul2u(fp8_hi<MODE & 1>(qb), sd[2 * jj + 1]);
#pragma unroll
              for (int bb = 0; bb < TB; bb++)
                mma_bf16(acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
            }
          }
        }
        n--;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();

  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 36;
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int jj = 0; jj < J; jj++)
#pragma unroll
      for (int v = 0; v < 4; v++) {
        const int col = 8 * (band*J+jj) + 4*(v>>1) + ls*UG+gm, tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 36 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* tile_base = reinterpret_cast<float*>(smem) + (wt_idx * WPT) * TOK * 36;
  __nv_bfloat16* out_t = p.out + tile * 64;
  int64_t ldo_t = p.ldo;
  {
    const int lc=lane&15;
    if (cs > 0) {
      float* p_dst = p.part + (int64_t)(y * (S - 1) + (cs - 1)) * (TOK * 32);
      for (int row = pw*2+(lane>>4); row < M; row += 2*NF*WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 36 + 2 * lc);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 36 + 2 * lc);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2* dst2 = reinterpret_cast<uint2*>(p_dst + row * 32) + lc;
        const uint32_t sx = __float_as_uint(sum.x), sy = __float_as_uint(sum.y);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                     ::"l"(dst2), "r"(sx), "r"(sy) : "memory");
      }
    } else {
      for (int row = pw*2+(lane>>4); row < M; row += 2*NF*WPT) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 36 + 2 * lc);
#pragma unroll
        for (int w = 1; w < WPT; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 36 + 2 * lc);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; k++) {
            const uint2* src = reinterpret_cast<const uint2*>(
                p.part + (int64_t)(y * (S - 1) + k) * (TOK * 32) + row * 32) + lc;
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; k++) {
          sum.x += __uint_as_float(u[k].x);
          sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              p.part + (int64_t)(y * (S - 1) + k) * (TOK * 32) + row * 32) + lc;
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                       ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        const int dst_col=(lc>>1)*8+part*4+(lc&1)*2;
        const auto val=__floats2bfloat162_rn(sum.x,sum.y);
        *reinterpret_cast<__nv_bfloat162*>(out_t + row * 1792 + dst_col)=val;
        if constexpr (SHARE) {
          unsigned bits;
          static_assert(sizeof(val)==sizeof(bits));
          __builtin_memcpy(&bits,&val,sizeof(bits));
          near::send(mail,seq,(tile-mail.parity*14)*32+(dst_col>>1),row,bits);
        }
      }
    }
  }
}

template<int F,int ST,int MODE,int SUB,bool SHARE>
int run(Params p,int sms,cudaStream_t st, near::Mail mail, bool setup, near::Norm norm, int policy) {
  constexpr int th=32*4*F/(1+SUB);
  constexpr int smem=(th/32)*ST*(128/F+36)*16;
  constexpr int groups=14*(1+SUB);
  auto fn=SUB? near1<SHARE,5120,1792,MODE,F,4,1,ST,1,4>:
               near0<SHARE,5120,1792,MODE,F,4,1,ST,1,4>;
  static const int occ=[&]{
    if (cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return 0;
    int n=0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n,fn,th,smem);
    return n;
  }();
  if (occ<=0 || groups*4>occ*sms) return -3;
  if (setup) return 0;
  if (p.M<1 || p.M>8 || p.part_n<8*1792*3) return -2;
  fn<<<dim3(4,groups),th,smem,st>>>(p,mail);
  if constexpr(SHARE) near::norm(mail,p.out,p.M,norm,st,policy);
  return 0;
}
extern "C" int near_norm(int id,int m,int sms,const __nv_bfloat16* x,
  const uint4* w,const uint8_t* sc,__nv_bfloat16* out,float* part,int n,
  cudaStream_t st,int parity,near::Word* user,near::Word* peer,int setup, int policy,
   const near::BF* qg,const near::BF* kg,near::BF* qo,near::BF* ko,float eps) {
  Params p{x,5120,m,w,sc,5120,1792,out,1792,part,nullptr,nullptr,0,n,nullptr,0,0};
  near::Mail mail{user,peer,parity};
  near::Norm norm{qg,kg,qo,ko,eps};
  if(id==0 && policy==0) {
    if(!setup) near::norm(mail,p.out,p.M,norm,st,0);
    return 0;
  }
  if(policy<1||policy>4)return -1;
  switch(id) {
    case 2104: return run<2,4,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2105: return run<2,5,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2106: return run<2,6,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2107: return run<2,7,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2108: return run<2,8,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2125: return run<2,5,2,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2126: return run<2,6,2,1,1>(p,sms,st,mail,setup,norm,policy);
    case 2127: return run<2,7,2,1,1>(p,sms,st,mail,setup,norm,policy);
    case 4106: return run<4,6,0,1,1>(p,sms,st,mail,setup,norm,policy);
    case 4107: return run<4,7,0,1,1>(p,sms,st,mail,setup,norm,policy);
    default:return -1;
  }
}
} // namespace tp4_near
