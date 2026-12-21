// SPDX-License-Identifier: Apache-2.0
// SM80 paged MXFP4 index scoring. 32 heads x 128 features, eight keys
// per warp. One block shares decoded queries, then warps proceed independently.
// Keys go straight from memory to registers. No intermediate K tile or block
// rendezvous in the key loop. This path is for verified selection only.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
namespace tp4_warp_mqa {
using U=uint32_t;
constexpr U full=0xffffffffu;

struct Args {
  const uint8_t *q;
  const U *scales;
  const float *weights;
  const uint8_t *cache;
  const int *lens, *table, *candidates;
  float *output;
  int *compact;
  int64_t page_bytes;
  int row_stride,table_stride,list_stride,cap,count,skip,rows;
};

__device__ __forceinline__ U mul(U x,U y) {
  U res;
  asm("fma.rn.bf16x2 %0,%1,%2,%3;" : "=r"(res) : "r"(x),"r"(y),"r"(0x80008000u));
  return res;
}
__device__ __forceinline__ U pair(U b,U scale) {
  // Low byte contains two E2M1 codes. Convert to BF16 in the same
  // order and with the same two round-to-nearest products as the reference.
  U mask=((b&255u)*4097u)&0x000f000fu;
  U raw=(mask*0x1040u)&0x81c081c0u;
  return mul(mul(raw,0x7e807e80u),scale);
}
__device__ __forceinline__ void mma(float (&t)[4],uint4 a,U x,U y) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
       :"+f"(t[0]),"+f"(t[1]),"+f"(t[2]),"+f"(t[3])
       :"r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(x),"r"(y));
}

template<bool FMA>
__device__ __forceinline__ float add_head(float acc,float v,float w) {
  if constexpr(FMA)return __fmaf_rn(fmaxf(v,0.0f),w,acc);
  return __fadd_rn(acc,__fmul_rn(fmaxf(v,0.0f),w));
}

template<int G,int W,int LOAD,int UNROLL,bool MAD,bool REG,int A>
__global__ void __launch_bounds__(32*W) score(Args a,int page_log) {
  const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
  const int h=lane>>2,c=lane&3;
  const int row=blockIdx.y*G;
  const bool compact=a.candidates!=nullptr;
  int len[G];
  int positions=0;
#pragma unroll
  for(int r=0;r<G;++r) {
    len[r]=a.lens[row+r];
    positions=max(positions,len[r]);
  }
  int width=positions;
  if(compact) {
    width=min((positions+7)/8,a.count)*8;
    if(tid==0 && blockIdx.x==0)a.compact[row]=width;
  }
  if(positions<=a.skip || int(blockIdx.x)*W*8*A>=width)return;
  // The first 128 threads produce one row of 32 query heads per pass.
  // Interleaved warp fragments feed the MMA directly, each thread reading
  // one uint4 for every 16x16 (head,feature) tile.
  __shared__ uint4 shared_q[G][8][2][32];

  for(int ix=tid;ix<G*128;ix+=W*32) {
    const int r=ix/128;
    const int xh=(ix/4)%32;
    const int base=(row+r)*32+xh;
    const int group=ix&3;
    const uint4 xvals=reinterpret_cast<const uint4*>(a.q+base*64)[group];
    const U sc=((a.scales[base]>>(group*8))&255u)*0x00800080u;

#pragma unroll
    for(int kk=0; kk<2;++kk) {
      const U x0=kk?xvals.z:xvals.x, x1=kk?xvals.w:xvals.y;
#pragma unroll
      for(int z=0;z<4;z++) {
        uint4& frag=shared_q[r][group*2+kk][xh/16][(xh%8)*4+z];
        U *p=reinterpret_cast<U*>(&frag)+(xh/8)%2;
        p[0]=pair(x0>>(8*z),sc);
        p[2]=pair(x1>>(8*z),sc);
      }
    }
  }
  __syncthreads();
  float w[G][4];
  uint4 qr[REG?G:1][REG?8:1][2];
#pragma unroll
  for(int r=0;r<G;++r) {
#pragma unroll
    for(int j=0;j<4;j++) w[r][j]=a.weights[(row+r)*32+h+j*8];
    if constexpr(REG) {
#pragma unroll
      for(int t=0;t<8;++t)
#pragma unroll
        for(int b=0;b<2;++b)qr[r][t][b]=shared_q[r][t][b][lane];
    }
  }
  const int bs=1<<page_log;
  const int* pages=a.table+(int64_t)row*a.table_stride;
  // Reuse each Q fragment across A successive octets of keys. A=1 also
  // tests full register pinning for groups of two decode positions.
  for(int k0=(blockIdx.x*W+warp)*8*A; k0<width; k0+=gridDim.x*W*8*A) {
    int pos[A];
    bool legal[A];
    const uint8_t* vals[A];
    U sf[A];
    uint4 raw[A];
#pragma unroll
    for(int i=0;i<A;++i) {
      const int dst=k0+8*i;
      pos[i]=dst;
      if(compact && dst<width) pos[i]=a.candidates[(int64_t)row*a.list_stride+dst/8]*8;
      legal[i]=dst<width && pos[i]>=0 && pos[i]<positions;
      sf[i]=0u;
      vals[i]=nullptr;
      raw[i]=make_uint4(0,0,0,0);
      if(legal[i]) {
        const int page=pages[pos[i]>>page_log];
        const uint8_t* data=a.cache+page*a.page_bytes;
        const int slot=(pos[i]&(bs-1))+h;
        vals[i]=data+slot*64;
        sf[i]=reinterpret_cast<const U*>(data+bs*64)[slot];
        if constexpr(LOAD==0) {
          if ((a.page_bytes&15)==0)
            raw[i]=reinterpret_cast<const uint4*>(vals[i])[c];
          else {
            const U* p=reinterpret_cast<const U*>(vals[i])+4*c;
            raw[i]=make_uint4(p[0],p[1],p[2],p[3]);
          }
        }
      }
    }
    float sum[A][G][2][4]={};
#pragma unroll UNROLL
    for(int t=0;t<4;++t) {
      U u[A][4],sc[A];
#pragma unroll
      for(int i=0;i<A;++i) {
        sc[i]=((sf[i]>>(8*t))&255u)*0x00800080u;
#pragma unroll
        for(int j=0;j<4;++j) {
          if constexpr(LOAD==0) {
            U v=(&raw[i].x)[j];
            u[i][j]=__shfl_sync(full,v,t,4)>>(8*c);
          } else if constexpr(LOAD==1) {
            u[i][j]=legal[i]?vals[i][16*t+4*j+c]:0;
          } else {
            u[i][j]=legal[i]?reinterpret_cast<const U*>(vals[i])[4*t+j]>>(8*c):0;
          }
        }
      }
#pragma unroll
      for(int kk=0;kk<2;++kk) {
        U x[A],y[A];
#pragma unroll
        for (int i=0;i<A;++i) {
          x[i]=pair(u[i][kk*2],sc[i]);
          y[i]=pair(u[i][kk*2+1],sc[i]);
        }
#pragma unroll
        for(int r=0;r<G;++r) {
#pragma unroll
          for(int p=0;p<2;++p) {
            uint4 frag;
            if constexpr(REG)frag=qr[r][t*2+kk][p];
            else frag=shared_q[r][t*2+kk][p][lane];
#pragma unroll
            for(int i=0;i<A;++i)mma(sum[i][r][p],frag,x[i],y[i]);
          }
        }
      }
    }
#pragma unroll
    for(int i=0;i<A;++i) {
      const int dst=k0+8*i;
#pragma unroll
      for(int r=0;r<G;++r) {
#pragma unroll
        for(int j=0;j<2;++j) {
          float y=0.f;
#pragma unroll
          for(int p=0;p<4;++p)y=add_head<MAD>(y,sum[i][r][p/2][(p%2)*2+j],w[r][p]);
#pragma unroll
          for(int s=4;s<=16;s*=2)y=__fadd_rn(y,__shfl_xor_sync(full,y,s));
          const int z=2*c+j;
          if(lane<4 && (compact?dst+z<width:dst+z<len[r]))
            a.output[(int64_t)(row+r)*a.row_stride+dst+z]=
               compact&&(!legal[i]||pos[i]+z>=positions)?-CUDART_INF_F:y;
        }
      }
    }
  }
}
template<int G,int W,int LOAD,int UNROLL,int MAD,int REG,int A>
static int run(const Args& a,int log,int splits,cudaStream_t s) {
  if(a.rows%G || (G>1 && a.candidates))return -3;
  score<G,W,LOAD,UNROLL,MAD,REG,A><<<dim3(splits,a.rows/G),W*32,0,s>>>(a,log);
  return 0;
}
}
extern "C" int launch_mqa(int id,const tp4_warp_mqa::Args* p,int log,int splits,cudaStream_t s) {
  using namespace tp4_warp_mqa;
  if((log!=6&&log!=7)||!p||splits<=0||p->rows<1||p->rows>8||
     p->page_bytes%(int)sizeof(uint32_t)||p->page_bytes<(68<<log)||
     ((uintptr_t)p->q&15)||((uintptr_t)p->cache&15)||((uintptr_t)p->scales&3))return -2;
  switch(id) {
    case 212:return run<1,8,0,4,1,0,4>(*p,log,splits,s);
    case 229:return run<2,8,0,4,1,0,2>(*p,log,splits,s);
    case 230:return run<2,8,0,4,1,0,3>(*p,log,splits,s);
    case 243:return run<4,8,0,4,1,0,2>(*p,log,splits,s);
    case 301:return run<3,4,0,4,1,0,1>(*p,log,splits,s);
    case 302:return run<3,4,0,4,1,0,2>(*p,log,splits,s);
    case 303:return run<3,4,0,4,1,0,3>(*p,log,splits,s);
    case 304:return run<3,4,0,1,1,0,1>(*p,log,splits,s);
    case 305:return run<3,4,0,1,1,0,2>(*p,log,splits,s);
    case 306:return run<3,4,0,1,1,0,3>(*p,log,splits,s);
    case 307:return run<3,4,2,4,1,0,1>(*p,log,splits,s);
    case 308:return run<3,4,2,4,1,0,2>(*p,log,splits,s);
    case 309:return run<3,4,2,4,1,0,3>(*p,log,splits,s);
    case 310:return run<3,8,0,4,1,0,1>(*p,log,splits,s);
    case 311:return run<3,8,0,4,1,0,2>(*p,log,splits,s);
    case 312:return run<3,8,0,4,1,0,3>(*p,log,splits,s);
    case 313:return run<3,8,0,1,1,0,1>(*p,log,splits,s);
    case 314:return run<3,8,0,1,1,0,2>(*p,log,splits,s);
    case 315:return run<3,8,0,1,1,0,3>(*p,log,splits,s);
    case 316:return run<3,8,2,4,1,0,1>(*p,log,splits,s);
    case 317:return run<3,8,2,4,1,0,2>(*p,log,splits,s);
    case 318:return run<3,8,2,4,1,0,3>(*p,log,splits,s);
    case 319:return run<4,4,0,4,1,0,1>(*p,log,splits,s);
    case 320:return run<4,4,0,4,1,0,2>(*p,log,splits,s);
    case 321:return run<4,4,0,4,1,0,3>(*p,log,splits,s);
    case 322:return run<4,4,0,1,1,0,1>(*p,log,splits,s);
    case 323:return run<4,4,0,1,1,0,2>(*p,log,splits,s);
    case 324:return run<4,4,0,1,1,0,3>(*p,log,splits,s);
    case 325:return run<4,4,2,4,1,0,1>(*p,log,splits,s);
    case 326:return run<4,4,2,4,1,0,2>(*p,log,splits,s);
    case 327:return run<4,4,2,4,1,0,3>(*p,log,splits,s);
    case 328:return run<4,8,0,4,1,0,1>(*p,log,splits,s);
    case 329:return run<4,8,0,4,1,0,2>(*p,log,splits,s);
    case 330:return run<4,8,0,4,1,0,3>(*p,log,splits,s);
    case 331:return run<4,8,0,1,1,0,1>(*p,log,splits,s);
    case 332:return run<4,8,0,1,1,0,2>(*p,log,splits,s);
    case 333:return run<4,8,0,1,1,0,3>(*p,log,splits,s);
    case 334:return run<4,8,2,4,1,0,1>(*p,log,splits,s);
    case 335:return run<4,8,2,4,1,0,2>(*p,log,splits,s);
    case 336:return run<4,8,2,4,1,0,3>(*p,log,splits,s);
    case 337:return run<5,4,0,4,1,0,1>(*p,log,splits,s);
    case 338:return run<5,4,0,4,1,0,2>(*p,log,splits,s);
    case 339:return run<5,4,0,4,1,0,3>(*p,log,splits,s);
    case 340:return run<5,4,0,1,1,0,1>(*p,log,splits,s);
    case 341:return run<5,4,0,1,1,0,2>(*p,log,splits,s);
    case 342:return run<5,4,0,1,1,0,3>(*p,log,splits,s);
    case 343:return run<5,4,2,4,1,0,1>(*p,log,splits,s);
    case 344:return run<5,4,2,4,1,0,2>(*p,log,splits,s);
    case 345:return run<5,4,2,4,1,0,3>(*p,log,splits,s);
    case 346:return run<5,8,0,4,1,0,1>(*p,log,splits,s);
    case 347:return run<5,8,0,4,1,0,2>(*p,log,splits,s);
    case 348:return run<5,8,0,4,1,0,3>(*p,log,splits,s);
    case 349:return run<5,8,0,1,1,0,1>(*p,log,splits,s);
    case 350:return run<5,8,0,1,1,0,2>(*p,log,splits,s);
    case 351:return run<5,8,0,1,1,0,3>(*p,log,splits,s);
    case 352:return run<5,8,2,4,1,0,1>(*p,log,splits,s);
    case 353:return run<5,8,2,4,1,0,2>(*p,log,splits,s);
    case 354:return run<5,8,2,4,1,0,3>(*p,log,splits,s);
    case 355:return run<6,4,0,4,1,0,1>(*p,log,splits,s);
    case 356:return run<6,4,0,4,1,0,2>(*p,log,splits,s);
    case 357:return run<6,4,0,4,1,0,3>(*p,log,splits,s);
    case 358:return run<6,4,0,1,1,0,1>(*p,log,splits,s);
    case 359:return run<6,4,0,1,1,0,2>(*p,log,splits,s);
    case 360:return run<6,4,0,1,1,0,3>(*p,log,splits,s);
    case 361:return run<6,4,2,4,1,0,1>(*p,log,splits,s);
    case 362:return run<6,4,2,4,1,0,2>(*p,log,splits,s);
    case 363:return run<6,4,2,4,1,0,3>(*p,log,splits,s);
    case 364:return run<6,8,0,4,1,0,1>(*p,log,splits,s);
    case 365:return run<6,8,0,4,1,0,2>(*p,log,splits,s);
    case 366:return run<6,8,0,4,1,0,3>(*p,log,splits,s);
    case 367:return run<6,8,0,1,1,0,1>(*p,log,splits,s);
    case 368:return run<6,8,0,1,1,0,2>(*p,log,splits,s);
    case 369:return run<6,8,0,1,1,0,3>(*p,log,splits,s);
    case 370:return run<6,8,2,4,1,0,1>(*p,log,splits,s);
    case 371:return run<6,8,2,4,1,0,2>(*p,log,splits,s);
    case 372:return run<6,8,2,4,1,0,3>(*p,log,splits,s);
    default:return -1;
  }
}
