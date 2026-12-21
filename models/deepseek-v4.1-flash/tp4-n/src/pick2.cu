// SPDX-License-Identifier: Apache-2.0
// SM80 exact selection. Within each contiguous warp tile the key at i*32+lane
// stays in the same lane through radix selection and the stable output pass.
#include <cuda_runtime.h>
#include <cstdint>
#include <type_traits>
namespace tp4_select {
using U=unsigned int;
constexpr U all=~0u;
struct Select {
  const U* score;
  const int* length;
  int* output;
  const int* list;
  const int* key_length;
  uint2* tmp;
  int width, stride, out_stride, list_stride, chunks;
};
__device__ __forceinline__ U ranked(U x) {
  // Ascending integer order = descending floating-point key, including signed zeros.
  return (x&0x80000000u) ? x : (x^0x7fffffffu);
}
__device__ __forceinline__ int scan32(int x) {
#pragma unroll
  for(int s=1;s<=16;s*=2) {
    const int v=__shfl_up_sync(all,x,s);
    if((threadIdx.x&31)>=s)x+=v;
  }
  return x;
}
template<int GROUP,bool FINAL>
__device__ __forceinline__ U readkey(const U* vals,const uint2* pairs,int pos,int n,int z) {
  if constexpr(FINAL) return pairs[pos].x;
  if constexpr(GROUP==1) return ranked(vals[pos]);
  if(pos==n-1)return 0;  // Pin the most recent (possibly partial) block.
  const uint4* v=reinterpret_cast<const uint4*>(vals+pos*GROUP);
  const uint4 a=v[0],b=v[1];
  return min(min(min(ranked(a.x),ranked(a.y)),min(ranked(a.z),ranked(a.w))),
             min(min(ranked(b.x),ranked(b.y)),min(ranked(b.z),ranked(b.w))));
}

template<int K,int G,int C,int NT,int REG,int BANKS,int V,bool FINAL>
__device__ __forceinline__ void select_items(Select q) {
  constexpr int WARPS=NT/32;
  constexpr int BINS=2048;
  static_assert(WARPS<=32 && REG<=64 && (C%NT==0));
  const int tid=threadIdx.x, lane=tid&31, warp=tid>>5;
  const int row=blockIdx.y, chunk=blockIdx.x;
  const int z=min(max(0,q.length[row]),q.width);
  const int n=(z+G-1)/G;
  const int low=FINAL?0:chunk*C;
  if constexpr(FINAL){if(n<=C)return;}
  else if(chunk && low>=n)return;
  const bool direct=FINAL || n<=C;
  int count=min(C,n-low);
  if constexpr(FINAL) {
    const int last=(n-1)/C;
    count=last*K+min(K,n-last*C);
  }
  int* __restrict__ dst=q.output+row*q.out_stride;
  uint2* const scratch=q.tmp + row*q.chunks*K;
  const U* __restrict__ vals=q.score+row*q.stride;
  const int* listed=q.list;
  if(listed) {
    listed+=row*q.list_stride;
    const int total=q.key_length[row];
    if(total<=K) {
      for(int i=tid;i<K;i+=NT) dst[i]=(i<total)?i:-1;
      return;
    }
  }
  if(count<=K) {
    if(direct) {
      for(int i=tid;i<K;i+=NT) {
        int chosen=-1;
        if(i<count) {
          if constexpr(FINAL) chosen=(int)scratch[i].y;
          else chosen=listed ? listed[i/8]*8+(i&7) : i;
        }
        dst[i]=chosen;
      }
    } else {
      for(int i=tid;i<count;i+=NT) {
        const int p=low+i;
        scratch[chunk*K+i]=make_uint2(readkey<G,false>(vals,scratch,p,n,z),p);
      }
    }
    return;
  }
  __shared__ int hist[BANKS][BINS];
  __shared__ int sums[32],ties[32];
  __shared__ int digit, quota, finished;
  U keys[REG];
  const int begin=warp*REG*32+lane;
  const int active=count-begin;
#pragma unroll
  for(int i=0;i<REG;i++) {
    const int p=begin+32*i;
    keys[i]=0u;
    if(p<count) keys[i]=readkey<G,FINAL>(vals,scratch,low+p,n,z);
  }
  U mask=0,prefix=0;
  int need=K;
  if(tid<32){sums[tid]=0;ties[tid]=0;}
  for(int j=tid;j<BINS*BANKS;j+=NT) hist[j/BINS][j%BINS]=0;
  __syncthreads();
#pragma unroll
  for(int p=0;p<3;p++) {
    const int shift=(p==0?21:(p==1?10:0));
    const U dm=p==2?1023u:2047u;
    const int bank=warp&(BANKS-1);
#pragma unroll
    for(int i=0;i<REG;++i) {
      const U word=keys[i];
      const U bin=(word>>shift)&dm;
      const bool take=(i*32<active && (word&mask)==prefix);
      if((V&1) && p==0) {
        const U group=__match_any_sync(all, take?bin:~0u);
        if(take && __ffs(group)==lane+1)atomicAdd(&hist[bank][bin],__popc(group));
      } else if(take) atomicAdd(&hist[bank][bin],1);
    }
    __syncthreads();
    // Each thread owns consecutive ascending digits. Scan thread totals
    // within each warp, then prefix the warp totals in warp zero.
    constexpr int PER=BINS/NT;
    int bins[PER],total=0;
#pragma unroll
    for(int i=0;i<PER;i++) {
      const int b=tid*PER+i; int x=0;
#pragma unroll
      for(int h=0;h<BANKS;h++) {
        x+=hist[h][b];
        hist[h][b]=0;
      }
      bins[i]=x;
      total+=x;
    }
    int scan=scan32(total);
    if(lane==31)sums[warp]=scan;
    __syncthreads();
    if(warp==0) {
      int part=sums[lane];sums[lane]=scan32(part)-part;
    }
    __syncthreads();
    int before=scan-total+sums[warp];
#pragma unroll
    for(int i=0;i<PER;i++) {
      if(before<need && need<=before+bins[i]) {
        digit=tid*PER+i;
        quota=need-before;
        finished=(need-before==bins[i]);
      }
      before+=bins[i];
    }
    __syncthreads();
    mask|=dm<<shift;
    prefix|=((U)digit)<<shift;
    need=quota;
    if(finished)break;
  }
  // Stable order includes exact tie breaking by the lower original position.
  // Store bitsets instead of materializing keys or rereading logits.
  using Bits=typename std::conditional<(REG<=32),U,unsigned long long>::type;
  Bits above=0,equal=0;
#pragma unroll
  for(int i=0;i<REG;i++) {
    const U a=keys[i]&mask;
    if(i*32<active && a<prefix)above|=Bits(1)<<i;
    if(i*32<active && a==prefix)equal|=Bits(1)<<i;
  }
  const int num_above=__reduce_add_sync(all,__popcll(above));
  const int num_equal=__reduce_add_sync(all,__popcll(equal));
  if(lane==0){sums[warp]=num_above;ties[warp]=num_equal;}
  __syncthreads();
  if(warp==0) {
    const int a=sums[lane],b=ties[lane];
    sums[lane]=scan32(a)-a;ties[lane]=scan32(b)-b;
  }
  __syncthreads();
  int tied=ties[warp],out=sums[warp]+min(tied,need);
  if(!num_equal && !num_above)return;
  const U lower=(1u<<lane)-1;
#pragma unroll
  for(int i=0;i<REG;i++) {
    const bool tied_here=((equal>>i)&1)!=0;
    const U eq=__ballot_sync(all,tied_here);
    const bool take=(((above>>i)&1)!=0) ||
                    (tied_here && tied+__popc(eq&lower)<need);
    const U emit=__ballot_sync(all,take);
    if(take) {
      const int j=out+__popc(emit&lower),p=begin+32*i;
      if constexpr(FINAL)dst[j]=(int)scratch[p].y;
      else if(direct)dst[j]=listed?listed[p/8]*8+(p&7):p;
      else scratch[chunk*K+j]=make_uint2(keys[i],low+p);
    }
    tied+=__popc(eq);
    out+=__popc(emit);
  }
}


template<int K,int G,int C,int NT,int LARGE,int POLICY,int HIST,bool FINAL>
__global__ void __launch_bounds__(NT) flex(Select q) {
  const int chunk=blockIdx.x;
  const int z=min(max(0,q.length[blockIdx.y]),q.width);
  const int n=(z+G-1)/G;
  if constexpr(FINAL) {
    if(n<=C)return;
  } else if(chunk && chunk*C>=n)return;
  // A partial tail uses only a prefix of the same set of candidates.
  int count=min(C,n-chunk*C);
  if constexpr(FINAL) {
    const int last=(n-1)/C;
    count=last*K+min(K,n-last*C);
  }
  constexpr int L=(POLICY==1?4096:2048);
  if constexpr ((POLICY>0 || FINAL) && LARGE>L) {
    if(count<=L) {
      select_items<K,G,C,NT,L/NT,1,HIST,FINAL>(q);
      return;
    }
  }
  if constexpr((POLICY>=3 || (FINAL && LARGE>=32768)) && LARGE>8192) {
    if(count<=8192) {
      select_items<K,G,C,NT,8192/NT,1,HIST,FINAL>(q);
      return;
    }
  }
  select_items<K,G,C,NT,LARGE/NT,1,HIST,FINAL>(q);
}

template<int K,int G,int C,int NT,int POLICY,int V>
int run(Select q,int m,cudaStream_t st) {
  const int T=(q.width+G-1)/G;
  q.chunks=(T+C-1)/C;
  const int max_reduced=q.chunks*K;
  if(max_reduced>32768 || (q.list && q.chunks!=1))return -1;
  flex<K,G,C,NT,C,POLICY,V,false><<<dim3(q.chunks,m),NT,0,st>>>(q);
  if(q.chunks>1) {
    if(max_reduced<=4096)
      flex<K,G,C,NT,4096,POLICY,V,true><<<dim3(1,m),NT,0,st>>>(q);
    else if(max_reduced<=8192)
      flex<K,G,C,NT,8192,POLICY,V,true><<<dim3(1,m),NT,0,st>>>(q);
    else if(max_reduced<=16384)
      flex<K,G,C,NT,16384,POLICY,V,true><<<dim3(1,m),NT,0,st>>>(q);
    else
      flex<K,G,C,512,32768,POLICY,V,true><<<dim3(1,m),512,0,st>>>(q);
  }
  return 0;
}

inline int launch(int id,Select q,int rows,int group,cudaStream_t st) {
  if(rows<1 || rows>8 || q.width<1 || q.width>1048576 ||
      (group!=1 && group!=8) || (q.list && group!=1))return -2;
  switch(id) {
  case 1:return group==8?run<2048,8,8192,1024,0,0>(q,rows,st):run<512,1,16384,1024,0,0>(q,rows,st);
  case 2:return group==8?run<2048,8,8192,1024,1,0>(q,rows,st):run<512,1,16384,1024,1,0>(q,rows,st);
  case 3:return group==8?run<2048,8,8192,1024,2,0>(q,rows,st):run<512,1,16384,1024,2,0>(q,rows,st);
  case 4:return group==8?run<2048,8,8192,1024,3,0>(q,rows,st):run<512,1,16384,1024,3,0>(q,rows,st);
  case 5:return group==8?run<2048,8,8192,512,0,0>(q,rows,st):run<512,1,16384,512,0,0>(q,rows,st);
  case 6:return group==8?run<2048,8,8192,512,1,0>(q,rows,st):run<512,1,16384,512,1,0>(q,rows,st);
  case 7:return group==8?run<2048,8,8192,512,2,0>(q,rows,st):run<512,1,16384,512,2,0>(q,rows,st);
  case 8:return group==8?run<2048,8,8192,512,3,0>(q,rows,st):run<512,1,16384,512,3,0>(q,rows,st);

  default:return -3;
  }
}
}
extern "C" int launch_select(int id,const tp4_select::Select* q,int rows,int group,cudaStream_t st) {
  return tp4_select::launch(id,*q,rows,group,st);
}
