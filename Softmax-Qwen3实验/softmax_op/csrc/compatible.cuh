// FP32 arithmetic layout compatible with the project's PyTorch 2.6 reference.
// Source reference: pytorch/pytorch v2.6.0 SoftMax.cu / PersistentSoftmax.cuh.
// No materialized FP32 input/output tensors are required.
template <typename T, bool Fused>
struct CompatibleInput {
  const T* scores; const T* mask;
  int cols, heads, queries;
  int64_t sb, sh, sq, sk;
  float scale;
  bool vector_layout = false;
  __device__ __forceinline__ float get(int64_t row, int col) const {
    if constexpr (!Fused) return to_float(scores[row * cols + col]);
    else {
      const int64_t hb = row / queries;
      const int64_t mi = hb / heads * sb + hb % heads * sh + row % queries * sq + col * sk;
      return fused_value(scores, mask, row * cols + col, mi, scale);
    }
  }
};
template <typename T, bool Fused, int Items>
__global__ void compatible_warp_kernel(CompatibleInput<T,Fused> in, T* out, int64_t rows) {
  int lane=threadIdx.x&31;
  int64_t row=int64_t(blockIdx.x)*(blockDim.x/32)+threadIdx.x/32;
  if(row>=rows) return;
  float v[Items], m=-CUDART_INF_F;
#pragma unroll
  for(int i=0;i<Items;++i) { int c=lane+32*i; v[i]=c<in.cols?in.get(row,c):-CUDART_INF_F; m=max_with_nan(m,v[i]); }
#pragma unroll
  for(int o=16;o>0;o>>=1) m=max_with_nan(m,__shfl_xor_sync(0xffffffffu,m,o));
  float s=0;
#pragma unroll
  for(int i=0;i<Items;++i) { v[i]=expf(v[i]-m); s+=v[i]; }
#pragma unroll
  for(int o=16;o>0;o>>=1) s+=__shfl_xor_sync(0xffffffffu,s,o);
#pragma unroll
  for(int i=0;i<Items;++i) { int c=lane+32*i; if(c<in.cols) out[row*in.cols+c]=from_float<T>(v[i]/s); }
}
template <bool Max>
__device__ __forceinline__ float compatible_reduce(float x,float* shared) {
  int lane=threadIdx.x&31,warp=threadIdx.x/32;
  __syncthreads();
#pragma unroll
  for(int o=16;o>0;o>>=1) { float b=__shfl_down_sync(0xffffffffu,x,o); x=Max?max_with_nan(x,b):x+b; }
  if(lane==0) shared[warp]=x;
  __syncthreads();
  x=threadIdx.x<blockDim.x/32?shared[lane]:(Max?-CUDART_INF_F:0.f);
  if(warp==0) {
#pragma unroll
    for(int o=16;o>0;o>>=1) { float b=__shfl_down_sync(0xffffffffu,x,o); x=Max?max_with_nan(x,b):x+b; }
  }
  if(threadIdx.x==0) shared[0]=x;
  __syncthreads(); return shared[0];
}
template <bool Max,typename T,bool Fused>
__device__ __forceinline__ float compatible_thread_reduce(CompatibleInput<T,Fused> in,int64_t row,float m) {
  float x=Max?-CUDART_INF_F:0.f;
  // BF16 reference first casts to a fresh contiguous FP32 allocation.
  if(in.vector_layout) {
    for(int v=threadIdx.x;v*4<in.cols;v+=blockDim.x) {
#pragma unroll
      for(int j=0;j<4;++j) { float a=in.get(row,v*4+j); x=Max?max_with_nan(x,a):x+expf(a-m); }
    }
    return x;
  }
  int shift=(row*in.cols)%4,origin=0,size=in.cols;
  if(shift) {
    int c=threadIdx.x-shift;
    if(c>=0 && c<size) { float a=in.get(row,c); x=Max?max_with_nan(x,a):x+expf(a-m); }
    origin=blockDim.x-shift; size-=origin;
  }
  int tail=size%(4*blockDim.x);
  for(int v=threadIdx.x;v*4<size-tail;v+=blockDim.x) {
#pragma unroll
    for(int j=0;j<4;++j) { float a=in.get(row,origin+v*4+j); x=Max?max_with_nan(x,a):x+expf(a-m); }
  }
  for(int c=size-tail+threadIdx.x;c<size;c+=blockDim.x) { float a=in.get(row,origin+c); x=Max?max_with_nan(x,a):x+expf(a-m); }
  return x;
}
template <typename T,bool Fused>
__global__ void compatible_block_kernel(CompatibleInput<T,Fused> in,T* out) {
  __shared__ float shared[32]; int64_t row=blockIdx.x;
  float m=compatible_reduce<true>(compatible_thread_reduce<true>(in,row,0),shared);
  float s=compatible_reduce<false>(compatible_thread_reduce<false>(in,row,m),shared);
  for(int c=threadIdx.x;c<in.cols;c+=blockDim.x) out[row*in.cols+c]=from_float<T>(expf(in.get(row,c)-m)/s);
}
template <typename T,bool Fused>
cudaError_t launch_compatible(CompatibleInput<T,Fused> in,T* out,int64_t rows,cudaStream_t stream) {
  if(in.cols<=1024) {
    unsigned blocks=(rows+3)/4;
    if(in.cols<=32) compatible_warp_kernel<T,Fused,1><<<blocks,128,0,stream>>>(in,out,rows);
    else if(in.cols<=64) compatible_warp_kernel<T,Fused,2><<<blocks,128,0,stream>>>(in,out,rows);
    else if(in.cols<=128) compatible_warp_kernel<T,Fused,4><<<blocks,128,0,stream>>>(in,out,rows);
    else if(in.cols<=256) compatible_warp_kernel<T,Fused,8><<<blocks,128,0,stream>>>(in,out,rows);
    else if(in.cols<=512) compatible_warp_kernel<T,Fused,16><<<blocks,128,0,stream>>>(in,out,rows);
    else compatible_warp_kernel<T,Fused,32><<<blocks,128,0,stream>>>(in,out,rows);
  } else {
    int device=0, shared_bytes=0;
    cudaError_t e=cudaGetDevice(&device);
    if(e!=cudaSuccess) return e;
    e=cudaDeviceGetAttribute(&shared_bytes,cudaDevAttrMaxSharedMemoryPerBlock,device);
    if(e!=cudaSuccess) return e;
    in.vector_layout=(in.cols%4==0 && in.cols*int(sizeof(float))+128<shared_bytes);
    compatible_block_kernel<T,Fused><<<unsigned(rows),1024,0,stream>>>(in,out);
  }
  return cudaGetLastError();
}
