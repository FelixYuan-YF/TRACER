// DVDQuant preprocessing. Original CUDA, not a Nunchaku derivative.
// Preserve FP32 butterfly stages, ARQ scales and round-to-nearest-even codes.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cfloat>
#include <cmath>
using at::Tensor;

// Each thread block processes whole Hadamard groups within rows.
// Split the tail into smaller groups to avoid padding.
template<class T>
__global__ void dvd_rotate_kernel(const T* x, float* out, int K, int offset,
                                  int count, int size, int64_t total, float norm) {
    __shared__ float shared[256];
    int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;
    int64_t row=i/(count*size);
    int col=offset+i%(count*size);
    float v=i<total ? float(x[row*K+col]) : 0.f;
    for(int d=1;d<size;d*=2) {
        float other;
        if(d<32) other=__shfl_xor_sync(0xffffffff,v,d);
        else {
            shared[threadIdx.x]=v;
            __syncthreads();
            other=shared[threadIdx.x^d];
            __syncthreads();
        }
        v=(threadIdx.x&d) ? other-v : v+other;
    }
    if(i<total) out[row*K+col]=v*norm;
}

Tensor dvd_rotate(Tensor x,int64_t size) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()>=1 && x.size(-1)>0,
                "DVD rotation expects contiguous CUDA input");
    TORCH_CHECK(x.scalar_type()==at::kFloat || x.scalar_type()==at::kHalf || x.scalar_type()==at::kBFloat16,
                "DVD rotation expects FP32/FP16/BF16");
    TORCH_CHECK(size>0 && size<=256 && !(size&(size-1)),"DVD CUDA rotation size must be a power of two <=256");
    c10::cuda::CUDAGuard guard(x.device());
    auto out=at::empty(x.sizes(),x.options().dtype(at::kFloat));
    if(!x.numel()) return out;
    int K=x.size(-1),offset=0;
    auto stream=at::cuda::getCurrentCUDAStream();
    while(offset<K) {
        int width=size;
        while(width>K-offset) width/=2;
        int count=(K-offset)/width;
        int64_t total=x.numel()/K*count*width;
        // PyTorch scalar division computes a reciprocal from the scalar after
        // conversion to FP32, then multiplies; keep that rounding boundary.
        float norm=1.f/float(std::sqrt(double(width)));
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"dvd_rotate",[&] {
            dvd_rotate_kernel<<<(total+255)/256,256,0,stream>>>(x.data_ptr<scalar_t>(),out.data_ptr<float>(),K,offset,count,width,total,norm);
        });
        offset+=count*width;
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Channel mode: coalesced columns, eight token lanes; split long reductions so
// small channel counts still occupy the GPU. Scratch is B*ceil(T/256)*K floats.
__global__ void dvd_channel_max(const float* x,float* partial,int T,int K,int splits) {
    __shared__ float sm[256];
    int col=blockIdx.x*32+threadIdx.x%32;
    int lane=threadIdx.x/32, split=blockIdx.y, batch=blockIdx.z;
    float v=0.f;
    for(int t=split*256+lane;t<min(T,(split+1)*256);t+=8)
        if(col<K) v=fmaxf(v,fabsf(x[(int64_t(batch)*T+t)*K+col]));
    sm[threadIdx.x]=v;
    __syncthreads();
    if(lane==0 && col<K) {
        for(int i=1;i<8;i++) v=fmaxf(v,sm[threadIdx.x+i*32]);
        partial[(int64_t(batch)*splits+split)*K+col]=v;
    }
}
__global__ void dvd_channel_scale(const float* partial,float* scales,int B,int K,int splits,int qmax) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=B*K) return;
    int b=i/K,k=i%K;
    float v=0.f;
    for(int s=0;s<splits;s++) v=fmaxf(v,partial[(int64_t(b)*splits+s)*K+k]);
    scales[i]=fmaxf(v,FLT_MIN)*__fdiv_rn(1.f,float(qmax));
}
__global__ void dvd_channel_codes(const float* x,const float* scales,int8_t* q,int64_t count,int T,int K,int qmax) {
    int64_t i=int64_t(blockIdx.x)*256+threadIdx.x;
    if(i<count) {
        float v=__fdiv_rn(x[i],scales[(i/(int64_t(T)*K))*K+i%K]);
        q[i]=int8_t(max(-qmax-1,min(qmax,__float2int_rn(v))));
    }
}
__global__ void dvd_block_codes(const float* x,float* scales,int8_t* q,int T,int K,int TB,int CB,int NT,int NC,int qmax) {
    __shared__ float sm[256];
    int b=blockIdx.x/(NT*NC),tile=blockIdx.x%(NT*NC),tb=tile/NC,cb=tile%NC;
    float v=0.f;
    for(int i=threadIdx.x;i<TB*CB;i+=256) {
        int t=tb*TB+i/CB,k=cb*CB+i%CB;
        if(t<T && k<K) v=fmaxf(v,fabsf(x[(int64_t(b)*T+t)*K+k]));
    }
    sm[threadIdx.x]=v;
    __syncthreads();
    for(int d=128;d;d/=2) {
        if(threadIdx.x<d) sm[threadIdx.x]=fmaxf(sm[threadIdx.x],sm[threadIdx.x+d]);
        __syncthreads();
    }
    float s=fmaxf(sm[0],FLT_MIN)*__fdiv_rn(1.f,float(qmax));
    if(!threadIdx.x) scales[blockIdx.x]=s;
    for(int i=threadIdx.x;i<TB*CB;i+=256) {
        int t=tb*TB+i/CB,k=cb*CB+i%CB;
        if(t<T && k<K) {
            int64_t index=(int64_t(b)*T+t)*K+k;
            q[index]=int8_t(max(-qmax-1,min(qmax,__float2int_rn(__fdiv_rn(x[index],s)))));
        }
    }
}
std::vector<Tensor> dvd_arq(Tensor x,int64_t bits,int64_t tb,int64_t cb,bool channel) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==3 && x.scalar_type()==at::kFloat,"DVD ARQ expects contiguous FP32 [B,T,K]");
    TORCH_CHECK(bits>=2 && bits<=8 && tb>0 && cb>0 && x.size(2)>0,"DVD ARQ invalid parameters");
    c10::cuda::CUDAGuard guard(x.device());
    int B=x.size(0),T=x.size(1),K=x.size(2),qmax=(1<<(bits-1))-1;
    auto q=at::empty(x.sizes(),x.options().dtype(at::kChar));
    if(!B || !T) return {q,at::empty({B,0,0},x.options())};
    int NT=channel?1:(T+tb-1)/tb,NC=channel?K:(K+cb-1)/cb;
    auto s=at::empty({B,NT,NC},x.options());
    auto stream=at::cuda::getCurrentCUDAStream();
    if(channel) {
        int splits=(T+255)/256;
        auto partial=at::empty({B,splits,K},x.options());
        dvd_channel_max<<<dim3((K+31)/32,splits,B),256,0,stream>>>(x.data_ptr<float>(),partial.data_ptr<float>(),T,K,splits);
        dvd_channel_scale<<<(B*K+255)/256,256,0,stream>>>(partial.data_ptr<float>(),s.data_ptr<float>(),B,K,splits,qmax);
        dvd_channel_codes<<<(x.numel()+255)/256,256,0,stream>>>(x.data_ptr<float>(),s.data_ptr<float>(),q.data_ptr<int8_t>(),x.numel(),T,K,qmax);
    } else {
        dvd_block_codes<<<B*NT*NC,256,0,stream>>>(x.data_ptr<float>(),s.data_ptr<float>(),q.data_ptr<int8_t>(),T,K,tb,cb,NT,NC,qmax);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q,s};
}
