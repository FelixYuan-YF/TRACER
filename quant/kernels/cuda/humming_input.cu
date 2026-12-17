// Exact A6/A8 token quantization into Humming's row-major layout.
// GELU optionally executes in registers, retaining the original dtype roundtrip.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "activation_range.h"
#include <cfloat>

template<class T, int K, bool GELU>
__global__ void humming_input_kernel(const T* x, int8_t* q, float* scales, float tiny, int qmax, at::BFloat16* adapter_input=nullptr) {
    constexpr int ITEMS=(K+255)/256;
    float values[ITEMS];
    float maximum=0;
#pragma unroll
    for(int i=0;i<ITEMS;i++) {
        int col=threadIdx.x+i*256;
        float v=col<K ? float(x[blockIdx.x*K+col]) : 0.f;
        if constexpr(GELU) {
            float cube=v*v*v;
            // Same tanh approximation and output rounding as torch GELU.
            v=float(T(0.5f*v*(1.f+tanhf(0.7978845608028654f*(v+0.044715f*cube)))));
        }
        values[i]=v;
        maximum=fmaxf(maximum,fabsf(v));
    }
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    __shared__ float warpmax[8];
    if(threadIdx.x%32==0) warpmax[threadIdx.x/32]=maximum;
    __syncthreads();
    float scale=warpmax[0];
#pragma unroll
    for(int w=1;w<8;w++) scale=fmaxf(scale,warpmax[w]);
    scale=float(T(fmaxf(__fdiv_rn(scale,float(qmax)),tiny)));
    if(threadIdx.x==0) scales[blockIdx.x]=scale;
#pragma unroll
    for(int i=0;i<ITEMS;i++) {
        int col=threadIdx.x+i*256;
        if(col<K) {
            if(adapter_input) adapter_input[blockIdx.x*K+col]=at::BFloat16(values[i]);
            float v=float(T(__fdiv_rn(values[i],scale)));
            q[blockIdx.x*K+col]=int8_t(max(-qmax,min(qmax,__float2int_rn(v))));
        }
    }
}

std::vector<at::Tensor> humming_input(at::Tensor x, bool gelu, int64_t activation_bits) {
    const int qmax = activation_qmax(activation_bits);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==2,"Expected contiguous CUDA matrix");
    TORCH_CHECK(x.scalar_type()==at::kBFloat16 || x.scalar_type()==at::kHalf || x.scalar_type()==at::kFloat,"Expected floating input");
    TORCH_CHECK(x.size(1)==128 || x.size(1)==1024 || x.size(1)==1536 || x.size(1)==3072 || x.size(1)==4096 || x.size(1)==5120 || x.size(1)==8960 || x.size(1)==13824 || x.size(1)==14336,"Unsupported fused input width");
    TORCH_CHECK(!x.requires_grad(),"Inference only");
    c10::cuda::CUDAGuard guard(x.device());
    auto q=at::empty(x.sizes(),x.options().dtype(at::kChar));
    auto s=at::empty({x.size(0),1},x.options().dtype(at::kFloat));
    if(x.size(0)==0) return {q,s};
    auto stream=at::cuda::getCurrentCUDAStream();
#define LAUNCH(K,G) humming_input_kernel<scalar_t,K,G><<<x.size(0),256,0,stream>>>(x.data_ptr<scalar_t>(),q.data_ptr<int8_t>(),s.data_ptr<float>(),tiny,qmax)
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"humming_input",[&] {
        float tiny=x.scalar_type()==at::kHalf ? 6.103515625e-5f : FLT_MIN;
        switch(x.size(1)) {
        case 128: if(gelu) { LAUNCH(128,true); } else { LAUNCH(128,false); } break;
        case 1024: if(gelu) { LAUNCH(1024,true); } else { LAUNCH(1024,false); } break;
        case 1536: if(gelu) { LAUNCH(1536,true); } else { LAUNCH(1536,false); } break;
        case 3072: if(gelu) { LAUNCH(3072,true); } else { LAUNCH(3072,false); } break;
        case 4096: if(gelu) { LAUNCH(4096,true); } else { LAUNCH(4096,false); } break;
        case 5120: if(gelu) { LAUNCH(5120,true); } else { LAUNCH(5120,false); } break;
        case 8960: if(gelu) { LAUNCH(8960,true); } else { LAUNCH(8960,false); } break;
        case 13824: if(gelu) { LAUNCH(13824,true); } else { LAUNCH(13824,false); } break;
        case 14336: if(gelu) { LAUNCH(14336,true); } else { LAUNCH(14336,false); } break;
        }
    });
#undef LAUNCH
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {q,s};
}

// One read of the FP32 modulation input supplies both activation codes/scales and the
// BF16 input that autocast would otherwise materialize independently for K/V.
std::vector<at::Tensor> humming_input_adapter(at::Tensor x, int64_t activation_bits) {
    const int qmax = activation_qmax(activation_bits);
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.dim()==2 && x.scalar_type()==at::kFloat,
                "Expected contiguous CUDA FP32 matrix");
    TORCH_CHECK(x.size(1)==1536 || x.size(1)==3072 || x.size(1)==5120,"Unsupported adapter input width");
    TORCH_CHECK(!x.requires_grad(),"Inference only");
    c10::cuda::CUDAGuard guard(x.device());
    auto q=at::empty(x.sizes(),x.options().dtype(at::kChar));
    auto s=at::empty({x.size(0),1},x.options().dtype(at::kFloat));
    auto a=at::empty(x.sizes(),x.options().dtype(at::kBFloat16));
    if(x.size(0)) {
#define ADAPTER(K) humming_input_kernel<float,K,false><<<x.size(0),256,0,at::cuda::getCurrentCUDAStream()>>>(x.data_ptr<float>(),q.data_ptr<int8_t>(),s.data_ptr<float>(),FLT_MIN,qmax,a.data_ptr<at::BFloat16>())
        switch(x.size(1)) {
            case 1536: ADAPTER(1536); break;
            case 3072: ADAPTER(3072); break;
            case 5120: ADAPTER(5120); break;
        }
#undef ADAPTER
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {q,s,a};
}

// Preserve the original two rounding points: correction * scale in T, then
// output + rounded correction in T. FMA must not combine these operations.
template<class T>
__global__ void adapter_scale_add_kernel(const T* out, const T* correction,
                                        T* result, int64_t count, float scale) {
    int64_t i=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i<count) {
        T rounded=T(float(correction[i])*scale);
        result[i]=T(float(out[i])+float(rounded));
    }
}

at::Tensor humming_adapter_add(at::Tensor out, at::Tensor correction, double scale) {
    TORCH_CHECK(out.is_cuda() && correction.device()==out.device(),"Expected same CUDA device");
    TORCH_CHECK(out.is_contiguous() && correction.is_contiguous() && out.sizes()==correction.sizes(),"Expected matching contiguous tensors");
    TORCH_CHECK(out.scalar_type()==correction.scalar_type() &&
        (out.scalar_type()==at::kBFloat16 || out.scalar_type()==at::kHalf || out.scalar_type()==at::kFloat),"Expected matching floating dtype");
    c10::cuda::CUDAGuard guard(out.device());
    auto result=at::empty_like(out);
    if(out.numel()) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,out.scalar_type(),"humming_adapter_add",[&] {
            adapter_scale_add_kernel<scalar_t><<<(out.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>(
                out.data_ptr<scalar_t>(),correction.data_ptr<scalar_t>(),result.data_ptr<scalar_t>(),out.numel(),float(scale));
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return result;
}
