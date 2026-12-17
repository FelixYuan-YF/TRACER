// CUDA bindings and layout conversion for the adapted Nunchaku kernel.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include "activation_range.h"
#include "gemm_wxa8.cuh"
using at::Tensor;

#define CUDA_CONTIG(x) TORCH_CHECK((x).is_cuda() && (x).is_contiguous(), #x " must be contiguous CUDA")

// Convert original little-endian row code stream to Nunchaku MMA fragment order.
template<int BITS>
__global__ void prepare_kernel(const uint8_t* input,uint8_t* output,int N,int K) {
    int lane=threadIdx.x%32;
    int frag=blockIdx.x*blockDim.x+threadIdx.x;
    int kt=(K+31)/32;
    int total=((N+127)/128)*kt*8*32;
    if(frag>=total) return;
    int tile=frag/32%8, kk=frag/(32*8)%kt, nb=frag/(32*8*kt);
    uint64_t raw=0;
#pragma unroll
    for(int r=0;r<4;r++) {
        int n=nb*128+tile*16+lane/4+(r/2)*8;
#pragma unroll
        for(int b=0;b<4;b++) {
            int k=kk*32+(lane%4)*4+(r%2)*16+b;
            int code=0;
            if(n<N && k<K) {
                int pos=k*BITS, stride=(K*BITS+7)/8;
                int word=input[n*stride+pos/8];
                if(pos%8+BITS>8) word |= int(input[n*stride+pos/8+1])<<8;
                code=(word>>(pos%8))&((1<<BITS)-1);
            }
            if constexpr(BITS==4) raw |= uint64_t(code)<<((r/2)*32+b*8+(r%2)*4);
            else raw |= uint64_t(code)<<((r*4+b)*BITS);
        }
    }
    uint16_t* out=reinterpret_cast<uint16_t*>(output+frag*(BITS*2));
#pragma unroll
    for(int i=0;i<BITS;i++) out[i]=uint16_t(raw>>(i*16));
}

std::vector<Tensor> prepare(Tensor w,int64_t K,int64_t bits) {
    CUDA_CONTIG(w);
    TORCH_CHECK(bits==3 || bits==4,"W3/W4 required");
    TORCH_CHECK(K>0 && K<=1000000 && w.dim()==2 && w.size(0)>0 && w.scalar_type()==at::kByte && w.size(1)==(K*bits+7)/8,"bad packed weights");
    c10::cuda::CUDAGuard guard(w.device());
    int N=w.size(0), total=((N+127)/128)*((K+31)/32)*8*32;
    auto result=at::empty({int64_t(total*bits*2)},w.options());
    auto stream=at::cuda::getCurrentCUDAStream();
    if(bits==3) prepare_kernel<3><<<(total+255)/256,256,0,stream>>>(w.data_ptr<uint8_t>(),result.data_ptr<uint8_t>(),N,K);
    else prepare_kernel<4><<<(total+255)/256,256,0,stream>>>(w.data_ptr<uint8_t>(),result.data_ptr<uint8_t>(),N,K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {result};
}

template<class T, bool LEGACY>
__global__ void quantize_kernel(const T* x,int8_t* q,float* scales,int K,int group,int ng,float tiny,int qmax) {
    int row=blockIdx.x, g=blockIdx.y;
    float maximum=0;
    for(int k=threadIdx.x;k<group && g*group+k<K;k+=blockDim.x)
        maximum=fmaxf(maximum,fabsf(float(x[row*K+g*group+k])));
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    __shared__ float warpmax[8];
    if(threadIdx.x%32==0) warpmax[threadIdx.x/32]=maximum;
    __syncthreads();
    float scale=warpmax[0];
#pragma unroll
    for(int w=1;w<8;w++) scale=fmaxf(scale,warpmax[w]);
    scale=fmaxf(__fdiv_rn(scale,float(qmax)),tiny);
    if constexpr(LEGACY) scale=float(T(scale));
    if(threadIdx.x==0) scales[g*gridDim.x+row]=scale;
    for(int k=threadIdx.x;k<group && g*group+k<K;k+=blockDim.x) {
        float v=__fdiv_rn(float(x[row*K+g*group+k]),scale);
        if constexpr(LEGACY) v=float(T(v));
        q[row*K+g*group+k]=int8_t(max(-qmax,min(qmax,__float2int_rn(v))));
    }
}

__global__ void pack_act_kernel(const int8_t* q,uint4* out,int M,int K,int BM) {
    int kt=(K+31)/32, mt=BM/16;
    int frag=blockIdx.x*blockDim.x+threadIdx.x;
    if(frag>=((M+BM-1)/BM)*kt*mt*32) return;
    int lane=frag%32, tile=frag/32%mt, kk=frag/(32*mt)%kt, mb=frag/(32*mt*kt);
    uint4 pack=make_uint4(0,0,0,0);
#pragma unroll
    for(int r=0;r<4;r++) {
        int row=mb*BM+tile*16+lane/4+(r%2)*8;
        uint32_t p=0;
#pragma unroll
        for(int b=0;b<4;b++) {
            int col=kk*32+(lane%4)*4+(r/2)*16+b;
            if(row<M && col<K) p|=uint32_t(uint8_t(q[row*K+col]))<<(8*b);
        }
        (&pack.x)[r]=p;
    }
    out[frag]=pack;
}

// Quantize directly into the upstream MMA activation layout. Each aligned
// group owns disjoint packed words, including explicit zero padding for M/K tails.
// No intermediate row-major INT8 activation tensor or second packing launch.
template<class T, bool LEGACY>
__global__ void quantize_packed_kernel(const T* x,uint32_t* out,float* scales,
        int M,int K,int group,int ng,int BM,float tiny,int qmax) {
    const int row=blockIdx.x,g=blockIdx.y,begin=g*group;
    const int valid=min(group,K-begin);
    float maximum=0;
    if(row<M) {
        for(int k=threadIdx.x;k<valid;k+=blockDim.x)
            maximum=fmaxf(maximum,fabsf(float(x[row*K+begin+k])));
    }
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    __shared__ float warpmax[8];
    if(threadIdx.x%32==0) warpmax[threadIdx.x/32]=maximum;
    __syncthreads();
    float scale=warpmax[0];
#pragma unroll
    for(int w=1;w<8;w++) scale=fmaxf(scale,warpmax[w]);
    scale=fmaxf(__fdiv_rn(scale,float(qmax)),tiny);
    if constexpr(LEGACY) scale=float(T(scale));
    if(threadIdx.x==0 && row<M) scales[g*M+row]=scale;
    const int padded=(valid+31)/32*32,kt=(K+31)/32,mt=BM/16;
    for(int offset=threadIdx.x*4;offset<padded;offset+=blockDim.x*4) {
        uint32_t word=0;
#pragma unroll
        for(int b=0;b<4;b++) {
            if(row<M && offset+b<valid) {
                float v=__fdiv_rn(float(x[row*K+begin+offset+b]),scale);
                if constexpr(LEGACY) v=float(T(v));
                int q=max(-qmax,min(qmax,__float2int_rn(v)));
                word |= uint32_t(uint8_t(q))<<(8*b);
            }
        }
        int k=begin+offset;
        int lane=(row%8)*4+(k%16)/4;
        int frag=(((row/BM)*kt+k/32)*mt+(row%BM)/16)*32+lane;
        int reg=(k%32)/16*2+(row%16)/8;
        out[frag*4+reg]=word;
    }
}

// Small scale groups need only one warp. Eight independent row/group jobs
// share a CTA; no cross-warp reduction or shared-memory barrier is required.
template<class T, bool LEGACY>
__global__ void quantize_packed_warp_kernel(const T* x,uint32_t* out,float* scales,
        int M,int K,int group,int ng,int BM,float tiny,int qmax) {
    const int job=blockIdx.x*8+threadIdx.x/32,lane_id=threadIdx.x%32;
    const int row=job/ng,g=job%ng,begin=g*group;
    if(row>=(M+BM-1)/BM*BM) return;
    const int valid=min(group,K-begin);
    float maximum=0;
    if(row<M) {
        for(int k=lane_id;k<valid;k+=32)
            maximum=fmaxf(maximum,fabsf(float(x[row*K+begin+k])));
    }
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    float scale=fmaxf(__fdiv_rn(maximum,float(qmax)),tiny);
    if constexpr(LEGACY) scale=float(T(scale));
    if(lane_id==0 && row<M) scales[g*M+row]=scale;
    const int padded=(valid+31)/32*32,kt=(K+31)/32,mt=BM/16;
    for(int offset=lane_id*4;offset<padded;offset+=128) {
        uint32_t word=0;
#pragma unroll
        for(int b=0;b<4;b++) {
            if(row<M && offset+b<valid) {
                float v=__fdiv_rn(float(x[row*K+begin+offset+b]),scale);
                if constexpr(LEGACY) v=float(T(v));
                word |= uint32_t(uint8_t(max(-qmax,min(qmax,__float2int_rn(v)))))<<(8*b);
            }
        }
        int k=begin+offset;
        int lane=(row%8)*4+(k%16)/4;
        int frag=(((row/BM)*kt+k/32)*mt+(row%BM)/16)*32+lane;
        int reg=(k%32)/16*2+(row%16)/8;
        out[frag*4+reg]=word;
    }
}

// Full-row GPTQ/Turbo inputs: retain each thread's values across the scale
// reduction. Vector loads avoid rereading the activation for quantization.
template<class T,bool LEGACY,int K>
__global__ void quantize_packed_cached_kernel(const T* x,uint32_t* out,float* scales,
        int M,int BM,float tiny,int qmax) {
    constexpr int VALUES=(K+1023)/1024;
    const int row=blockIdx.x;
    float values[VALUES][4];
    float maximum=0;
#pragma unroll
    for(int i=0;i<VALUES;i++) {
        const int col=threadIdx.x*4+i*1024;
        alignas(16) T v[4]={};
        if(row<M && col<K) {
            if constexpr(sizeof(T)==2) *reinterpret_cast<uint2*>(v)=*reinterpret_cast<const uint2*>(x+row*K+col);
            else if constexpr(sizeof(T)==4) *reinterpret_cast<uint4*>(v)=*reinterpret_cast<const uint4*>(x+row*K+col);
            else for(int b=0;b<4;b++) v[b]=x[row*K+col+b];
        }
#pragma unroll
        for(int b=0;b<4;b++) {
            values[i][b]=float(v[b]);
            maximum=fmaxf(maximum,fabsf(values[i][b]));
        }
    }
    for(int d=16;d;d/=2) maximum=fmaxf(maximum,__shfl_xor_sync(0xffffffff,maximum,d));
    __shared__ float warpmax[8];
    if(threadIdx.x%32==0) warpmax[threadIdx.x/32]=maximum;
    __syncthreads();
    float scale=warpmax[0];
#pragma unroll
    for(int w=1;w<8;w++) scale=fmaxf(scale,warpmax[w]);
    scale=fmaxf(__fdiv_rn(scale,float(qmax)),tiny);
    if constexpr(LEGACY) scale=float(T(scale));
    if(threadIdx.x==0 && row<M) scales[row]=scale;
    const int kt=K/32,mt=BM/16;
#pragma unroll
    for(int i=0;i<VALUES;i++) {
        const int col=threadIdx.x*4+i*1024;
        if(col<K) {
            uint32_t word=0;
#pragma unroll
            for(int b=0;b<4;b++) {
                float v=__fdiv_rn(values[i][b],scale);
                if constexpr(LEGACY) v=float(T(v));
                word|=uint32_t(uint8_t(max(-qmax,min(qmax,__float2int_rn(v)))))<<(8*b);
            }
            const int lane=(row%8)*4+(col%16)/4;
            const int frag=(((row/BM)*kt+col/32)*mt+(row%BM)/16)*32+lane;
            const int reg=(col%32)/16*2+(row%16)/8;
            out[frag*4+reg]=word;
        }
    }
}

std::vector<Tensor> quantize_impl(Tensor x,int64_t group,bool legacy,int64_t BM,int64_t activation_bits,bool fused,bool cached=false) {
    const int qmax = activation_qmax(activation_bits);
    CUDA_CONTIG(x);
    TORCH_CHECK(x.dim()==2 && x.size(1)>0,"input must be M,K");
    TORCH_CHECK(group>0 && group<=x.size(1),"invalid activation group");
    TORCH_CHECK(BM==64 || BM==128 || BM==256,"invalid tile");
    c10::cuda::CUDAGuard guard(x.device());
    int M=x.size(0),K=x.size(1),ng=(K+group-1)/group;
    auto scales=at::empty({M,ng},x.options().dtype(at::kFloat));
    int fragments=((M+BM-1)/BM)*((K+31)/32)*(BM/16)*32;
    auto packed=at::empty({int64_t(fragments*16)},x.options().dtype(at::kByte));
    if(!M) return {packed,scales};
    float tiny=legacy ? (x.scalar_type()==at::kHalf?0x1p-14f:0x1p-126f):1e-8f;
    auto stream=at::cuda::getCurrentCUDAStream();
    if(cached && group==K && (K==1536 || K==8960)) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"quantize_cached",[&] {
            auto launch=[&](auto width,auto rounding) {
                quantize_packed_cached_kernel<scalar_t,decltype(rounding)::value,decltype(width)::value><<<(M+BM-1)/BM*BM,256,0,stream>>>(x.data_ptr<scalar_t>(),reinterpret_cast<uint32_t*>(packed.data_ptr<uint8_t>()),scales.data_ptr<float>(),M,BM,tiny,qmax);
            };
            if(K==1536) {
                if(legacy) launch(std::integral_constant<int,1536>{},std::true_type{});
                else launch(std::integral_constant<int,1536>{},std::false_type{});
            } else {
                if(legacy) launch(std::integral_constant<int,8960>{},std::true_type{});
                else launch(std::integral_constant<int,8960>{},std::false_type{});
            }
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {packed,scales};
    }
    if(fused && (group==K || group%32==0)) {
        AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"quantize_packed",[&] {
            if(group<=256) {
                int jobs=((M+BM-1)/BM*BM)*ng;
                if(legacy) quantize_packed_warp_kernel<scalar_t,true><<<(jobs+7)/8,256,0,stream>>>(x.data_ptr<scalar_t>(),reinterpret_cast<uint32_t*>(packed.data_ptr<uint8_t>()),scales.data_ptr<float>(),M,K,group,ng,BM,tiny,qmax);
                else quantize_packed_warp_kernel<scalar_t,false><<<(jobs+7)/8,256,0,stream>>>(x.data_ptr<scalar_t>(),reinterpret_cast<uint32_t*>(packed.data_ptr<uint8_t>()),scales.data_ptr<float>(),M,K,group,ng,BM,tiny,qmax);
            } else if(legacy) quantize_packed_kernel<scalar_t,true><<<dim3((M+BM-1)/BM*BM,ng),256,0,stream>>>(x.data_ptr<scalar_t>(),reinterpret_cast<uint32_t*>(packed.data_ptr<uint8_t>()),scales.data_ptr<float>(),M,K,group,ng,BM,tiny,qmax);
            else quantize_packed_kernel<scalar_t,false><<<dim3((M+BM-1)/BM*BM,ng),256,0,stream>>>(x.data_ptr<scalar_t>(),reinterpret_cast<uint32_t*>(packed.data_ptr<uint8_t>()),scales.data_ptr<float>(),M,K,group,ng,BM,tiny,qmax);
        });
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return {packed,scales};
    }
    auto q=at::empty({M,K},x.options().dtype(at::kChar));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,x.scalar_type(),"quantize",[&] {
        if(legacy) quantize_kernel<scalar_t,true><<<dim3(M,ng),256,0,stream>>>(x.data_ptr<scalar_t>(),q.data_ptr<int8_t>(),scales.data_ptr<float>(),K,group,ng,tiny,qmax);
        else quantize_kernel<scalar_t,false><<<dim3(M,ng),256,0,stream>>>(x.data_ptr<scalar_t>(),q.data_ptr<int8_t>(),scales.data_ptr<float>(),K,group,ng,tiny,qmax);
    });
    pack_act_kernel<<<(fragments+255)/256,256,0,stream>>>(q.data_ptr<int8_t>(),reinterpret_cast<uint4*>(packed.data_ptr<uint8_t>()),M,K,BM);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {packed,scales};
}

std::vector<Tensor> quantize_cached(Tensor x,int64_t group,bool legacy,int64_t BM,int64_t activation_bits) {
    return quantize_impl(x,group,legacy,BM,activation_bits,true,true);
}

std::vector<Tensor> quantize(Tensor x,int64_t group,bool legacy,int64_t BM,int64_t activation_bits) {
    // Measured Ada improvements: wide rows with small M, and K1536 with
    // enough rows to amortize the launch. Keep the original long-row bulk path.
    CUDA_CONTIG(x);
    TORCH_CHECK(x.dim()==2 && x.size(1)>0,"input must be M,K");
    const auto* props=at::cuda::getDeviceProperties(x.get_device());
    const bool cached=props->major==8 && props->minor==9 &&
        ((x.size(1)==1536 && x.size(0)>=256) || (x.size(1)==8960 && x.size(0)<1024));
    return quantize_impl(x,group,legacy,BM,activation_bits,true,cached);
}
// Kept as an explicit diagnostic baseline, never selected by Python inference.
std::vector<Tensor> quantize_unfused(Tensor x,int64_t group,bool legacy,int64_t BM,int64_t activation_bits) {
    return quantize_impl(x,group,legacy,BM,activation_bits,false);
}

template<int BITS,int BM,int NW,int BN,class T,bool GROUPED>
__global__ void gemm_kernel(const uint4* a,const uint8_t* w,const float* as,const float* ws,
        const int8_t* z,const T* bias,T* out,int M,int N,int K,int WG,int AG) {
    tracer::GEMM_WXA8<BITS,BM,NW,BN>::template run<T,GROUPED>(a,w,as,ws,z,bias,out,M,N,K,WG,AG);
}

Tensor gemm_tiled(Tensor a,Tensor w,Tensor as,Tensor ws,Tensor z,c10::optional<Tensor> bias,
            int64_t M,int64_t K,int64_t WG,int64_t AG,int64_t bits,int64_t BM,int64_t dtype,int64_t BN) {
    CUDA_CONTIG(a); CUDA_CONTIG(w); CUDA_CONTIG(as); CUDA_CONTIG(ws); CUDA_CONTIG(z);
    TORCH_CHECK(BN==64 || BN==128,"invalid N tile");
    TORCH_CHECK(ws.dim()==2 && ws.size(0)>0 && M>=0 && K>0 && K<=1000000,"invalid dimensions");
    TORCH_CHECK(WG>0 && AG>0,"groups must be positive");
    int N=ws.size(0),ng=(K+WG-1)/WG;
    TORCH_CHECK(WG>0 && WG<=K && (WG==K || WG%32==0) && (AG==K || AG==WG),"invalid groups");
    TORCH_CHECK((bits==3 || bits==4) && (BM==64 || BM==128 || BM==256),"invalid kernel selection");
    TORCH_CHECK(a.device()==w.device() && a.device()==as.device() && a.device()==ws.device() && a.device()==z.device(),"device mismatch");
    TORCH_CHECK(a.scalar_type()==at::kByte && w.scalar_type()==at::kByte && as.scalar_type()==at::kFloat && ws.scalar_type()==at::kFloat && z.scalar_type()==at::kChar,"dtype mismatch");
    TORCH_CHECK(ws.size(1)==ng && z.sizes()==ws.sizes() && as.dim()==2 && as.size(0)==M && as.size(1)==(K+AG-1)/AG,"scale shape mismatch");
    TORCH_CHECK(a.numel()==((M+BM-1)/BM)*((K+31)/32)*(BM/16)*32*16 && w.numel()==((N+127)/128)*((K+31)/32)*8*32*(bits*2),"packed layout mismatch");
    auto type=static_cast<at::ScalarType>(dtype);
    TORCH_CHECK(type==at::kHalf || type==at::kBFloat16 || type==at::kFloat,"unsupported output");
    if(bias) {CUDA_CONTIG(*bias); TORCH_CHECK(bias->device()==a.device() && bias->scalar_type()==type && bias->numel()==N,"bad bias");}
    c10::cuda::CUDAGuard guard(a.device());
    auto out=at::empty({M,N},a.options().dtype(type));
    if(!M) return out;
    auto stream=at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::kHalf,at::kBFloat16,type,"gemm",[&] {
        auto launch=[&](auto b,auto bm,auto nw,auto bn) {
            auto grouped_launch=[&](auto grouped) {
            gemm_kernel<decltype(b)::value,decltype(bm)::value,decltype(nw)::value,decltype(bn)::value,scalar_t,decltype(grouped)::value><<<dim3((M+BM-1)/BM,(N+BN-1)/BN),decltype(nw)::value*32,0,stream>>>(
                reinterpret_cast<const uint4*>(a.data_ptr<uint8_t>()),w.data_ptr<uint8_t>(),as.data_ptr<float>(),ws.data_ptr<float>(),z.data_ptr<int8_t>(),
                bias?bias->data_ptr<scalar_t>():nullptr,out.data_ptr<scalar_t>(),M,N,K,WG,AG);
            };
            if(WG==K) grouped_launch(std::false_type{});
            else grouped_launch(std::true_type{});
        };
        auto shape_launch=[&](auto b,auto bn) {
            if(BM==64) launch(b,std::integral_constant<int,64>{},std::integral_constant<int,4>{},bn);
            else if(BM==128) launch(b,std::integral_constant<int,128>{},std::integral_constant<int,8>{},bn);
            else launch(b,std::integral_constant<int,256>{},std::integral_constant<int,8>{},bn);
        };
        if(BN==64) {
            if(bits==3) shape_launch(std::integral_constant<int,3>{},std::integral_constant<int,64>{});
            else shape_launch(std::integral_constant<int,4>{},std::integral_constant<int,64>{});
        } else {
            if(bits==3) shape_launch(std::integral_constant<int,3>{},std::integral_constant<int,128>{});
            else shape_launch(std::integral_constant<int,4>{},std::integral_constant<int,128>{});
        }
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

// Preserve the original extension API for diagnostic scripts.
Tensor gemm(Tensor a,Tensor w,Tensor as,Tensor ws,Tensor z,c10::optional<Tensor> bias,
            int64_t M,int64_t K,int64_t WG,int64_t AG,int64_t bits,int64_t BM,int64_t dtype) {
    return gemm_tiled(a,w,as,ws,z,bias,M,K,WG,AG,bits,BM,dtype,128);
}
