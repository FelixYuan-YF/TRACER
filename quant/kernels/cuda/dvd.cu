// DVDQuant channel-scale fallback. This file is original CUDA, NOT
// Nunchaku GEMM: scales vary along K and must be applied before reduction.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
using at::Tensor;

template<int BITS>
__global__ void dvd_products(const int8_t* a,const uint8_t* w,const float* as,
        const float* ws,const int8_t* z,float* partial,int M,int N,int K,int T,
        int WG,int TB,int CB,int NT,int NC) {
    int lane=threadIdx.x%32, n=blockIdx.y*8+threadIdx.x/32;
    int start=blockIdx.z*1024, ng=(K+WG-1)/WG, stride=(K*BITS+7)/8;
    float sums[4]={};
    for(int k=start+lane;k<min(K,start+1024);k+=32) {
        int weight=0;
        float scale=0;
        if(n<N) {
            int pos=k*BITS;
            int raw=w[n*stride+pos/8];
            if(pos%8+BITS>8) raw |= int(w[n*stride+pos/8+1])<<8;
            weight=((raw>>(pos%8))&((1<<BITS)-1))-int(z[n*ng+k/WG]);
            scale=ws[n*ng+k/WG];
        }
#pragma unroll
        for(int i=0;i<4;i++) {
            int m=blockIdx.x*4+i;
            if(m<M && n<N) {
                int product=int(a[m*K+k])*weight;
                float s=as[(m/T*NT+(m%T)/TB)*NC+k/CB];
                sums[i] += (float(product)*s)*scale;
            }
        }
    }
#pragma unroll
    for(int i=0;i<4;i++) {
        for(int d=16;d;d/=2) sums[i]+=__shfl_down_sync(0xffffffff,sums[i],d);
        int m=blockIdx.x*4+i;
        if(lane==0 && m<M && n<N) partial[(blockIdx.z*M+m)*N+n]=sums[i];
    }
}

// Tiled channel-scaled integer products: reuse both operands across 16x32
// outputs. Scales still apply to each integer product before FP32 reduction.
// This is SIMT, not an INT8 Tensor Core contraction.
template<int BITS, class Output>
__global__ void dvd_tiled_products(const int8_t* a,const uint8_t* w,const float* as,
        const float* ws,const int8_t* z,const Output* bias,Output* out,int M,int N,int K,int T,
        int WG,int TB,int CB,int NT,int NC) {
    __shared__ int aq[16][32],wq[32][33];
    __shared__ float sa[16][32],sw[32][33];
    int tid=threadIdx.x,m0=blockIdx.x*16,n0=blockIdx.y*32;
    int mi=tid/32,ni=tid%32,ng=(K+WG-1)/WG,stride=(K*BITS+7)/8;
    float s0=0.f,s1=0.f;
    for(int start=0;start<K;start+=32) {
#pragma unroll
        for(int j=0;j<2;j++) {
            int lm=tid/32+j*8,lk=tid%32,m=m0+lm,k=start+lk;
            bool valid=m<M && k<K;
            aq[lm][lk]=valid ? int(a[m*K+k]) : 0;
            sa[lm][lk]=valid ? as[(m/T*NT+(m%T)/TB)*NC+k/CB] : 0.f;
        }
#pragma unroll
        for(int j=0;j<4;j++) {
            int ln=tid/32+j*8,lk=tid%32,n=n0+ln,k=start+lk;
            int weight=0;float scale=0.f;
            if(n<N && k<K) {
                int pos=k*BITS,raw=w[n*stride+pos/8];
                if(pos%8+BITS>8) raw|=int(w[n*stride+pos/8+1])<<8;
                weight=((raw>>(pos%8))&((1<<BITS)-1))-int(z[n*ng+k/WG]);
                scale=ws[n*ng+k/WG];
            }
            wq[lk][ln]=weight;sw[lk][ln]=scale;
        }
        __syncthreads();
#pragma unroll
        for(int k=0;k<32;k++) {
            int weight=wq[k][ni];float scale=sw[k][ni];
            s0+=(float(aq[mi][k]*weight)*sa[mi][k])*scale;
            s1+=(float(aq[mi+8][k]*weight)*sa[mi+8][k])*scale;
        }
        __syncthreads();
    }
    int n=n0+ni,m=m0+mi;
    if(n<N) {
        float b=bias ? float(bias[n]) : 0.f;
        if(m<M) out[m*N+n]=Output(s0+b);
        if(m+8<M) out[(m+8)*N+n]=Output(s1+b);
    }
}

template<class T>
__global__ void dvd_finish(const float* p,const T* bias,T* out,int M,int N,int splits) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=M*N) return;
    float sum=0;
    for(int s=0;s<splits;s++) sum+=p[s*M*N+i];
    out[i]=T(sum+(bias?float(bias[i%N]):0.f));
}

Tensor dvd(Tensor a,Tensor w,Tensor as,Tensor ws,Tensor z,c10::optional<Tensor> bias,
           int64_t WG,int64_t TB,int64_t CB,int64_t bits,int64_t dtype,bool tiled=false) {
    for(const auto& t:{a,w,as,ws,z}) TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.device()==a.device(),"DVD tensors must be contiguous on same GPU");
    TORCH_CHECK(a.dim()==3 && w.dim()==2 && ws.dim()==2 && as.dim()==3,"DVD rank mismatch");
    int B=a.size(0),T=a.size(1),K=a.size(2),N=w.size(0),M=B*T;
    TORCH_CHECK(K>0 && N>0 && WG>0 && WG<=K && TB>0 && CB>0 && (bits==3 || bits==4),"DVD invalid dimensions");
    int ng=(K+WG-1)/WG,NT=(T+TB-1)/TB,NC=(K+CB-1)/CB;
    TORCH_CHECK(a.scalar_type()==at::kChar && w.scalar_type()==at::kByte && as.scalar_type()==at::kFloat && ws.scalar_type()==at::kFloat && z.scalar_type()==at::kChar,"DVD dtype mismatch");
    TORCH_CHECK(w.size(1)==(K*bits+7)/8 && ws.size(0)==N && ws.size(1)==ng && z.sizes()==ws.sizes() && as.size(0)==B && as.size(1)==NT && as.size(2)==NC,"DVD shape mismatch");
    auto type=static_cast<at::ScalarType>(dtype);
    TORCH_CHECK(type==at::kHalf || type==at::kBFloat16,"DVD output must be FP16/BF16");
    if(bias) TORCH_CHECK(bias->is_contiguous() && bias->device()==a.device() && bias->scalar_type()==type && bias->numel()==N,"DVD bias mismatch");
    c10::cuda::CUDAGuard guard(a.device());
    auto out=at::empty({M,N},a.options().dtype(type));
    if(!M) return out;
    if(tiled) {
        auto stream=at::cuda::getCurrentCUDAStream();
#define DVD_TILED(BITS) dvd_tiled_products<BITS,scalar_t><<<dim3((M+15)/16,(N+31)/32),256,0,stream>>>(a.data_ptr<int8_t>(),w.data_ptr<uint8_t>(),as.data_ptr<float>(),ws.data_ptr<float>(),z.data_ptr<int8_t>(),bias?bias->data_ptr<scalar_t>():nullptr,out.data_ptr<scalar_t>(),M,N,K,T,WG,TB,CB,NT,NC)
        AT_DISPATCH_REDUCED_FLOATING_TYPES(type,"dvd_tiled",[&] {
            if(bits==3) { DVD_TILED(3); } else { DVD_TILED(4); }
        });
#undef DVD_TILED
        C10_CUDA_KERNEL_LAUNCH_CHECK();
        return out;
    }
    int splits=(K+1023)/1024;
    auto p=at::empty({splits,M,N},a.options().dtype(at::kFloat));
    auto stream=at::cuda::getCurrentCUDAStream();
    auto launch=[&](auto b) {
        dvd_products<decltype(b)::value><<<dim3((M+3)/4,(N+7)/8,splits),256,0,stream>>>(
            a.data_ptr<int8_t>(),w.data_ptr<uint8_t>(),as.data_ptr<float>(),ws.data_ptr<float>(),z.data_ptr<int8_t>(),p.data_ptr<float>(),M,N,K,T,WG,TB,CB,NT,NC);
    };
    if(bits==3) launch(std::integral_constant<int,3>{});
    else launch(std::integral_constant<int,4>{});
    AT_DISPATCH_REDUCED_FLOATING_TYPES(type,"dvd_finish",[&] {
        dvd_finish<<<(M*N+255)/256,256,0,stream>>>(p.data_ptr<float>(),bias?bias->data_ptr<scalar_t>():nullptr,out.data_ptr<scalar_t>(),M,N,splits);
    });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
