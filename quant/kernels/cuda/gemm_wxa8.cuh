// Copyright 2024 MIT HAN Lab. Licensed under Apache-2.0 (upstream/LICENCE.txt).
// MODIFIED: adapted from Nunchaku 302e0e97024ebd68688fe890e5df83731edf7b54.
// mma() and compute() below are verbatim upstream GEMM_W8A8 methods.
// The two-stage register pipeline below directly adapts gemm_w8a8_block().
// New: low-bit fragment loads, FP32 group scales, tail handling and output epilogue.
#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cstdint>

namespace tracer {
template<int BITS, int BLOCK_M = 256, int NUM_WARPS = 8, int BLOCK_N = 128>
struct GEMM_WXA8 {
    static constexpr int WARP_SIZE=32, WARP_K=32;
    static constexpr int WARP_M=BLOCK_M/NUM_WARPS;
    static constexpr int WARP_M_TILES=WARP_M/16, WARP_N_TILES=BLOCK_N/16;
    using packed_act_t=uint4;
    using packed_wgt_t=uint4;
    struct alignas(32) packed_psum_t { int data[8]; };
    using act_warp=std::array<packed_act_t,WARP_M_TILES>;
    using wgt_warp=std::array<packed_wgt_t,WARP_N_TILES>;
    using zero_warp=std::array<uint2,WARP_N_TILES>;
    using psum_warp=std::array<packed_psum_t,WARP_M_TILES*WARP_N_TILES>;
    __device__ __forceinline__ static packed_psum_t mma(packed_act_t act, packed_wgt_t wgt, packed_psum_t psum) {
        // packed_psum_t psum;
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,  %1,  %2,  %3},"
                     "{%4,  %5,  %6,  %7},"
                     "{%8,  %9},"
                     "{%10,  %11,  %12,  %13};\n"
                     : "=r"(psum.data[0]), "=r"(psum.data[1]), "=r"(psum.data[2]), "=r"(psum.data[3])
                     : "r"(act.x),
                       "r"(act.y),
                       "r"(act.z),
                       "r"(act.w),
                       "r"(wgt.x),
                       "r"(wgt.y),
                       // "r"(0), "r"(0), "r"(0), "r"(0)
                       "r"(psum.data[0]),
                       "r"(psum.data[1]),
                       "r"(psum.data[2]),
                       "r"(psum.data[3]));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                     "{%0,  %1,  %2,  %3},"
                     "{%4,  %5,  %6,  %7},"
                     "{%8,  %9},"
                     "{%10,  %11,  %12,  %13};\n"
                     : "=r"(psum.data[4]), "=r"(psum.data[5]), "=r"(psum.data[6]), "=r"(psum.data[7])
                     : "r"(act.x),
                       "r"(act.y),
                       "r"(act.z),
                       "r"(act.w),
                       "r"(wgt.z),
                       "r"(wgt.w),
                       // "r"(0), "r"(0), "r"(0), "r"(0)
                       "r"(psum.data[4]),
                       "r"(psum.data[5]),
                       "r"(psum.data[6]),
                       "r"(psum.data[7]));
        return psum;
    }

    __device__ __forceinline__ static void compute(act_warp A, wgt_warp W, psum_warp &psum) {
        const int laneId = threadIdx.x % WARP_SIZE;
        const int warpId = threadIdx.x / WARP_SIZE;

#pragma unroll
        for (int j = 0; j < WARP_N_TILES; j++) {
#pragma unroll
            for (int i = 0; i < WARP_M_TILES; i++) {
                psum[i * WARP_N_TILES + j] = mma(A[i], W[j], psum[i * WARP_N_TILES + j]);
            }
        }
    }


    // Codes and affine zeros are each <= 15. Biasing every byte by 128
    // prevents inter-byte borrow, so one scalar subtract implements four exact
    // signed INT8 differences. XOR removes the bias in two's-complement form.
    __device__ __forceinline__ static uint32_t subtract_zero(uint32_t codes,uint32_t zero) {
        return ((codes | 0x80808080u) - zero) ^ 0x80808080u;
    }

    // Upstream load_act layout: [bm, k32, warp, m16, lane] uint4.
    __device__ __forceinline__ static void load_act(const uint4* act, int k, act_warp& a, bool pred) {
        int lane=threadIdx.x%32, warp=threadIdx.x/32;
#pragma unroll
        for(int i=0;i<WARP_M_TILES;i++)
            a[i]=pred ? act[((k*NUM_WARPS+warp)*WARP_M_TILES+i)*32+lane] : make_uint4(0,0,0,0);
    }
    // Upstream weight fragment ordering, compressed to BITS*2 bytes per uint4.
    // Zero subtraction occurs in registers; global memory never holds float weights.
    __device__ __forceinline__ static void load_wgt(const uint8_t* w, const zero_warp& zeros,
            int k, wgt_warp& out, bool pred) {
        int lane=threadIdx.x%32;
#pragma unroll
        for(int j=0;j<WARP_N_TILES;j++) {
            if constexpr(BITS==4) {
                const uint2* p=reinterpret_cast<const uint2*>(w+((k*8+j+(blockIdx.y%(128/BLOCK_N))*WARP_N_TILES)*32+lane)*8);
                uint2 raw=pred ? *p : make_uint2(0,0);
                uint32_t z0=pred?zeros[j].x:0;
                uint32_t z1=pred?zeros[j].y:0;
                out[j]=make_uint4(subtract_zero(raw.x&0x0f0f0f0fu,z0),
                    subtract_zero((raw.x>>4)&0x0f0f0f0fu,z0),
                    subtract_zero(raw.y&0x0f0f0f0fu,z1),
                    subtract_zero((raw.y>>4)&0x0f0f0f0fu,z1));
            } else {
            uint64_t raw=0;
            if(pred) {
                const uint16_t* p=reinterpret_cast<const uint16_t*>(w+((k*8+j+(blockIdx.y%(128/BLOCK_N))*WARP_N_TILES)*32+lane)*(BITS*2));
#pragma unroll
                for(int t=0;t<BITS;t++) raw |= uint64_t(p[t])<<(t*16);
            }
            uint4 v=make_uint4(0,0,0,0);
            uint32_t z0=pred?zeros[j].x:0;
            uint32_t z1=pred?zeros[j].y:0;
#pragma unroll
            for(int r=0;r<4;r++) {
                // Four 3-bit codes occupy 12 bits. Spread them into bytes,
                // then subtract four zero points together, not sixteen scalar
                // 64-bit shift/subtract/sign-conversion sequences per fragment.
                uint32_t bits12=uint32_t(raw>>(r*12));
                uint32_t codes=(bits12&7u) | ((bits12&0x38u)<<5)
                    | ((bits12&0x1c0u)<<10) | ((bits12&0xe00u)<<15);
                (&v.x)[r]=subtract_zero(codes,r<2?z0:z1);
            }
            out[j]=v;
            }
        }
    }
    __device__ __forceinline__ static void load_wgt_grouped(const uint8_t* w, const int8_t* zeros,
            int k, int K, int N, int ng, int group, wgt_warp& out, bool pred) {
        int lane=threadIdx.x%32;
#pragma unroll
        for(int j=0;j<WARP_N_TILES;j++) {
            if constexpr(BITS==4) {
                const uint2* p=reinterpret_cast<const uint2*>(w+((k*8+j+(blockIdx.y%(128/BLOCK_N))*WARP_N_TILES)*32+lane)*8);
                uint2 raw=pred ? *p : make_uint2(0,0);
                int n=blockIdx.y*BLOCK_N+j*16+lane/4;
                uint32_t z0=(pred && n<N)?uint32_t(zeros[group*N+n])*0x01010101u:0;
                uint32_t z1=(pred && n+8<N)?uint32_t(zeros[group*N+n+8])*0x01010101u:0;
                out[j]=make_uint4(subtract_zero(raw.x&0x0f0f0f0fu,z0),
                    subtract_zero((raw.x>>4)&0x0f0f0f0fu,z0),
                    subtract_zero(raw.y&0x0f0f0f0fu,z1),
                    subtract_zero((raw.y>>4)&0x0f0f0f0fu,z1));
            } else {
            uint64_t raw=0;
            if(pred) {
                const uint16_t* p=reinterpret_cast<const uint16_t*>(w+((k*8+j+(blockIdx.y%(128/BLOCK_N))*WARP_N_TILES)*32+lane)*(BITS*2));
#pragma unroll
                for(int t=0;t<BITS;t++) raw |= uint64_t(p[t])<<(t*16);
            }
            uint4 v=make_uint4(0,0,0,0);
            int n=blockIdx.y*BLOCK_N+j*16+lane/4;
            uint32_t z0=(pred && n<N)?uint32_t(zeros[group*N+n])*0x01010101u:0;
            uint32_t z1=(pred && n+8<N)?uint32_t(zeros[group*N+n+8])*0x01010101u:0;
#pragma unroll
            for(int r=0;r<4;r++) {
                // Four 3-bit codes occupy 12 bits. Spread them into bytes,
                // then subtract four zero points together, not sixteen scalar
                // 64-bit shift/subtract/sign-conversion sequences per fragment.
                uint32_t bits12=uint32_t(raw>>(r*12));
                uint32_t codes=(bits12&7u) | ((bits12&0x38u)<<5)
                    | ((bits12&0x1c0u)<<10) | ((bits12&0xe00u)<<15);
                (&v.x)[r]=subtract_zero(codes,r<2?z0:z1);
            }
            out[j]=v;
            }
        }
    }
    template<class Output, bool GROUPED>
    __device__ static void run(const uint4* act, const uint8_t* wgt,
            const float* ascales, const float* wscales, const int8_t* zeros,
            const Output* bias, Output* output, int M, int N, int K, int WG, int AG) {
        constexpr int NUM_STAGES=2;
#if __CUDA_ARCH__ == 890
        // Large grouped tiles regress from the extra live zero registers.
        constexpr bool CACHE_ZEROS=!GROUPED || BLOCK_M<256;
#else
        constexpr bool CACHE_ZEROS=false;
#endif
        const int laneId=threadIdx.x%WARP_SIZE, warpId=threadIdx.x/WARP_SIZE;
        const int kt=(K+31)/32, ng=GROUPED ? (K+WG-1)/WG : 1, nag=(K+AG-1)/AG;
        act += blockIdx.x*kt*(BLOCK_M/16)*32;
        wgt += (blockIdx.y/(128/BLOCK_N))*kt*8*32*(BITS*2);
        act_warp A[NUM_STAGES];
        wgt_warp W[NUM_STAGES];
        psum_warp psum;
        float total[WARP_M_TILES*WARP_N_TILES][8]={};
        for(int group=0;group<ng;group++) {
            // Affine zeros are invariant across every K tile of this group.
            // Hoist the global loads, N-tail predicates and byte replication.
            zero_warp packed_zeros;
#pragma unroll
            for(int j=0;j<WARP_N_TILES;j++) {
                if constexpr(CACHE_ZEROS) {
                    const int n=blockIdx.y*BLOCK_N+j*16+laneId/4;
                    packed_zeros[j]=make_uint2(n<N ? uint32_t(zeros[group*N+n])*0x01010101u : 0,
                        n+8<N ? uint32_t(zeros[group*N+n+8])*0x01010101u : 0);
                }
            }
#pragma unroll
            for(auto& pack:psum) {
#pragma unroll
                for(int i=0;i<8;i++) pack.data[i]=0;
            }
            const int begin=group*WG/32, end=min(kt,(group*WG+WG+31)/32);
            // Direct adaptation of upstream gemm_w8a8_block register pipeline:
            // prime stage 0, prefetch alternating stage before consuming current.
            for(int k=0;k<NUM_STAGES-1;k++) {
                load_act(act,begin+k,A[k],begin+k<end);
                if constexpr(CACHE_ZEROS) load_wgt(wgt,packed_zeros,begin+k,W[k],begin+k<end);
                else load_wgt_grouped(wgt,zeros,begin+k,K,N,ng,group,W[k],begin+k<end);
            }
            for(int k1=begin;k1<end;k1+=NUM_STAGES) {
#pragma unroll
                for(int k2=0;k2<NUM_STAGES;k2++) {
                    int nextk=k1+k2+NUM_STAGES-1;
                    int idx=(k2+NUM_STAGES-1)%NUM_STAGES;
                    bool pred=nextk<end;
                    load_act(act,nextk,A[idx],pred);
                    if constexpr(CACHE_ZEROS) load_wgt(wgt,packed_zeros,nextk,W[idx],pred);
                    else load_wgt_grouped(wgt,zeros,nextk,K,N,ng,group,W[idx],pred);
                    compute(A[k2],W[k2],psum);
                }
            }
            // Adapted from GEMMBase::apply_scales: load each row scale once,
            // each four-column scale once, then update the eight MMA accumulators.
            // FP32 replaces upstream BF16 pairs; group-major storage is coalesced.
            float as0[WARP_M_TILES], as1[WARP_M_TILES];
#pragma unroll
            for(int i=0;i<WARP_M_TILES;i++) {
                int row=blockIdx.x*BLOCK_M+warpId*WARP_M+i*16+laneId/4;
                int ag=(group*WG)/AG;
                as0[i]=row<M ? ascales[ag*M+row] : 0.f;
                as1[i]=row+8<M ? ascales[ag*M+row+8] : 0.f;
            }
#pragma unroll
            for(int j=0;j<WARP_N_TILES;j++) {
                int col=blockIdx.y*BLOCK_N+j*16+(laneId%4)*2;
                float ws0=col<N ? wscales[group*N+col] : 0.f;
                float ws1=col+1<N ? wscales[group*N+col+1] : 0.f;
                float ws2=col+8<N ? wscales[group*N+col+8] : 0.f;
                float ws3=col+9<N ? wscales[group*N+col+9] : 0.f;
#pragma unroll
                for(int i=0;i<WARP_M_TILES;i++) {
                    auto& p=psum[i*WARP_N_TILES+j];
                    auto& f=total[i*WARP_N_TILES+j];
                    f[0]+=(float(p.data[0])*as0[i])*ws0;
                    f[1]+=(float(p.data[1])*as0[i])*ws1;
                    f[2]+=(float(p.data[2])*as1[i])*ws0;
                    f[3]+=(float(p.data[3])*as1[i])*ws1;
                    f[4]+=(float(p.data[4])*as0[i])*ws2;
                    f[5]+=(float(p.data[5])*as0[i])*ws3;
                    f[6]+=(float(p.data[6])*as1[i])*ws2;
                    f[7]+=(float(p.data[7])*as1[i])*ws3;
                }
            }
        }
#pragma unroll
        for(int i=0;i<WARP_M_TILES;i++) {
#pragma unroll
            for(int j=0;j<WARP_N_TILES;j++) {
#pragma unroll
                for(int e=0;e<8;e++) {
                    int row=blockIdx.x*BLOCK_M+warpId*WARP_M+i*16+laneId/4+(e%4/2)*8;
                    int col=blockIdx.y*BLOCK_N+j*16+(laneId%4)*2+(e/4)*8+e%2;
                    if(row<M && col<N) output[row*N+col]=Output(total[i*WARP_N_TILES+j][e]+(bias?float(bias[col]):0.f));
                }
            }
        }
    }
};
} // namespace tracer
