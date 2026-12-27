#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace mpp::tensor_ops;

inline half4 muse_rhs8(const device uchar *row, uint k) {
    const device uchar *b = row + (k >> 5) * 34;
    return half4(as_type<char4>(pre_u32(b + 2 + (k & 31)))) * half(pre_half(b));
}

// Glimmer projections are multiples of 128 inputs and 64 outputs.
// Stage only the quantized side. Read activations directly from device memory.
template <int BITS, int ROWS = 64, int GROUPS = 4, int K = 128>
kernel void muse_m5_direct(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant MmParams &p [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half rhs[64*K];
    using Tile = tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>;
    uint start=tile.y*ROWS;
    using Input = conditional_t<K == 256, half, float>;
    device Input *base=(device Input *)x+ulong(start)*p.n_in;
    const int m=min(uint(ROWS),p.n_rows-start);
    auto a = tensor(base,dextents<int32_t,2>(K,m),array<int,2>({1,int(p.n_in)}));
    auto b = Tile(rhs,dextents<int32_t,2>(K,64));
    constexpr auto desc = matmul2d_descriptor(ROWS,64,K,false,true,true,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<GROUPS>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for (ushort j=0;j<acc.get_capacity();j++) if (acc.is_valid_element(j)) acc[j]=0.f;
    for (uint k=0;k<p.n_in;k+=K) {
        for (uint i=tid*4;i<32*K;i+=128*GROUPS) {
            uint o=tile.x*64+i/(K/2), j=i%64;
            uint idx=i/64*128+j;
            uint offset=k+(i%(K/2))/64*128;
            if constexpr (BITS==8) {
                const device uchar *row=w+ulong(o)*p.row_bytes;
                *(threadgroup half4*)(rhs+idx)=muse_rhs8(row,offset+j);
                *(threadgroup half4*)(rhs+idx+64)=muse_rhs8(row,offset+j+64);
                continue;
            }
            // Each packed nibble pair covers positions 64 apart.
            const device uchar *block = w+ulong(o)*p.row_bytes+ulong(k/256)*210;
            uint h=(offset>>7)&1, shift=(j>>5)*2;
            uint lo=pre_u32(block+h*64+j);
            uint hi=pre_u32(block+128+h*32+j%32)>>shift;
            const device char *sc=(const device char *)(block+192+h*8+j/16);
            float d=pre_half(block+208);
            uint v=(lo&0x0f0f0f0fu)|((hi&0x03030303u)<<4);
            uint u=((lo>>4)&0x0f0f0f0fu)|(hi&0x30303030u);
            *(threadgroup half4*)(rhs+idx)=half4((float4(as_type<uchar4>(v))-32.f)*(d*sc[0]));
            *(threadgroup half4*)(rhs+idx+64)=half4((float4(as_type<uchar4>(u))-32.f)*(d*sc[4]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto block=tensor(base+k,dextents<int32_t,2>(K,m),array<int,2>({1,int(p.n_in)}));
        op.run(block,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort j=0;j<acc.get_capacity();j++) if (acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint r=ROWS*tile.y+idx[1], o=64*tile.x+idx[0];
        if (r<p.n_rows && o<p.n_out) y[ulong(r)*p.n_out+o]=acc[j];
    }
}
template [[host_name("muse_prompt_q6")]] kernel void muse_m5_direct<6>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
template [[host_name("muse_prompt_q8")]] kernel void muse_m5_direct<8>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
template [[host_name("muse_long_q6")]] kernel void muse_m5_direct<6,128,8,256>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
template [[host_name("muse_long_q8")]] kernel void muse_m5_direct<8,128,8,256>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
kernel void muse_pack(device const float4 *x [[buffer(0)]], device half4 *y [[buffer(1)]],
    constant uint &n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i<n) y[i]=half4(x[i]);
}
#endif
