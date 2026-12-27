#if __METAL_VERSION__ >= 400
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace mpp::tensor_ops;

// Unpack four adjacent weights directly into the transposed RHS tile.
template <int BITS>
inline half4 muse_rhs(const device uchar *row, uint k) {
    if constexpr (BITS == 8) {
        const device uchar *b = row + (k >> 5) * 34;
        return half4(as_type<char4>(pre_u32(b + 2 + (k & 31)))) * half(pre_half(b));
    }
    const device uchar *b = row + (k >> 8) * 210;
    uint plane = (k >> 5) & 3, bank = (k >> 7) & 1;
    uint low = pre_u32(b + bank*64 + (plane & 1)*32 + (k & 31));
    uint high = pre_u32(b + 128 + bank*32 + (k & 31));
    uint codes = ((low >> ((plane & 2)*2)) & 0x0f0f0f0fu) |
                 (((high >> (plane*2)) & 0x03030303u) << 4);
    float scale = pre_half(b+208) * float(as_type<char>(b[192+((k>>4)&15)]));
    return half4((float4(as_type<uchar4>(codes))-32.f)*scale);
}

// M5 tensor cores, 64 rows per tile, FP16 inputs and FP32 accumulation.
// The verifier retains the original quantized SIMD kernels.
template <int BITS, int ROWS = 64, int GROUPS = 4>
kernel void muse_prompt(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
    device float *y [[buffer(2)]], constant MmParams &p [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half lhs[ROWS*64], rhs[4096];
    using Tile = tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>;
    auto a = Tile(lhs,dextents<int32_t,2>(64,ROWS));
    auto b = Tile(rhs,dextents<int32_t,2>(64,64));
    constexpr auto desc = matmul2d_descriptor(ROWS,64,64,false,true,false,matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc,execution_simdgroups<GROUPS>> op;
    auto acc = op.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    for (ushort j=0;j<acc.get_capacity();j++) if (acc.is_valid_element(j)) acc[j]=0.f;
    for (uint k=0;k<p.n_in;k+=64) {
        for (uint i=tid*4;i<ROWS*64;i+=128*GROUPS) {
            uint r=tile.y*ROWS+i/64, col=k+i%64;
            *(threadgroup half4*)(lhs+i) = r<p.n_rows ? half4(*(device const float4*)(x+ulong(r)*p.n_in+col)) : half4(0);
        }
        for (uint i=tid*4;i<4096;i+=128*GROUPS) {
            uint o=tile.x*64+i/64, col=k+i%64;
            *(threadgroup half4*)(rhs+i) = o<p.n_out ? muse_rhs<BITS>(w+ulong(o)*p.row_bytes,col) : half4(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op.run(a,b,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort j=0;j<acc.get_capacity();j++) if (acc.is_valid_element(j)) {
        auto idx=acc.get_multidimensional_index(j);
        uint r=ROWS*tile.y+idx[1], o=64*tile.x+idx[0];
        if (r<p.n_rows && o<p.n_out) y[ulong(r)*p.n_out+o]=acc[j];
    }
}
template [[host_name("muse_prompt_q6")]] kernel void muse_prompt<6>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
template [[host_name("muse_prompt_q8")]] kernel void muse_prompt<8>(device const uchar*,device const float*,device float*,constant MmParams&,uint2,uint);
#endif
