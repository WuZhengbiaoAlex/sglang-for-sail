#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>

#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

// Optimizations (bit-exact):
//  - Row-by-row interleaved push+combine keeps working set hot in L2 and pipelines P2P traffic
//  - Preloads local rank payload while LSEs arrive and accumulates local rank first
//  - 3-shuffle butterfly (off=4,2,1) for kWorldSize <= 8
//  - __launch_bounds__(256, 4) for higher resident CTA concurrency

namespace sglang {

using device::distributed::EpochCounter;
using host::distributed::CommunicatorRef;

namespace dcp_push_combine {

constexpr uint32_t kHeadDim = 128;
constexpr uint32_t kRowBytes = kHeadDim * 2;
constexpr uint32_t kRowVecs = kRowBytes / 16;
constexpr uint32_t kBlockSize = 256;
constexpr uint32_t kWarps = kBlockSize / 32;
constexpr uint32_t kNegZeroWord = 0x80000000u;

struct alignas(16) Vec16 {
  uint32_t w[4];
};

template <uint32_t kWorldSize>
struct Params {
  const uint8_t* v;
  int64_t v_stride_b;
  int64_t v_stride_h;
  const float* lse;
  int64_t lse_stride_b;
  int64_t lse_stride_h;
  uint8_t* out;
  uint8_t* workspaces[kWorldSize];
  EpochCounter* counter;
  uint32_t slot_bytes;
  uint32_t lse_offset;
  uint32_t rank;
  uint32_t num_rows;
  uint32_t heads_per_rank;
  bool lse_base_e;
};

SGL_DEVICE float bf16_lo(uint32_t w) {
  return __uint_as_float(w << 16);
}

SGL_DEVICE float bf16_hi(uint32_t w) {
  return __uint_as_float(w & 0xffff0000u);
}

SGL_DEVICE uint32_t pack_bf16x2(float lo, float hi) {
  const __nv_bfloat162 p = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&p);
}

SGL_DEVICE void mark_payload(Vec16& x) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (x.w[i] == 0) x.w[i] = 0x00008000u;
  }
}

SGL_DEVICE bool arrived(const Vec16& x) {
  return x.w[0] != 0 && x.w[1] != 0 && x.w[2] != 0 && x.w[3] != 0;
}

SGL_DEVICE float sanitize_lse(float lse) {
  return (lse != lse || lse == INFINITY) ? -INFINITY : lse;
}

template <uint32_t kWorldSize, bool kUsePDL>
__global__ __launch_bounds__(kBlockSize, 4) void push_combine_kernel(const __grid_constant__ Params<kWorldSize> p) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t bx = blockIdx.x;
  const uint32_t gwarp = bx * kWarps + warp;
  const uint32_t num_gwarps = gridDim.x * kWarps;
  const uint32_t r = p.rank;
  const uint32_t hpr = p.heads_per_rank;

  device::PDLWaitPrimary<kUsePDL>();
  const uint32_t phase = p.counter->load();
  const auto slot = [&](uint32_t dst, uint32_t src) {
    return p.workspaces[dst] + (phase * kWorldSize + src) * p.slot_bytes;
  };
  const Vec16 zero{{0, 0, 0, 0}};

  // Interleaved row-by-row push + combine: keeps working set in L2 and pipelines P2P traffic
  for (uint32_t row = gwarp; row < p.num_rows; row += num_gwarps) {
    const uint32_t b = row / hpr;
    const uint32_t j = row - b * hpr;
    const uint32_t h_local = r * hpr + j;
#pragma unroll 1
    for (uint32_t k = 1; k < kWorldSize; ++k) {
      const uint32_t dst = (r + k) % kWorldSize;
      const uint32_t h = dst * hpr + j;
      uint8_t* const dst_slot = slot(dst, r);
      if (lane < kRowVecs) {
        Vec16 x;
        device::ptx::ld_global_16B(x, p.v + b * p.v_stride_b + h * p.v_stride_h, lane);
        mark_payload(x);
        device::ptx::st_relaxed_16B(x, dst_slot + row * kRowBytes, lane);
      } else if (lane == kRowVecs) {
        const float lse = p.lse[b * p.lse_stride_b + h * p.lse_stride_h];
        uint32_t bits = __float_as_uint(lse);
        Vec16 x{{bits == 0 ? kNegZeroWord : bits, kNegZeroWord, kNegZeroWord, kNegZeroWord}};
        device::ptx::st_relaxed_16B(x, dst_slot + p.lse_offset + row * 16, 0);
      }
    }

    // Load local payload while peers' LSEs travel
    Vec16 local_v;
    if (lane < kRowVecs) {
      device::ptx::ld_global_16B(local_v, p.v + b * p.v_stride_b + h_local * p.v_stride_h, lane);
    }

    float lse = -INFINITY;
    if (lane < kWorldSize) {
      if (lane == r) {
        lse = p.lse[b * p.lse_stride_b + h_local * p.lse_stride_h];
      } else {
        uint8_t* const src_lse = slot(r, lane) + p.lse_offset + row * 16;
        Vec16 x;
        do {
          device::ptx::ld_relaxed_16B(x, src_lse, 0);
        } while (!arrived(x));
        device::ptx::st_global_16B(zero, src_lse, 0);
        lse = __uint_as_float(x.w[0] == kNegZeroWord ? 0u : x.w[0]);
      }
      lse = sanitize_lse(lse);
    }
    float lse_max = lse;
    if constexpr (kWorldSize > 8) {
      lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, 16));
      lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, 8));
    }
    lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, 4));
    lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, 2));
    lse_max = fmaxf(lse_max, __shfl_xor_sync(0xffffffffu, lse_max, 1));
    if (lse_max == -INFINITY) lse_max = 0.f;
    float w = 0.f;
    if (lane < kWorldSize) {
      w = p.lse_base_e ? expf(lse - lse_max) : exp2f(lse - lse_max);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const float wr = __shfl_sync(0xffffffffu, w, r);
    float weight_sum = wr;
    if (lane < kRowVecs) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        acc[2 * q] += bf16_lo(local_v.w[q]) * wr;
        acc[2 * q + 1] += bf16_hi(local_v.w[q]) * wr;
      }
    }
#pragma unroll
    for (uint32_t kk = 1; kk < kWorldSize; ++kk) {
      const uint32_t i = (r + kk) % kWorldSize;
      const float wi = __shfl_sync(0xffffffffu, w, i);
      weight_sum += wi;
      if (lane < kRowVecs) {
        uint8_t* const src = slot(r, i) + row * kRowBytes;
        Vec16 x;
        do {
          device::ptx::ld_relaxed_16B(x, src, lane);
        } while (!arrived(x));
        device::ptx::st_global_16B(zero, src, lane);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          acc[2 * q] += bf16_lo(x.w[q]) * wi;
          acc[2 * q + 1] += bf16_hi(x.w[q]) * wi;
        }
      }
    }
    if (lane < kRowVecs) {
      const float inv = 1.f / fmaxf(weight_sum, 1.f);
      Vec16 o;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        o.w[q] = pack_bf16x2(acc[2 * q] * inv, acc[2 * q + 1] * inv);
      }
      device::ptx::st_global_16B(o, p.out + row * kRowBytes, lane);
    }
  }
  device::PDLTriggerSecondary<kUsePDL>();

  __syncthreads();
  if (threadIdx.x == 0) p.counter->commit();
}

}  // namespace dcp_push_combine

template <uint32_t kWorldSize, bool kUsePDL>
struct DcpPushCombineKernel {
  static int64_t max_active_blocks(int64_t device_id) {
    using namespace dcp_push_combine;
    const auto bpsm = host::runtime::get_blocks_per_sm(push_combine_kernel<kWorldSize, kUsePDL>, kBlockSize);
    const auto num_sm = host::runtime::get_sm_count(static_cast<int>(device_id));
    return static_cast<int64_t>(bpsm) * static_cast<int64_t>(num_sm);
  }

  static void
  run(CommunicatorRef ref,
      tvm::ffi::TensorView v,
      tvm::ffi::TensorView lse,
      tvm::ffi::TensorView out,
      bool lse_base_e) {
    using namespace host;
    using namespace dcp_push_combine;
    const auto& push = ref.get()->get_push_obj();
    CHECK_HOST(push.world_size == kWorldSize) << push.world_size;
    SymbolicSize B = {"batch"}, H = {"num_heads"}, HO = {"local_heads_x_head_dim"};
    SymbolicDevice device;
    device.set_options<kDLCUDA>();
    TensorMatcher({B, H, kHeadDim}).with_strides({-1, -1, 1}).with_dtype<bf16_t>().with_device(device).verify(v);
    TensorMatcher({B, H}).with_strides({-1, -1}).with_dtype<float>().with_device(device).verify(lse);
    TensorMatcher({B, HO}).with_dtype<bf16_t>().with_device(device).verify(out);
    const int64_t num_heads = H.unwrap();
    CHECK_HOST(num_heads % kWorldSize == 0) << num_heads;
    const int64_t hpr = num_heads / kWorldSize;
    CHECK_HOST(HO.unwrap() == hpr * kHeadDim) << HO.unwrap();
    CHECK_HOST(out.stride(0) == hpr * kHeadDim && out.stride(1) == 1);
    const int64_t batch = B.unwrap();
    if (batch == 0) return;
    const int64_t num_rows = batch * hpr;
    const int64_t max_rows = push.slot_bytes / (kRowBytes + 16);
    const int64_t need = num_rows * (kRowBytes + 16);
    CHECK_HOST(num_rows <= max_rows) << "DCP push-combine needs " << need << " B per slot, plane has "
                                     << push.slot_bytes;
    CHECK_HOST(reinterpret_cast<uintptr_t>(v.data_ptr()) % 16 == 0 && v.stride(0) % 8 == 0 && v.stride(1) % 8 == 0);
    Params<kWorldSize> p{};
    p.v = static_cast<const uint8_t*>(v.data_ptr());
    p.v_stride_b = v.stride(0) * 2;
    p.v_stride_h = v.stride(1) * 2;
    p.lse = static_cast<const float*>(lse.data_ptr());
    p.lse_stride_b = lse.stride(0);
    p.lse_stride_h = lse.stride(1);
    p.out = static_cast<uint8_t*>(out.data_ptr());
    for (uint32_t i = 0; i < kWorldSize; ++i) {
      p.workspaces[i] = push.workspaces[i];
    }
    p.counter = push.counter;
    p.slot_bytes = static_cast<uint32_t>(push.slot_bytes);
    p.lse_offset = static_cast<uint32_t>(max_rows * kRowBytes);
    p.rank = push.rank;
    p.num_rows = static_cast<uint32_t>(num_rows);
    p.heads_per_rank = static_cast<uint32_t>(hpr);
    p.lse_base_e = lse_base_e;
    const auto num_blocks = std::min<int64_t>(push.default_blocks, div_ceil(num_rows, int64_t{kWarps}));
    LaunchKernel(static_cast<uint32_t>(num_blocks), kBlockSize, v.device())
        .enable_pdl(kUsePDL)(push_combine_kernel<kWorldSize, kUsePDL>, p);
  }
};

}  // namespace sglang
