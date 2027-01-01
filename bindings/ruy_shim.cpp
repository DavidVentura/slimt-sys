#include <cstdint>

#include "ruy/allocator.h"
#include "ruy/context.h"
#include "ruy/context_get_ctx.h"
#include "ruy/cpuinfo.h"
#include "ruy/ctx.h"
#include "ruy/frontend.h"
#include "ruy/ruy.h"
#include "ruy/system_aligned_alloc.h"
#include "ruy/trmul.h"
#include "ruy/trmul_params.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

// ruy transposes the whole problem when the destination is row-major, which
// moves our right-hand weights to the left side of TrMul.
constexpr ruy::Side kWeights = ruy::Side::kLhs;
constexpr ruy::Side kInput = ruy::Side::kRhs;

struct Packed {
  void* data;
  void* sums;
};

void create_params(const int8_t* input, const int8_t* weights, int rows,
                   int width, int cols, int32_t* out, ruy::Ctx* ctx,
                   ruy::TrMulParams* params) {
  ruy::Matrix<int8_t> lhs;
  ruy::MakeSimpleLayout(rows, width, ruy::Order::kRowMajor,
                        lhs.mutable_layout());
  lhs.set_data(input);
  ruy::Matrix<int8_t> rhs;
  ruy::MakeSimpleLayout(width, cols, ruy::Order::kColMajor,
                        rhs.mutable_layout());
  rhs.set_data(weights);
  ruy::Matrix<int32_t> dst;
  ruy::MakeSimpleLayout(rows, cols, ruy::Order::kRowMajor,
                        dst.mutable_layout());
  dst.set_data(out);
  ruy::MulParams<int32_t, int32_t> mul_params;
  ruy::MulFrontEndUpToCreateTrMulParams<ruy::kDefaultPaths>(
      ruy::ToInternal(lhs), ruy::ToInternal(rhs), ruy::ToInternal(dst),
      mul_params, ctx, params);
}

#if defined(__aarch64__)
// ruy's int8 kernel computes an 8-row block regardless of the row count and
// packs both operands first, so decode-sized inputs are cheaper as a direct
// dot product per column.
constexpr int kGemvRowLimit = 4;

__attribute__((target("+dotprod"))) void gemv_i8_dotprod(
    const int8_t* x, const int8_t* W, size_t width, size_t cols,
    int32_t* out) {
  // Four columns per iteration: one shared x load feeds four independent
  // sdot accumulator chains, otherwise the loop is bound by sdot's latency
  // instead of its throughput.
  size_t j = 0;
  for (; j + 4 <= cols; j += 4) {
    const int8_t* c0 = W + (j + 0) * width;
    const int8_t* c1 = W + (j + 1) * width;
    const int8_t* c2 = W + (j + 2) * width;
    const int8_t* c3 = W + (j + 3) * width;
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int32x4_t acc2 = vdupq_n_s32(0);
    int32x4_t acc3 = vdupq_n_s32(0);
    size_t k = 0;
    for (; k + 16 <= width; k += 16) {
      int8x16_t xv = vld1q_s8(x + k);
      acc0 = vdotq_s32(acc0, xv, vld1q_s8(c0 + k));
      acc1 = vdotq_s32(acc1, xv, vld1q_s8(c1 + k));
      acc2 = vdotq_s32(acc2, xv, vld1q_s8(c2 + k));
      acc3 = vdotq_s32(acc3, xv, vld1q_s8(c3 + k));
    }
    int32x4_t sums =
        vpaddq_s32(vpaddq_s32(acc0, acc1), vpaddq_s32(acc2, acc3));
    for (; k < width; ++k) {
      int32_t lane[4] = {c0[k], c1[k], c2[k], c3[k]};
      sums = vaddq_s32(sums, vmulq_n_s32(vld1q_s32(lane), x[k]));
    }
    vst1q_s32(out + j, sums);
  }
  for (; j < cols; ++j) {
    const int8_t* column = W + j * width;
    int32x4_t acc = vdupq_n_s32(0);
    size_t k = 0;
    for (; k + 16 <= width; k += 16) {
      acc = vdotq_s32(acc, vld1q_s8(x + k), vld1q_s8(column + k));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; k < width; ++k) {
      sum += x[k] * column[k];
    }
    out[j] = sum;
  }
}
#endif

}  // namespace

extern "C" {

void* slimt_ruy_context_new() { return new ruy::Context; }

void slimt_ruy_context_delete(void* context) {
  delete static_cast<ruy::Context*>(context);
}

void* slimt_ruy_pack_i8(void* context, const int8_t* weights, int width,
                        int cols) {
  ruy::Ctx* ctx = ruy::get_ctx(static_cast<ruy::Context*>(context));
  // Packing reads only the weights; the one-row input and the destination
  // exist to select the same kernel layout the multiply will use.
  int32_t unused_dst = 0;
  ruy::TrMulParams params;
  create_params(weights, weights, 1, width, cols, &unused_dst, ctx, &params);
  ruy::PEMat& packed = params.packed_matrix[kWeights];
  packed.data = ruy::detail::SystemAlignedAlloc(ruy::DataBytes(packed));
  packed.sums = ruy::detail::SystemAlignedAlloc(ruy::SumsBytes(packed));
  params.RunPack(kWeights, ctx->GetMainThreadTuning(), 0, packed.layout.cols);
  return new Packed{packed.data, packed.sums};
}

void slimt_ruy_packed_delete(void* packed_ptr) {
  auto* packed = static_cast<Packed*>(packed_ptr);
  ruy::detail::SystemAlignedFree(packed->data);
  ruy::detail::SystemAlignedFree(packed->sums);
  delete packed;
}

void slimt_ruy_mul_i8(void* context, const int8_t* input, const int8_t* weights,
                      const void* packed_ptr, int rows, int width, int cols,
                      int32_t* out) {
  ruy::Ctx* ctx = ruy::get_ctx(static_cast<ruy::Context*>(context));
  const auto* owned = static_cast<const Packed*>(packed_ptr);
  ruy::TrMulParams params;
  create_params(input, weights, rows, width, cols, out, ctx, &params);
  params.packed_matrix[kWeights].data = owned->data;
  params.packed_matrix[kWeights].sums = owned->sums;
  params.is_prepacked[kWeights] = true;

  ruy::PEMat& packed_input = params.packed_matrix[kInput];
  ruy::Allocator* allocator = ctx->GetMainAllocator();
  packed_input.data = allocator->AllocateBytesAvoidingAliasingWith(
      ruy::DataBytes(packed_input), params.src[kInput].data);
  packed_input.sums = allocator->AllocateBytes(ruy::SumsBytes(packed_input));
  ruy::TrMul(ctx, &params);
  allocator->FreeAll();
}

bool slimt_ruy_gemv_i8(void* context, const int8_t* input,
                       const int8_t* weights, int rows, int width, int cols,
                       int32_t* out) {
#if defined(__aarch64__)
  ruy::Ctx* ctx = ruy::get_ctx(static_cast<ruy::Context*>(context));
  if (rows > kGemvRowLimit || !ctx->mutable_cpuinfo()->NeonDotprod()) {
    return false;
  }
  for (int r = 0; r < rows; ++r) {
    gemv_i8_dotprod(input + static_cast<size_t>(r) * width, weights, width,
                    cols, out + static_cast<size_t>(r) * cols);
  }
  return true;
#else
  (void)context;
  (void)input;
  (void)weights;
  (void)rows;
  (void)width;
  (void)cols;
  (void)out;
  return false;
#endif
}

void slimt_ruy_mul_f32(void* context, const float* lhs_data,
                       const float* rhs_data, bool rhs_col_major, int rows,
                       int depth, int cols, float* out) {
  ruy::Matrix<float> lhs;
  ruy::MakeSimpleLayout(rows, depth, ruy::Order::kRowMajor,
                        lhs.mutable_layout());
  lhs.set_data(lhs_data);
  ruy::Matrix<float> rhs;
  ruy::MakeSimpleLayout(
      depth, cols,
      rhs_col_major ? ruy::Order::kColMajor : ruy::Order::kRowMajor,
      rhs.mutable_layout());
  rhs.set_data(rhs_data);
  ruy::Matrix<float> dst;
  ruy::MakeSimpleLayout(rows, cols, ruy::Order::kRowMajor,
                        dst.mutable_layout());
  dst.set_data(out);
  ruy::MulParams<float, float> mul_params;
  ruy::Mul(lhs, rhs, mul_params, static_cast<ruy::Context*>(context), &dst);
}
}
