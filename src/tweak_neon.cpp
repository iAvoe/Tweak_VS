// Tweak - NEON row kernels (AArch64; NEON is baseline, no extra flags needed)

#if defined(__aarch64__) || defined(_M_ARM64)

#include "tweak_simd.h"

#include <arm_neon.h>

namespace {

inline int FloatAffineRow(const float *src, float *dst, int width, float mul,
                          float add, float lo, float hi) {
    const float32x4_t vmul = vdupq_n_f32(mul);
    const float32x4_t vadd = vdupq_n_f32(add);
    const float32x4_t vlo = vdupq_n_f32(lo);
    const float32x4_t vhi = vdupq_n_f32(hi);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        float32x4_t v = vmulq_f32(vld1q_f32(src + x), vmul);
        v = vaddq_f32(v, vadd);
        v = vminq_f32(vmaxq_f32(v, vlo), vhi);
        vst1q_f32(dst + x, v);
    }
    return x;
}

} // namespace

int TweakFloatAffineRowNeon(const float *src, float *dst, int width, float mul,
                            float add, float lo, float hi) {
    return FloatAffineRow(src, dst, width, mul, add, lo, hi);
}

#endif