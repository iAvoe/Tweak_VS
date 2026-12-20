// Tweak - AVX row kernels (compiled with -mavx -mssse3 or /arch:AVX)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "tweak_simd.h"

#include <immintrin.h>

namespace {

inline int FloatAffineRow(const float *src, float *dst, int width, float mul,
                          float add, float lo, float hi) {
    const __m128 vmul = _mm_set1_ps(mul);
    const __m128 vadd = _mm_set1_ps(add);
    const __m128 vlo = _mm_set1_ps(lo);
    const __m128 vhi = _mm_set1_ps(hi);
    int x = 0;
    for (; x + 4 <= width; x += 4) {
        __m128 v = _mm_add_ps(_mm_mul_ps(_mm_loadu_ps(src + x), vmul), vadd);
        v = _mm_max_ps(vlo, _mm_min_ps(vhi, v));
        _mm_storeu_ps(dst + x, v);
    }
    return x;
}

} // namespace

int TweakFloatAffineRowAvx(const float *src, float *dst, int width, float mul,
                           float add, float lo, float hi) {
    return FloatAffineRow(src, dst, width, mul, add, lo, hi);
}

#endif