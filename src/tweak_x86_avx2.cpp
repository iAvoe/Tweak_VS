// Tweak - AVX2 row kernels (compiled with -mavx2 or /arch:AVX2)

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#include "tweak_simd.h"

#include <immintrin.h>

namespace {

// 16-bit LUT: gather 4-byte words from the 16-bit table at byte offset
// 2*index (each word holds lut[index] and lut[index+1]; the low half is the
// wanted entry, so the table carries two spare entries at the end).
inline int Lut16Row(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                    int width) {
    const __m128i lowMask = _mm_set1_epi32(0xFFFF);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        // Zero-extend 4+4 samples to clean int32 gather indices (each load
        // touches exactly 8 bytes).
        const __m128i idx0 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x)));
        const __m128i idx1 = _mm_cvtepu16_epi32(
            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(src + x + 4)));
        const __m128i g0 =
            _mm_and_si128(_mm_i32gather_epi32(reinterpret_cast<const int *>(lut),
                                              idx0, 2),
                          lowMask);
        const __m128i g1 =
            _mm_and_si128(_mm_i32gather_epi32(reinterpret_cast<const int *>(lut),
                                              idx1, 2),
                          lowMask);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + x),
                         _mm_packus_epi32(g0, g1));
    }
    return x;
}

inline int FloatAffineRow(const float *src, float *dst, int width, float mul,
                          float add, float lo, float hi) {
    const __m256 vmul = _mm256_set1_ps(mul);
    const __m256 vadd = _mm256_set1_ps(add);
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);
    int x = 0;
    for (; x + 8 <= width; x += 8) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(src + x), vmul),
                                 vadd);
        v = _mm256_max_ps(vlo, _mm256_min_ps(vhi, v));
        _mm256_storeu_ps(dst + x, v);
    }
    return x;
}

} // namespace

int TweakLut16RowAvx2(const uint16_t *src, const uint16_t *lut, uint16_t *dst,
                      int width) {
    return Lut16Row(src, lut, dst, width);
}

int TweakFloatAffineRowAvx2(const float *src, float *dst, int width, float mul,
                            float add, float lo, float hi) {
    return FloatAffineRow(src, dst, width, mul, add, lo, hi);
}

#endif