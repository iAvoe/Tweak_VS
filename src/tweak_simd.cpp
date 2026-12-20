// Tweak - scalar reference kernels, CPU detection and kernel selection
// (see tweak_simd.h).

#include "tweak_simd.h"

void TweakLut8RowScalar(const uint8_t *src, const uint8_t *lut, uint8_t *dst,
                        int width) {
    for (int x = 0; x < width; ++x) dst[x] = lut[src[x]];
}

void TweakLut16RowScalar(const uint16_t *src, const uint16_t *lut,
                         uint16_t *dst, int width) {
    for (int x = 0; x < width; ++x) dst[x] = lut[src[x]];
}

void TweakFloatAffineRowScalar(const float *src, float *dst, int width,
                               float mul, float add, float lo, float hi) {
    for (int x = 0; x < width; ++x) {
        const float v = src[x] * mul + add;
        dst[x] = v < lo ? lo : (v > hi ? hi : v);
    }
}

// ---------------------------------------------------------------------------

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#include <immintrin.h>

// Level the CPU and the operating system support: 0 = none, 1 = AVX, 2 = AVX2.
static int DetectX86Level() {
    int info[4];
    __cpuid(info, 0);
    const int maxLeaf = info[0];
    if (maxLeaf < 1) return 0;
    __cpuid(info, 1);
    const bool osxsave = (info[2] & (1 << 27)) != 0;
    const bool avx = (info[2] & (1 << 28)) != 0;
    if (!osxsave || !avx) return 0;
    if ((_xgetbv(0) & 0x6) != 0x6) return 0; // XMM and YMM state enabled
    if (maxLeaf < 7) return 1;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) ? 2 : 1;
}
#else
static int DetectX86Level() {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx2")) return 2;
    if (__builtin_cpu_supports("avx")) return 1;
    return 0;
}
#endif

static const TweakKernels kScalar = {"C", nullptr, nullptr};
static const TweakKernels kAvx = {"AVX", nullptr, TweakFloatAffineRowAvx};
static const TweakKernels kAvx2 = {"AVX2", TweakLut16RowAvx2,
                                   TweakFloatAffineRowAvx2};

const TweakKernels *TweakSelectKernels() {
    static const int level = DetectX86Level();
    return level == 2   ? &kAvx2
           : level == 1 ? &kAvx
                        : &kScalar;
}

#elif defined(__aarch64__) || defined(_M_ARM64)

static const TweakKernels kScalar = {"C", nullptr, nullptr};
static const TweakKernels kNeon = {"NEON", nullptr, TweakFloatAffineRowNeon};

const TweakKernels *TweakSelectKernels() { return &kNeon; }

#else

static const TweakKernels kScalar = {"C", nullptr, nullptr};

const TweakKernels *TweakSelectKernels() { return &kScalar; }

#endif