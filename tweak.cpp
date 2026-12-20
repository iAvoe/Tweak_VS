#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <vector>

#include <vapoursynth/VSHelper.h>
#include <vapoursynth/VapourSynth.h>

#if defined(__AVX2__) || defined(__SSE2__)
#include <immintrin.h>
#endif

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double toRadians(double degrees) noexcept {
    return degrees * kPi / 180.0;
}

template <typename T>
inline T clampVal(T v, T lo, T hi) noexcept {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int roundAndClampInt(double val, int lo, int hi) noexcept {
    const double rounded = std::floor(val + 0.5);
    if (rounded <= static_cast<double>(lo)) return lo;
    if (rounded >= static_cast<double>(hi)) return hi;
    return static_cast<int>(rounded);
}

// Compute piecewise-linear gain multiplier for normalized position x in [0, 1].
// Safe for numLuma >= 1 (no out-of-bounds read, no division by zero).
inline double evalLumaCurveMult(double x, const std::vector<double> &lumaAdjust) noexcept {
    const size_t n = lumaAdjust.size();
    if (n == 0) return 1.0;
    if (n == 1) return 1.0 + (lumaAdjust[0] / 100.0);

    const double pos = clampVal(x, 0.0, 1.0) * static_cast<double>(n - 1);
    const size_t idx = std::min(static_cast<size_t>(std::floor(pos)), n - 2);
    const double t = pos - static_cast<double>(idx);

    const double m0 = 1.0 + (lumaAdjust[idx] / 100.0);
    const double m1 = 1.0 + (lumaAdjust[idx + 1] / 100.0);
    return m0 + (m1 - m0) * t;
}

// ---------------------------------------------------------------------------
// SIMD-accelerated plane processing helpers
// ---------------------------------------------------------------------------

inline void processFloatAffineRow(const float *src, float *dst, int width,
                                  float mul, float add,
                                  float lo, float hi) noexcept {
    int x = 0;

#if defined(__AVX2__)
    const __m256 vmul = _mm256_set1_ps(mul);
    const __m256 vadd = _mm256_set1_ps(add);
    const __m256 vlo = _mm256_set1_ps(lo);
    const __m256 vhi = _mm256_set1_ps(hi);

    for (; x + 8 <= width; x += 8) {
        __m256 v = _mm256_loadu_ps(src + x);
#if defined(__FMA__)
        v = _mm256_fmadd_ps(v, vmul, vadd);
#else
        v = _mm256_add_ps(_mm256_mul_ps(v, vmul), vadd);
#endif
        v = _mm256_max_ps(vlo, _mm256_min_ps(vhi, v));
        _mm256_storeu_ps(dst + x, v);
    }
#elif defined(__SSE2__)
    const __m128 vmul = _mm_set1_ps(mul);
    const __m128 vadd = _mm_set1_ps(add);
    const __m128 vlo = _mm_set1_ps(lo);
    const __m128 vhi = _mm_set1_ps(hi);

    for (; x + 4 <= width; x += 4) {
        __m128 v = _mm_loadu_ps(src + x);
        v = _mm_add_ps(_mm_mul_ps(v, vmul), vadd);
        v = _mm_max_ps(vlo, _mm_min_ps(vhi, v));
        _mm_storeu_ps(dst + x, v);
    }
#endif

    for (; x < width; ++x) {
        const float v = src[x] * mul + add;
        dst[x] = clampVal(v, lo, hi);
    }
}

template <typename T>
inline void applyLutPlane(const uint8_t *srcBytes, int srcStride,
                          uint8_t *dstBytes, int dstStride,
                          int width, int height,
                          const std::vector<T> &lut) noexcept {
    const T *table = lut.data();
    for (int y = 0; y < height; ++y) {
        const T *s = reinterpret_cast<const T *>(srcBytes);
        T *d = reinterpret_cast<T *>(dstBytes);
        int x = 0;
        for (; x + 4 <= width; x += 4) {
            d[x + 0] = table[s[x + 0]];
            d[x + 1] = table[s[x + 1]];
            d[x + 2] = table[s[x + 2]];
            d[x + 3] = table[s[x + 3]];
        }
        for (; x < width; ++x) {
            d[x] = table[s[x]];
        }
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

inline void applyFloatAffinePlane(const uint8_t *srcBytes, int srcStride,
                                  uint8_t *dstBytes, int dstStride,
                                  int width, int height,
                                  float mul, float add,
                                  float lo, float hi) noexcept {
    for (int y = 0; y < height; ++y) {
        processFloatAffineRow(reinterpret_cast<const float *>(srcBytes),
                              reinterpret_cast<float *>(dstBytes),
                              width, mul, add, lo, hi);
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

inline void applyFloatCurvePlane(const uint8_t *srcBytes, int srcStride,
                                 uint8_t *dstBytes, int dstStride,
                                 int width, int height,
                                 const std::vector<double> &lumaAdjust,
                                 double cont, double bright) noexcept {
    for (int y = 0; y < height; ++y) {
        const float *s = reinterpret_cast<const float *>(srcBytes);
        float *d = reinterpret_cast<float *>(dstBytes);
        for (int x = 0; x < width; ++x) {
            const double val = static_cast<double>(s[x]) * evalLumaCurveMult(s[x], lumaAdjust);
            d[x] = static_cast<float>(clampVal(val * cont + bright, 0.0, 1.0));
        }
        srcBytes += srcStride;
        dstBytes += dstStride;
    }
}

// ---------------------------------------------------------------------------
// RAII helper for VSNodeRef / VSMap
// ---------------------------------------------------------------------------

struct VSNodeDeleter {
    const VSAPI *vsapi;
    void operator()(VSNodeRef *n) const noexcept {
        if (n && vsapi) vsapi->freeNode(n);
    }
};
using VSNodePtr = std::unique_ptr<VSNodeRef, VSNodeDeleter>;

struct VSMapDeleter {
    const VSAPI *vsapi;
    void operator()(VSMap *m) const noexcept {
        if (m && vsapi) vsapi->freeMap(m);
    }
};
using VSMapPtr = std::unique_ptr<VSMap, VSMapDeleter>;

// ---------------------------------------------------------------------------
// Tweak filter
// ---------------------------------------------------------------------------

struct TweakData {
    VSNodeRef *node = nullptr;
    const VSVideoInfo *vi = nullptr;
    const VSAPI *vsapi = nullptr;

    bool adjustLuma = false;
    bool hasLumaCurve = false;

    double bright = 0.0;
    double cont = 1.0;
    std::vector<double> lumaAdjust;

    std::vector<uint8_t> lut8;
    std::vector<uint16_t> lut16;

    ~TweakData() {
        if (node && vsapi) vsapi->freeNode(node);
    }
};

void VS_CC tweakInit(VSMap *, VSMap *, void **instanceData,
                     VSNode *node, VSCore *, const VSAPI *vsapi) {
    auto *d = static_cast<TweakData *>(*instanceData);
    vsapi->setVideoInfo(d->vi, 1, node);
}

void VS_CC tweakFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<TweakData *>(instanceData);
}

const VSFrameRef *VS_CC tweakGetFrame(int n, int activationReason,
                                      void **instanceData, void **,
                                      VSFrameContext *frameCtx,
                                      VSCore *core, const VSAPI *vsapi) {
    auto *d = static_cast<TweakData *>(*instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }

    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrameRef *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    const VSFormat *fi = d->vi->format;
    VSFrameRef *dst = vsapi->newVideoFrame(fi, d->vi->width, d->vi->height, src, core);

    // Plane 0 (Luma / Y)
    {
        const int w = vsapi->getFrameWidth(src, 0);
        const int h = vsapi->getFrameHeight(src, 0);
        const int srcStride = vsapi->getStride(src, 0);
        const int dstStride = vsapi->getStride(dst, 0);
        const uint8_t *sptr = vsapi->getReadPtr(src, 0);
        uint8_t *dptr = vsapi->getWritePtr(dst, 0);

        if (!d->adjustLuma) {
            vs_bitblt(dptr, dstStride, sptr, srcStride,
                      static_cast<size_t>(w) * fi->bytesPerSample, h);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 1) {
            applyLutPlane(sptr, srcStride, dptr, dstStride, w, h, d->lut8);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 2) {
            applyLutPlane(sptr, srcStride, dptr, dstStride, w, h, d->lut16);
        } else if (fi->sampleType == stFloat && fi->bytesPerSample == 4) {
            if (d->hasLumaCurve) {
                applyFloatCurvePlane(sptr, srcStride, dptr, dstStride, w, h,
                                     d->lumaAdjust, d->cont, d->bright);
            } else {
                applyFloatAffinePlane(sptr, srcStride, dptr, dstStride, w, h,
                                      static_cast<float>(d->cont),
                                      static_cast<float>(d->bright),
                                      0.0f, 1.0f);
            }
        }
    }

    // Remaining planes (U, V, etc.) copied with per-plane stride
    for (int p = 1; p < fi->numPlanes; ++p) {
        const int w = vsapi->getFrameWidth(src, p);
        const int h = vsapi->getFrameHeight(src, p);
        vs_bitblt(vsapi->getWritePtr(dst, p), vsapi->getStride(dst, p),
                  vsapi->getReadPtr(src, p), vsapi->getStride(src, p),
                  static_cast<size_t>(w) * fi->bytesPerSample, h);
    }

    vsapi->freeFrame(src);
    return dst;
}

VSNodePtr tweakChroma(VSNodePtr node, double multCos, double multSin,
                      const VSFormat *fi, bool coring,
                      VSCore *core, VSMap *out, const VSAPI *vsapi) {
    VSPlugin *std = vsapi->getPluginById("com.vapoursynth.std", core);
    if (!std) {
        vsapi->setError(out, "Tweak: standard plugin (com.vapoursynth.std) not found");
        return {nullptr, {vsapi}};
    }

    VSMapPtr args(vsapi->createMap(), {vsapi});
    vsapi->propSetNode(args.get(), "clips", node.get(), paReplace);
    vsapi->propSetInt(args.get(), "planes", 1, paReplace);
    vsapi->propSetInt(args.get(), "colorfamily", cmGray, paReplace);

    VSMapPtr uPlaneMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->getError(uPlaneMap.get())) {
        vsapi->setError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr usrc(vsapi->propGetNode(uPlaneMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->propSetInt(args.get(), "planes", 2, paReplace);
    VSMapPtr vPlaneMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->getError(vPlaneMap.get())) {
        vsapi->setError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr vsrc(vsapi->propGetNode(vPlaneMap.get(), "clip", 0, nullptr), {vsapi});

    char exprU[256];
    char exprV[256];
    if (fi->sampleType == stFloat) {
        std::snprintf(exprU, sizeof(exprU),
                      "x %.15g * y %.15g * + -0.5 max 0.5 min",
                      multCos, multSin);
        std::snprintf(exprV, sizeof(exprV),
                      "y %.15g * x %.15g * - -0.5 max 0.5 min",
                      multCos, multSin);
    } else {
        const int bits = fi->bitsPerSample;
        const int shift = bits - 8;
        const int gray = 128 << shift;
        const int cMin = coring ? (16 << shift) : 0;
        const int cMax = coring ? (240 << shift) : ((1 << bits) - 1);

        std::snprintf(exprU, sizeof(exprU),
                      "x %d - %.15g * y %d - %.15g * + %d + %d max %d min",
                      gray, multCos, gray, multSin, gray, cMin, cMax);
        std::snprintf(exprV, sizeof(exprV),
                      "y %d - %.15g * x %d - %.15g * - %d + %d max %d min",
                      gray, multCos, gray, multSin, gray, cMin, cMax);
    }

    vsapi->clearMap(args.get());
    vsapi->propSetNode(args.get(), "clips", usrc.get(), paReplace);
    vsapi->propSetNode(args.get(), "clips", vsrc.get(), paAppend);
    vsapi->propSetData(args.get(), "expr", exprU, -1, paReplace);

    VSMapPtr uOutMap(vsapi->invoke(std, "Expr", args.get()), {vsapi});
    if (const char *err = vsapi->getError(uOutMap.get())) {
        vsapi->setError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr udst(vsapi->propGetNode(uOutMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->propSetData(args.get(), "expr", exprV, -1, paReplace);
    VSMapPtr vOutMap(vsapi->invoke(std, "Expr", args.get()), {vsapi});
    if (const char *err = vsapi->getError(vOutMap.get())) {
        vsapi->setError(out, err);
        return {nullptr, {vsapi}};
    }
    VSNodePtr vdst(vsapi->propGetNode(vOutMap.get(), "clip", 0, nullptr), {vsapi});

    vsapi->clearMap(args.get());
    vsapi->propSetNode(args.get(), "clips", node.get(), paReplace);
    vsapi->propSetNode(args.get(), "clips", udst.get(), paAppend);
    vsapi->propSetNode(args.get(), "clips", vdst.get(), paAppend);
    vsapi->propSetInt(args.get(), "planes", 0, paReplace);
    vsapi->propSetInt(args.get(), "planes", 0, paAppend);
    vsapi->propSetInt(args.get(), "planes", 0, paAppend);
    vsapi->propSetInt(args.get(), "colorfamily", fi->colorFamily, paReplace);

    VSMapPtr tweakedMap(vsapi->invoke(std, "ShufflePlanes", args.get()), {vsapi});
    if (const char *err = vsapi->getError(tweakedMap.get())) {
        vsapi->setError(out, err);
        return {nullptr, {vsapi}};
    }
    return VSNodePtr(vsapi->propGetNode(tweakedMap.get(), "clip", 0, nullptr), {vsapi});
}

void VS_CC tweakCreate(const VSMap *in, VSMap *out, void *,
                       VSCore *core, const VSAPI *vsapi) {
    VSNodePtr node(vsapi->propGetNode(in, "clip", 0, nullptr), {vsapi});
    const VSVideoInfo *vi = vsapi->getVideoInfo(node.get());

    if (!isConstantFormat(vi)) {
        vsapi->setError(out, "Tweak: only clips with constant format are accepted");
        return;
    }
    const VSFormat *fi = vi->format;
    if (fi->colorFamily == cmRGB || fi->colorFamily == cmCompat) {
        vsapi->setError(out, "Tweak: RGB and Compat clips are not accepted");
        return;
    }
    const bool isInt8 = (fi->sampleType == stInteger && fi->bytesPerSample == 1);
    const bool isInt16 = (fi->sampleType == stInteger && fi->bytesPerSample == 2 &&
                          fi->bitsPerSample >= 9 && fi->bitsPerSample <= 16);
    const bool isFloat32 = (fi->sampleType == stFloat && fi->bytesPerSample == 4);
    if (!isInt8 && !isInt16 && !isFloat32) {
        vsapi->setError(out, "Tweak: only 8-16 bit integer and 32-bit float formats are supported");
        return;
    }

    int err = 0;
    double hue = vsapi->propGetFloat(in, "hue", 0, &err);
    if (err) hue = 0.0;

    double sat = vsapi->propGetFloat(in, "sat", 0, &err);
    if (err) sat = 1.0;

    double bright = vsapi->propGetFloat(in, "bright", 0, &err);
    const bool hasBright = (err == 0);
    if (err) bright = 0.0;

    double cont = vsapi->propGetFloat(in, "cont", 0, &err);
    const bool hasCont = (err == 0);
    if (err) cont = 1.0;

    int coringInt = static_cast<int>(vsapi->propGetInt(in, "coring", 0, &err));
    const bool coring = (err != 0) ? true : (coringInt != 0);

    std::vector<double> lumaAdjust;
    const int numLuma = vsapi->propNumElements(in, "luma");
    if (numLuma > 0) {
        const double *arr = vsapi->propGetFloatArray(in, "luma", &err);
        if (!err && arr) {
            lumaAdjust.assign(arr, arr + numLuma);
        }
    }

    // Apply chroma rotation via std.Expr when requested on non-Gray clips
    if ((hue != 0.0 || sat != 1.0) && fi->colorFamily != cmGray && fi->numPlanes >= 3) {
        const double rad = toRadians(hue);
        node = tweakChroma(std::move(node), std::cos(rad) * sat, std::sin(rad) * sat,
                           fi, coring, core, out, vsapi);
        if (!node) return;
        vi = vsapi->getVideoInfo(node.get());
        fi = vi->format;
    }

    auto data = std::make_unique<TweakData>();
    data->vi = vi;
    data->vsapi = vsapi;
    data->bright = bright;
    data->cont = cont;
    data->lumaAdjust = std::move(lumaAdjust);
    data->hasLumaCurve = !data->lumaAdjust.empty();
    data->adjustLuma = hasBright || hasCont || data->hasLumaCurve;

    if (data->adjustLuma && fi->sampleType == stInteger) {
        const int bits = fi->bitsPerSample;
        const int shift = bits - 8;
        const int maxSample = (1 << bits) - 1;
        const int lumaMin = coring ? (16 << shift) : 0;
        const int lumaMax = coring ? (235 << shift) : maxSample;

        // If only legacy `luma` curve is passed without bright/cont, respect [0, maxSample]
        // when coring wasn't explicitly set? Match adjust.py semantics: clamp to [lumaMin, lumaMax]
        // when bright/cont/coring is active.
        const int clampLo = (hasBright || hasCont) ? lumaMin : 0;
        const int clampHi = (hasBright || hasCont) ? lumaMax : maxSample;

        if (isInt8) {
            data->lut8.resize(256);
            for (int i = 0; i <= maxSample; ++i) {
                double val = static_cast<double>(i);
                if (data->hasLumaCurve) {
                    val *= evalLumaCurveMult(val / static_cast<double>(maxSample),
                                             data->lumaAdjust);
                }
                if (hasBright || hasCont) {
                    val = (val - lumaMin) * cont + bright + lumaMin;
                }
                data->lut8[i] = static_cast<uint8_t>(roundAndClampInt(val, clampLo, clampHi));
            }
        } else {
            data->lut16.resize(static_cast<size_t>(maxSample) + 1);
            for (int i = 0; i <= maxSample; ++i) {
                double val = static_cast<double>(i);
                if (data->hasLumaCurve) {
                    val *= evalLumaCurveMult(val / static_cast<double>(maxSample),
                                             data->lumaAdjust);
                }
                if (hasBright || hasCont) {
                    val = (val - lumaMin) * cont + bright + lumaMin;
                }
                data->lut16[i] = static_cast<uint16_t>(roundAndClampInt(val, clampLo, clampHi));
            }
        }
    }

    data->node = node.release();
    vsapi->createFilter(in, out, "Tweak", tweakInit, tweakGetFrame, tweakFree,
                        fmParallel, 0, data.release(), core);
}

// ---------------------------------------------------------------------------
// RGB filter
// ---------------------------------------------------------------------------

struct RgbData {
    VSNodeRef *node = nullptr;
    const VSVideoInfo *vi = nullptr;
    const VSAPI *vsapi = nullptr;

    double gain[3] = {1.0, 1.0, 1.0};
    std::vector<uint8_t> lut8[3];
    std::vector<uint16_t> lut16[3];

    ~RgbData() {
        if (node && vsapi) vsapi->freeNode(node);
    }
};

void VS_CC rgbInit(VSMap *, VSMap *, void **instanceData,
                   VSNode *node, VSCore *, const VSAPI *vsapi) {
    auto *d = static_cast<RgbData *>(*instanceData);
    vsapi->setVideoInfo(d->vi, 1, node);
}

void VS_CC rgbFree(void *instanceData, VSCore *, const VSAPI *) {
    delete static_cast<RgbData *>(instanceData);
}

const VSFrameRef *VS_CC rgbGetFrame(int n, int activationReason,
                                    void **instanceData, void **,
                                    VSFrameContext *frameCtx,
                                    VSCore *core, const VSAPI *vsapi) {
    auto *d = static_cast<RgbData *>(*instanceData);

    if (activationReason == arInitial) {
        vsapi->requestFrameFilter(n, d->node, frameCtx);
        return nullptr;
    }

    if (activationReason != arAllFramesReady) {
        return nullptr;
    }

    const VSFrameRef *src = vsapi->getFrameFilter(n, d->node, frameCtx);
    const VSFormat *fi = d->vi->format;
    VSFrameRef *dst = vsapi->newVideoFrame(fi, d->vi->width, d->vi->height, src, core);

    for (int p = 0; p < 3; ++p) {
        const int w = vsapi->getFrameWidth(src, p);
        const int h = vsapi->getFrameHeight(src, p);
        const int srcStride = vsapi->getStride(src, p);
        const int dstStride = vsapi->getStride(dst, p);
        const uint8_t *sptr = vsapi->getReadPtr(src, p);
        uint8_t *dptr = vsapi->getWritePtr(dst, p);

        if (d->gain[p] == 1.0) {
            vs_bitblt(dptr, dstStride, sptr, srcStride,
                      static_cast<size_t>(w) * fi->bytesPerSample, h);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 1) {
            applyLutPlane(sptr, srcStride, dptr, dstStride, w, h, d->lut8[p]);
        } else if (fi->sampleType == stInteger && fi->bytesPerSample == 2) {
            applyLutPlane(sptr, srcStride, dptr, dstStride, w, h, d->lut16[p]);
        } else if (fi->sampleType == stFloat && fi->bytesPerSample == 4) {
            applyFloatAffinePlane(sptr, srcStride, dptr, dstStride, w, h,
                                  static_cast<float>(d->gain[p]), 0.0f, 0.0f, 1.0f);
        }
    }

    vsapi->freeFrame(src);
    return dst;
}

void VS_CC rgbCreate(const VSMap *in, VSMap *out, void *,
                     VSCore *core, const VSAPI *vsapi) {
    VSNodePtr node(vsapi->propGetNode(in, "clip", 0, nullptr), {vsapi});
    const VSVideoInfo *vi = vsapi->getVideoInfo(node.get());

    if (!isConstantFormat(vi)) {
        vsapi->setError(out, "RGB: only clips with constant format are accepted");
        return;
    }

    if (vi->format->colorFamily != cmRGB) {
        VSPlugin *resize = vsapi->getPluginById("com.vapoursynth.resize", core);
        if (!resize) {
            vsapi->setError(out, "RGB: resize plugin (com.vapoursynth.resize) not found");
            return;
        }
        VSMapPtr args(vsapi->createMap(), {vsapi});
        vsapi->propSetNode(args.get(), "clip", node.get(), paReplace);
        vsapi->propSetInt(args.get(), "format", pfRGB24, paReplace);
        vsapi->propSetInt(args.get(), "matrix_in", 1, paReplace);

        VSMapPtr image(vsapi->invoke(resize, "Spline36", args.get()), {vsapi});
        if (const char *err = vsapi->getError(image.get())) {
            vsapi->setError(out, err);
            return;
        }
        node.reset(vsapi->propGetNode(image.get(), "clip", 0, nullptr));
        vi = vsapi->getVideoInfo(node.get());
    }

    const VSFormat *fi = vi->format;
    const bool isInt8 = (fi->sampleType == stInteger && fi->bytesPerSample == 1);
    const bool isInt16 = (fi->sampleType == stInteger && fi->bytesPerSample == 2 &&
                          fi->bitsPerSample >= 9 && fi->bitsPerSample <= 16);
    const bool isFloat32 = (fi->sampleType == stFloat && fi->bytesPerSample == 4);
    if (!isInt8 && !isInt16 && !isFloat32) {
        vsapi->setError(out, "RGB: only 8-16 bit integer and 32-bit float RGB formats are supported");
        return;
    }

    int err = 0;
    double red = vsapi->propGetFloat(in, "red", 0, &err);
    if (err) red = 1.0;
    double green = vsapi->propGetFloat(in, "green", 0, &err);
    if (err) green = 1.0;
    double blue = vsapi->propGetFloat(in, "blue", 0, &err);
    if (err) blue = 1.0;

    auto data = std::make_unique<RgbData>();
    data->vi = vi;
    data->vsapi = vsapi;
    data->gain[0] = red;
    data->gain[1] = green;
    data->gain[2] = blue;

    if (fi->sampleType == stInteger) {
        const int maxSample = (1 << fi->bitsPerSample) - 1;
        for (int p = 0; p < 3; ++p) {
            if (isInt8) {
                data->lut8[p].resize(256);
                for (int i = 0; i <= maxSample; ++i) {
                    data->lut8[p][i] = static_cast<uint8_t>(
                        roundAndClampInt(i * data->gain[p], 0, maxSample));
                }
            } else {
                data->lut16[p].resize(static_cast<size_t>(maxSample) + 1);
                for (int i = 0; i <= maxSample; ++i) {
                    data->lut16[p][i] = static_cast<uint16_t>(
                        roundAndClampInt(i * data->gain[p], 0, maxSample));
                }
            }
        }
    }

    data->node = node.release();
    vsapi->createFilter(in, out, "RGB", rgbInit, rgbGetFrame, rgbFree,
                        fmParallel, 0, data.release(), core);
}

} // namespace

VS_EXTERNAL_API(void)
VapourSynthPluginInit(VSConfigPlugin configFunc,
                      VSRegisterFunction registerFunc,
                      VSPlugin *plugin) {
    configFunc("xyz.noctem.tweak", "tweak",
               "Filter for luma and chroma adjustment",
               VAPOURSYNTH_API_VERSION, 1, plugin);
    registerFunc("Tweak",
                 "clip:clip;sat:float:opt;hue:float:opt;bright:float:opt;"
                 "cont:float:opt;coring:int:opt;luma:float[]:opt;",
                 tweakCreate, nullptr, plugin);
    registerFunc("RGB",
                 "clip:clip;red:float:opt;green:float:opt;blue:float:opt;",
                 rgbCreate, nullptr, plugin);
}