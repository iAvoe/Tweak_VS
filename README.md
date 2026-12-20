# Tweak — VapourSynth luma and chroma adjustment filter

A port of the AviSynth `Tweak()` filter to the VapourSynth v4 API, plus an RGB per-channel gain filter. The plugin is a single library (`tweak.dll` / `libtweak.so` / `libtweak.dylib`, API R4, entry point `VapourSynthPluginInit2`); SIMD kernels are split per platform into static libraries and selected at run time from the CPU. This project is built on top of [Noctem/vapoursynth-tweak](https://github.com/Noctem/vapoursynth-tweak).

- Runtime: VapourSynth API R4 (`xyz.noctem.tweak`, namespace `tweak`)
- Build: Meson + C++17; MSVC, MinGW/GCC or Clang; no link dependency on the VapourSynth library
- The plugin imports only system DLLs: the MSVC runtime is linked statically (`-Db_vscrt=mt`), MinGW builds link `-static`, so nothing extra ships next to the DLL
- The `Tweak` hue/saturation path delegates to the built-in `std` plugin (`ShufflePlanes` + `Expr`); the `RGB` filter converts non-RGB input with the built-in `resize` plugin (`Spline36`)

## Parameters

```python
clip = core.tweak.Tweak(clip, sat, hue, bright, cont, coring, luma)
clip = core.tweak.RGB(clip, red, green, blue)
```

| Parameter        | Type    | Default  | Description                                                                                                                              |
|------------------|---------|----------|------------------------------------------------------------------------------------------------------------------------------------------|
| `clip`           | —       | —        | Video source variable                                                                                                                    |
| `sat`            | float   | `1.0`    | Chroma saturation multiplier (applied with `hue` as a rotation around 128)                                                               |
| `hue`            | float   | `0.0`    | Chroma rotation angle in degrees                                                                                                         |
| `bright`         | float   | `0.0`    | Luma brightness offset, applied around the coring black level                                                                            |
| `cont`           | float   | `1.0`    | Luma contrast multiplier                                                                                                                 |
| `coring`         | int     | `true`   | Clamp to the broadcast-safe range: luma `16..235`, chroma `16..240` (scaled to bitdepth)                                                 |
| `luma`           | float[] | none     | Legacy piecewise-linear luma gain curve; each entry is a percentage (-100..); positions are evenly spaced over the normalized luma range |
| `red green blue` | float   | `1.0`    | `RGB` only: per-plane gain multipliers, applied as a round-half clamped LUT                                                              |

> Unlike the [ColorBalance](https://github.com/iAvoe/ColorBalance_VS_AVS_Plus) project replacing `coring` to `range`, this project kept coring to better mimic the original AviSynth filter
>
> So it's a design choice, and can be changed or fitted to use `range` if needed.

### Behavior

- **Input formats (`Tweak`)**: non-RGB clips (YUV and gray), 8-bit integer, 9–16-bit integer and 32-bit float. RGB clips are rejected — use `RGB` for those.
- **Input formats (`RGB`)**: any constant-format clip; non-RGB input is converted to RGB24 via `resize.Spline36`, then the gain LUT is applied per plane. 8/16-bit integer and 32-bit float RGB are supported natively.
- **Luma math**: `val = (val - black) * cont + bright + black` with `black = 16 << (bits-8)` when `coring` is on, else `0`; the legacy `luma` curve multiplies the normalized value before that. 8-bit uses a scalar 256-entry LUT, 9–16-bit a vectorized LUT lookup, float a SIMD affine (no curve) or scalar double math (curve).
- **Hue/sat**: `U' = (U - c) * cos(hue) * sat - (V - c) * sin(hue) * sat + c`, `V'` with the opposite sign, where `c = 128 << (bits-8)`; results clamped to `16..240` (scaled) when `coring` is on. Skipped for gray clips and when `sat == 1 && hue == 0`.
- **Frame properties**: copied via `newVideoFrame(..., src, core)`; the filter runs under `fmParallel` and its state is read-only after creation.

### Examples

```python
import vapoursynth as vs
core = vs.core
core.std.LoadPlugin(path=r"tweak.dll")   # autoloaded from a wheel install: skip this

clip = core.lsmas.LWLibavSource(r"input.mkv")

clip = core.tweak.Tweak(clip)                                   # identity / defaults
clip = core.tweak.Tweak(clip, bright=10.0, cont=1.5)            # luma only
clip = core.tweak.Tweak(clip, hue=90.0, sat=1.5)                # chroma rotation
clip = core.tweak.Tweak(clip, luma=[20.0, -10.0, 5.0])          # legacy curve
clip = core.tweak.RGB(clip, red=1.3, green=0.7, blue=1.0)       # per-channel gain
```

## Build

The build uses [Meson](https://mesonbuild.com) (`pip install meson ninja`) and a C++17 compiler:

```shell
meson setup build
meson compile -C build
meson test -C build
python test/test_tweak.py        # end-to-end against the installed core; pass a plugin path as argv[1]
```

- Windows: `build\tweak.dll` (x64; MSVC with a static runtime via `meson setup build --vsenv -Db_vscrt=mt`, or MinGW with `-static` link arguments)
- Linux / macOS: `build/libtweak.so` / `build/libtweak.dylib`
- The API 4 headers are part of the repo (`vapoursynth/`), ensuring reproducible builds
- Python wheel: `pip wheel .` (meson-python, `-Dpython_package=true`); the plugin is installed into `site-packages/vapoursynth/plugins`, where the VapourSynth PyPI package autoloads it

### Release builds

`.github/workflows/build.yml` builds, tests and packages the plugin on GitHub Actions for Windows x64, Windows ARM64 (core test only — no ARM wheel on PyPI), Linux x86_64, Linux aarch64 (both manylinux_2_28) and macOS arm64. Each platform produces a wheel (`vapoursynth_tweak-<version>-py3-none-<platform>.whl`) and a zip with the bare plugin file (`Tweak-<version>-<platform>.zip`); a `v*` tag attaches both to a GitHub release.

### SIMD

| Platform | Levels            | Selection                                |
|----------|-------------------|------------------------------------------|
| x86-64   | scalar, AVX, AVX2 | at run time from the CPU                 |
| AArch64  | scalar, NEON      | NEON always (baseline), scalar otherwise |

Each level is a separate static library compiled with its own instruction-set flags (`/arch:AVX`, `/arch:AVX2`, `-mavx`…), so no wider instruction is ever emitted for the baseline code. The 8-bit LUT stays scalar (there is no cheap 256-entry vector gather); the 16-bit LUT uses an AVX2 `vpgatherdd` table lookup / NEON table lookup; the float affine uses AVX/NEON. Floating-point contraction (FMA) is disabled so every level returns exactly the pixels of the scalar code; `meson test` verifies this byte for byte on the build machine.

## Tests

- `test/test_kernels.cpp` (`meson test`): no host needed. Runs every SIMD kernel against the scalar code on random and edge-case planes (all supported bitdepths, odd widths, LUT boundary values) and compares byte for byte.
- `test/test_tweak.py`: end-to-end against the installed VapourSynth core (R73 tested). Builds a deterministic ramp clip and compares `Tweak`/`RGB` output planes against an independent Python reference: exact match for the LUT, float affine and float curve paths, ±1 tolerance for the `std.Expr` chroma rotation (rounding differences). Covers identity, bright/cont/coring at 8 and 10 bit, luma curves (8-bit and float), hue/sat, and RGB gains (RGB24 direct, native RGB48). 20 checks, 0 failures.

## File description

| File                                                 | Description                                                                                     |
|------------------------------------------------------|-------------------------------------------------------------------------------------------------|
| `src/tweak_vs.cpp`                                   | VapourSynth API v4 frontend: parameter parsing, `Tweak`/`RGB` filters, `VapourSynthPluginInit2` |
| `src/tweak_simd.h` / `src/tweak_simd.cpp`            | Kernel interface, CPU detection (`DetectX86Level`), scalar reference kernels, LUT builders      |
| `src/tweak_x86_avx.cpp`                              | x86-64 AVX kernels (float affine)                                                               |
| `src/tweak_x86_avx2.cpp`                             | x86-64 AVX2 kernels (16-bit LUT gather, float affine)                                           |
| `src/tweak_neon.cpp`                                 | AArch64 NEON kernels                                                                            |
| `meson.build`, `meson_options.txt`, `pyproject.toml` | Build and Python wheel definition                                                               |
| `.github/workflows/build.yml`                        | CI: build, test and package for five platforms                                                  |
| `test/`                                              | Kernel consistency (`meson test`) and end-to-end VapourSynth tests                              |
| `tweak.cpp`                                          | Original single-file source, reference only, not part of the build                              |
| `vapoursynth/`                                       | Bundled VapourSynth API 4 headers                                                               |

---

## License and Credit

1. Licensed under the Mozilla Public License 2.0 (`LICENSE.txt`).
2. I do not consider myself the author of this project. The code for this project was primarily written using the AI model Qwen4-35b-a3b-Ukisai-GSQ-RCO-IQ3_s (vibe coding).
3. I was mainly responsible for planning, documentation, research, and testing; I did not write any code.