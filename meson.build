project('tweak', 'cpp',
  default_options : ['buildtype=release', 'b_ndebug=if-release', 'cpp_std=c++17'],
  meson_version : '>=0.63.0',
  version : '0.3'
)

# One plugin file for the VapourSynth API 4 entry point (VapourSynthPluginInit2).
# The API 4 headers are bundled (same layout as the VapourSynth SDK) and there
# is no link dependency on libvapoursynth: the plugin exports
# VapourSynthPluginInit2 and the host loads it at runtime.
incs = include_directories('vapoursynth', 'src')

cxx = meson.get_compiler('cpp')
cpu = host_machine.cpu_family()
msvc = cxx.get_argument_syntax() == 'msvc'

# The float math has to give the same result in the scalar code and in every
# SIMD kernel: no fused multiply-add, strict IEEE.
if msvc
  add_project_arguments('/fp:precise', language : 'cpp')
else
  add_project_arguments('-Wall', '-ffp-contract=off', language : 'cpp')
  # The plugin is a shared module: it must link against the dynamic runtime.
  # Full static linking (-static) drags the static-only startup files
  # (crtbeginT.o) and libc.a into the .so and fails to link; the system
  # libstdc++/libc++ is present everywhere the plugin runs.
endif

# Each SIMD level is its own static library so that only its kernels are built
# with the wider instruction set; the level is picked at run time.
simd_libs = []

if cpu == 'x86_64' or cpu == 'x86'
  # The AVX level needs SSSE3 for the 8-bit LUT lookups; every AVX CPU has it.
  simd_libs += static_library('tweak_avx', 'src/tweak_x86_avx.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX'] : ['-mavx', '-mssse3'],
    gnu_symbol_visibility : 'hidden')
  simd_libs += static_library('tweak_avx2', 'src/tweak_x86_avx2.cpp',
    include_directories : incs,
    cpp_args : msvc ? ['/arch:AVX2'] : ['-mavx2'],
    gnu_symbol_visibility : 'hidden')
elif cpu == 'aarch64'
  # NEON is baseline on AArch64: no extra flags needed.
  simd_libs += static_library('tweak_neon', 'src/tweak_neon.cpp',
    include_directories : incs,
    gnu_symbol_visibility : 'hidden')
endif

core = static_library('tweak_core', 'src/tweak_simd.cpp',
  include_directories : incs,
  link_with : simd_libs,
  gnu_symbol_visibility : 'hidden')

# VapourSynth only autoloads *.dylib on macOS, while Meson defaults to *.so for modules.
module_kwargs = {}
if host_machine.system() == 'darwin'
  module_kwargs += {'name_suffix' : 'dylib'}
endif

if get_option('python_package')
  # Same layout as the VapourSynth PyPI package autoloads from: site-packages/vapoursynth/plugins
  py = import('python').find_installation(pure : false)
  install_dir = join_paths(py.get_install_dir(), 'vapoursynth', 'plugins')
else
  install_dir = join_paths(get_option('prefix'), get_option('libdir'), 'vapoursynth')
endif

shared_module('tweak', 'src/tweak_vs.cpp',
  include_directories : incs,
  link_with : core,
  name_prefix : '',
  install : true,
  install_dir : install_dir,
  gnu_symbol_visibility : 'hidden',
  kwargs : module_kwargs
)

# Host-independent check: every SIMD kernel against the scalar code.
test_core = executable('test_kernels', 'test/test_kernels.cpp',
  include_directories : incs,
  link_with : core)
test('kernels', test_core)