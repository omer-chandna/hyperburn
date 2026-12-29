cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED HYPERBURN_VERSION)
  set(HYPERBURN_VERSION 0.0.0)
endif()

# HYPERBURN_VERSION is numeric (project(VERSION) rejects pre-release suffixes);
# HYPERBURN_VERSION_FULL carries the complete Cargo version string.
if(NOT DEFINED HYPERBURN_VERSION_FULL)
  set(HYPERBURN_VERSION_FULL ${HYPERBURN_VERSION})
endif()

project(hyperburn_native VERSION ${HYPERBURN_VERSION} LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(HYPERBURN_CUDA "Build the CUDA plugin (hyperburn_cuda shared library)" OFF)
set(HYPERBURN_CUDA_ARCHS "native" CACHE STRING "CUDA architectures for hyperburn_cuda (CMake syntax)")

# CPU expert kernels, compiled into both the static library and the CUDA plugin. AVX2 and AVX-512 live in files with
# their own flags, called only after a CPUID check.
include(CheckCXXSourceCompiles)
check_cxx_source_compiles("
  #if !(defined(__x86_64__) || defined(_M_X64)) || defined(_M_ARM64EC)
  #error not x86-64
  #endif
  int main() { return 0; }" HYPERBURN_TARGET_X86_64)
set(HYPERBURN_CPU_SOURCES cpu/dispatch.cpp cpu/expert_act.cpp cpu/expert_pool.cpp cpu/expert_scalar.cpp
  cpu/stand_in.cpp core/ref/quant_ref.cpp)
if(HYPERBURN_TARGET_X86_64)
  list(APPEND HYPERBURN_CPU_SOURCES cpu/expert_avx2.cpp cpu/expert_avx512.cpp)
endif()
# Their bits are defined step by step, so the compiler must never fuse a multiply and an add by itself.
if(MSVC)
  # With a Visual Studio generator the cmake crate overwrites CMAKE_CXX_FLAGS_<CONFIG>, and /O2 with it. Without /O2 the
  # kernels are more than 10 times slower, so ask for it here (not in Debug, whose /RTC1 excludes it).
  set(HYPERBURN_CPU_FLAGS /fp:precise "$<$<NOT:$<CONFIG:Debug>>:/O2;/Ob2>")
else()
  set(HYPERBURN_CPU_FLAGS -ffp-contract=off)
endif()
set_source_files_properties(${HYPERBURN_CPU_SOURCES} PROPERTIES COMPILE_OPTIONS "${HYPERBURN_CPU_FLAGS}")
if(HYPERBURN_TARGET_X86_64)
  set_source_files_properties(cpu/dispatch.cpp cpu/expert_act.cpp PROPERTIES COMPILE_DEFINITIONS HYPERBURN_CPU_X86)
  if(MSVC)
    set(HYPERBURN_AVX2_FLAGS /arch:AVX2)
    set(HYPERBURN_AVX512_FLAGS /arch:AVX512)
  else()
    set(HYPERBURN_AVX2_FLAGS -mavx2 -mfma -mf16c)
    set(HYPERBURN_AVX512_FLAGS ${HYPERBURN_AVX2_FLAGS} -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni)
  endif()
  set_property(SOURCE cpu/expert_avx2.cpp APPEND PROPERTY COMPILE_OPTIONS ${HYPERBURN_AVX2_FLAGS})
  set_property(SOURCE cpu/expert_avx512.cpp APPEND PROPERTY COMPILE_OPTIONS ${HYPERBURN_AVX512_FLAGS})
endif()

add_library(hyperburn_native STATIC core/version.cpp core/error.cpp core/registry.cpp core/toy_engine.cpp
  core/ple_hash.cpp core/host_ram.cpp core/ram_cache.cpp ${HYPERBURN_CPU_SOURCES})
target_include_directories(hyperburn_native PUBLIC include PRIVATE . cuda)
target_compile_definitions(hyperburn_native PRIVATE HYPERBURN_VERSION_STRING="${HYPERBURN_VERSION_FULL}")
# The expert pool starts threads. crates/hyperburn-sys/build.rs repeats this for the final link.
find_package(Threads REQUIRED)
target_link_libraries(hyperburn_native PUBLIC Threads::Threads)

install(TARGETS hyperburn_native ARCHIVE DESTINATION lib)

if(HYPERBURN_CUDA)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)
  set(CMAKE_CUDA_ARCHITECTURES ${HYPERBURN_CUDA_ARCHS})
  enable_language(CUDA)
  find_package(CUDAToolkit 12.8 REQUIRED)

  # core/error.cpp gives the plugin its own hyperburn_last_error (exported: HYPERBURN_BUILDING_PLUGIN).
  add_library(hyperburn_cuda SHARED
    cuda/plugin.cu
    engines/qwen35/qwen35_cuda.cu
    engines/qwen4exp/qwen4exp_cuda.cu
    core/error.cpp
    core/host_ram.cpp
    ${HYPERBURN_CPU_SOURCES})
  # qwen4exp reproduces llama.cpp's -use_fast_math arithmetic (ruling PF5); qwen35's TU stays untouched.
  set_source_files_properties(engines/qwen4exp/qwen4exp_cuda.cu PROPERTIES
    COMPILE_OPTIONS "--use_fast_math")
  target_include_directories(hyperburn_cuda PRIVATE include cuda core .)
  target_compile_definitions(hyperburn_cuda PRIVATE HYPERBURN_BUILDING_PLUGIN)
  # nvcc flags of the port source (qwen-coder-kernel 8461273, CMakeLists.txt): the CMake defaults of its Release
  # build (MSVC: -Xcompiler="-O2 -Ob2" -DNDEBUG; nvcc optimizes device code at -O3 by default) plus
  #   --generate-line-info -Xcompiler=/EHsc
  # and no separable compilation. Cargo's debug builds use RelWithDebInfo, which changes only host flags
  # (-Zi -O2 -Ob1 / -O2 -g), so device code is the same in both profiles.
  target_compile_options(hyperburn_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--generate-line-info>
    $<$<AND:$<COMPILE_LANGUAGE:CUDA>,$<CXX_COMPILER_ID:MSVC>>:-Xcompiler=/EHsc>)
  target_link_libraries(hyperburn_cuda PRIVATE CUDA::cudart_static CUDA::cublas Threads::Threads)
  set_target_properties(hyperburn_cuda PROPERTIES
    CUDA_VISIBILITY_PRESET hidden
    CXX_VISIBILITY_PRESET hidden
    CUDA_SEPARABLE_COMPILATION OFF)
  if(UNIX AND NOT APPLE)
    set_target_properties(hyperburn_cuda PROPERTIES
      BUILD_RPATH "$ORIGIN"
      INSTALL_RPATH "$ORIGIN")
  endif()

  install(TARGETS hyperburn_cuda RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
endif()
