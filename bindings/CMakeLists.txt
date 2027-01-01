cmake_minimum_required(VERSION 3.5.1)
cmake_policy(SET CMP0069 NEW)
set(CMAKE_POLICY_DEFAULT_CMP0069 NEW)

if(NOT DEFINED CMAKE_C_COMPILER)
    set(CMAKE_C_COMPILER "/usr/bin/clang")
    set(CMAKE_CXX_COMPILER "/usr/bin/clang++")
endif()

project(slimt-sys CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)

# Optional C++ link-time optimization. Off by default to match bergamot, but
# turn-on-able for benchmarking or production builds where the longer link
# time is acceptable. Honors CMP0069 NEW so it propagates to all targets
# created after this point (ruy, our shim).
if(SLIMT_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT _slimt_ipo_supported OUTPUT _slimt_ipo_msg)
  if(_slimt_ipo_supported)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
    # Emit fat LTO objects so the resulting .a has both bytecode for
    # cross-TU optimization AND a normal object section the system linker can
    # consume when rustc later links the static archive into the final
    # binary. Without -ffat-lto-objects, rust-lld can't see the C symbols
    # because they only exist as LLVM bitcode.
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -ffat-lto-objects")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffat-lto-objects")
    message(STATUS "slimt-sys: IPO/LTO enabled (fat objects)")
  else()
    message(WARNING "slimt-sys: IPO/LTO requested but not supported: ${_slimt_ipo_msg}")
  endif()
endif()

# cpuinfo's utils.h calls _BitScanReverse under _MSC_VER without including
# <intrin.h>; clang-cl rejects that. cpuinfo is an upstream submodule two levels
# down (ruy -> cpuinfo), so force the include from here instead of forking it.
if(MSVC)
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} /FIintrin.h")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /FIintrin.h")
endif()

# Size / reproducibility / perf flags ported from bergamot-sys's CMakeLists so
# the resulting .a behaves the same way ours used to:
#   * -fdebug-prefix-map + -Wno-builtin-macro-redefined: keep paths and
#     __FILE__ macros stable across build dirs (reproducible builds)
#   * -ffunction-sections -fdata-sections -fvisibility=hidden
#     -fvisibility-inlines-hidden + linker --gc-sections / --strip-all: drop
#     unreferenced symbols and debug info from the final shared object
#   * -g0 / -s: no debug info; let the linker strip
# A C++ side LTO toggle is intentionally not enabled (matches bergamot — it's
# commented out there). Rust-side LTO is on via Cargo.toml [profile.release].
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fdebug-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=. -Wno-builtin-macro-redefined")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fdebug-prefix-map=${CMAKE_CURRENT_SOURCE_DIR}=. -Wno-builtin-macro-redefined")
set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -ffunction-sections -fdata-sections -fvisibility=hidden")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden")
if(SLIMT_PROFILE_BUILD)
  # Keep frame pointers + DWARF info so `perf record --call-graph=dwarf` can
  # produce useful flamegraphs. Skip --strip-all so symbols survive.
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g -fno-omit-frame-pointer")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g -fno-omit-frame-pointer")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--gc-sections")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--gc-sections")
else()
  set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -g0 -s")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -g0 -s")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -Wl,--gc-sections -Wl,--strip-all")
  set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -Wl,--gc-sections -Wl,--strip-all")
endif()

# No -march here: under clang-cl, `-march=` silently overrides a later
# `/arch:AVX2`, so setting a baseline globally would strip AVX2/AVX512 from
# ruy's per-target kernel translation units. ruy then reports no built SIMD path
# and dispatches to its kStandardCpp reference kernel, ~75x slower, with no
# diagnostic.
add_subdirectory(${RUY_SOURCE_DIR} ruy EXCLUDE_FROM_ALL)

add_library(ruy_shim STATIC ruy_shim.cpp)
target_link_libraries(ruy_shim PRIVATE ruy)

install(TARGETS ruy_shim ARCHIVE DESTINATION lib)
