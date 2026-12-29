# q4_hip_shim.cmake - which hip_compat shim a q4-lite HIP build uses, and the definitions that go with it.
#
# A q4-lite HIP build on RDNA (the default, Q4LITE_HIP_ARCH gfx10xx..gfx12xx) uses include/strata/hip_compat:
# wave32 cards, and STRATA_WMMA_GFX11 gives the gfx11 WMMA kernels.  On gfx906 (Q4LITE_GFX906) it uses the engine's
# include/strata/platform/hip_compat instead: a 64-lane wavefront where a CUDA warp is a logical 32-lane half
# (strata_hip.h's contract), and there is no gfx11 WMMA to ask for.
#
# Included by CMakeLists.txt and by tests/cmake/q4lite_gfx906_configure_test.cmake, which checks both settings
# and the option's rules without a HIP compiler.

# -> _q4_hip_compat_dir (the include directory) and _q4_hip_compat_defs (the target definitions)
macro(q4lite_hip_shim)
  if(Q4LITE_GFX906)
    set(_q4_hip_compat_dir "${engine_root}/include/strata/platform/hip_compat")
    set(_q4_hip_compat_defs STRATA_USE_HIP=1 STRATA_HIP_GFX906=1)
  else()
    set(_q4_hip_compat_dir "${engine_root}/include/strata/hip_compat")
    set(_q4_hip_compat_defs STRATA_USE_HIP=1 STRATA_WMMA_GFX11=1)
  endif()
endmacro()

# The option's own rules: a gfx906 build is a HIP build, and for gfx906 only.  -> _q4_gfx906_error, empty when the
# settings are consistent (the caller turns it into a FATAL_ERROR; a configure-only test reads it).
macro(q4lite_gfx906_validate)
  set(_q4_gfx906_error "")
  if(Q4LITE_GFX906)
    if(NOT Q4LITE_HIP)
      set(_q4_gfx906_error "Q4LITE_GFX906 needs Q4LITE_HIP=ON (the gfx906 build is a HIP build through the platform hip_compat)")
    elseif(NOT "${Q4LITE_HIP_ARCH}" STREQUAL "gfx906")
      set(_q4_gfx906_error "Q4LITE_GFX906 is the gfx906 build: Q4LITE_HIP_ARCH must be gfx906, not '${Q4LITE_HIP_ARCH}'")
    endif()
  endif()
endmacro()
