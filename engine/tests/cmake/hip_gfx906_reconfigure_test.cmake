# Configure-only check (no build, no GPU): two configures of the q4_lite gfx906 compat build in the same
# binary directory must produce the same compile commands and the same relevant cache entries.
# Run inside a HIP-capable environment as
#   cmake -P engine/tests/cmake/hip_gfx906_reconfigure_test.cmake
# It skips (reports NOT RUN) when hipcc is not on PATH.
get_filename_component(_here "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
get_filename_component(_engine "${_here}/../.." ABSOLUTE)
if(NOT DEFINED WORK_DIR)
  set(WORK_DIR "${CMAKE_BINARY_DIR}/hip_gfx906_reconfigure_test")
endif()

find_program(_hipcc NAMES hipcc)
if(NOT _hipcc)
  message(STATUS "hip_gfx906_reconfigure: NOT RUN (hipcc not found)")
  return()
endif()

set(_prefix "")
foreach(_p /opt/rocm /usr/local/rocm)
  if(EXISTS "${_p}/lib/cmake/hip/hip-config.cmake")
    set(_prefix "${_p}")
    break()
  endif()
endforeach()

function(_relevant_cache out)
  file(READ "${WORK_DIR}/CMakeCache.txt" _cache)
  set(_text "")
  foreach(_key STRATA_ENABLE_CUDA STRATA_ENABLE_HIP STRATA_HIP_GFX906 STRATA_GEOMETRY)
    string(REGEX MATCH "(^|\n)${_key}:[^\n]*" _line "${_cache}")
    string(STRIP "${_line}" _line)
    string(APPEND _text "${_line}\n")
  endforeach()
  set(${out} "${_text}" PARENT_SCOPE)
endfunction()

file(REMOVE_RECURSE "${WORK_DIR}")
set(_args
  -S "${_engine}"
  -B "${WORK_DIR}"
  -DCMAKE_BUILD_TYPE=Release
  -DSTRATA_BUILD_TESTS=OFF
  -DSTRATA_GEOMETRY=q4_lite
  -DSTRATA_HIP_GFX906=ON
  "-DCMAKE_HIP_ARCHITECTURES=gfx906;gfx1100"
  -DCMAKE_EXPORT_COMPILE_COMMANDS=ON)
if(_prefix)
  list(APPEND _args "-DCMAKE_PREFIX_PATH=${_prefix}")
endif()

execute_process(COMMAND "${CMAKE_COMMAND}" ${_args}
  RESULT_VARIABLE _rc1 OUTPUT_VARIABLE _out1 ERROR_VARIABLE _err1)
if(NOT _rc1 EQUAL 0)
  message(FATAL_ERROR "hip_gfx906_reconfigure: first configure failed (${_rc1})\n${_out1}\n${_err1}")
endif()
file(SHA256 "${WORK_DIR}/compile_commands.json" _hash1)
_relevant_cache(_cache1)

execute_process(COMMAND "${CMAKE_COMMAND}" ${_args}
  RESULT_VARIABLE _rc2 OUTPUT_VARIABLE _out2 ERROR_VARIABLE _err2)
if(NOT _rc2 EQUAL 0)
  message(FATAL_ERROR "hip_gfx906_reconfigure: second configure failed (${_rc2})\n${_out2}\n${_err2}")
endif()
file(SHA256 "${WORK_DIR}/compile_commands.json" _hash2)
_relevant_cache(_cache2)

if(NOT _hash1 STREQUAL _hash2)
  message(FATAL_ERROR "hip_gfx906_reconfigure: compile definitions changed between the first and second configure")
endif()
if(NOT _cache1 STREQUAL _cache2)
  message(FATAL_ERROR "hip_gfx906_reconfigure: relevant cache entries changed between configures\nfirst:\n${_cache1}\nsecond:\n${_cache2}")
endif()
file(REMOVE_RECURSE "${WORK_DIR}")
message(STATUS "hip_gfx906_reconfigure: the first and second configure agree (${_hash1})")
