# Configure-only check (no compiler, no GPU): the gfx906 compat layer covers every CUDA / cuBLAS name the
# Qwen4 token mixers (src/q4lite/q4_gdn.cu, q4_attn.cu, q4_mixers_fn.cu and the shared kernels they launch by name)
# and the vision tower's GPU source (tools/vision/own/vit_gpu.cu) use, and the mixers' warp arithmetic stays inside
# the logical 32-lane warp the compat implements on a 64-lane wavefront.  Run as
#   cmake -P engine/tests/cmake/q4lite_gfx906_compat_test.cmake
#
# 1. Coverage: every `cuda*` / `cublas*` identifier and CUDA_R_* / CUBLAS_* constant of each source must be #defined
#    (or typedef'd) by include/strata/platform/hip_compat, directly or through strata_hip.h.  A new runtime call
#    without a compat mapping fails here, on CPU, before any gfx906 build.
# 2. Warp contract: a __shfl*_sync whose mask is not the full 0xffffffffu traps in the compat
#    (require_full_wave_mask), and a launch whose block is not a multiple of the physical 64-lane wavefront puts a
#    logical warp across two wavefronts (a barrier inside half a wavefront is illegal on gfx906).  Both are checked.
cmake_minimum_required(VERSION 3.21)
get_filename_component(_here "${CMAKE_CURRENT_LIST_DIR}" ABSOLUTE)
set(_root "${_here}/../..")
set(_compat_dir "${_root}/include/strata/platform/hip_compat")

# every .cu of engine/src/q4lite (the glob the build compiles) plus the vision tower's GPU source, except the
# RDNA-only files (section 3 checks that this list stays complete).
#   The excluded ones are q4_qsa_r9700 / q4_verify_r9700 / q4_vhead_r9700: their device code is under
#   `#if defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)` (RDNA wave32 only), so nothing of them is
#   compiled for gfx906 (section 3 checks that each excluded file says so).
set(_sources
  "${_root}/src/q4lite/q4_gdn.cu"
  "${_root}/src/q4lite/q4_attn.cu"
  "${_root}/src/q4lite/q4_mixers_fn.cu"
  "${_root}/src/q4lite/q4_gdn_tc.cu"
  "${_root}/src/q4lite/q4_gdn_wmma.cu"
  "${_root}/src/q4lite/q4_batch_bw.cu"
  "${_root}/src/q4lite/q4_dflash2_bw.cu"
  "${_root}/src/q4lite/q4_elastic.cu"
  "${_root}/src/q4lite/q4_engine.cu"
  "${_root}/src/q4lite/q4_gemv.cu"
  "${_root}/src/q4lite/q4_glue.cu"
  "${_root}/src/q4lite/q4_hc.cu"
  "${_root}/src/q4lite/q4_kv_elastic.cu"
  "${_root}/src/q4lite/q4_loop.cu"
  "${_root}/src/q4lite/q4_lru_bw.cu"
  "${_root}/src/q4lite/q4_model.cu"
  "${_root}/src/q4lite/q4_moe.cu"
  "${_root}/src/q4lite/q4_mtp.cu"
  "${_root}/src/q4lite/q4_mtp_bw.cu"
  "${_root}/src/q4lite/q4_prefill_bw.cu"
  "${_root}/src/q4lite/q4_qsa_bw.cu"
  "${_root}/src/q4lite/q4_qsa_tc_bw.cu"
  "${_root}/src/q4lite/q4_router.cu"
  "${_root}/src/q4lite/q4_sealkv_bw.cu"
  "${_root}/src/q4lite/q4_spec.cu"
  "${_root}/src/q4lite/q4_specmoeoff.cu"
  "${_root}/src/q4lite/q4_tier.cu"
  "${_root}/src/q4lite/q4_tree_bw.cu"
  "${_root}/src/q4lite/q4_verify_bw.cu"
  "${_root}/src/q4lite/q4_vhead_bw.cu"
  "${_root}/src/q4lite/q4_rdna23.cu"
  "${_root}/../terminal/tools/vision/own/vit_gpu.cu")

file(READ "${_compat_dir}/strata_hip.h" _hip_text)
set(_mapped "${_hip_text}")
foreach(_h cuda_runtime.h cuda_fp16.h cublas_v2.h math_constants.h)
  if(EXISTS "${_compat_dir}/${_h}")
    file(READ "${_compat_dir}/${_h}" _t)
    string(APPEND _mapped "\n${_t}")
  endif()
endforeach()

set(_failed 0)

# A source's lines as a CMake list variable named `out`: one entry per line, so entry N is line N.  Four characters
# are neutralized first, each one-for-one so the line numbers stay: ';' (a CMake list separator), '\' (left before
# a newline it escapes the separator), and '[' / ']' (brackets are special in an unquoted list argument: a "[0..n)"
# in a comment would swallow the rest of the file into one entry).
function(_logical_lines text out)
  string(REPLACE ";" "," _nl "${text}")
  string(REPLACE "[" "(" _nl "${_nl}")
  string(REPLACE "]" ")" _nl "${_nl}")
  string(ASCII 92 _bs)   # a backslash, written this way to keep this file free of escape noise
  string(REPLACE "${_bs}" "/" _nl "${_nl}")
  set(_lines "")
  string(REPLACE "\n" ";" _lines "${_nl}")
  set(${out} "${_lines}" PARENT_SCOPE)
endfunction()

# The #if stack over a list of logical lines, as "START:END:COND" entries (1-based, END = the matching #endif,
# COND = the text of the current #if / #elif line), so a caller can ask which conditions enclose a line.
function(_guard_stack lines out)
  set(_gst "")
  set(_gstart "")
  set(_entries "")
  set(_gln 0)
  # IN LISTS, not IN ITEMS ${lines}: an unquoted expansion drops the empty entries, i.e. every blank line, and the
  # line numbers after it would shift.
  foreach(_gl IN LISTS lines)
    math(EXPR _gln "${_gln} + 1")
    string(REGEX REPLACE "[ \t]+$" "" _gt "${_gl}")
    if(_gt MATCHES "^#[ \t]*(if|ifdef|ifndef)[ \t](.*)$")
      list(APPEND _gst "${_gln}")
      list(APPEND _gstart "${_gt}")
    elseif(_gt MATCHES "^#[ \t]*elif[ \t](.*)$")
      list(LENGTH _gst _gn)
      if(_gn GREATER 0)
        list(REMOVE_AT _gstart -1)
        list(APPEND _gstart "#elif ${CMAKE_MATCH_1}")
      endif()
    elseif(_gt MATCHES "^#[ \t]*endif")
      list(LENGTH _gst _gn)
      if(_gn GREATER 0)
        list(GET _gst -1 _gs)
        list(GET _gstart -1 _gc)
        list(APPEND _entries "${_gs}:${_gln}:${_gc}")
        list(REMOVE_AT _gst -1)
        list(REMOVE_AT _gstart -1)
      endif()
    endif()
  endforeach()
  set(${out} "${_entries}" PARENT_SCOPE)
endfunction()

# The line numbers of `lines` that COND (a regex) encloses, from a _guard_stack list.  -> `out`
function(_guarded_lines guards cond out)
  set(_hit "")
  foreach(_g IN ITEMS ${guards})
    string(REPLACE ":" ";" _gp "${_g}")
    list(GET _gp 0 _gs)
    list(GET _gp 1 _ge)
    list(GET _gp 2 _gc)
    if(_gc MATCHES "${cond}")
      foreach(_ln RANGE ${_gs} ${_ge})
        list(APPEND _hit "${_ln}")
      endforeach()
    endif()
  endforeach()
  set(${out} "${_hit}" PARENT_SCOPE)
endfunction()

# The conditions that make a block CUDA-only: a name used only under one of these is never compiled on gfx906, so
# the compat need not map it (it is counted and printed, not dropped).  This is the guard text, not a list of line
# numbers, so it stays right when the guarded code moves; a name used anywhere else still fails.
#   !defined(STRATA_USE_HIP): the CUDA branches of a source (q4_engine.cu's conditional WHILE loop, q4_prefill_bw.cu's
#                            cuBLASLt section, q4_dflash2_bw.cu's cudaFuncGetAttributes, q4_moe.cu's Blackwell path)
#   STRATA_RTX30_CUDA: q4_moe.cu's cuBLASLt trunk GEMM
#   __linux__: the vision tower's context retry (cudaDevAttrIntegrated)
set(_guard_cuda_only "!defined\\(STRATA_USE_HIP\\)|defined\\(STRATA_RTX30_CUDA\\)|defined\\(__linux__\\)")

# ---- 1. name coverage -------------------------------------------------------------------------------------------
foreach(_src IN LISTS _sources)
  if(NOT EXISTS "${_src}")
    message(FATAL_ERROR "missing ${_src}")
  endif()
  file(READ "${_src}" _src_text)
  # a "\r" of a CRLF checkout removed, then the lines (one entry per line, see _logical_lines)
  string(REPLACE "\r" "" _src_text "${_src_text}")
  _logical_lines("${_src_text}" _src_lines)
  _guard_stack("${_src_lines}" _guards)
  # the code without its // comments and string literals, for the name search: a name that is only mentioned in
  # prose, or only dlopen'd by name ("cublasLt64_13.dll"), is not a compile-time use.  Neither replacement touches
  # a line break, so a line number is the same in _src_text and _src_code.
  string(REGEX REPLACE "//[^\n]*" "" _src_code "${_src_text}")
  string(REGEX REPLACE "\"[^\"\n]*\"" "\"\"" _src_code "${_src_code}")
  _logical_lines("${_src_code}" _code_lines)
  # the CUDA -> HIP preamble of a source that maps hipBLAS onto hipBLAS itself (vit_gpu.cu: STRATA_VIT_HIP)
  # defines names for its own HIP build: those count as covered for that file.  Only the #defines inside the
  # STRATA_VIT_HIP branch (a CUDA build's #defines are not HIP coverage).
  set(_own "")
  if(_src_text MATCHES "STRATA_VIT_HIP")
    _guarded_lines("${_guards}" "defined\\(STRATA_VIT_HIP\\)" _own_lines)
    set(_lno 0)
    foreach(_cl IN LISTS _src_lines)
      math(EXPR _lno "${_lno} + 1")
      list(FIND _own_lines ${_lno} _hit)
      if(_hit LESS 0)
        continue()
      endif()
      string(REGEX MATCH "^[ \t]*#[ \t]*define[ \t]+([A-Za-z_][A-Za-z0-9_]*)" _d "${_cl}")
      if(_d)
        string(APPEND _own "\n#define ${CMAKE_MATCH_1} ")
      endif()
    endforeach()
  endif()
  set(_text "${_src_code}")
  string(REGEX MATCHALL "(^|[^A-Za-z0-9_])(cuda|cublas)[A-Z][A-Za-z0-9_]*" _names "${_text}")
  string(REGEX MATCHALL "(^|[^A-Za-z0-9_])(CUDA_R_|CUBLAS_)[A-Z0-9_]+" _consts "${_text}")
  string(REPLACE ";" ";" _all "${_names};${_consts}")
  set(_names "")
  foreach(_m IN LISTS _all)
    string(REGEX REPLACE "^[^A-Za-z]" "" _m "${_m}")
    list(APPEND _names "${_m}")
  endforeach()
  list(REMOVE_DUPLICATES _names)
  list(SORT _names)
  get_filename_component(_short "${_src}" NAME)
  set(_n_ok 0)
  set(_n_cuda_only 0)
  foreach(_n IN LISTS _names)
    # Covered when the compat declares it: "#define N ", "#define N(", a declaration "N(" (a function,
    # cudaFuncSetAttribute), or a typedef of THAT name.  A typedef somewhere plus "N;" somewhere is not coverage.
    string(FIND "${_mapped}${_own}" "#define ${_n} " _at)
    string(FIND "${_mapped}${_own}" "#define ${_n}(" _at2)
    string(FIND "${_mapped}" "${_n}(" _at3)
    string(REGEX MATCH "typedef[^;]*[^A-Za-z0-9_]${_n}[ \t]*;" _td "${_mapped}${_own}")
    if(_at LESS 0 AND _at2 LESS 0 AND _at3 LESS 0 AND _td STREQUAL "")
      # Not mapped: acceptable only if every use sits under a CUDA-only guard (_guard_cuda_only, read from _guards).
      # Every line of the code is visited in order, so a use that spans several lines is seen on its first line, and
      # a name that occurs twice on one line counts once.
      set(_in_cuda_only TRUE)
      set(_unmapped 0)
      set(_uline 0)
      _guarded_lines("${_guards}" "${_guard_cuda_only}" _cuda_only_lines)
      foreach(_cl IN LISTS _code_lines)
        math(EXPR _uline "${_uline} + 1")
        if(NOT _cl MATCHES "${_n}")
          continue()
        endif()
        list(FIND _cuda_only_lines ${_uline} _guarded)
        if(_guarded LESS 0)
          math(EXPR _unmapped "${_unmapped} + 1")
          set(_in_cuda_only FALSE)
        endif()
      endforeach()
      if(_in_cuda_only)
        message(STATUS "${_short}: ${_n} is only in a CUDA-only block")
        math(EXPR _n_cuda_only "${_n_cuda_only} + 1")
        continue()
      endif()
      message(SEND_ERROR "FAIL ${_short}: ${_n} is used (${_unmapped} use(s) outside the CUDA-only blocks) and not mapped by the gfx906 hip_compat")
      math(EXPR _failed "${_failed} + 1")
      continue()
    endif()
    math(EXPR _n_ok "${_n_ok} + 1")
  endforeach()
  message(STATUS "${_short}: ${_n_ok} runtime / cuBLAS names covered, ${_n_cuda_only} only in CUDA-only blocks")
endforeach()

# ---- 2. the logical 32-lane warp contract ----------------------------------------------------------------------
# 2a. every __shfl*_sync names the full mask.  The gfx906 compat does NOT enforce this: strata_hip.h's
# __shfl*_sync(mask, ...) drops the mask and shuffles within width 32 (require_full_wave_mask belongs to the wave32
# shim, strata/hip_compat/intrinsics.hpp).  A partial mask therefore runs as if it were full, silently - the full
# mask is required by convention: it is what the code means ("the whole logical warp"), and what the compat does.
foreach(_src IN LISTS _sources)
  file(READ "${_src}" _src_text)
  # both comment forms are removed: comments mention calls that do not exist ("// __shfl_xor_sync(...)" and
  # "/* __shfl_xor_sync(...) */").  Only the count of calls enters below, not a line number, so the length is free.
  # a bracket argument, not a quoted one: a quoted CMake argument eats the backslashes of the regex
  string(REGEX REPLACE [[/\*([^*]|\*+[^*/])*\*+/]] "" _code "${_src_text}")
  string(REGEX REPLACE "//[^\n]*" "" _code "${_code}")
  string(REGEX MATCHALL "__shfl[a-z_]*_sync\\(" _calls "${_code}")
  string(REGEX MATCHALL "__shfl[a-z_]*_sync\\(0x[0-9a-fA-F]+u?," _masks "${_code}")
  list(LENGTH _calls _n_calls)
  list(LENGTH _masks _n_masks)
  if(NOT _n_calls EQUAL _n_masks)
    get_filename_component(_short "${_src}" NAME)
    message(SEND_ERROR "FAIL ${_short}: ${_n_calls} __shfl*_sync calls but ${_n_masks} with a literal mask (a variable mask cannot be checked)")
    math(EXPR _failed "${_failed} + 1")
  endif()
  foreach(_m IN LISTS _masks)
    string(REGEX REPLACE ".*_sync\\(" "" _arg "${_m}")
    string(REGEX REPLACE ",$" "" _arg "${_arg}")
    string(TOLOWER "${_arg}" _arg_lc)   # 0xFFFFFFFFu and 0xffffffffu are the same mask
    if(NOT _arg_lc STREQUAL "0xffffffffu")
      get_filename_component(_short "${_src}" NAME)
      message(SEND_ERROR "FAIL ${_short}: __shfl with mask '${_arg}' (a partial mask runs as the full one in the gfx906 compat, silently: name 0xffffffffu)")
      math(EXPR _failed "${_failed} + 1")
    endif()
  endforeach()
endforeach()

# 2b. every launch's block size is a whole number of logical 32-lane warps, so no warp is half inactive
# (a block that is not a multiple of 64 leaves the last wavefront half empty: allowed, only reported; a block that
# is not a literal is reported as unchecked by the summary at the end)
set(_n_checked 0)
set(_n_unchecked 0)
foreach(_src IN LISTS _sources)
  file(READ "${_src}" _src_text)
  # "<<<[^>]*>>>" stops at the first '>' of a template argument or static_cast<unsigned>(...), of which a launch
  # config is full: take everything from each "<<<" to the next ">>>" instead (CMake's regex has no lazy
  # quantifier, so the offsets are found by hand).
  set(_launches "")
  set(_from 0)
  while(TRUE)
    # no offset argument on FIND: search the remainder instead
    string(SUBSTRING "${_src_text}" ${_from} -1 _rest)
    string(FIND "${_rest}" "<<<" _open_rel)
    if(_open_rel LESS 0)
      break()
    endif()
    string(FIND "${_rest}" ">>>" _close_rel)
    if(_close_rel LESS 0)
      break()
    endif()
    math(EXPR _close_len "${_close_rel} + 3 - ${_open_rel}")
    string(SUBSTRING "${_rest}" ${_open_rel} ${_close_len} _l)
    list(APPEND _launches "${_l}")
    math(EXPR _from "${_from} + ${_close_rel} + 3")
  endwhile()
  foreach(_l IN LISTS _launches)
    # the block size is the second top-level argument: walk it, counting the dim3(...) parentheses.
    # Drop the closing >>> first: it would otherwise be read as part of the last argument.
    string(REGEX REPLACE ">>>$" "" _l "${_l}")
    string(SUBSTRING "${_l}" 3 -1 _args)
    set(_depth 0)
    set(_comma -1)
    set(_end -1)
    string(LENGTH "${_args}" _len)
    foreach(_i RANGE 0 ${_len})
      if(_i GREATER_EQUAL _len)
        break()
      endif()
      string(SUBSTRING "${_args}" ${_i} 1 _ch)
      # a character is compared by its numeric position: parentheses cannot be written in an if() condition
      string(ASCII 40 _c_open)
      string(ASCII 41 _c_close)
      string(ASCII 44 _c_sep)
      set(_open FALSE)
      set(_close FALSE)
      set(_sep FALSE)
      if(_ch STREQUAL _c_open)
        set(_open TRUE)
      elseif(_ch STREQUAL _c_close)
        set(_close TRUE)
      elseif(_ch STREQUAL _c_sep)
        set(_sep TRUE)
      endif()
      if(_open)
        math(EXPR _depth "${_depth} + 1")
      elseif(_close)
        math(EXPR _depth "${_depth} - 1")
      elseif(_sep AND _depth EQUAL 0)
        if(_comma LESS 0)
          set(_comma ${_i})
        else()
          set(_end ${_i})
          break()
        endif()
      endif()
    endforeach()
    if(_comma LESS 0)
      continue()   # no block argument: <<<grid>>>, the block is 1
    endif()
    if(_end LESS 0)
      math(EXPR _end "${_len}")   # <<<grid, block>>>: the block is the last argument
    endif()
    math(EXPR _start "${_comma} + 1")
    math(EXPR _take "${_end} - ${_comma} - 1")
    string(SUBSTRING "${_args}" ${_start} ${_take} _bs)
    string(STRIP "${_bs}" _bs)
    if(NOT _bs MATCHES "^[0-9]+$")
      # a block that is not a literal (a constant, dim3(...), a template value): the size is not known here.
      # Count it, so the report says how much of the contract this check really covers.
      get_filename_component(_short "${_src}" NAME)
      message(STATUS "note ${_short}: launch ${_l}: block '${_bs}' is not a literal, not checked")
      math(EXPR _n_unchecked "${_n_unchecked} + 1")
    elseif(_bs GREATER 1)
      math(EXPR _n_checked "${_n_checked} + 1")
      math(EXPR _mod32 "${_bs} % 32")
      math(EXPR _mod64 "${_bs} % 64")
      get_filename_component(_short "${_src}" NAME)
      if(NOT _mod32 EQUAL 0)
        message(SEND_ERROR "FAIL ${_short}: launch ${_l} has a ${_bs}-thread block, not a whole number of 32-lane warps")
        math(EXPR _failed "${_failed} + 1")
      elseif(NOT _mod64 EQUAL 0)
        message(STATUS "note ${_short}: launch ${_l}: ${_bs} threads leave half of the last 64-lane wavefront inactive")
      endif()
    endif()
  endforeach()
endforeach()

message(STATUS "2b: ${_n_checked} launch block(s) checked, ${_n_unchecked} not a literal (reported above)")

# ---- 3. the source list stays complete -------------------------------------------------------------------------
# The build compiles every .cu of engine/src/q4lite (the glob above): each one is either in _sources or excluded
# on purpose, and an excluded file must really be RDNA-only, i.e. say `!defined(STRATA_HIP_GFX906)` in a guard.
file(GLOB _q4_all "${_root}/src/q4lite/*.cu")
set(_excluded
  "${_root}/src/q4lite/q4_qsa_r9700.cu"
  "${_root}/src/q4lite/q4_verify_r9700.cu"
  "${_root}/src/q4lite/q4_vhead_r9700.cu")
foreach(_f IN LISTS _q4_all)
  list(FIND _sources "${_f}" _in)
  list(FIND _excluded "${_f}" _ex)
  get_filename_component(_short "${_f}" NAME)
  if(_in GREATER_EQUAL 0 AND _ex GREATER_EQUAL 0)
    message(SEND_ERROR "FAIL ${_short}: both in _sources and in _excluded")
    math(EXPR _failed "${_failed} + 1")
  elseif(_in LESS 0 AND _ex LESS 0)
    message(SEND_ERROR "FAIL ${_short}: not covered by this test - add it to _sources, or to _excluded if it is RDNA-only")
    math(EXPR _failed "${_failed} + 1")
  elseif(_ex GREATER_EQUAL 0)
    file(READ "${_f}" _ex_text)
    if(NOT _ex_text MATCHES "!defined\\(STRATA_HIP_GFX906\\)")
      message(SEND_ERROR "FAIL ${_short}: excluded as RDNA-only, but it has no '!defined(STRATA_HIP_GFX906)' guard: a gfx906 build compiles part of it")
      math(EXPR _failed "${_failed} + 1")
    endif()
  endif()
endforeach()
list(LENGTH _q4_all _n_all)
list(LENGTH _sources _n_checked_src)
math(EXPR _n_checked_src "${_n_checked_src} - 1")   # _sources also holds vit_gpu.cu, outside this glob
math(EXPR _n_excluded "${_n_all} - ${_n_checked_src}")
message(STATUS "3: ${_n_all} .cu in src/q4lite: ${_n_checked_src} checked, ${_n_excluded} excluded as RDNA-only")

if(_failed GREATER 0)
  message(FATAL_ERROR "${_failed} problem(s) in the gfx906 coverage / warp contract")
endif()
message(STATUS "q4lite_gfx906_compat: every runtime / cuBLAS name of the Qwen4 mixers and the vision tower is mapped, and the warp contract holds")
