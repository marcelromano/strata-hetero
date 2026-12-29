"""Validate a Strata pack index and GGUF header, plus CUDA/HIP CMake aliases.

This is a small, fail-closed CPU oracle. It reads headers and index text only;
it does not load model weights or initialize a GPU.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

if __package__:
    from .gguf_reader import GGML_TYPES, GGUFFile
else:
    from gguf_reader import GGML_TYPES, GGUFFile

INDEX_VERSION = 3
INDEX_COLUMNS = 19
INDEX_HEADER = (
    "name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias "
    "group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind"
)


def check_index(path: Path) -> int:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read index: {exc}") from None
    if len(lines) < 3 or not re.fullmatch(r"# strata pack index v(\d+)\s+--.*", lines[0]):
        raise ValueError("invalid pack index header")
    version = int(re.fullmatch(r"# strata pack index v(\d+)\s+--.*", lines[0]).group(1))
    if version != INDEX_VERSION:
        raise ValueError(f"pack index v{version}; expected v{INDEX_VERSION}")
    if lines[2].split() != ["#", *INDEX_HEADER.split()]:
        raise ValueError("invalid pack index column header")
    count_match = re.fullmatch(r"# align (\d+) pool (\d+) tensors (\d+)", lines[1])
    if not count_match:
        raise ValueError("invalid pack index metadata line")
    align, pool, expected_count = (int(value) for value in count_match.groups())
    if align <= 0 or pool <= 0:
        raise ValueError("pack index align and pool must be positive")
    rows = [(number, line) for number, line in enumerate(lines[3:], 4) if line.strip()]
    if len(rows) != expected_count:
        raise ValueError(f"index declares {expected_count} tensors but has {len(rows)} rows")
    if not rows:
        raise ValueError("pack index has no tensor rows")
    for number, line in rows:
        fields = line.split()
        if len(fields) != INDEX_COLUMNS:
            raise ValueError(f"index line {number}: expected {INDEX_COLUMNS} columns, got {len(fields)}")
        try:
            values = [int(value) for value in fields[1:]]
        except ValueError:
            raise ValueError(f"index line {number}: non-integer numeric field") from None
        file_id, kind = values[:2]
        if file_id not in (0, 1, 2):
            raise ValueError(f"index line {number}: invalid file type {file_id}")
        if kind not in (0, 1, 2, 3):
            raise ValueError(f"index line {number}: invalid tensor kind {kind}")
        src_off, src_bytes, dst_off, dst_bytes = values[2:6]
        ne0, ne1 = values[6:8]
        code_bits, _code_bias, group_elems = values[8:11]
        codes_bytes, scales_bytes, offset_bytes = values[13:16]
        if src_off < 0 or dst_off < 0:
            raise ValueError(f"index line {number}: negative offset")
        if src_bytes <= 0 or dst_bytes <= 0:
            raise ValueError(f"index line {number}: non-positive byte size")
        if ne0 <= 0 or ne1 <= 0:
            raise ValueError(f"index line {number}: non-positive tensor shape")
        if code_bits < 0 or group_elems < 0 or codes_bytes < 0 or scales_bytes < 0 or offset_bytes < 0:
            raise ValueError(f"index line {number}: negative numeric field")
        if values[11] not in (0, 1) or values[12] not in (0, 1) or values[16] not in (0, 1):
            raise ValueError(f"index line {number}: invalid boolean/type field")
        if values[17] not in (0, 1):
            raise ValueError(f"index line {number}: invalid activation type {values[17]}")
    return len(rows)


def check_gguf(path: Path) -> int:
    try:
        gguf = GGUFFile(path)
        file_size = path.stat().st_size
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid GGUF: {exc}") from None
    for tensor in gguf.tensors:
        if tensor.type_id not in GGML_TYPES:
            raise ValueError(f"GGUF tensor {tensor.name!r}: unsupported type id {tensor.type_id}")
        expected = tensor.expected_bytes()
        if expected is not None:
            end = gguf.data_start + tensor.offset + expected
            if tensor.offset < 0 or end > file_size:
                raise ValueError(
                    f"GGUF tensor {tensor.name!r}: truncated data (needs {end} bytes, file has {file_size})"
                )
    return len(gguf.tensors)


def _strip_cmake_comments(text: str) -> str:
    out: list[str] = []
    for line in text.splitlines():
        in_string = escaped = False
        cut = len(line)
        for index, char in enumerate(line):
            if in_string:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == '"':
                    in_string = False
            elif char == '"':
                in_string = True
            elif char == "#":
                cut = index
                break
        out.append(line[:cut])
    return "\n".join(out)


def check_build_aliases(paths: list[Path]) -> None:
    texts: list[tuple[str, str]] = []
    for path in paths:
        try:
            raw = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ValueError(f"cannot read CMake file {path}: {exc}") from None
        text = _strip_cmake_comments(raw)
        roles = set()
        name = path.name.lower()
        if "cuda" in name or re.search(r"\bmacro\s*\(\s*strata_cuda_", text):
            roles.add("cuda")
        if "hip" in name or re.search(r"\bmacro\s*\(\s*strata_hip_", text):
            roles.add("hip")
        for role in roles:
            texts.append((role, text))
    required = {
        "CUDA toolkit package": ("cuda", r"find_package\(CUDAToolkit\s+REQUIRED\)"),
        "CUDA runtime target": ("cuda", r"_strata_gpu_runtime_target\s+CUDA::cudart"),
        "CUDA BLAS target": ("cuda", r"_strata_gpu_blas_target\s+CUDA::cublas"),
        "HIP gfx906 toolchain": ("hip", r"macro\s*\(\s*strata_hip_gfx906_toolchain\s*\)"),
        "HIP CUDA runtime alias": ("hip", r"add_library\(CUDA::cudart\s+INTERFACE\s+IMPORTED\)"),
        "HIP CUDA BLAS alias": ("hip", r"add_library\(CUDA::cublas\s+INTERFACE\s+IMPORTED\)"),
        "HIP runtime backing": ("hip", r"target_link_libraries\(CUDA::cudart\s+INTERFACE\s+hip::host\)"),
        "HIP BLAS backing": ("hip", r"target_link_libraries\(CUDA::cublas\s+INTERFACE\s+roc::hipblas\s+CUDA::cudart\)"),
    }
    missing = [
        label for label, (role, pattern) in required.items()
        if not any(re.search(pattern, text) for candidate, text in texts if candidate == role)
    ]
    if missing:
        raise ValueError("missing build alias definitions: " + ", ".join(missing))


def main(argv: list[str] | None = None) -> int:
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", required=True, type=Path, help="pack index.txt")
    parser.add_argument("--gguf", required=True, type=Path, help="GGUF file to inspect")
    parser.add_argument("--cmake", action="append", type=Path, help="CMake file (repeat for CUDA and HIP files)")
    args = parser.parse_args(argv)
    cmake_files = args.cmake or [repo / "engine" / "cmake" / "backends" / name
                                 for name in ("cuda.cmake", "hip.cmake")]
    try:
        index_count = check_index(args.index)
        gguf_count = check_gguf(args.gguf)
        check_build_aliases(cmake_files)
    except ValueError as exc:
        print(f"pack_oracle: {exc}", file=sys.stderr)
        return 1
    print(f"pack_oracle: OK index={index_count} tensors gguf={gguf_count} tensors build-aliases=CUDA,HIP")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
