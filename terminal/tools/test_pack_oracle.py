"""CPU fixtures for pack_oracle: index, GGUF magic/version/types, and CMake aliases."""
from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

if __package__:
    from . import pack_oracle
else:
    import pack_oracle

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parents[1]


def gguf(version: int = 3, magic: int = 0x46554747, type_id: int = 0) -> bytes:
    # One F32 tensor with 32 elements: header, tensor directory, alignment padding and 128 data bytes.
    header = struct.pack("<IIQQ", magic, version, 1, 0)
    directory = struct.pack("<Q", 1) + b"w" + struct.pack("<IQIQ", 1, 32, type_id, 0)
    head = header + directory
    return head + bytes(-len(head) % 32) + bytes(128)


VALID_INDEX = (
    "# strata pack index v3  --  generated fixture\n"
    "# align 64 pool 64 tensors 1\n"
    "# name file kind src_off src_bytes dst_off dst_bytes ne0 ne1 code_bits code_bias group_elems codebook has_offset codes_bytes scales_bytes offset_bytes scales_fp16 act_kind\n"
    "weight 0 0 0 4 0 4 1 1 0 0 0 0 0 4 0 0 0 0\n"
)

VALID_CUDA = """macro(strata_cuda_toolchain)
  find_package(CUDAToolkit REQUIRED)
  set(_strata_gpu_runtime_target CUDA::cudart)
  set(_strata_gpu_blas_target CUDA::cublas)
endmacro()
"""
VALID_HIP = """macro(strata_hip_gfx906_toolchain)
  add_library(CUDA::cudart INTERFACE IMPORTED)
  target_link_libraries(CUDA::cudart INTERFACE hip::host)
  add_library(CUDA::cublas INTERFACE IMPORTED)
  target_link_libraries(CUDA::cublas INTERFACE roc::hipblas CUDA::cudart)
endmacro()
"""


class PackOracleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.index = self.root / "index.txt"
        self.gguf = self.root / "fixture.gguf"
        self.cuda = self.root / "cuda.cmake"
        self.hip = self.root / "hip.cmake"
        self.index.write_text(VALID_INDEX, encoding="utf-8")
        self.gguf.write_bytes(gguf())
        self.cuda.write_text(VALID_CUDA, encoding="utf-8")
        self.hip.write_text(VALID_HIP, encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_cli_accepts_index_gguf_and_cmake_arguments(self):
        self.assertEqual(pack_oracle.main([
            "--index", str(self.index), "--gguf", str(self.gguf),
            "--cmake", str(self.cuda), "--cmake", str(self.hip),
        ]), 0)

    def test_cli_default_cmake_uses_real_repository_files(self):
        self.assertEqual(pack_oracle.main(["--index", str(self.index), "--gguf", str(self.gguf)]), 0)
        self.assertTrue((REPO / "engine/cmake/backends/cuda.cmake").is_file())
        self.assertTrue((REPO / "engine/cmake/backends/hip.cmake").is_file())

    def test_script_runs_from_another_cwd_without_sys_path_setup(self):
        proc = subprocess.run(
            [sys.executable, str(TOOLS / "pack_oracle.py"),
             "--index", str(self.index), "--gguf", str(self.gguf)],
            cwd=self.root, capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("build-aliases=CUDA,HIP", proc.stdout)

    def test_rejects_index_version_and_invalid_kind(self):
        self.index.write_text(VALID_INDEX.replace("index v3", "index v4"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "index v4"):
            pack_oracle.check_index(self.index)
        self.assertNotEqual(pack_oracle.main([
            "--index", str(self.index), "--gguf", str(self.gguf),
            "--cmake", str(self.cuda), "--cmake", str(self.hip),
        ]), 0)
        self.index.write_text(VALID_INDEX.replace("weight 0 0", "weight 0 9"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid tensor kind"):
            pack_oracle.check_index(self.index)
        self.index.write_text(VALID_INDEX.replace("weight 0 0", "weight 9 0"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid file type"):
            pack_oracle.check_index(self.index)

    def test_rejects_invalid_index_column_header(self):
        broken = VALID_INDEX.replace("src_off src_bytes", "src_off X")
        self.index.write_text(broken, encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "column header"):
            pack_oracle.check_index(self.index)

    def test_rejects_zero_align_and_pool(self):
        for old, new in (("# align 64 pool 64", "# align 0 pool 64"),
                         ("# align 64 pool 64", "# align 64 pool 0")):
            with self.subTest(metadata=new):
                self.index.write_text(VALID_INDEX.replace(old, new), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "align and pool must be positive"):
                    pack_oracle.check_index(self.index)

    def test_rejects_negative_offsets_and_nonpositive_sizes(self):
        cases = (
            ("weight 0 0 0 4 0 4", "weight 0 0 -1 4 0 4", "negative offset"),
            ("weight 0 0 0 4 0 4", "weight 0 0 0 4 -1 4", "negative offset"),
            ("weight 0 0 0 4 0 4", "weight 0 0 0 0 0 4", "non-positive byte size"),
            ("weight 0 0 0 4 0 4", "weight 0 0 0 4 0 0", "non-positive byte size"),
        )
        for old, new, message in cases:
            with self.subTest(row=new):
                self.index.write_text(VALID_INDEX.replace(old, new), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    pack_oracle.check_index(self.index)

    def test_reports_original_line_number_across_blank_lines(self):
        lines = VALID_INDEX.splitlines()
        lines[3] = lines[3].replace("weight 0 0", "weight 0 9")
        self.index.write_text("\n".join(lines[:3]) + "\n\n\n" + lines[3] + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "index line 6: invalid tensor kind"):
            pack_oracle.check_index(self.index)

    def test_rejects_malformed_index_rows_and_counts(self):
        self.index.write_text(VALID_INDEX.replace("weight 0 0", "weight 0"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "expected 19 columns"):
            pack_oracle.check_index(self.index)
        self.index.write_text(VALID_INDEX.replace("weight 0 0 0 4", "weight 0 0 x 4"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "non-integer numeric field"):
            pack_oracle.check_index(self.index)
        self.index.write_text(VALID_INDEX.replace("tensors 1", "tensors 2"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "declares 2 tensors but has 1 rows"):
            pack_oracle.check_index(self.index)
        self.index.write_text("\n".join(VALID_INDEX.splitlines()[:3]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "declares 1 tensors but has 0 rows"):
            pack_oracle.check_index(self.index)

    def test_rejects_gguf_version_and_bad_magic(self):
        self.gguf.write_bytes(gguf(version=2))
        with self.assertRaisesRegex(ValueError, "GGUF v2"):
            pack_oracle.check_gguf(self.gguf)
        self.gguf.write_bytes(gguf(magic=0))
        with self.assertRaisesRegex(ValueError, "magic"):
            pack_oracle.check_gguf(self.gguf)

    def test_rejects_unsupported_gguf_type(self):
        self.gguf.write_bytes(gguf(type_id=999))
        with self.assertRaisesRegex(ValueError, "unsupported type id 999"):
            pack_oracle.check_gguf(self.gguf)

    def test_rejects_truncated_gguf_data_and_header(self):
        raw = gguf()
        self.gguf.write_bytes(raw[:-1])
        with self.assertRaisesRegex(ValueError, "truncated data"):
            pack_oracle.check_gguf(self.gguf)
        self.gguf.write_bytes(b"GG")
        with self.assertRaisesRegex(ValueError, "invalid GGUF"):
            pack_oracle.check_gguf(self.gguf)

    def test_rejects_commented_cuda_and_hip_aliases(self):
        self.cuda.write_text(VALID_CUDA.replace(
            "find_package(CUDAToolkit REQUIRED)", "# find_package(CUDAToolkit REQUIRED)"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "CUDA toolkit package"):
            pack_oracle.check_build_aliases([self.cuda, self.hip])
        self.cuda.write_text(VALID_CUDA, encoding="utf-8")
        self.hip.write_text(VALID_HIP.replace(
            "add_library(CUDA::cudart INTERFACE IMPORTED)", "# add_library(CUDA::cudart INTERFACE IMPORTED)"),
            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "HIP CUDA runtime alias"):
            pack_oracle.check_build_aliases([self.cuda, self.hip])

    def test_scopes_cuda_and_hip_patterns_per_file(self):
        self.cuda.write_text(VALID_CUDA + "add_library(CUDA::cudart INTERFACE IMPORTED)\n", encoding="utf-8")
        self.hip.write_text(VALID_HIP.replace("  add_library(CUDA::cudart INTERFACE IMPORTED)\n", ""),
                            encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "HIP CUDA runtime alias"):
            pack_oracle.check_build_aliases([self.cuda, self.hip])

    def test_rejects_missing_hip_alias(self):
        self.hip.write_text("macro(strata_hip_gfx906_toolchain)\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "HIP CUDA runtime alias"):
            pack_oracle.check_build_aliases([self.cuda, self.hip])

    def test_rejects_missing_cuda_alias(self):
        self.cuda.write_text("macro(strata_cuda_toolchain)\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "CUDA toolkit package"):
            pack_oracle.check_build_aliases([self.cuda, self.hip])


if __name__ == "__main__":
    unittest.main()
