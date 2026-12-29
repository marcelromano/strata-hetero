"""Contract tests for the STRGKV v1 CPU-only oracle."""
from __future__ import annotations

import struct
import unittest

from tools.strgkv_check import (
    CONTRACT,
    InvalidSession,
    check_async_saved_metadata,
    check_saved_metadata,
    fnv64,
    parse_bytes,
)


LAYOUT = "glimmer-v1;f16;layers=2;kv=4;ctx=65536"
LAYOUT_FP = f"{fnv64(LAYOUT.encode()):016x}"
MODEL_FP = "0123456789abcdef"


def make_session(ids: tuple[int, ...], sections: tuple[tuple[int, int, int, int, bytes], ...]) -> bytes:
    values = {
        "contract": CONTRACT,
        "layout": LAYOUT,
        "layout_fp": LAYOUT_FP,
        "model_fp": MODEL_FP,
        "n_tokens": str(len(ids)),
        "target_swa_oldest": "32768",
        "draft_kv_oldest": "32000",
        "draft_kv_valid_from": str(max(0, len(ids) - 128)),
    }
    header = "".join(f"{key}={value}\n" for key, value in sorted(values.items())).encode()
    ids_raw = struct.pack(f"<{len(ids)}i", *ids) if ids else b""
    out = bytearray(b"STRGKV\x01\x00")
    out += struct.pack("<II", 1, len(header)) + header + struct.pack("<Q", fnv64(header))
    out += struct.pack("<Q", len(ids)) + ids_raw + struct.pack("<Q", fnv64(ids_raw))
    out += struct.pack("<I", len(sections))
    for kind, dev, layer, kv, payload in sections:
        fields = struct.pack("<IIIIQ", kind, dev, layer, kv, len(payload))
        out += fields + payload + struct.pack("<Q", fnv64(fields + payload))
    out += b"STRGKVE\x00"
    return bytes(out)


class StrgkvContract(unittest.TestCase):
    def setUp(self):
        self.ids = (4, 18, 99, 70000, 5)
        self.parts = (
            (1, 0, 3, 0, bytes(range(40))),
            (2, 0, 0, 1, bytes(range(64))),
            (3, 0, 1, 0, b"draft-ring"),
        )
        self.blob = make_session(self.ids, self.parts)
        self.expected_sections = tuple((k, d, layer, kv, len(data)) for k, d, layer, kv, data in self.parts)

    def parse(self, blob=None, **kw):
        return parse_bytes(blob if blob is not None else self.blob,
                           model_fp=MODEL_FP, layout_fp=LAYOUT_FP,
                           sections=self.expected_sections, **kw)

    def test_fnv64_matches_standard_64_bit_vectors(self):
        self.assertEqual(fnv64(b""), 0xCBF29CE484222325)
        self.assertEqual(fnv64(b"foobar"), 0x85944171F73967E8)

    def test_synthetic_round_trip_matches_real_v1_fields(self):
        got = self.parse()
        self.assertEqual(got.ids, self.ids)
        self.assertEqual(tuple((s.metadata, s.data) for s in got.sections),
                         tuple(((k, d, layer, kv, len(data)), data)
                               for k, d, layer, kv, data in self.parts))
        self.assertEqual(got.header["contract"], CONTRACT)
        self.assertEqual(got.header["target_swa_oldest"], "32768")

    def test_magic_version_checksums_truncation_and_trailing_bytes_fail_closed(self):
        for bad in (b"NOPE" + self.blob[4:], self.blob[:8] + struct.pack("<I", 2) + self.blob[12:],
                    self.blob[:-1], self.blob + b"x"):
            with self.subTest(length=len(bad)), self.assertRaises(InvalidSession):
                self.parse(bad)
        changed = bytearray(self.blob)
        changed[-9] ^= 0x40
        with self.assertRaises(InvalidSession):
            self.parse(bytes(changed))

    def test_header_and_ids_checksums_are_independently_verified(self):
        header_len = struct.unpack_from("<I", self.blob, 12)[0]
        header_start = 16
        ids_count_offset = header_start + header_len + 8
        ids_count = struct.unpack_from("<Q", self.blob, ids_count_offset)[0]
        ids_start = ids_count_offset + 8

        bad_header = bytearray(self.blob)
        bad_header[header_start] ^= 0x01
        with self.assertRaisesRegex(InvalidSession, "header checksum"):
            self.parse(bytes(bad_header))

        bad_ids = bytearray(self.blob)
        bad_ids[ids_start] ^= 0x01
        with self.assertRaisesRegex(InvalidSession, "ids checksum"):
            self.parse(bytes(bad_ids))
        self.assertEqual(ids_count, len(self.ids))

    def test_model_dtype_and_dimensions_incompatibilities_are_refused(self):
        with self.assertRaisesRegex(InvalidSession, "another model"):
            parse_bytes(self.blob, model_fp="fedcba9876543210")
        with self.assertRaisesRegex(InvalidSession, "another KV layout"):
            parse_bytes(self.blob, model_fp=MODEL_FP, layout_fp="0" * 16)
        with self.assertRaisesRegex(InvalidSession, "another KV layout"):
            parse_bytes(self.blob, model_fp=MODEL_FP, layout_fp="")
        altered_sections = self.expected_sections[:-1] + ((3, 0, 1, 0, 9),)
        with self.assertRaisesRegex(InvalidSession, "dtype/dimensions"):
            parse_bytes(self.blob, model_fp=MODEL_FP, layout_fp=LAYOUT_FP, sections=altered_sections)

    def test_long_context_resume_preserves_all_ids_and_cache_metadata(self):
        ids = tuple(i % 131072 for i in range(65536))
        long_blob = make_session(ids, ((1, 0, 0, 0, b"G" * 96), (2, 0, 0, 1, b"S" * 128)))
        expected = ((1, 0, 0, 0, 96), (2, 0, 0, 1, 128))
        got = parse_bytes(long_blob, model_fp=MODEL_FP, layout_fp=LAYOUT_FP, sections=expected)
        self.assertEqual(len(got.ids), 65536)
        self.assertEqual(got.ids[0:3], (0, 1, 2))
        self.assertEqual(got.ids[-1], 65535)
        self.assertEqual(got.header["draft_kv_valid_from"], "65408")

    def test_save_completion_metadata_matches_file_and_async_generation(self):
        session = self.parse()
        sync = check_saved_metadata(f"SAVED {len(self.ids)} {len(self.blob)} 12.5", session)
        self.assertEqual(sync, (len(self.ids), len(self.blob), 12.5))
        async_result = check_async_saved_metadata(
            f"SAVEDONE tag-a SAVED {len(self.ids)} {len(self.blob)} 12.5 kv_gen=9", session)
        self.assertEqual(async_result, ("tag-a", len(self.ids), len(self.blob), 12.5, 9))
        with self.assertRaisesRegex(InvalidSession, "does not match"):
            check_async_saved_metadata("SAVEDONE tag-a SAVED 5 10 12.5 kv_gen=9", session)
        for line, error in (
            (f"SAVEDONE tag-a SAVED {len(self.ids)} {len(self.blob)} 12.5", "does not match"),
            (f"SAVEDONE tag-a SAVED {len(self.ids)} {len(self.blob)} 12.5 kv_gen=bad", "generation"),
        ):
            with self.subTest(line=line), self.assertRaisesRegex(InvalidSession, error):
                check_async_saved_metadata(line, session)


if __name__ == "__main__":
    unittest.main()
