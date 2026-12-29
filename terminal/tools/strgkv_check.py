"""CPU-only reader/checker for the native STRGKV v1 Glimmer session format.

This is an independent byte-level oracle for the host format in
``glimmer_session_file.hpp``.  It does not implement or emulate KV tensors.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct

MAGIC = b"STRGKV\x01\x00"
TRAILER = b"STRGKVE\x00"
VERSION = 1
CONTRACT = "strata-glimmer-kv-v1"
HEADER_MAX = 1 << 16
MAX_SECTION = 1 << 36
MAX_SECTIONS = 4096


class InvalidSession(ValueError):
    """The file is malformed or incompatible with the requested session."""


def fnv64(data: bytes) -> int:
    value = 0xCBF29CE484222325
    for byte in data:
        value = ((value ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return value


@dataclass(frozen=True)
class Section:
    kind: int
    dev: int
    layer: int
    kv: int
    data: bytes

    @property
    def metadata(self) -> tuple[int, int, int, int, int]:
        return self.kind, self.dev, self.layer, self.kv, len(self.data)


@dataclass(frozen=True)
class Session:
    header: dict[str, str]
    ids: tuple[int, ...]
    sections: tuple[Section, ...]
    file_bytes: int


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, size: int, label: str) -> bytes:
        if size < 0 or self.pos + size > len(self.data):
            raise InvalidSession(f"truncated {label}")
        out = self.data[self.pos:self.pos + size]
        self.pos += size
        return out

    def unpack(self, fmt: str, label: str) -> tuple:
        size = struct.calcsize(fmt)
        return struct.unpack(fmt, self.take(size, label))


def _parse_header(raw: bytes) -> dict[str, str]:
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidSession("malformed header") from exc
    result: dict[str, str] = {}
    if not text and raw:
        raise InvalidSession("malformed header")
    for line in text.splitlines(keepends=True):
        if not line.endswith("\n") or "=" not in line:
            raise InvalidSession("malformed header")
        key, value = line[:-1].split("=", 1)
        if not key or key in result:
            raise InvalidSession("malformed header")
        result[key] = value
    return result


def parse_bytes(data: bytes, *, model_fp: str | None = None,
                layout_fp: str | None = None,
                sections: tuple[tuple[int, int, int, int, int], ...] | None = None) -> Session:
    """Parse and verify STRGKV v1, optionally checking engine identity/section shape.

    ``layout_fp`` identifies the complete engine layout (including dtype and
    dimensions). ``sections`` can additionally constrain each concrete section
    tuple: kind, device, layer, K/V index, byte count.
    """
    r = _Reader(data)
    if r.take(8, "magic") != MAGIC:
        raise InvalidSession("not a STRGKV file")
    (version,) = r.unpack("<I", "version")
    if version != VERSION:
        raise InvalidSession("unsupported STRGKV version")
    (header_len,) = r.unpack("<I", "header length")
    if header_len > HEADER_MAX:
        raise InvalidSession("bad header length")
    header_raw = r.take(header_len, "header")
    (header_sum,) = r.unpack("<Q", "header checksum")
    if header_sum != fnv64(header_raw):
        raise InvalidSession("header checksum mismatch")
    header = _parse_header(header_raw)

    (n_ids,) = r.unpack("<Q", "token count")
    if n_ids > (1 << 28):
        raise InvalidSession("bad token count")
    ids_raw = r.take(n_ids * 4, "ids")
    (ids_sum,) = r.unpack("<Q", "ids checksum")
    if ids_sum != fnv64(ids_raw):
        raise InvalidSession("ids checksum mismatch")
    ids = struct.unpack(f"<{n_ids}i", ids_raw) if n_ids else ()
    (n_sections,) = r.unpack("<I", "section count")
    if n_sections > MAX_SECTIONS:
        raise InvalidSession("bad section count")
    parsed_sections = []
    for _ in range(n_sections):
        fields = r.take(24, "section header")
        kind, dev, layer, kv, nbytes = struct.unpack("<IIIIQ", fields)
        if nbytes > MAX_SECTION:
            raise InvalidSession("bad section header")
        payload = r.take(nbytes, "section")
        (checksum,) = r.unpack("<Q", "section checksum")
        if checksum != fnv64(fields + payload):
            raise InvalidSession("section checksum mismatch")
        parsed_sections.append(Section(kind, dev, layer, kv, payload))
    if r.take(8, "trailer") != TRAILER:
        raise InvalidSession("missing trailer")
    if r.pos != len(data):
        raise InvalidSession("trailing bytes")

    if header.get("contract") != CONTRACT:
        raise InvalidSession("invalid another contract")
    if header.get("n_tokens") != str(len(ids)):
        raise InvalidSession("invalid token count mismatch")
    if model_fp is not None and (not model_fp or header.get("model_fp") != model_fp):
        raise InvalidSession("invalid saved with another model")
    if layout_fp is not None and (not layout_fp or header.get("layout_fp") != layout_fp):
        raise InvalidSession("invalid saved with another KV layout")
    if sections is not None and tuple(s.metadata for s in parsed_sections) != sections:
        raise InvalidSession("invalid section dtype/dimensions")
    return Session(header, tuple(ids), tuple(parsed_sections), len(data))


def parse_file(path: str | Path, **expected) -> Session:
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise InvalidSession("missing or unreadable session file") from exc
    return parse_bytes(data, **expected)


def check_saved_metadata(line: str, session: Session) -> tuple[int, int, float]:
    """Validate synchronous completion metadata: SAVED tokens bytes milliseconds."""
    fields = line.strip().split()
    if len(fields) < 4 or fields[0] != "SAVED":
        raise InvalidSession("malformed SAVED metadata")
    try:
        tokens, written, elapsed_ms = int(fields[1]), int(fields[2]), float(fields[3])
    except ValueError as exc:
        raise InvalidSession("malformed SAVED metadata") from exc
    if tokens != len(session.ids) or written != session.file_bytes:
        raise InvalidSession("SAVED metadata does not match session")
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise InvalidSession("invalid SAVED duration")
    return tokens, written, elapsed_ms


def check_async_saved_metadata(line: str, session: Session) -> tuple[str, int, int, float, int]:
    """Validate  SAVEDONE completion metadata against the parsed STRGKV file."""
    fields = line.strip().split()
    if len(fields) < 6 or fields[0] != "SAVEDONE" or fields[2] != "SAVED":
        raise InvalidSession("malformed SAVEDONE metadata")
    try:
        tokens, written, elapsed_ms = int(fields[3]), int(fields[4]), float(fields[5])
    except ValueError as exc:
        raise InvalidSession("malformed SAVEDONE metadata") from exc
    kv_gen = None
    for field in fields[6:]:
        if field.startswith("kv_gen="):
            try:
                kv_gen = int(field[7:])
            except ValueError as exc:
                raise InvalidSession("malformed SAVEDONE generation") from exc
    if kv_gen is None or tokens != len(session.ids) or written != session.file_bytes:
        raise InvalidSession("SAVEDONE metadata does not match session")
    if not math.isfinite(elapsed_ms) or elapsed_ms < 0:
        raise InvalidSession("invalid SAVEDONE duration")
    return fields[1], tokens, written, elapsed_ms, kv_gen
