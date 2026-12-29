"""serve/server_parts/loghygiene.py - what the server writes to its log: content redaction (opt-out), a cap on one
line's size, and the fields of a refused request that make it attributable without printing the key.

Ported to Strata from the fork's own log hygiene (fork-qwen4 `14c9f3073`: `src/log-redact.h` and
`common/log.cpp`; `1309cef62`: the 401 line of `server-http.cpp`).  Strata's contribution rule keeps the default
path as it was: with nothing in the environment, content is written as before and no line is capped.

    STRATA_LOG_NO_CONTENT=1      redact content in the log (0/false/off/no keeps it; unset keeps it)
    STRATA_LOG_MAX_LINE_BYTES=N  cap a log line at N bytes (0 = no cap; unset = no cap)
    STRATA_LOG_PEER=1            the peer's address in a refused request's line (unset: not logged)

The redaction keeps a line useful: it replaces the content with its length and a short stable hash, so lines of
the same text still correlate.  The cap never splits a UTF-8 character and says how many bytes it dropped.
"""
from __future__ import annotations

import hashlib
import os

#: The cap the fork uses (COMMON_LOG_MAX_LINE_BYTES); journald splits larger lines into 48 KiB blocks.
FORK_LOG_MAX_LINE_BYTES = 8192

_FALSY = ("0", "false", "off", "no")


def _env_on(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None or not value.strip():
        return default
    return value.strip().lower() not in _FALSY


def no_content() -> bool:
    """True when content must be redacted: the fork's LLAMA_LOG_NO_CONTENT, as STRATA_LOG_NO_CONTENT.  The fork
    defaults it to on; Strata keeps its old log by default (off) and turns it on with 1/true/on/yes."""
    return _env_on("STRATA_LOG_NO_CONTENT", False)


def fnv1a64(data: bytes) -> int:
    """FNV-1a 64 bit: a short stable identity for a piece of text, with no cryptographic dependency."""
    h = 1469598103934665603
    for b in data:
        h = ((h ^ b) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def redact(content: str) -> str:
    """`content` itself when redaction is off, else `<len=N hash=H>`: the byte length and the FNV-1a hash of its
    UTF-8, as the fork writes it."""
    if not no_content():
        return content
    raw = content.encode("utf-8", "surrogatepass")
    return f"<len={len(raw)} hash={fnv1a64(raw):016x}>"


def max_line_bytes() -> int:
    """The cap for one log line: STRATA_LOG_MAX_LINE_BYTES (0 or a bad value = no cap; unset = no cap)."""
    value = os.environ.get("STRATA_LOG_MAX_LINE_BYTES")
    if value is None or not value.strip():
        return 0
    try:
        return max(0, int(value.strip()))
    except ValueError:
        return 0


def truncate_line(text: str, cap: int | None = None) -> str:
    """`text` cut to at most `cap` bytes (max_line_bytes() when None), with `…<truncated N bytes>` for what was
    dropped (N counts bytes).  The trailing newlines are kept, and a UTF-8 character is never split: the cut backs
    off to its start.  A cap at or under 32 bytes is a hard cut with no marker."""
    cap = max_line_bytes() if cap is None else cap
    data = text.encode("utf-8", "surrogatepass")
    if cap <= 0 or len(data) <= cap:
        return text
    if cap <= 32:
        return data[:cap].decode("utf-8", "ignore")
    newlines = min(len(data) - len(data.rstrip(b"\n")), cap)
    tail = data[len(data) - newlines:]
    budget = cap - newlines
    if budget <= 32:
        return (data[:budget] + tail).decode("utf-8", "ignore")
    marker, keep = "", budget
    for _ in range(8):                      # the marker's own size depends on the bytes dropped: until it fits
        marker = f"\u2026<truncated {len(data) - keep} bytes>"
        if keep + len(marker.encode("utf-8")) <= budget:
            break
        keep = max(0, budget - len(marker.encode("utf-8")))
    while keep > 0 and (data[keep] & 0xC0) == 0x80:      # do not start inside a character
        keep -= 1
    return (data[:keep] + marker.encode("utf-8") + tail).decode("utf-8", "replace")


def auth_log_field(raw: str, max_len: int = 160) -> str:
    """`raw` as one log field: printable ASCII only (anything else becomes `?`) and at most `max_len` characters,
    with `...` when it was longer.  A hostile path or header can then neither forge a log line nor make it huge."""
    out = []
    for ch in str(raw):
        if len(out) >= max_len:
            out.append("...")
            break
        out.append(ch if " " <= ch < "\x7f" else "?")
    return "".join(out)


def api_key_id(given: str | bytes) -> str:
    """Which key a request carried, as `sha256[:12]` of it: `none` when it carried none.  The key itself never
    reaches the log."""
    raw = given.encode("utf-8", "surrogatepass") if isinstance(given, str) else bytes(given)
    return hashlib.sha256(raw).hexdigest()[:12] if raw else "none"


def log_peer() -> bool:
    """Whether a refused request's line carries the peer's address: STRATA_LOG_PEER=1 turns it on.  Off by
    default: the address of a client is not something the server keeps in its log unless it was asked to."""
    return _env_on("STRATA_LOG_PEER", False)


def refused_key_line(method: str, target: str, peer: str, given: str | bytes, what: str = "API Key") -> str:
    """The one line a refused key leaves: what was asked, from where (only when `peer` is given: see
    log_peer()), and which key (sha256[:12]) with its length - never the key."""
    raw = given.encode("utf-8", "surrogatepass") if isinstance(given, str) else bytes(given)
    where = f"ip={auth_log_field(peer, 64)}, " if peer else ""
    return (f"[strata] unauthorized: Invalid {what} ({where}"
            f"{auth_log_field(method, 16)} {auth_log_field(target)}, key_sha256={api_key_id(raw)}, "
            f"key_len={len(raw)})")
