#!/usr/bin/env python3
"""Static inventory of HIP lane-width compatibility assumptions.

The scanner is intentionally conservative and lexical: it reports review
candidates, not proof of a GPU correctness bug. ``--report`` inventories the
whole engine and never fails on existing findings. The default check examines
only matching lines added since ``origin/main``.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True, order=True)
class Finding:
    file: str
    line: int
    category: str
    code: str
    message: str


SOURCE_SUFFIXES = {".cu", ".cuh", ".hip", ".hpp", ".h", ".cpp", ".cc"}
SHUFFLE = re.compile(r"\b(__shfl(?:_up|_down|_xor)?(?:_sync)?)\s*\(")
VOTE = re.compile(r"\b(__ballot(?:_sync)?|__any(?:_sync)?|__all(?:_sync)?)\s*\(")
WARP_SYNC = re.compile(r"\b(__syncwarp)\s*\(")
ASSUMPTIONS = re.compile(
    r"\b(?:warpSize|warp_size|WARP_SIZE|__lane_id)\b"
    r"|\bthreadIdx\s*\.\s*x\s*(?:&\s*31\b|%\s*32\b|>>\s*5\b|/\s*32\b)"
    r"|\b(?:WAVE_SIZE|WARP_WIDTH)\s*(?:==|!=|=)\s*(?:32|64)\b"
)


def _code_lines(text: str) -> list[str]:
    """Blank comments while preserving line count and non-comment code."""
    result: list[str] = []
    in_block = False
    for line in text.splitlines():
        out: list[str] = []
        i = 0
        quote: str | None = None
        escaped = False
        while i < len(line):
            if in_block:
                end = line.find("*/", i)
                if end < 0:
                    i = len(line)
                    continue
                in_block = False
                i = end + 2
                continue
            ch = line[i]
            if quote:
                out.append(" ")
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                i += 1
                continue
            if ch in ("'", '"'):
                quote = ch
                out.append(" ")
                i += 1
            elif line.startswith("//", i):
                break
            elif line.startswith("/*", i):
                in_block = True
                i += 2
            else:
                out.append(ch)
                i += 1
        result.append("".join(out))
    return result


def _call_argument_count(line: str, open_paren: int) -> int | None:
    depth = 0
    commas = 0
    saw_token = False
    for char in line[open_paren:]:
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                return commas + 1 if saw_token else 0
        elif char == "," and depth == 1:
            commas += 1
        elif depth == 1 and not char.isspace():
            saw_token = True
    return None


def _is_vision_or_common(path: Path) -> bool:
    parts = [part.lower() for part in path.parts]
    name = path.name.lower()
    return (
        "vision" in name or "vit" in name or "mmproj" in name
        or any(part in {"vision", "vit", "common", "kernels", "platform"} for part in parts)
    )


def scan_file(engine_root: Path, path: Path) -> list[Finding]:
    relative = path.relative_to(engine_root).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    if not any(token in text for token in (
        "__shfl", "__ballot", "__any", "__all", "__syncwarp",
        "STRATA_SHFL_W_DEFAULT", "strata_ballot32", "strata_syncwarp",
        "warpSize", "warp_size", "WARP_SIZE", "__lane_id", "threadIdx", "WAVE_SIZE", "WARP_WIDTH",
    )):
        return []
    lines = _code_lines(text)
    findings: list[Finding] = []
    compat = "hip_compat" in relative.lower() or path.name.lower() == "strata_hip.h"

    for line_number, line in enumerate(lines, 1):
        for match in SHUFFLE.finditer(line):
            name = match.group(1)
            argc = _call_argument_count(line, match.end() - 1)
            if argc is None:
                category = "shuffle-call-multiline-review"
                message = "Multiline shuffle call needs manual width review."
            else:
                required = 4 if name.endswith("_sync") else 3
                if argc >= required:
                    continue
                category = "shuffle-width-implicit"
                message = f"{name} has no explicit logical lane width argument."
            findings.append(Finding(relative, line_number, category, name, message))

        for match in VOTE.finditer(line):
            name = match.group(1)
            findings.append(Finding(
                relative, line_number, "ballot-width-implicit", name,
                f"{name} uses an implicit whole-wave lane mask; review logical lane width.",
            ))

        for match in WARP_SYNC.finditer(line):
            name = match.group(1)
            findings.append(Finding(
                relative, line_number, "sync-width-implicit", name,
                f"{name} uses an implicit wavefront barrier; review logical lane width.",
            ))

        if compat and re.search(r"#\s*define\s+STRATA_SHFL_W_DEFAULT\s*\([^)]*\)\s*32\b", line):
            findings.append(Finding(
                relative, line_number, "compat-default-width", "STRATA_SHFL_W_DEFAULT",
                "Compatibility shuffles silently default to logical width 32.",
            ))
        if compat and re.search(r"\bstrata_ballot32\s*\(", line):
            findings.append(Finding(
                relative, line_number, "compat-ballot-fixed-width", "strata_ballot32",
                "Ballot compatibility path implements a fixed 32-lane logical mask.",
            ))
        if compat and re.search(r"\bstrata_syncwarp\s*\(", line):
            findings.append(Finding(
                relative, line_number, "compat-sync-wave-assumption", "strata_syncwarp",
                "Sync wrapper uses a wavefront barrier; review per target architecture.",
            ))

        if path.suffix.lower() in SOURCE_SUFFIXES and _is_vision_or_common(path):
            for match in ASSUMPTIONS.finditer(line):
                findings.append(Finding(
                    relative, line_number, "warp-width-assumption", match.group(0),
                    "Vision/common code references a physical or hard-coded lane width.",
                ))
    return findings


def scan_tree(engine_root: Path) -> list[Finding]:
    findings: list[Finding] = []
    for path in sorted(engine_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        relative = path.relative_to(engine_root)
        if not relative.parts or relative.parts[0] not in {"include", "src"}:
            continue
        findings.extend(scan_file(engine_root, path))
    return sorted(set(findings))


def added_lines(repo_root: Path, base: str) -> set[tuple[str, int]]:
    proc = subprocess.run(
        ["git", "diff", "--unified=0", base, "--", "engine"],
        cwd=repo_root, text=True, capture_output=True, check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.strip() or f"git diff exited {proc.returncode}")
    current_file: str | None = None
    new_line = 0
    added: set[tuple[str, int]] = set()
    hunk = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")
    for line in proc.stdout.splitlines():
        if line.startswith("+++ b/"):
            current_file = line[6:]
        elif line.startswith("@@ "):
            match = hunk.match(line)
            if match:
                new_line = int(match.group(1))
        elif line.startswith("+") and not line.startswith("+++"):
            if current_file and current_file.startswith("engine/"):
                added.add((current_file[len("engine/"):], new_line))
            new_line += 1
        elif line.startswith(" "):
            new_line += 1
    return added


def new_findings(repo_root: Path, findings: Iterable[Finding], base: str) -> list[Finding]:
    added = added_lines(repo_root, base)
    return [finding for finding in findings if (finding.file, finding.line) in added]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", type=Path, default=Path("engine"), help="engine directory")
    parser.add_argument("--report", action="store_true", help="read-only inventory of all findings; always exits 0")
    parser.add_argument("--base", default="origin/main", help="git ref used to check newly added findings")
    args = parser.parse_args(argv)
    engine_root = args.engine.resolve()
    repo_root = engine_root.parent
    findings = scan_tree(engine_root)
    selected = findings if args.report else new_findings(repo_root, findings, args.base)
    payload = {
        "mode": "report" if args.report else "new-since-base",
        "base": None if args.report else args.base,
        "count": len(selected),
        "findings": [asdict(item) for item in selected],
    }
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0 if args.report or not selected else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"hip_compat_check: {exc}", file=sys.stderr)
        raise SystemExit(2)
