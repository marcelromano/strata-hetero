// include/strata/program/logits_dump.hpp - the dump --dump-logits writes: its rows, and whether a run may say it dumped.
//
// The file is `i32 hdr[2] = {n_vocab, n_rows}` followed by n_rows x n_vocab f32 rows, which is what
// tools/kld-harness/kld_harness.py's read_strata() parses.  The header goes out WITH THE FIRST ROW rather than at open, so a
// run that dumps nothing leaves no header promising rows that were never written.  What it must not leave either is a
// 0-byte file plus the line "logits dumped" and exit code 0: that is what a q4_lite run did when its decode ran in the
// speculative loop (which has its own dump site) instead of the per-token loop.  A reader cannot tell an empty file from a
// dump of nothing, so the run has to fail instead of claiming success.
#pragma once

#include <cstdint>
#include <cstdio>

#include "strata/program/logits_selection.hpp"

namespace strata::program::logits_dump {

/// The two i32 the file starts with, written as they stand (two int32: no padding).
struct Header {
    int32_t n_vocab = 0;
    int32_t n_rows = 0;
};

/// The header of a dump over `total` positions at `stride`: n_vocab and the rows `selected()` will actually write.
inline Header header_for(int64_t n_vocab, int64_t total, int64_t stride) {
    return Header{(int32_t) n_vocab, (int32_t) strata::program::logits_selection::row_count(total, stride)};
}

/// One selected position's row: the header before the first one, then n_vocab floats.  False when the write failed (the
/// caller stops the run with a message: a short dump is not a dump).
inline bool write_row(std::FILE* f, const Header& hdr, const float* row, bool& hdr_written) {
    if (f == nullptr || row == nullptr || hdr.n_vocab <= 0) return false;
    if (!hdr_written) {
        if (std::fwrite(&hdr, sizeof hdr, 1, f) != 1) return false;
        hdr_written = true;
    }
    return std::fwrite(row, sizeof(float), (size_t) hdr.n_vocab, f) == (size_t) hdr.n_vocab;
}

/// What a finished run may say about its dump.  `closed` is fclose()'s answer.
struct Report {
    bool ok = true;             ///< the file is the dump its header describes
    bool wrote_rows = false;    ///< at least one row reached it
    bool count_mismatch = false;///< rows written differed from hdr.n_rows
    bool size_mismatch = false; ///< file size differed from 8 + rows * n_vocab * 4
};

/// Expected file byte size for a dump with `hdr` and `rows_written` rows (0 when no row was written).
inline int64_t expected_bytes(const Header& hdr, int64_t rows_written) {
    if (rows_written <= 0 || hdr.n_vocab <= 0) return 0;
    return 8 + rows_written * (int64_t) hdr.n_vocab * (int64_t) sizeof(float);
}

/// Current byte offset of an open stream (64-bit safe), or -1 on error.
inline int64_t file_pos(std::FILE* f) {
    if (f == nullptr) return -1;
#if defined(_WIN32)
    return (int64_t) _ftelli64(f);
#elif defined(_POSIX_C_SOURCE) || defined(__unix__) || defined(__APPLE__)
    return (int64_t) ftello(f);
#else
    return (int64_t) std::ftell(f);
#endif
}

/// A requested dump is ok only when it was closed cleanly and holds what its header promises: every planned row, or none
/// when the selection planned none (total <= 0).  `hdr_written` false with rows planned is the q4_lite case: the decode
/// never reached the dump site, so the run must not report a dump.
inline Report report(bool requested, const Header& hdr, bool hdr_written, bool closed) {
    Report r;
    if (!requested) return r;
    r.wrote_rows = hdr_written;
    r.ok = closed && (hdr_written || hdr.n_rows <= 0);
    return r;
}

/// Strict check against both the planned row count and the actual byte offset (`ftell`/`_ftelli64`/`ftello`).
inline Report report(bool requested, const Header& hdr, bool hdr_written, int64_t rows_written, int64_t bytes_written,
                     bool closed) {
    Report r;
    if (!requested) return r;
    r.wrote_rows = hdr_written || rows_written > 0;
    if (rows_written != (int64_t) hdr.n_rows) {
        r.count_mismatch = true;
        r.ok = false;
        return r;
    }
    if (hdr.n_rows <= 0) {
        if (hdr_written || bytes_written > 0) {
            r.size_mismatch = true;
            r.ok = false;
            return r;
        }
        r.ok = closed && bytes_written == 0;
        return r;
    }
    const int64_t want = expected_bytes(hdr, rows_written);
    if (bytes_written != want) {
        r.size_mismatch = true;
        r.ok = false;
        return r;
    }
    r.ok = closed && hdr_written;
    return r;
}

} // namespace strata::program::logits_dump
