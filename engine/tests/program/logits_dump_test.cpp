// tests/program/logits_dump_test.cpp - the --dump-logits file's contract (include/strata/program/logits_dump.hpp).
//
// The bug this locks down: a q4_lite run wrote NO row (its decode runs in the speculative loop, which has its own dump
// site) and still printed "logits dumped" with exit code 0, leaving a 0-byte file.  An empty file is not a dump of
// nothing - a reader (tools/kld-harness/kld_harness.py's read_strata) refuses it, so the run has to fail too.
//
// Plain asserts-style checks, no GPU and no model: builds with MSVC and GCC.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "strata/program/logits_dump.hpp"
#include "strata/program/logits_selection.hpp"

namespace ld = strata::program::logits_dump;
namespace ls = strata::program::logits_selection;

static int fails = 0;
#define CHECK(x)                                                                   \
    do {                                                                           \
        if (!(x)) {                                                                \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++fails;                                                               \
        }                                                                          \
    } while (0)

// The file read back the way the harness reads it: two int32, then n_rows x n_vocab floats, no slack.
static bool read_back(const std::string& path, int32_t& n_vocab, int32_t& n_rows, std::vector<float>& rows) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    int32_t hdr[2] = {0, 0};
    rows.clear();
    const bool header = std::fread(hdr, sizeof hdr, 1, f) == 1;
    if (header) {
        rows.resize((size_t) hdr[0] * (size_t) hdr[1]);
        if (!rows.empty() && std::fread(rows.data(), sizeof(float), rows.size(), f) != rows.size()) rows.clear();
        const bool exact = std::fgetc(f) == EOF;   // nothing after the rows
        header == exact ? (void) 0 : (rows.clear());
    }
    std::fclose(f);
    n_vocab = hdr[0];
    n_rows = hdr[1];
    return header && (!rows.empty() || n_rows == 0);
}

int main() {
    // the header describes exactly the rows selected() writes, for every stride
    for (int64_t total : {1, 2, 5, 128, 129}) {
        for (int64_t stride : {1, 2, 3, 7}) {
            const ld::Header h = ld::header_for(248320, total, stride);
            int64_t rows = 0;
            for (int64_t pos = 0; pos < total; ++pos) rows += ls::selected(pos, total, stride) ? 1 : 0;
            CHECK(h.n_vocab == 248320);
            CHECK((int64_t) h.n_rows == rows);
            CHECK(h.n_rows == ls::row_count(total, stride));
        }
    }

    // write_rows: a run that reaches no position writes nothing at all - no header promising rows that were never written
    {
        const ld::Header h = ld::header_for(4, 3, 1);
        bool hdr_written = false;
        const ld::Report r = ld::report(true, h, hdr_written, true);
        CHECK(!r.ok);            // THE BUG: this used to be "ok" with a 0-byte file and a success line
        CHECK(!r.wrote_rows);
        CHECK(h.n_rows == 3);    // the planned rows are what makes the empty file a failure
        // ... and nothing selected (total 0) is a dump of nothing, which is honest
        const ld::Report none = ld::report(true, ld::header_for(4, 0, 1), false, true);
        CHECK(none.ok);
        CHECK(!none.wrote_rows);
        // no --dump-logits at all: nothing to report
        CHECK(ld::report(false, h, false, true).ok);
    }
    // fclose()'s failure propagates, and a file with rows but no clean close is not ok either
    CHECK(!ld::report(true, ld::header_for(4, 3, 1), true, false).ok);
    CHECK(ld::report(true, ld::header_for(4, 3, 1), true, true).ok);

    // the whole file, row by row: header once, then one row per selected position, exactly n_vocab floats each
    {
        const std::string path = (std::filesystem::temp_directory_path() / "strata_logits_dump_test.bin").string();
        const int64_t n_vocab = 6, total = 10, stride = 3;
        const ld::Header h = ld::header_for(n_vocab, total, stride);
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f != nullptr);
        bool hdr_written = false, all = true;
        std::vector<float> want;
        for (int64_t pos = 0; pos < total; ++pos) {
            if (!ls::selected(pos, total, stride)) continue;
            std::vector<float> row((size_t) n_vocab);
            for (int64_t v = 0; v < n_vocab; ++v) row[(size_t) v] = (float) (pos * 100 + v);
            want.insert(want.end(), row.begin(), row.end());
            all = ld::write_row(f, h, row.data(), hdr_written) && all;
        }
        CHECK(all);
        CHECK(hdr_written);
        CHECK(std::fclose(f) == 0);
        int32_t rv = 0, rr = 0;
        std::vector<float> got;
        CHECK(read_back(path, rv, rr, got));
        CHECK(rv == n_vocab);
        CHECK(rr == h.n_rows);
        CHECK(got == want);   // the harness's rows, in order
        std::remove(path.c_str());
    }

    // a write that cannot succeed is a false, not a silent short file: a read-only stream
    {
        const std::string path = (std::filesystem::temp_directory_path() / "strata_logits_dump_test_ro.bin").string();
        std::FILE* f = std::fopen(path.c_str(), "rb");   // does not exist: no stream either
        CHECK(f == nullptr);
        const float row[2] = {1.0f, 2.0f};
        bool hdr_written = false;
        CHECK(!ld::write_row(f, ld::header_for(2, 1, 1), row, hdr_written));
        CHECK(!hdr_written);
        // a header of no columns is refused too (nothing could read it)
        std::FILE* w = std::fopen(path.c_str(), "wb");
        CHECK(w != nullptr);
        CHECK(!ld::write_row(w, ld::Header{0, 1}, row, hdr_written));
        CHECK(std::fclose(w) == 0);
        std::remove(path.c_str());
    }

    // strict report: count and ftell byte size must match the header
    {
        const ld::Header h = ld::header_for(6, 10, 3); // selected: 0, 3, 6, 9 => 4 rows
        CHECK(h.n_rows == 4);
        CHECK(ld::expected_bytes(h, 4) == 8 + 4 * 6 * 4);
        CHECK(ld::expected_bytes(h, 0) == 0);
        // exact match passes
        CHECK(ld::report(true, h, true, 4, ld::expected_bytes(h, 4), true).ok);
        CHECK(ld::report(true, h, true, 4, ld::expected_bytes(h, 4), true).wrote_rows);
        // close failure still fails
        CHECK(!ld::report(true, h, true, 4, ld::expected_bytes(h, 4), false).ok);
        // 0 rows written when 4 planned fails (q4_lite bug)
        const ld::Report empty = ld::report(true, h, false, 0, 0, true);
        CHECK(!empty.ok);
        CHECK(!empty.wrote_rows);
        CHECK(empty.count_mismatch);
        // partial write (e.g. only spec row written without prefill rows, or stopped early on EOS) fails
        const ld::Report partial = ld::report(true, h, true, 1, ld::expected_bytes(h, 1), true);
        CHECK(!partial.ok);
        CHECK(partial.wrote_rows);
        CHECK(partial.count_mismatch);
        // size mismatch against ftell fails even if row counter matches
        const ld::Report bad_size = ld::report(true, h, true, 4, ld::expected_bytes(h, 4) - 4, true);
        CHECK(!bad_size.ok);
        CHECK(bad_size.size_mismatch);
        // total 0 with 0 bytes and no header is ok; stray bytes fail
        const ld::Header hz = ld::header_for(6, 0, 1);
        CHECK(ld::report(true, hz, false, 0, 0, true).ok);
        CHECK(!ld::report(true, hz, false, 0, 8, true).ok);
        CHECK(ld::report(true, hz, false, 0, 8, true).size_mismatch);
        CHECK(!ld::report(true, hz, true, 0, 0, true).ok);
        // not requested: always ok
        CHECK(ld::report(false, h, false, 0, 0, false).ok);
    }

    // simulated prefill [0, n_prompt - 1) + speculative loop [n_prompt - 1, n_prompt - 1 + max_new)
    for (int64_t max_new : {1, 2}) {
        for (int64_t stride : {1, 2, 3, 7}) {
            if (stride > 1 && max_new != 1) continue; // CLI enforces max_new==1 for stride>1
            const int64_t n_vocab = 5, n_prompt = 11;
            const int64_t total = n_prompt - 1 + max_new;
            const ld::Header h = ld::header_for(n_vocab, total, stride);
            const std::string path = (std::filesystem::temp_directory_path() / "strata_logits_dump_split_test.bin").string();
            std::FILE* f = std::fopen(path.c_str(), "wb");
            CHECK(f != nullptr);
            bool hdr_written = false, all = true;
            int64_t rows_written = 0;
            std::vector<float> want;
            // phase 1: prefill covers [0, n_prompt - 1)
            for (int64_t pos = 0; pos < n_prompt - 1; ++pos) {
                if (!ls::selected(pos, total, stride)) continue;
                std::vector<float> row((size_t) n_vocab);
                for (int64_t v = 0; v < n_vocab; ++v) row[(size_t) v] = (float) (pos * 10 + v);
                want.insert(want.end(), row.begin(), row.end());
                all = ld::write_row(f, h, row.data(), hdr_written) && all;
                ++rows_written;
            }
            // phase 2: speculative loop covers [n_prompt - 1, total)
            for (int64_t pos = n_prompt - 1; pos < total; ++pos) {
                if (!ls::selected(pos, total, stride)) continue;
                std::vector<float> row((size_t) n_vocab);
                for (int64_t v = 0; v < n_vocab; ++v) row[(size_t) v] = (float) (pos * 10 + v);
                want.insert(want.end(), row.begin(), row.end());
                all = ld::write_row(f, h, row.data(), hdr_written) && all;
                ++rows_written;
            }
            const int64_t bytes = ld::file_pos(f);
            const bool closed = std::fclose(f) == 0;
            const ld::Report r = ld::report(true, h, hdr_written, rows_written, bytes, closed);
            CHECK(all);
            CHECK(r.ok);
            CHECK(r.wrote_rows);
            CHECK(bytes == 8 + (int64_t) h.n_rows * n_vocab * 4);
            int32_t rv = 0, rr = 0;
            std::vector<float> got;
            CHECK(read_back(path, rv, rr, got));
            CHECK(rv == n_vocab);
            CHECK(rr == h.n_rows);
            CHECK(got == want);
            std::remove(path.c_str());
        }
    }

    std::printf("logits_dump tests: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
