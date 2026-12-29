// CPU-only tests for the on-disk session format (include/strata/core/conversation_file.hpp).
// Built with -DSTRATA_BUILD_CONVERSATION_TESTS=ON; no CUDA, no model.
#include "strata/core/conversation_file.hpp"
#include "strata/core/ckpt_cow.hpp"
#include "strata/core/session_save_reclaim.hpp"

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <new>
#include <thread>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
void set_env(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1); else unsetenv(name);
#endif
}
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

ConversationBuffer pattern(size_t n, uint8_t seed) {
    ConversationBuffer b;
    b.resize(n);
    b.visit(0, n, [&](uint8_t* p, size_t c, size_t at) {
        for (size_t i = 0; i < c; ++i) p[i] = uint8_t((at + i) * 131u + seed);
        return true;
    });
    return b;
}

std::vector<uint8_t> bytes_of(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = uint8_t(i * 7u + seed);
    return v;
}

ConversationCheckpoint checkpoint(size_t tokens, uint8_t seed) {
    ConversationCheckpoint c;
    for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(1000 + i));
    c.imgs = {{3, 0x1234567890abcdefull ^ seed}};
    c.gdn = bytes_of(4099, seed);
    c.ple = bytes_of(77, seed + 1);
    c.tails = bytes_of(301, seed + 2);
    c.dead = bytes_of(64, seed + 3);
    c.block_pos = bytes_of(8, seed + 4);
    c.used = 42 + seed;
    return c;
}

SavedConversation sample() {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(100 + i);
    s.layer_lo = 0; s.layer_hi = 48;
    s.cvec = false;
    s.live = checkpoint(1000, 1);
    s.checkpoints.push_back(checkpoint(10, 2));
    s.checkpoints.push_back(checkpoint(500, 3));
    for (int layer = 0; layer < 3; ++layer) {
        ConversationKv kv;
        kv.format = 2 + layer; kv.cells = 1024; kv.heads = 2; kv.head_dim = 256;
        kv.page_size = 64; kv.pooled_rows = layer == 2 ? 0 : 9; kv.idx_dim = 128;
        // > 16 MiB so the buffer spans several segments
        kv.k = pattern(layer == 0 ? (17u << 20) + 5 : 4096, uint8_t(layer));
        kv.v = pattern(4096 + layer, uint8_t(layer + 10));
        kv.k_scale = pattern(layer == 1 ? 0 : 512, uint8_t(layer + 20));
        kv.v_scale = pattern(512, uint8_t(layer + 30));
        kv.pooled = pattern(layer == 2 ? 0 : 9 * 128 * 4, uint8_t(layer + 40));
        s.kv.push_back(std::move(kv));
    }
    return s;
}

// format v1 golden: the file the fixed sample() gives (size and session_hash64 of all bytes, seed 0)
constexpr size_t kGoldenSize = 17878535;
constexpr uint64_t kGoldenHash = 0x70f812b350360d09ull;

bool same_checkpoint(const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
    return a.ids == b.ids && a.imgs == b.imgs && a.gdn == b.gdn && a.ple == b.ple && a.tails == b.tails &&
           a.dead == b.dead && a.block_pos == b.block_pos && a.used == b.used && b.stage_parts.empty();
}

bool same(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.layer_lo != b.layer_lo || a.layer_hi != b.layer_hi || a.cvec != b.cvec ||
        !same_checkpoint(a.live, b.live) || a.checkpoints.size() != b.checkpoints.size() || a.kv.size() != b.kv.size() ||
        a.stage_images.size() != b.stage_images.size())
        return false;
#ifdef STRATA_WITH_LOOP
    if (a.loop_key != b.loop_key) return false;
#endif
    for (size_t i = 0; i < a.checkpoints.size(); ++i)
        if (!same_checkpoint(a.checkpoints[i], b.checkpoints[i])) return false;
    for (size_t i = 0; i < a.kv.size(); ++i) {
        const auto& x = a.kv[i]; const auto& y = b.kv[i];
        if (x.format != y.format || x.cells != y.cells || x.heads != y.heads || x.head_dim != y.head_dim ||
            x.page_size != y.page_size || x.pooled_rows != y.pooled_rows || x.idx_dim != y.idx_dim ||
            !(x.k == y.k) || !(x.v == y.v) || !(x.k_scale == y.k_scale) || !(x.v_scale == y.v_scale) ||
            !(x.pooled == y.pooled)) return false;
    }
    for (size_t k = 0; k < a.stage_images.size(); ++k)
        if (!same(a.stage_images[k], b.stage_images[k])) return false;
    return true;
}

std::vector<char> slurp(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}
void spit(const fs::path& p, const std::vector<char>& d) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.write(d.data(), (std::streamsize) d.size());
}

// no temporary file (any leftover of a write) in the directory
bool no_temp(const fs::path& dir) {
    for (const auto& e : fs::directory_iterator(dir)) {
        const std::string n = e.path().filename().string();
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".tmp") == 0 && n != "keep.bin.tmp") return false;
        if (n.size() > 4 && n.compare(n.size() - 4, 4, ".old") == 0) return false;   // the kept previous file
    }
    return true;
}

bool rejects(const fs::path& p, const SessionFileIdentity& id, const char* expect = nullptr,
             const SessionReadLimits& limits = {}) {
    SavedConversation out;
    size_t bytes = 0;
    std::string error;
    const bool ok = session_file_read(p.string(), id, out, bytes, error, limits);
    if (!ok && expect && error.find(expect) == std::string::npos) {
        std::fprintf(stderr, "  unexpected error text: %s (wanted %s)\n", error.c_str(), expect);
        return false;
    }
    return !ok && !error.empty();
}

void test_layer_split(const fs::path& dir, const SessionFileIdentity& id) {
    SavedConversation split;
    SavedConversation later;
    split.geometry[1] = later.geometry[1] = 48;
    split.layer_hi = later.layer_lo = 24;
    later.layer_hi = 48;
    split.live = checkpoint(32, 1);
    later.live = checkpoint(32, 2);
    split.live.imgs.clear();
    later.live.imgs.clear();
    split.checkpoints = {checkpoint(9, 3)};
    later.checkpoints = {checkpoint(9, 4)};
    split.checkpoints[0].imgs.clear();
    later.checkpoints[0].imgs.clear();
#ifdef STRATA_WITH_LOOP
    split.loop_key = later.loop_key = 77;
#endif
    ConversationKv first;
    first.cells = 32;
    first.k = pattern(113, 7);
    first.v = pattern(93, 8);
    ConversationKv last;
    last.cells = 32;
    last.k = pattern(235, 9);
    last.v = pattern(63, 10);
    split.kv.push_back(std::move(first));
    later.kv.push_back(std::move(last));
    split.stage_images.push_back(std::move(later));

    auto limits_for = [](const SavedConversation& s) {
        SessionReadLimits limits;
        limits.geometry = s.geometry;
        limits.layer_range = std::make_pair(s.layer_lo, s.layer_hi);
        limits.max_tokens = 32;
        limits.max_checkpoints = 1;
        limits.max_kv_layers = 1;
        limits.max_state_bytes = {4099, 77, 301, 64, 8};
        limits.max_kv_bytes = {{s.kv[0].k.size(), s.kv[0].v.size(), 0, 0, 0}};
        return limits;
    };
    auto limits = limits_for(split);
    limits.stage_limits.push_back(limits_for(split.stage_images[0]));
    size_t written = 0, read = 0;
    std::string error;
    const auto path = dir / "staged.bin";
    if (!session_file_write(path.string(), split, id, written, error)) {
        check(false, "layer split: write succeeds");
        return;
    }
    const auto disk = slurp(path);
    check(disk.size() >= 12 && std::memcmp(disk.data(), "STRSESS\x01", 8) == 0 && (uint8_t) disk[8] == 2,
          "layer split: default writer emits STRSESS v2 (not v3 without the env)");
    SavedConversation back;
    check(session_file_read(path.string(), id, back, read, error, limits) && read == written && same(split, back),
          "layer split: running state, checkpoints, and each stage's K/V round trip");

    auto meta = split;
    std::vector<std::vector<SessionKvSource>> sources(2);
    for (size_t i = 0; i < sources.size(); ++i) {
        const auto& kv = i == 0 ? split.kv[0] : split.stage_images[0].kv[0];
        const std::array<const ConversationBuffer*, 5> parts{&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
        SessionKvSource source;
        source.cells = kv.cells;
        for (size_t j = 0; j < parts.size(); ++j) source.sizes[j] = parts[j]->size();
        source.read = [parts](size_t j, size_t off, void* dst, size_t n) { return parts[j]->read(dst, off, n); };
        sources[i].push_back(std::move(source));
    }
    meta.kv.clear();
    meta.stage_images[0].kv.clear();
    check(session_file_write_staged(path.string(), meta, sources, id, written, error) && slurp(path) == disk,
          "layer split: staged streaming and captured saves have identical bytes");
    sources[1][0].read = [](size_t, size_t, void*, size_t) { return false; };
    check(!session_file_write_staged(path.string(), meta, sources, id, written, error) && slurp(path) == disk && no_temp(dir),
          "layer split: failure while streaming a later shard retains the prior file");
    meta.stage_images[0].layer_lo = 25;
    check(!session_file_write(path.string(), meta, id, written, error) && slurp(path) == disk,
          "layer split: writer rejects a gap without replacing the file");

    auto refused_without_change = [&](const fs::path& p, const SessionReadLimits& bound, const char* why) {
        SavedConversation incumbent = split;
        incumbent.live.ids[0] = incumbent.stage_images[0].live.ids[0] = 23;
        auto expected = incumbent;
        size_t bytes = 17;
        SessionStatus st;
        check(!session_file_read(p.string(), id, incumbent, bytes, error, bound, &st) &&
              st.error == SessionError::invalid && error.find(why) != std::string::npos &&
              bytes == 17 && same(incumbent, expected), why);
    };
    refused_without_change(path, {}, "stage count");
    auto other_split = limits;
    other_split.stage_limits[0].layer_range = std::make_pair(int64_t(25), int64_t(48));
    refused_without_change(path, other_split, "layer range");
    const auto legacy = dir / "legacy-single.bin";
    auto single = split;
    single.layer_hi = 48;
    single.stage_images.clear();
    check(session_file_write(legacy.string(), single, id, written, error) &&
          session_file_read(legacy.string(), id, back, read, error) && same(single, back),
          "layer split: legacy v1 still loads on a single-stage runtime");
    refused_without_change(legacy, limits, "stage count");
    auto narrow = limits;
    narrow.stage_limits[0].max_kv_bytes[0][0] = 229;
    refused_without_change(path, narrow, "exceeds this engine's limit");

    constexpr size_t header = 64, trailer = 16;
    uint64_t first_size = 0;
    std::memcpy(&first_size, disk.data() + header, 8);
    const size_t second = header + 8 + (size_t) first_size;
    const auto damaged = dir / "staged-damaged.bin";
    auto data = disk;
    // Flip a K/V byte in the second shard. The last 16 payload bytes may carry the optional loop key.
    data[data.size() - trailer - 64] ^= 1;
    spit(damaged, data);
    refused_without_change(damaged, limits, "checksum mismatch");

    // Repair the outer length and hashes so the reader has to detect the missing/truncated shard itself.
    auto repair = [&](std::vector<char>& d) {
        const uint64_t payload_size = d.size() - header - trailer;
        std::memcpy(d.data() + 32, &payload_size, 8);
        const uint64_t h = session_hash64(d.data(), 56, 0);
        std::memcpy(d.data() + 56, &h, 8);
        const uint64_t ph = session_hash64(d.data() + header, payload_size, 0);
        std::memcpy(d.data() + header + payload_size, &ph, 8);
    };
    for (size_t cut : {second, second + 100}) {
        data = disk;
        data.erase(data.begin() + cut, data.end() - trailer);
        repair(data);
        spit(damaged, data);
        refused_without_change(damaged, limits, cut == second ? "payload ends early" : "exceeds the payload");
    }
    data = disk;
    data[second + 8 + 21 * 8 + 8] ^= 1;   // the later shard's first live token
    repair(data);
    spit(damaged, data);
    refused_without_change(damaged, limits, "inconsistent layer-split stage images");
}

std::vector<int64_t> v3_qsa_list(int64_t lo, int64_t hi, int64_t I) {
    std::vector<int64_t> v;
    for (int64_t l = lo; l < hi; ++l) if (l % I == I - 1) v.push_back(l);
    return v;
}

SavedConversation v3_sample(int64_t n_layers, int64_t I, bool draft) {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(200 + i);
    s.geometry[1] = n_layers;
    s.geometry[2] = I;
    s.geometry[11] = 256;
    s.layer_lo = 0; s.layer_hi = n_layers;
    s.cvec = true;
#ifdef STRATA_WITH_LOOP
    s.loop_key = 12345;
#endif
    const auto qsa = v3_qsa_list(0, n_layers, I);
    const size_t ng = (size_t) n_layers - qsa.size();
    const size_t per_gdn = 12, per_tail = 4, per_dead = 3, per_block = 2, ple = 7;
    auto make_cp = [&](size_t tokens, uint8_t seed, bool with_imgs) {
        ConversationCheckpoint c;
        for (size_t i = 0; i < tokens; ++i) c.ids.push_back(int32_t(1000 + i));
        if (with_imgs) c.imgs.push_back({3, 0x1234567890abcdefull ^ seed});
        c.gdn = bytes_of(ng * per_gdn, seed);
        c.ple = bytes_of(ple, uint8_t(seed + 1));
        c.tails = bytes_of(qsa.size() * per_tail, uint8_t(seed + 2));
        c.dead = bytes_of(qsa.size() * per_dead, uint8_t(seed + 3));
        c.block_pos = bytes_of(qsa.size() * per_block, uint8_t(seed + 4));
        c.used = 42 + seed;
        return c;
    };
    s.live = make_cp(32, 1, true);
    s.checkpoints.push_back(make_cp(9, 2, true));
    s.checkpoints[0].ids.assign(s.live.ids.begin(), s.live.ids.begin() + 9);
    for (size_t q = 0; q < qsa.size(); ++q) {
        ConversationKv kv;
        kv.format = 2; kv.cells = 32; kv.heads = 2; kv.head_dim = 256; kv.page_size = 64;
        kv.pooled_rows = 9; kv.idx_dim = 128;
        kv.k = pattern(64 + q, uint8_t(q));
        kv.v = pattern(48 + q, uint8_t(q + 10));
        kv.k_scale = pattern(16, uint8_t(q + 20));
        kv.v_scale = pattern(16, uint8_t(q + 30));
        kv.pooled = pattern(32, uint8_t(q + 40));
        s.kv.push_back(std::move(kv));
    }
    if (draft) {
        ConversationKv kv;
        kv.format = 2; kv.cells = 32; kv.heads = 2; kv.head_dim = 256; kv.page_size = 64;
        kv.pooled_rows = 0; kv.idx_dim = 128;
        kv.k = pattern(80, 77); kv.v = pattern(40, 78);
        kv.k_scale = pattern(8, 79); kv.v_scale = pattern(8, 80);
        s.kv.push_back(std::move(kv));
    }
    return s;
}

SavedConversation v3_split(const SavedConversation& full, const std::vector<int64_t>& cuts) {
    const int64_t I = full.geometry[2], n_layers = full.geometry[1];
    const auto all_qsa = v3_qsa_list(0, n_layers, I);
    const size_t ng = (size_t) n_layers - all_qsa.size();
    const bool has_draft = full.kv.size() == all_qsa.size() + 1;
    const size_t per_gdn = full.live.gdn.size() / ng;
    const size_t per_tail = full.live.tails.size() / all_qsa.size();
    const size_t per_dead = full.live.dead.size() / all_qsa.size();
    const size_t per_block = full.live.block_pos.size() / all_qsa.size();
    auto gdn_ord = [&](int64_t l) { size_t n = 0; for (int64_t x = 0; x < l; ++x) if (x % I != I - 1) ++n; return n; };
    auto qsa_ord = [&](int64_t l) { size_t n = 0; for (int64_t x = 0; x < l; ++x) if (x % I == I - 1) ++n; return n; };
    auto append_cp = [&](const ConversationCheckpoint& src, ConversationCheckpoint& dst, int64_t lo, int64_t hi) {
        dst.ids = src.ids; dst.imgs = src.imgs; dst.used = src.used;
        for (int64_t l = lo; l < hi; ++l) {
            if (l % I == I - 1) {
                const size_t q = qsa_ord(l);
                dst.tails.insert(dst.tails.end(), src.tails.begin() + q * per_tail, src.tails.begin() + (q + 1) * per_tail);
                dst.dead.insert(dst.dead.end(), src.dead.begin() + q * per_dead, src.dead.begin() + (q + 1) * per_dead);
                dst.block_pos.insert(dst.block_pos.end(), src.block_pos.begin() + q * per_block,
                                     src.block_pos.begin() + (q + 1) * per_block);
            } else {
                const size_t g = gdn_ord(l);
                dst.gdn.insert(dst.gdn.end(), src.gdn.begin() + g * per_gdn, src.gdn.begin() + (g + 1) * per_gdn);
            }
        }
        dst.ple = src.ple;
    };
    SavedConversation root;
    std::vector<SavedConversation> stages;
    for (size_t i = 0; i + 1 < cuts.size(); ++i) {
        SavedConversation st;
        st.geometry = full.geometry; st.layer_lo = cuts[i]; st.layer_hi = cuts[i + 1];
        st.cvec = full.cvec;
#ifdef STRATA_WITH_LOOP
        st.loop_key = full.loop_key;
#endif
        append_cp(full.live, st.live, cuts[i], cuts[i + 1]);
        st.checkpoints.resize(full.checkpoints.size());
        for (size_t c = 0; c < full.checkpoints.size(); ++c)
            append_cp(full.checkpoints[c], st.checkpoints[c], cuts[i], cuts[i + 1]);
        for (int64_t l = cuts[i]; l < cuts[i + 1]; ++l)
            if (l % I == I - 1) st.kv.push_back(full.kv[qsa_ord(l)]);
        if (i + 2 == cuts.size() && has_draft) st.kv.push_back(full.kv.back());
        if (i == 0) root = std::move(st);
        else stages.push_back(std::move(st));
    }
    root.stage_images = std::move(stages);
    return root;
}

SessionReadLimits v3_stage_limits(const SavedConversation& full, int64_t lo, int64_t hi, bool draft) {
    const int64_t I = full.geometry[2], n_layers = full.geometry[1];
    const auto all_qsa = v3_qsa_list(0, n_layers, I);
    const auto loc_qsa = v3_qsa_list(lo, hi, I);
    const size_t ng = (size_t) n_layers - all_qsa.size();
    const size_t per_gdn = full.live.gdn.size() / ng;
    const size_t per_tail = full.live.tails.size() / all_qsa.size();
    const size_t per_dead = full.live.dead.size() / all_qsa.size();
    const size_t per_block = full.live.block_pos.size() / all_qsa.size();
    const size_t local_ng = (size_t) (hi - lo) - loc_qsa.size();
    SessionReadLimits l;
    l.geometry = full.geometry;
    l.layer_range = std::make_pair(lo, hi);
    l.max_tokens = full.live.ids.size();
    l.max_checkpoints = full.checkpoints.size();
    l.max_kv_layers = loc_qsa.size() + (draft ? 1 : 0);
    l.max_state_bytes = {local_ng * per_gdn, full.live.ple.size(), loc_qsa.size() * per_tail,
                         loc_qsa.size() * per_dead, loc_qsa.size() * per_block};
    l.max_kv_bytes.assign((size_t) l.max_kv_layers, {});
    for (size_t q = 0; q < loc_qsa.size(); ++q) {
        size_t gi = 0;
        for (size_t x = 0; x < all_qsa.size(); ++x) if (all_qsa[x] == loc_qsa[q]) { gi = x; break; }
        const auto& k = full.kv[gi];
        l.max_kv_bytes[q] = {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()};
    }
    if (draft) {
        const auto& k = full.kv.back();
        l.max_kv_bytes[loc_qsa.size()] = {k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()};
    }
    return l;
}

SessionReadLimits v3_limits_for(const SavedConversation& full, const std::vector<int64_t>& cuts) {
    const bool has_draft = full.kv.size() == v3_qsa_list(0, full.geometry[1], full.geometry[2]).size() + 1;
    const size_t nst = cuts.size() - 1;
    auto lim = [&](size_t i) {
        const bool draft = has_draft && i + 1 == nst;
        return v3_stage_limits(full, cuts[i], cuts[i + 1], draft);
    };
    SessionReadLimits outer = lim(0);
    for (size_t i = 1; i < nst; ++i) outer.stage_limits.push_back(lim(i));
    return outer;
}

SessionReadLimits v3_limits_for_draft_stage(const SavedConversation& full, const std::vector<int64_t>& cuts,
                                            size_t draft_stage) {
    const bool has_draft = full.kv.size() == v3_qsa_list(0, full.geometry[1], full.geometry[2]).size() + 1;
    const size_t nst = cuts.size() - 1;
    auto lim = [&](size_t i) {
        const bool draft = has_draft && i == draft_stage;
        return v3_stage_limits(full, cuts[i], cuts[i + 1], draft);
    };
    SessionReadLimits outer = lim(0);
    for (size_t i = 1; i < nst; ++i) outer.stage_limits.push_back(lim(i));
    outer.draft_stage = has_draft ? (int64_t) draft_stage : -1;
    return outer;
}

void test_v3_portable(const fs::path& dir, const SessionFileIdentity& base) {
    (void) base;
    const SavedConversation full = v3_sample(48, 4, true);
    const std::vector<int64_t> c24{0, 24, 48}, c28{0, 28, 48}, c32{0, 32, 48};
    const SavedConversation solo = full;
    const SavedConversation split24 = v3_split(full, c24);
    const SavedConversation split28 = v3_split(full, c28);
    const SavedConversation split32 = v3_split(full, c32);

    SessionConfig cfg;
    cfg.engine_version = "0.1.93-hip"; cfg.backend = "hip"; cfg.kv = "fp16";
    cfg.max_context = 262144; cfg.kv_resident = 1; cfg.mtp_window = 32;
    cfg.kv_rot = false; cfg.rope = {1, 1000000.0, 1.0, 1.0, 262144.0, 0.0, 1.0, 32.0, 1.0};
    cfg.cvec = 77; cfg.switches = {{"native_qsa", 1}, {"native_rope", 1}};
    const uint64_t hip_cfg = session_config_fingerprint(cfg);
    const uint64_t portable = session_portable_config_fingerprint(cfg);
    const SessionFileIdentity hip{0x1111222233334444ull, hip_cfg, portable, 0xabcdef, "fp16", 262144};
    cfg.engine_version = "0.1.93-cuda"; cfg.backend = "cuda";
    const uint64_t cuda_cfg = session_config_fingerprint(cfg);
    const uint64_t cuda_portable = session_portable_config_fingerprint(cfg);
    const SessionFileIdentity cuda{hip.model, cuda_cfg, cuda_portable, hip.tokenizer, "fp16", 262144};
    check(hip.portable == cuda.portable && hip.config != cuda.config &&
          cuda.portable == session_portable_config_fingerprint(cfg),
          "v3: portable identity ignores backend, legacy config does not (computed independently per backend)");
    SessionConfig other = cfg; other.kv = "int8";
    check(session_portable_config_fingerprint(other) != portable,
          "v3: portable identity keeps the KV type strict");

    SessionWriteOptions wo;
    wo.portable = true;
    size_t written = 0, read = 0;
    std::string error;
    const auto solo_path = dir / "v3-solo.bin";
    check(session_file_write(solo_path.string(), solo, hip, written, error, wo), "v3: solo write by HIP identity");
    {
        const auto g = slurp(solo_path);
        check(g.size() >= 128 && std::memcmp(g.data(), "STRSESS\x03", 8) == 0 &&
              uint8_t(g[8]) == 3 && uint8_t(g[12]) == 128, "v3: header magic/version/size");
    }
    auto lim24 = v3_limits_for(full, c24);
    auto lim_solo = v3_limits_for(full, {0, 48});
    // : a v3 file without META must be refused before indexing the per-layer presence arrays.
    {
        const auto g = slurp(solo_path);
        std::vector<char> tiny(128 + 16, 0);
        std::memcpy(tiny.data(), g.data(), 128);
        const uint64_t zero = 0;
        std::memcpy(tiny.data() + 104, &zero, 8);
        std::memcpy(tiny.data() + 112, &zero, 8);
        const uint64_t hh = session_hash64(tiny.data(), 120, 0);
        std::memcpy(tiny.data() + 120, &hh, 8);
        const auto no_meta = dir / "v3-no-meta.bin";
        spit(no_meta, tiny);
        SavedConversation keep = solo;
        keep.live.ids[0] = 7;
        const auto expected = keep;
        size_t b = 99;
        SessionStatus st;
        check(!session_file_read(no_meta.string(), cuda, keep, b, error, lim_solo, &st) &&
              st.error == SessionError::invalid && b == 99 && same(keep, expected) &&
              error.find("META") != std::string::npos,
              "v3: refuses a file without META before indexing presence arrays, preserving destination");
    }
    // : META declaring state larger than the remaining payload is refused before allocating it.
    {
        auto data = slurp(solo_path);
        const uint64_t huge = uint64_t(1) << 40;
        const size_t per_gdn_offset = 128 + 24 + 160;
        std::memcpy(data.data() + per_gdn_offset, &huge, 8);
        const auto bloated = dir / "v3-bloated-meta.bin";
        spit(bloated, data);
        SavedConversation keep = solo;
        keep.live.ids[0] = 7;
        const auto expected = keep;
        size_t b = 99;
        SessionStatus st;
        auto l = lim_solo;
        uint64_t admitted = 0;
        int calls = 0;
        l.admit = [&](uint64_t n, std::string&) { admitted = n; ++calls; return true; };
        const uint64_t file_bytes = (uint64_t) [&] { const auto g = slurp(bloated); return g.size(); }();
        check(!session_file_read(bloated.string(), cuda, keep, b, error, l, &st) &&
              st.error == SessionError::invalid && b == 99 && same(keep, expected) &&
              error.find("payload") != std::string::npos && calls == 1 &&
              admitted == session_read_peak_bytes(file_bytes),
              "v3: mandatory payload check refuses declared state larger than remaining bytes before allocation");
    }
    // : the RAM floor is consulted before META vectors are allocated, so a floor exceeded by those vectors refuses
    // immediately (before parsing META), with the destination untouched.
    {
        SavedConversation wide = solo;
        wide.live.ids.resize(4096);
        for (size_t i = 0; i < wide.live.ids.size(); ++i) wide.live.ids[i] = int32_t(i + 1);
        wide.live.imgs.resize(512);
        for (size_t i = 0; i < wide.live.imgs.size(); ++i) wide.live.imgs[i] = {int64_t(i), uint64_t(i) * 17 + 1};
        const auto wide_path = dir / "v3-wide-meta.bin";
        check(session_file_write(wide_path.string(), wide, hip, written, error, wo), "v3: wide-META write");
        auto data = slurp(wide_path);
        const int64_t wrong_tokens = 1;
        std::memcpy(data.data() + 80, &wrong_tokens, 8);
        const uint64_t hh = session_hash64(data.data(), 120, 0);
        std::memcpy(data.data() + 120, &hh, 8);
        const auto wide_bad = dir / "v3-wide-meta-tampered.bin";
        spit(wide_bad, data);
        SavedConversation keep = solo;
        keep.live.ids[0] = 7;
        const auto expected = keep;
        size_t b = 99;
        SessionStatus st;
        auto l = v3_limits_for(wide, {0, 48});
        uint64_t asked = 0;
        int calls = 0;
        const uint64_t file_bytes = (uint64_t) data.size();
        l.admit = [&](uint64_t n, std::string& why) {
            asked = n; ++calls;
            why = "RAM floor exceeded by META vectors";
            return false;
        };
        check(!session_file_read(wide_bad.string(), cuda, keep, b, error, l, &st) &&
              st.error == SessionError::memory && b == 99 && same(keep, expected) &&
              calls == 1 && asked == session_read_peak_bytes(file_bytes) &&
              error.find("META vectors") != std::string::npos,
              "v3: RAM floor exceeded by META vectors refuses before parsing META, preserving destination");
    }
    // : admission counts the reconstructed stage images (PLE and metadata replicated per stage).
    {
        auto l = lim24;
        uint64_t asked = 0;
        l.admit = [&](uint64_t n, std::string&) { asked = n; return true; };
        SavedConversation rb;
        const uint64_t file_bytes = (uint64_t) [&] { const auto g = slurp(solo_path); return g.size(); }();
        check(session_file_read(solo_path.string(), cuda, rb, read, error, l) && same(split24, rb) &&
              asked > session_read_peak_bytes(file_bytes),
              "v3: RAM admission includes reconstructed stage images beyond the physical file size");
    }
    // : CoW checkpoints (state only in shared_payload) are measured and written through the ckpt_* accessors.
    {
        SavedConversation shared = solo;
        ckpt_freeze_shared(shared.live);
        for (auto& c : shared.checkpoints) ckpt_freeze_shared(c);
        const auto shared_path = dir / "v3-shared.bin";
        check(session_file_write(shared_path.string(), shared, hip, written, error, wo),
              "v3: shared-payload (CoW) checkpoints pass the SAVE plan");
        SavedConversation rb;
        check(session_file_read(shared_path.string(), cuda, rb, read, error, lim_solo) && same(solo, rb),
              "v3: shared-payload (CoW) checkpoints round trip bit-exactly");
    }
    SavedConversation back;
    check(session_file_read(solo_path.string(), cuda, back, read, error, lim24) && read == written &&
          same(split24, back), "v3: solo -> s24 read by CUDA is bit-exact by logical layer");
    check(session_file_read(solo_path.string(), cuda, back, read, error, lim_solo) && same(solo, back),
          "v3: solo -> solo read by CUDA is bit-exact");

    const auto s24_path = dir / "v3-s24.bin";
    wo.portable = true;
    check(session_file_write(s24_path.string(), split24, hip, written, error, wo), "v3: s24 staged write");
    {
        const auto g = slurp(s24_path);
        check(g.size() >= 128 && std::memcmp(g.data(), "STRSESS\x03", 8) == 0, "v3: s24 file is v3");
    }
    auto lim28 = v3_limits_for(full, c28);
    check(session_file_read(s24_path.string(), cuda, back, read, error, lim28) && same(split28, back),
          "v3: s24 -> s28 read by CUDA is bit-exact by logical layer");
    auto lim32 = v3_limits_for(full, c32);
    check(session_file_read(s24_path.string(), cuda, back, read, error, lim32) && same(split32, back),
          "v3: s24 -> s32 read by CUDA is bit-exact by logical layer");
    {
        SavedConversation expected_first = split24;
        ConversationKv draft_kv = std::move(expected_first.stage_images[0].kv.back());
        expected_first.stage_images[0].kv.pop_back();
        expected_first.kv.push_back(std::move(draft_kv));
        auto lim_draft_first = v3_limits_for_draft_stage(full, c24, 0);
        check(session_file_read(s24_path.string(), cuda, back, read, error, lim_draft_first) && same(expected_first, back),
              "v3: DRAF/MTP K/V redirects to the first requested stage");
    }
    check(session_file_read(s24_path.string(), cuda, back, read, error, lim_solo) && same(solo, back),
          "v3: s24 -> solo read by CUDA is bit-exact");

    const auto s28_path = dir / "v3-s28.bin";
    check(session_file_write(s28_path.string(), split28, hip, written, error, wo), "v3: s28 staged write by HIP");
    check(session_file_read(s28_path.string(), cuda, back, read, error, lim_solo) && same(solo, back),
          "v3: s28(HIP) -> solo(CUDA) accepted and bit-exact");
    check(session_file_read(s28_path.string(), cuda, back, read, error, lim24) && same(split24, back),
          "v3: s28 -> s24 read by CUDA is bit-exact");

    // Environment default selects v3 write without options.portable.
    const auto s32_path = dir / "v3-s32-env.bin";
    set_env("STRATA_STRSESS_PORTABLE", "1");
    SessionWriteOptions env_wo;
    const bool wrote_env = session_file_write(s32_path.string(), split32, cuda, written, error, env_wo);
    set_env("STRATA_STRSESS_PORTABLE", "");
    check(wrote_env && std::memcmp(slurp(s32_path).data(), "STRSESS\x03", 8) == 0,
          "v3: STRATA_STRSESS_PORTABLE=1 selects v3 by default");
    check(session_file_read(s32_path.string(), hip, back, read, error, lim24) && same(split24, back),
          "v3: s32 -> s24 portable round trip");
    //  (SAVE flow): the async writer with default options honors the same format selection as the sync SAVE.
    {
        const auto async_path = dir / "v3-s32-async.bin";
        set_env("STRATA_STRSESS_PORTABLE", "1");
        SessionAsyncWriter writer;
        SessionWriteOptions default_wo;
        check(writer.start(async_path.string(), split32, cuda, default_wo), "v3: async SAVE starts with default options");
        size_t ab = 0;
        std::string ae;
        const bool aok = writer.wait(ab, ae);
        set_env("STRATA_STRSESS_PORTABLE", "");
        check(aok && memcmp(slurp(async_path).data(), "STRSESS\x03", 8) == 0,
              "v3: async SAVE writes the v3 magic under STRATA_STRSESS_PORTABLE=1");
        const auto async_v2_path = dir / "v2-s32-async.bin";
        SessionAsyncWriter writer_v2;
        check(writer_v2.start(async_v2_path.string(), split32, cuda, SessionWriteOptions{}),
              "v2: async SAVE starts with default options");
        size_t vb = 0;
        std::string ve;
        const bool vok = writer_v2.wait(vb, ve);
        const auto vdata = slurp(async_v2_path);
        check(vok && vdata.size() >= 12 && memcmp(vdata.data(), "STRSESS\x01", 8) == 0 && (uint8_t) vdata[8] == 2,
              "v2: async SAVE writes STRSESS v2 by default on a layer split when portable is off");
    }

    // Explicit refusals: another model, KV type, head_dim, corrupted or truncated blob.
    auto refused = [&](const fs::path& p, const SessionFileIdentity& rid, const SessionReadLimits& lim,
                       const char* needle, const char* label) {
        SavedConversation keep = full;
        keep.live.ids[0] = 7;
        const auto expected = keep;
        size_t b = 99;
        SessionStatus st;
        const bool ok = session_file_read(p.string(), rid, keep, b, error, lim, &st);
        check(!ok && st.error == SessionError::invalid && b == 99 && same(keep, expected) &&
              (needle == nullptr || error.find(needle) != std::string::npos), label);
    };
    auto bad = hip; bad.model ^= 1;
    refused(solo_path, bad, lim_solo, "model", "v3: refuses another model");
    auto bad_kv = cuda; bad_kv.kv_type = "int8";
    refused(solo_path, bad_kv, lim_solo, "kv_type", "v3: refuses another kv_type");
    auto bad_geo = lim_solo;
    bad_geo.geometry->at(11) = 128;
    refused(solo_path, cuda, bad_geo, "head_dim", "v3: refuses another head_dim");
    auto bad_port = cuda; bad_port.portable ^= 1;
    refused(solo_path, bad_port, lim_solo, "portable", "v3: refuses another portable config fingerprint");
    auto bad_ctx = cuda; bad_ctx.max_context = 131072;
    refused(solo_path, bad_ctx, lim_solo, "max_context", "v3: refuses another max_context");
    auto bad_tok = cuda; bad_tok.tokenizer ^= 1;
    refused(solo_path, bad_tok, lim_solo, "tokenizer", "v3: refuses another tokenizer with identical weights");

    auto data = slurp(solo_path);
    const auto damaged = dir / "v3-damaged.bin";
    data[data.size() / 2] ^= 1;
    spit(damaged, data);
    refused(damaged, cuda, lim_solo, nullptr, "v3: refuses a corrupted payload");
    data = slurp(solo_path);
    data.resize(data.size() - 40);
    const auto truncated = dir / "v3-truncated.bin";
    spit(truncated, data);
    refused(truncated, cuda, lim_solo, nullptr, "v3: refuses a truncated blob");
    check(no_temp(dir), "v3: no temporary files left behind");
}
} // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("strata-session-test-" + std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count()));
    fs::create_directories(dir);
    const SessionFileIdentity id{0x1111222233334444ull, 0x5555666677778888ull};
    const SavedConversation original = sample();
    const fs::path good = dir / "good.bin";

    // round trip
    size_t written = 0;
    std::string error;
    check(session_file_write(good.string(), original, id, written, error), "write succeeds");
    check(error.empty(), "write leaves no error");

    // golden: format v1 is frozen. The fixed sample must give these exact bytes (little-endian header fields at
    // fixed offsets, and a fixed hash of the whole file); a format change must bump the version and this test.
    {
        const std::vector<char> g = slurp(good);
        auto u32 = [&](size_t o) { uint32_t v = 0; for (int i = 3; i >= 0; --i) v = v << 8 | uint8_t(g[o + i]); return v; };
        auto u64 = [&](size_t o) { uint64_t v = 0; for (int i = 7; i >= 0; --i) v = v << 8 | uint8_t(g[o + i]); return v; };
        check(g.size() >= 80 && std::memcmp(g.data(), "STRSESS\x01", 8) == 0, "golden: magic");
        check(u32(8) == 1 && u32(12) == 64, "golden: version 1, header 64 bytes (little-endian)");
        check(u64(16) == id.model && u64(24) == id.config, "golden: fingerprints at offsets 16 and 24");
        check(u64(32) == g.size() - 64 - 16, "golden: payload length at offset 32");
        check(u64(40) == 0 && u64(48) == 0, "golden: reserved fields are zero");
        check(std::memcmp(g.data() + g.size() - 8, "STRSEND\x01", 8) == 0, "golden: end marker");
        const uint64_t h = session_hash64(g.data(), g.size(), 0);
        const char* golden = std::getenv("STRATA_SESSION_GOLDEN_PRINT");
        if (golden) std::printf("golden size %zu hash %016llx\n", g.size(), (unsigned long long)h);
        check(g.size() == kGoldenSize && h == kGoldenHash, "golden: the fixed sample's file bytes are unchanged");
    }
    check(written == fs::file_size(good), "write reports the file size");
    test_layer_split(dir, id);
    test_v3_portable(dir, id);
    check(no_temp(dir), "no temporary left behind");
    {
        SavedConversation back;
        size_t read = 0;
        check(session_file_read(good.string(), id, back, read, error), "read succeeds");
        check(read == written, "read reports the file size");
        check(same(original, back), "round trip is identical");
    }
    // writing twice produces the same bytes (deterministic format)
    {
        const fs::path again = dir / "again.bin";
        check(session_file_write(again.string(), original, id, written, error), "second write");
        check(slurp(again) == slurp(good), "format is deterministic");
    }
    // saving over an existing file replaces it (MoveFileExW on Windows, rename elsewhere)
    {
        const fs::path over = dir / "over.bin";
        spit(over, std::vector<char>(100, 'o'));
        check(session_file_write(over.string(), original, id, written, error), "write over an existing file");
        check(slurp(over) == slurp(good), "existing file replaced by the session");
        check(no_temp(dir), "no temporary left behind after replace");
    }
    // buffered I/O (the path taken where direct I/O is refused or unavailable) writes and reads the same bytes
    {
        const char* inherited = std::getenv("STRATA_SESSION_BUFFERED");
        const std::string kept = inherited ? inherited : "";
        set_env("STRATA_SESSION_BUFFERED", "1");
        const fs::path p = dir / "buffered.bin";
        check(session_file_write(p.string(), original, id, written, error), "buffered write");
        check(slurp(p) == slurp(good), "buffered write equals the default write");
        SavedConversation back;
        size_t read = 0;
        check(session_file_read(p.string(), id, back, read, error) && same(original, back), "buffered read");
        set_env("STRATA_SESSION_BUFFERED", inherited ? kept.c_str() : nullptr);   // the caller's choice again
    }

    const std::vector<char> image = slurp(good);
    //  : the transactional write - a failure after the rename puts the previous file back, and a
    // successful write leaves neither temporary nor kept file behind
    {
        const fs::path p = dir / "trans.bin";
        const std::vector<char> old(10, 'q');
        spit(p, old);
        SessionWriteOptions opt;
        opt.fault = [](const char* step) { return std::string(step) == "dir_flush" ? EIO : 0; };
        SessionStatus st;
        const bool ok = session_file_write(p.string(), original, id, written, error, opt, &st);
#ifdef _WIN32
        check(!ok && st.published, "transactional: Windows reports the move as published (no folder flush to roll back)");
#else
        check(!ok && !st.published && st.rolled_back, "transactional: a folder flush failure rolls back");
        check(slurp(p) == old, "transactional: the previous file is back at its name");
#endif
        check(no_temp(dir), "transactional: no temporary or kept file left after the failure");
        check(session_file_write(p.string(), original, id, written, error) && no_temp(dir),
              "transactional: a successful write leaves nothing behind");
    }
    // truncation at every structural boundary and in the middle
    for (size_t cut : {size_t(0), size_t(7), size_t(63), size_t(64), size_t(65), size_t(200), image.size() / 2,
                       image.size() - 17, image.size() - 16, image.size() - 8, image.size() - 1}) {
        const fs::path p = dir / "cut.bin";
        spit(p, std::vector<char>(image.begin(), image.begin() + (std::ptrdiff_t) cut));
        check(rejects(p, id), "truncated file rejected");
    }
    // trailing garbage
    {
        auto d = image; d.push_back('x');
        const fs::path p = dir / "tail.bin"; spit(p, d);
        check(rejects(p, id, "size"), "file with trailing bytes rejected");
    }
    // flipped payload byte (inside the big K buffer), flipped header byte, flipped trailer
    for (size_t at : {size_t(64 + 300), image.size() / 2, size_t(20), image.size() - 12, image.size() - 3}) {
        auto d = image; d[at] ^= 0x40;
        const fs::path p = dir / "flip.bin"; spit(p, d);
        check(rejects(p, id), "corrupted byte rejected");
    }
    // other model or other configuration
    check(rejects(good, {id.model ^ 1, id.config}, "model"), "different model fingerprint rejected");
    check(rejects(good, {id.model, id.config ^ 1}, "config"), "different configuration rejected");
    // wrong version: header field patched and header hash recomputed so only the version differs
    {
        auto d = image;
        uint32_t v = 3; std::memcpy(d.data() + 8, &v, 4);
        const uint64_t h = session_hash64(d.data(), 56, 0); std::memcpy(d.data() + 56, &h, 8);
        const fs::path p = dir / "ver.bin"; spit(p, d);
        check(rejects(p, id, "version"), "unknown version rejected");
    }
    // a corrupted element count with a recomputed payload hash must fail on bounds, not allocate
    {
        auto d = image;
        // payload starts at 64: geometry 18*8, layer_lo, layer_hi, cvec = 21*8 bytes, then live.ids count
        const size_t at = 64 + 21 * 8;
        uint64_t huge = 0x0fffffffffffffffull; std::memcpy(d.data() + at, &huge, 8);
        uint64_t payload = 0; std::memcpy(&payload, d.data() + 32, 8);
        const uint64_t h = session_hash64(d.data() + 64, payload, 0);
        std::memcpy(d.data() + 64 + payload, &h, 8);
        const fs::path p = dir / "count.bin"; spit(p, d);
        check(rejects(p, id, "count"), "oversized count rejected before allocation");
    }
    // missing file
    check(rejects(dir / "absent.bin", id), "missing file rejected");
    // a failed read leaves the destination untouched
    {
        SavedConversation keep = sample();
        size_t b = 0;
        check(!session_file_read((dir / "absent.bin").string(), id, keep, b, error), "missing read fails");
        check(same(keep, original), "failed read does not modify the destination");
    }
    // Unseparated checkpoint stage parts are refused; no file appears.
    {
        SavedConversation split = sample();
        split.live.stage_parts.push_back(checkpoint(1, 9));
        const fs::path p = dir / "split.bin";
        check(!session_file_write(p.string(), split, id, written, error), "unseparated checkpoint stage parts refused");
        check(!fs::exists(p) && no_temp(dir), "refused write leaves no file");
    }
    // a write into a missing directory fails cleanly
    check(!session_file_write((dir / "nope" / "x.bin").string(), original, id, written, error),
          "write into a missing directory fails");
    // the hash is position-sensitive and seed-sensitive
    {
        const char a[] = "abcdefghijklmnopqrstuvwxyz0123456789", b[] = "bacdefghijklmnopqrstuvwxyz0123456789";
        check(session_hash64(a, sizeof a, 0) != session_hash64(b, sizeof b, 0), "hash sees swapped bytes");
        check(session_hash64(a, sizeof a, 0) != session_hash64(a, sizeof a, 1), "hash sees the seed");
        SessionHasher h; h.update(a, 5); h.update(a + 5, sizeof a - 5);
        check(h.digest() == session_hash64(a, sizeof a, 0), "streaming hash equals one-shot hash");
    }
    // model fingerprint: changes with content at the head of a file and with the file list
    {
        const fs::path m1 = dir / "m1.bin", m2 = dir / "m2.bin";
        spit(m1, std::vector<char>(3u << 20, 'a'));
        spit(m2, std::vector<char>(100, 'b'));
        uint64_t f1 = 0, f2 = 0, f3 = 0, f4 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0;
        const std::vector<SessionModelFile> both = {{"a", m1.string()}, {"b", m2.string()}};
        check(session_model_fingerprint(both, f1, error), "fingerprint ok");
        const std::vector<SessionModelFile> subset = {{"a", m1.string()}};
        const std::vector<SessionModelFile> roles = {{"b", m1.string()}, {"a", m2.string()}};
        check(session_model_fingerprint(subset, f2, error), "fingerprint subset ok");
        check(session_model_fingerprint(roles, f5, error), "fingerprint roles ok");
        check(f1 != f5, "fingerprint follows the role each file plays");
        // a moved folder: same roles, same bytes, other paths
        const fs::path moved = dir / "moved";
        fs::create_directories(moved);
        fs::copy_file(m1, moved / "m1.bin"); fs::copy_file(m2, moved / "m2.bin");
        const std::vector<SessionModelFile> moved_list = {{"a", (moved / "m1.bin").string()}, {"b", (moved / "m2.bin").string()}};
        check(session_model_fingerprint(moved_list, f6, error) && f6 == f1, "fingerprint does not follow the folder");
        // an optional input that is absent is recorded, not an error; a present one changes the fingerprint
        const std::vector<SessionModelFile> absent = {{"a", m1.string()}, {"b", m2.string()}, {"c", (dir / "nothere").string(), true}};
        const std::vector<SessionModelFile> present = {{"a", m1.string()}, {"b", m2.string()}, {"c", m2.string(), true}};
        check(session_model_fingerprint(absent, f7, error), "absent optional input ok");
        check(session_model_fingerprint(present, f8, error) &&
              f7 != f8 && f7 != f1, "optional input presence enters the fingerprint");
        auto d = slurp(m1); d[10] = 'z'; spit(m1, d);
        check(session_model_fingerprint(both, f3, error), "fingerprint after edit ok");
        check(f1 != f2 && f1 != f3, "fingerprint follows files and content");
        check(!session_model_fingerprint({{"x", (dir / "absent").string()}}, f4, error), "fingerprint of a missing file fails");
    }

    // only the deepest checkpoint is worth a disk write: the next turn resumes from it
    {
        std::vector<ConversationCheckpoint> chain;
        check(session_checkpoints_to_save(chain).empty(), "no checkpoints, none saved");
        chain.push_back(checkpoint(10, 2));
        chain.push_back(checkpoint(700, 3));
        chain.push_back(checkpoint(500, 4));
        const auto kept = session_checkpoints_to_save(chain);
        check(kept.size() == 1 && same_checkpoint(kept[0], chain[1]), "deepest checkpoint kept, alone");
    }
    // K/V streamed from its owner (no host copy): the same bytes as writing the captured image
    {
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> sources;
        for (const auto& k : original.kv) {
            SessionKvSource s;
            s.format = k.format; s.cells = k.cells; s.heads = k.heads; s.head_dim = k.head_dim;
            s.page_size = k.page_size; s.pooled_rows = k.pooled_rows; s.idx_dim = k.idx_dim;
            const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
            for (size_t i = 0; i < 5; ++i) s.sizes[i] = parts[i]->size();
            s.read = [parts](size_t part, size_t offset, void* dst, size_t n) {
                return parts[part]->read(dst, offset, n);
            };
            sources.push_back(std::move(s));
        }
        const fs::path p = dir / "streamed.bin";
        check(session_file_write(p.string(), meta, sources, id, written, error), "streamed write succeeds");
        check(slurp(p) == image, "streamed write equals the captured-image write");
        // a failing source leaves no file
        auto broken = sources;
        broken[1].read = [](size_t, size_t, void*, size_t) { return false; };
        const fs::path q = dir / "broken.bin";
        check(!session_file_write(q.string(), meta, broken, id, written, error), "failing source fails the write");
        check(!fs::exists(q) && no_temp(dir), "failed streamed write leaves no file");
        // K/V in the image and as sources at once is ambiguous: refused
        check(!session_file_write((dir / "both.bin").string(), original, sources, id, written, error),
              "image K/V plus sources refused");
    }

    // the configuration fingerprint: every field counts, doubles by their exact bits
    {
        SessionConfig c;
        c.engine_version = "0.1.38"; c.backend = "cuda"; c.kv = "int8"; c.max_context = 65536; c.kv_resident = 0;
        c.mtp_window = 4; c.rope.type = 0; c.rope.freq_base = 1e7; c.rope.factor = 1.0; c.rope.freq_scale = 1.0;
        c.rope.orig_ctx = 262144; c.rope.attn_factor = 1.0; c.rope.beta_fast = 32; c.rope.beta_slow = 1;
        c.switches = {{"STRATA_FAST_GDN", 0}};
        const uint64_t base = session_config_fingerprint(c);
        check(session_config_fingerprint(c) == base, "config fingerprint is deterministic");
        auto differs = [&](auto edit) { SessionConfig d = c; edit(d); return session_config_fingerprint(d) != base; };
        check(differs([](SessionConfig& d) { d.engine_version = "0.1.39"; }), "engine version enters the config");
        check(differs([](SessionConfig& d) { d.backend = "hip"; }), "backend enters the config");
        check(differs([](SessionConfig& d) { d.kv = "fp16"; }), "kv enters the config");
        check(differs([](SessionConfig& d) { d.max_context = 65537; }), "max context enters the config");
        check(differs([](SessionConfig& d) { d.kv_resident = 1; }), "kv residency enters the config");
        check(differs([](SessionConfig& d) { d.mtp_window = 0; }), "mtp window enters the config");
        check(differs([](SessionConfig& d) { d.kv_rot = true; }), "kv rotation enters the config");
        check(differs([](SessionConfig& d) { d.rope.factor = std::nextafter(1.0, 2.0); }),
              "a one-ulp rope change enters the config");
        check(differs([](SessionConfig& d) { d.rope.type = 2; }), "rope type enters the config");
        check(differs([](SessionConfig& d) { d.rope.beta_slow = 2; }), "rope beta enters the config");
        check(differs([](SessionConfig& d) { d.cvec = 7; }), "control vectors enter the config");
        check(differs([](SessionConfig& d) { d.switches[0].second = 1; }), "a switch value enters the config");
        check(differs([](SessionConfig& d) { d.switches.push_back({"X", 0}); }), "the switch list enters the config");
        // split serving across builds: the same backend never needs a note, another one is named in the log, and the
        // hand-over rule is a decision of its own (today every pair is allowed, the reader still checks the rest)
        check(split_backend_note("hip", "hip").empty(), "same backend: no split note");
        check(!split_backend_note("hip", "cuda").empty(), "another backend: the split note says it");
        check(split_backend_note("hip", "cuda").find("cuda") != std::string::npos, "the note names the reader's backend");
        check(split_handover_backends_compatible("hip", "cuda"), "a split pair may hand over across backends");
        // field boundaries: ("ab","c") and ("a","bc") hash differently
        SessionIdentityBuilder x(1), y(1);
        x.str("ab", "c"); y.str("a", "bc");
        check(x.digest() != y.digest(), "identity fields are length-delimited");
        SessionIdentityBuilder i(1), u(1);
        i.i64("n", 5); u.u64("n", 5);
        check(i.digest() != u.digest(), "identity fields are typed");
    }
    // bounds a read checks before it allocates, and the caller's admission
    {
        SessionReadLimits l;
        l.max_tokens = 999;   // the live state holds 1000
        check(rejects(good, id, "limit", l), "token count over the limit refused");
        l = {}; l.max_checkpoints = 1;
        check(rejects(good, id, "limit", l), "checkpoint count over the limit refused");
        l = {}; l.max_kv_layers = 2;
        check(rejects(good, id, "limit", l), "K/V layer count over the limit refused");
        l = {}; l.max_file_bytes = image.size() - 1;
        check(rejects(good, id, "limit", l), "file over the size limit refused");
        l = {};
        uint64_t asked = 0;
        l.admit = [&](uint64_t n, std::string& why) { asked = n; why = "no room for it"; return false; };
        check(rejects(good, id, "no room", l) && asked == session_read_peak_bytes(image.size()) &&
              asked > image.size(), "admission sees the parse's peak (more than the file) and can refuse");
        l = {};
        bool admitted = false;
        l.admit = [&](uint64_t, std::string&) { admitted = true; return true; };
        check(rejects(good, {id.model ^ 1, id.config}, "model", l) && !admitted,
              "admission is not asked for a foreign file");
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(good.string(), id, back, n, error, l) && admitted && same(back, original),
              "admitted file reads");
    }
    // free-space reserve: an impossible reserve refuses the write and leaves the existing file untouched
    {
        const fs::path p = dir / "reserve.bin";
        spit(p, std::vector<char>(10, 'r'));
        SessionWriteOptions opt;
        opt.min_free_bytes = UINT64_MAX / 2;
        check(!session_file_write(p.string(), original, id, written, error, opt) &&
              error.find("disk space") != std::string::npos, "write over the free-space reserve refused");
        check(slurp(p) == std::vector<char>(10, 'r') && no_temp(dir), "refused write keeps the old file, no temporary");
        opt.min_free_bytes = 1;
        uint64_t calls = 0;
        opt.progress = [&](uint64_t, uint64_t) { ++calls; };
        check(session_file_write(p.string(), original, id, written, error, opt) && slurp(p) == image,
              "write with a small reserve succeeds");
    }
    // a failed write over an existing session keeps it, and touches no other file (a planted "<name>.tmp", the old
    // fixed temporary pattern included)
    {
        const fs::path p = dir / "keep.bin", planted = dir / "keep.bin.tmp";
        check(session_file_write(p.string(), original, id, written, error), "keep: first write");
        spit(planted, std::vector<char>(5, 'p'));
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> broken(1);
        broken[0].sizes = {100, 0, 0, 0, 0};
        broken[0].read = [](size_t, size_t, void*, size_t) { return false; };
        check(!session_file_write(p.string(), meta, broken, id, written, error), "keep: failing write fails");
        check(slurp(p) == image, "keep: the previous session survives a failed write");
        check(slurp(planted) == std::vector<char>(5, 'p') && no_temp(dir), "keep: no other file touched");
    }
    // R1: the input list carries every expert file the loader resolved, per (layer, role) - a GGUF that only
    // native_experts.txt names changes the fingerprint when it changes; one file in two roles is two entries
    {
        const fs::path g1 = dir / "ext-a.gguf", g2 = dir / "ext-b.gguf";
        spit(g1, std::vector<char>(4096, 'g'));
        spit(g2, std::vector<char>(4096, 'h'));
        SessionInputs in;
        in.native_shards = {g1.string()};
        in.experts = {{"expert blk.0.ffn_gate", g1.string()}, {"expert blk.0.ffn_up", g2.string()},
                      {"expert blk.0.ffn_down", g2.string()}};
        const auto list = session_model_inputs(in);
        check(list.size() == 4, "inputs: shard plus three expert roles, none merged");
        uint64_t a = 0, b = 0, c = 0;
        check(session_model_fingerprint(list, a, error), "inputs: fingerprint");
        auto d = slurp(g2); d[0] = 'X'; spit(g2, d);   // the expert-only file changes; the CLI shard does not
        check(session_model_fingerprint(list, b, error) && a != b, "inputs: an expert-only GGUF enters the fingerprint");
        SessionInputs swapped = in;
        std::swap(swapped.experts[0].second, swapped.experts[1].second);
        check(session_model_fingerprint(session_model_inputs(swapped), c, error) && c != b,
              "inputs: the role each expert file plays enters the fingerprint");
    }
    // spill fp: an --mtp directory holding only draft_vocab.bin (an rt dir) resolves to the sibling GGUF the Metal
    // loader opens, not to dense.bin it never has; a pack dir keeps its own files; a cleared drafter lists nothing
    {
        const fs::path mroot = dir / "mtp", mdir = mroot / "rt", gg = mroot / "mtp-q2_0.gguf";   // the live layout: <data>/mtp/rt + sibling GGUF
        fs::create_directories(mdir);
        spit(mdir / "draft_vocab.bin", std::vector<char>(512, 'v'));
        spit(gg, std::vector<char>(4096, 'q'));
        const auto rt_list = session_mtp_pack_files(mdir.string());
        bool has_gguf = false, has_vocab = false, has_dense = false;
        for (const auto& e : rt_list) {
            if (e.path == gg.string()) has_gguf = true;
            if (e.role == "mtp draft_vocab.bin") has_vocab = true;
            if (e.path.find("dense.bin") != std::string::npos) has_dense = true;
        }
        check(has_gguf && has_vocab && !has_dense, "spill fp: an rt dir resolves to the sibling GGUF, no dense.bin");
        uint64_t fa = 0, fb = 0, fc = 0;
        check(session_model_fingerprint(rt_list, fa, error), "spill fp: the rt dir fingerprints");
        check(session_model_fingerprint(session_mtp_pack_files(mdir.string()), fb, error) && fa == fb,
              "spill fp: the fingerprint is stable");
        auto d = slurp(gg); d[0] = 'X'; spit(gg, d);
        check(session_model_fingerprint(rt_list, fc, error) && fc != fa, "spill fp: the sibling GGUF enters the fingerprint");
        // a pack folder keeps what its loader opens; an empty one and a cleared drafter list nothing
        const fs::path pdir = dir / "mtp-pack";
        fs::create_directories(pdir);
        spit(pdir / "dense.txt", std::vector<char>(64, 't'));
        spit(pdir / "dense.bin", std::vector<char>(1024, 'd'));
        const auto pl = session_mtp_pack_files(pdir.string());
        check(pl.size() == 2 && pl[0].role == "mtp dense.txt" && pl[1].role == "mtp dense.bin",
              "spill fp: a pack dir lists its own files, no sibling GGUF");
        check(session_model_fingerprint(pl, fa, error), "spill fp: the pack dir fingerprints");
        const fs::path edir = dir / "mtp-empty";
        fs::create_directories(edir);
        check(session_mtp_pack_files(edir.string()).empty(), "spill fp: a folder with nothing opens nothing");
        check(session_mtp_pack_files("").empty(), "spill fp: a cleared drafter lists no entry");
        // an --mtp GGUF file is the drafter itself; --mtp-draft-vocab names the subset explicitly
        const auto gl = session_mtp_pack_files(gg.string());
        check(gl.size() == 2 && gl[0].role == "mtp gguf" && gl[0].path == gg.string() &&
              gl[1].role == "mtp draft_vocab.bin" && gl[1].path == (mdir / "draft_vocab.bin").string(),
              "spill fp: --mtp FILE is the GGUF, with the rt vocab beside it");
        const fs::path vf = dir / "vocab-given.bin";
        spit(vf, std::vector<char>(256, 'w'));
        const auto vl = session_mtp_pack_files(mdir.string(), vf.string());
        check(vl.size() == 2 && vl[0].role == "mtp draft_vocab" && vl[0].path == vf.string() &&
              vl[1].role == "mtp gguf" && vl[1].path == gg.string(),
              "spill fp: --mtp-draft-vocab replaces the dir's vocab");
        // STRATA_METAL_MTP_GGUF (passed through by generate.cpp) overrides the sibling path, as window.cpp does
        const auto el = session_mtp_pack_files(mdir.string(), "", gg.string());
        check(el.size() == 2 && el[0].role == "mtp gguf" && el[0].path == gg.string() &&
              el[1].role == "mtp draft_vocab.bin", "spill fp: the env override names the GGUF");
    }
    // R2: runtime limits bound every array before it is allocated, and the file size follows from them
    {
        auto exact = [&] {
            SessionReadLimits l;
            l.max_tokens = 1000; l.max_checkpoints = 2; l.max_kv_layers = 3;
            l.geometry = original.geometry;
            l.layer_range = std::make_pair(original.layer_lo, original.layer_hi);
            l.max_state_bytes = {4099, 77, 301, 64, 8};
            for (const auto& k : original.kv)
                l.max_kv_bytes.push_back({k.k.size(), k.v.size(), k.k_scale.size(), k.v_scale.size(), k.pooled.size()});
            return l;
        };
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(good.string(), id, back, n, error, exact()) && same(back, original),
              "limits: a file within the exact runtime limits reads");
        check(session_read_max_file_bytes(exact()) >= image.size() &&
              session_read_max_file_bytes(exact()) < UINT64_MAX, "limits: the runtime limits bound the file size");
        check(session_read_max_file_bytes(SessionReadLimits{}) == UINT64_MAX, "limits: open limits leave it open");
        auto l = exact(); l.max_state_bytes[0] = 4098;
        check(rejects(good, id, "limit", l), "limits: a GDN state over the runtime size refused");
        l = exact(); l.max_state_bytes[4] = 7;
        check(rejects(good, id, "limit", l), "limits: block_pos over the runtime size refused");
        l = exact(); l.max_kv_bytes[0][0] = original.kv[0].k.size() - 1;
        check(rejects(good, id, "limit", l), "limits: a K buffer over the runtime size refused");
        l = exact(); l.max_kv_bytes[2][1] = original.kv[2].v.size() - 1;
        check(rejects(good, id, "limit", l), "limits: the draft's V over the runtime size refused");
        l = exact(); (*l.geometry)[3] ^= 1;
        check(rejects(good, id, "geometry", l), "limits: another geometry refused before the state is read");
        l = exact(); l.layer_range = std::make_pair(int64_t(0), int64_t(24));
        check(rejects(good, id, "layer", l), "limits: another layer range refused");
        // a huge count in a state array with a recomputed hash: refused by the bound, nothing allocated
        auto d = image;
        // live: ids count (8) + 1000*4, imgs count (8) + 1*16, then the gdn byte count
        const size_t at = 64 + 21 * 8 + 8 + 1000 * 4 + 8 + 16;
        uint64_t was = 0; std::memcpy(&was, d.data() + at, 8);
        check(was == 4099, "limits: test offset finds the GDN count");
        uint64_t huge = 3ull << 30; std::memcpy(d.data() + at, &huge, 8);
        uint64_t payload = 0; std::memcpy(&payload, d.data() + 32, 8);
        const uint64_t h = session_hash64(d.data() + 64, payload, 0);
        std::memcpy(d.data() + 64 + payload, &h, 8);
        const fs::path p = dir / "bigstate.bin"; spit(p, d);
        check(rejects(p, id, nullptr, exact()), "limits: an oversized state count refused before allocation");
        // status kinds of a read
        SessionStatus st;
        check(!session_file_read(p.string(), id, back, n, error, exact(), &st) && st.error == SessionError::invalid,
              "status: a bad file is 'invalid'");
        l = exact();
        l.admit = [](uint64_t, std::string& why) { why = "no RAM"; return false; };
        check(!session_file_read(good.string(), id, back, n, error, l, &st) && st.error == SessionError::memory,
              "status: the RAM preflight is 'memory'");
    }
    // R3/R5: injected failures at each write step - kind, publication and the old file
    {
        const fs::path p = dir / "fault.bin";
        const std::vector<char> old(10, 'q');
        struct Case { const char* step; int err; SessionError kind; bool published; };
        for (const Case c : {Case{"write", ENOSPC, SessionError::storage, false},
#ifdef EDQUOT
                             Case{"write", EDQUOT, SessionError::storage, false},
#endif
                             Case{"write", EIO, SessionError::io, false},
                             Case{"file_flush", EIO, SessionError::io, false},
                             Case{"rename", EACCES, SessionError::io, false},
#ifndef _WIN32
                             //  : a folder flush that fails after the rename is rolled back
                             Case{"dir_flush", EIO, SessionError::io, false}
#else
                             Case{"dir_flush", EIO, SessionError::io, true}
#endif
                             }) {
            spit(p, old);
            SessionWriteOptions opt;
            const std::string want = c.step;
            const int code = c.err;
            opt.fault = [want, code](const char* step) { return want == step ? code : 0; };
            SessionStatus st;
            const bool ok = session_file_write(p.string(), original, id, written, error, opt, &st);
            check(!ok && st.error == c.kind, "fault: the failure has its kind");
            check(st.published == c.published, "fault: publication reported exactly");
            if (c.published) {
                check(slurp(p) == image && error.find("replaced") != std::string::npos,
                      "fault: after a published failure the new file is there and the error says so");
            } else {
                check(slurp(p) == old, "fault: a failure before the rename (or rolled back) keeps the old file");
                if (std::string(c.step) == "dir_flush") {
                    check(st.rolled_back && error.find("put back") != std::string::npos,
                          "fault: the folder flush failure says the previous file was put back");
                }
            }
            check(no_temp(dir), "fault: no temporary left behind");
        }
#ifndef _WIN32
        // a filesystem that cannot flush a folder: saved, and said
        spit(p, old);
        SessionWriteOptions opt;
        opt.fault = [](const char* step) { return std::string(step) == "dir_flush" ? EINVAL : 0; };
        SessionStatus st;
        check(session_file_write(p.string(), original, id, written, error, opt, &st) && st.dir_flush_unsupported &&
              slurp(p) == image, "fault: EINVAL on the folder flush is not a failure, and is reported");
#endif
        // the free-space preflight is 'storage'
        SessionWriteOptions big;
        big.min_free_bytes = UINT64_MAX / 2;
        SessionStatus st2;
        check(!session_file_write(p.string(), original, id, written, error, big, &st2) &&
              st2.error == SessionError::storage, "status: the free-space preflight is 'storage'");
        check(std::string(session_error_name(SessionError::storage)) == "storage" &&
              std::string(session_error_name(SessionError::memory)) == "memory" &&
              std::string(session_error_name(SessionError::invalid)) == "invalid" &&
              std::string(session_error_name(SessionError::io)) == "io", "status: protocol names");
    }
    // B: progress after every block, the last partial one included (a file below 16 MiB reports too), and the
    // blocking steps announced before they start
    {
        const fs::path p = dir / "progress.bin";
        std::vector<std::pair<uint64_t, uint64_t>> seen;
        std::vector<std::string> phases;
        SessionWriteOptions opt;
        opt.progress = [&](uint64_t d, uint64_t t) { seen.push_back({d, t}); };
        opt.phase = [&](const char* ph, uint64_t b) { phases.push_back(std::string(ph) + ":" + std::to_string(b)); };
        // a file below one block (the sample without its K/V layers) reports too: at the start and its one block
        SavedConversation small = original;
        small.kv.clear();
        check(session_file_write(p.string(), small, id, written, error, opt), "progress: small write");
        check(written > 0 && written < (16u << 20), "progress: the small file is below one block");
        check(seen.size() == 2 && seen[0] == std::make_pair(uint64_t(0), uint64_t(written)) &&
              seen[1] == std::make_pair(uint64_t(written), uint64_t(written)), "progress: start and the partial block");
        check(phases.size() == 2 && phases[0] == "flush:" + std::to_string(written) &&
              phases[1] == "publish:" + std::to_string(written), "progress: flush and publish announced, in order");
        opt.durable = false;
        phases.clear();
        check(session_file_write(p.string(), small, id, written, error, opt) && phases.size() == 1 &&
              phases[0].rfind("publish:", 0) == 0, "progress: no flush step announced without a flush");
        // a read reports every block, the first (the header's) included
        seen.clear();
        SessionReadLimits l;
        l.progress = [&](uint64_t d, uint64_t t) { seen.push_back({d, t}); };
        SavedConversation back;
        size_t n = 0;
        check(session_file_read(p.string(), id, back, n, error, l) && seen.size() == 1 &&
              seen[0] == std::make_pair(uint64_t(n), uint64_t(n)), "progress: a small read reports its one block");
        // the fixed sample: one full block and a partial one, both reported on write and on read
        seen.clear();
        opt.durable = true;
        check(session_file_write(p.string(), original, id, written, error, opt) && written > (16u << 20) &&
              written < (32u << 20), "progress: sample write");
        check(seen.size() == 3 && seen[1].first == (16u << 20) && seen[2].first == written,
              "progress: the sample's full block and its partial last block");
        seen.clear();
        check(session_file_read(p.string(), id, back, n, error, l) && seen.size() == 2 &&
              seen[0].first == (16u << 20) && seen[1].first == n, "progress: the sample's read reports both blocks");
        // a multi-block streamed write: 16 MiB blocks then the partial one, never more than a block apart
        SavedConversation meta = original;
        meta.kv.clear();
        std::vector<SessionKvSource> big(1);
        big[0].sizes = {(40u << 20) + 123, 0, 0, 0, 0};
        big[0].read = [](size_t, size_t, void* d, size_t c) { std::memset(d, 0x5a, c); return true; };
        seen.clear();
        opt.durable = true;
        check(session_file_write(p.string(), meta, big, id, written, error, opt), "progress: 40 MiB write");
        bool steps = seen.size() == 4 && seen.front().first == 0 && seen.back().first == written;
        for (size_t i = 1; i < seen.size(); ++i)
            steps = steps && seen[i].first > seen[i - 1].first && seen[i].first - seen[i - 1].first <= (16u << 20);
        check(steps, "progress: every block reported, at most 16 MiB apart, the last one at the end");
        // the allowance of a blocking step: bounded, growing with its size
        check(session_phase_limit_s(0) == 60 && session_phase_limit_s(1198691396) == 60 + (1198691396 >> 22) &&
              session_phase_limit_s(UINT64_MAX) == 3600, "phase limit: 60 s + 1 s per 4 MiB, at most an hour");
    }
    // A: the SAVE's RAM preflight comes BEFORE the checkpoint is copied
    {
        std::vector<ConversationCheckpoint> chain;
        chain.push_back(checkpoint(10, 2));
        chain.push_back(checkpoint(700, 3));
        chain.back().gdn.assign(8u << 20, 0x11);   // the deepest: an 8 MiB running state
        const auto before = chain;
        SessionSaveLive live;
        live.state_bytes = 5000; live.tokens = 1000; live.images = 1; live.kv_layers = 13;
        check(session_deepest_checkpoint(chain) == &chain[1], "save: deepest chosen by reference");
        {   // pin=N: the pinned checkpoint is the one kept, even when a deeper periodic one exists
            auto pinned_chain = chain;
            pinned_chain[0].pinned = true;
            check(session_deepest_checkpoint(pinned_chain) == &pinned_chain[0], "save: a pinned shared prefix beats a deeper checkpoint");
            check(session_deepest_checkpoint(chain) == &chain[1], "save: no pin, the deepest as before");
        }
        const uint64_t need = session_save_peak_bytes(&chain[1], live);
        check(need >= 2 * (uint64_t) chain[1].bytes() + 5000 + 4000 + (16u << 20) &&
              need <= 2 * (uint64_t) chain[1].bytes() + 5000 + 4000 + (18u << 20),
              "save: the peak counts two checkpoint copies, the live state, tokens and the buffer");
        SessionSaveLive huge = live;
        huge.state_bytes = UINT64_MAX;
        check(session_save_peak_bytes(&chain[1], huge) == UINT64_MAX, "save: the peak saturates");
        std::vector<ConversationCheckpoint> out(1);
        std::string why;
        uint64_t asked = 0;
        bool empty_when_asked = false;
        const auto refuse = [&](uint64_t n, std::string& w) { asked = n; empty_when_asked = out.empty(); w = "low RAM"; return false; };
        check(!session_save_checkpoints(chain, live, refuse, out, why) && why == "low RAM" && asked == need,
              "save: the preflight is asked for the peak and can refuse");
        check(empty_when_asked && out.empty(), "save: refused before any copy (nothing copied)");
        bool same_chain = chain.size() == before.size();
        for (size_t i = 0; same_chain && i < chain.size(); ++i) same_chain = same_checkpoint(chain[i], before[i]);
        check(same_chain, "save: a refusal leaves the live checkpoints untouched");
        const auto agree = [&](uint64_t, std::string&) { return true; };
        check(session_save_checkpoints(chain, live, agree, out, why) && out.size() == 1 &&
              same_checkpoint(out[0], chain[1]), "save: admitted, the deepest checkpoint is copied");
        check(session_save_checkpoints({}, live, agree, out, why) && out.empty(), "save: no checkpoints, none copied");
#if defined(__linux__) && !defined(__SANITIZE_ADDRESS__) && !defined(STRATA_NO_RLIMIT_TEST)
        // under a real address-space limit that cannot hold one more copy: the refusal comes first, no bad_alloc;
        // and the same limit with an admitting preflight does fail at the copy (the test can see the difference)
        std::vector<ConversationCheckpoint> fat(1);
        fat[0].ids = {1, 2, 3};
        fat[0].gdn.assign(256u << 20, 0x22);
        const fs::path old_file = dir / "old-session.bin";
        spit(old_file, std::vector<char>(9, 'o'));
        std::fflush(nullptr);
        const pid_t pid = ::fork();
        if (pid == 0) {
            long pages = 0, rss = 0;
            if (FILE* f = std::fopen("/proc/self/statm", "r")) { if (std::fscanf(f, "%ld %ld", &pages, &rss) != 2) pages = 0; std::fclose(f); }
            struct rlimit rl {};
            rl.rlim_cur = rl.rlim_max = (rlim_t) pages * (rlim_t) ::sysconf(_SC_PAGESIZE) + (64u << 20);
            if (pages <= 0 || ::setrlimit(RLIMIT_AS, &rl) != 0) ::_exit(10);
            std::vector<ConversationCheckpoint> o2;
            std::string w;
            const auto low = [](uint64_t n, std::string& m) { m = "need " + std::to_string(n); return false; };
            bool refused = false;
            try { refused = !session_save_checkpoints(fat, live, low, o2, w) && o2.empty(); } catch (...) { ::_exit(11); }
            if (!refused) ::_exit(12);
            try { session_save_checkpoints(fat, live, agree, o2, w); } catch (const std::bad_alloc&) { ::_exit(0); }
            ::_exit(13);   // the copy fitted: the limit did not bite, the test proves nothing
        }
        int status = 0;
        check(pid > 0 && ::waitpid(pid, &status, 0) == pid, "save: low-memory child ran");
        check(WIFEXITED(status) && WEXITSTATUS(status) == 0,
              "save: under a low address-space limit the preflight refuses before the copy (an admitted copy fails)");
        check(fat[0].gdn.size() == (256u << 20) && fat[0].gdn[12345] == 0x22 &&
              slurp(old_file) == std::vector<char>(9, 'o'), "save: live state and the old file intact");
#endif
    }
    // Opt-in pressure reclamation does not change the selected file bytes, even with pin=N.
    for (bool pin : {false, true}) {
        auto source = sample();
        source.checkpoints[0].pinned = pin;
        const auto live_before = source.live;
        auto expected = sample();
        expected.checkpoints = session_checkpoints_to_save(source.checkpoints);
        const fs::path before_path = dir / "reclaim-before.bin", after_path = dir / "reclaim-after.bin";
        check(session_file_write(before_path.string(), expected, id, written, error), "reclaim: baseline file written");
        ConversationCache parked(1u << 20, 4);
        SessionSaveLive sl; sl.state_bytes = source.live.bytes(); sl.tokens = source.live.ids.size();
        const auto freed = session_save_reclaim(source.checkpoints, parked, sl, 0,
                                                [] { return std::optional<uint64_t>(0); });
        check(freed.checkpoints == 1, "reclaim: a non-selected checkpoint released");
        check(same_checkpoint(source.live, live_before), "reclaim: live state remains intact");
        check(session_file_write(after_path.string(), source, id, written, error), "reclaim: file written after pressure");
        check(slurp(before_path) == slurp(after_path), "reclaim: file byte-identical to original selection");
        const auto old = slurp(after_path);
        SessionWriteOptions opt;
        opt.fault = [](const char* step) { return std::strcmp(step, "write") == 0 ? ENOSPC : 0; };
        SessionStatus status;
        check(!session_file_write(after_path.string(), source, id, written, error, opt, &status) &&
              status.error == SessionError::storage && !status.published, "reclaim: later write failure reported");
        check(slurp(after_path) == old && same_checkpoint(source.live, live_before) && no_temp(dir),
              "reclaim: later failure preserves old file and live state, no temporary left");
    }
    // R6: the folder the free-space query is asked about
    {
        check(session_free_space_dir("\\\\server\\share\\sessions\\chat.bin", true) == "\\\\server\\share\\sessions\\",
              "free space: UNC subfolder keeps its trailing backslash");
        check(session_free_space_dir("\\\\server\\share\\chat.bin", true) == "\\\\server\\share\\",
              "free space: UNC share root keeps its trailing backslash");
        check(session_free_space_dir("//server/share/s/chat.bin", true) == "\\\\server\\share\\s\\",
              "free space: forward slashes become backslashes");
        check(session_free_space_dir("C:\\chat.bin", true) == "C:\\", "free space: drive root");
        check(session_free_space_dir("C:chat.bin", true) == "C:\\", "free space: drive-relative name");
        check(session_free_space_dir("chat.bin", true).empty(), "free space: bare name is the current folder");
        check(session_free_space_dir("/a/b/chat.bin", false) == "/a/b", "free space: POSIX folder");
        check(session_free_space_dir("/chat.bin", false) == "/", "free space: POSIX root");
        check(session_free_space_dir("chat.bin", false) == ".", "free space: POSIX bare name");
    }
#ifndef _WIN32
    // what restore will not open: a symbolic link, a hard-linked file, a FIFO, a directory
    {
        const fs::path link = dir / "link.bin";
        fs::create_symlink(good, link);
        check(rejects(link, id, "symbolic link"), "a symbolic link is not followed");
        const fs::path hard = dir / "hard.bin";
        fs::create_hard_link(dir / "again.bin", hard);
        check(rejects(hard, id, "hard link"), "a hard-linked file is refused");
        fs::remove(hard);
        check(!rejects(dir / "again.bin", id), "the same file with one name again reads");
        const fs::path fifo = dir / "fifo.bin";
        check(::mkfifo(fifo.c_str(), 0600) == 0, "mkfifo");
        check(rejects(fifo, id, "regular"), "a FIFO is refused without blocking");
        check(rejects(dir / "moved", id, "regular"), "a directory is refused");
    }
    // saving over a symbolic link replaces the link, never writes through it; the new file is the owner's only
    {
        const fs::path target = dir / "target.bin", link = dir / "out-link.bin";
        spit(target, std::vector<char>(7, 't'));
        fs::create_symlink(target, link);
        check(session_file_write(link.string(), original, id, written, error), "write at a link name");
        check(!fs::is_symlink(link) && slurp(link) == image, "the link was replaced by the file");
        check(slurp(target) == std::vector<char>(7, 't'), "the link's target is untouched");
        struct stat st {};
        check(::stat(link.c_str(), &st) == 0 && (st.st_mode & 0777) == kSessionFileMode, "the session file is mode 0640");
    }
#endif

    // : one file per batch slot - N conversations of their own, each round-tripped exactly and never mixed.
    // A slot's file is an image of that slot's session alone (its own tokens, checkpoints and K/V), written and
    // read with the same calls the live session's file uses, so a restore into slot b gives b its conversation back.
    {
        constexpr int kSlots = 4;
        std::vector<SavedConversation> slot_meta(kSlots);
        std::vector<std::vector<std::vector<uint8_t>>> slot_kv(kSlots);   // the bytes each slot's sources give
        for (int b = 0; b < kSlots; ++b) {
            SavedConversation m;
            m.geometry = original.geometry;
            m.layer_lo = original.layer_lo; m.layer_hi = original.layer_hi;
            m.cvec = (b % 2) == 1;
            m.live = checkpoint(100 + (size_t) b * 7, uint8_t(10 + b));   // each slot holds another conversation
            m.checkpoints.push_back(checkpoint((size_t) b + 1, uint8_t(20 + b)));
            slot_meta[b] = std::move(m);
            for (const ConversationKv& k : original.kv) {
                const std::array<const ConversationBuffer*, 5> parts = {&k.k, &k.v, &k.k_scale, &k.v_scale, &k.pooled};
                for (const ConversationBuffer* part : parts) {
                    std::vector<uint8_t> v(part->size());
                    if (!v.empty() && !part->read(v.data(), 0, v.size())) check(false, "slots: source read");
                    for (uint8_t& x : v) x = uint8_t(x + b);   // the slot's own bytes: a shifted copy, same sizes
                    slot_kv[b].push_back(std::move(v));
                }
            }
        }
        auto sources_of = [&](int b) {
            std::vector<SessionKvSource> out;
            size_t i = 0;
            for (const ConversationKv& k : original.kv) {
                SessionKvSource src;
                src.format = k.format; src.cells = k.cells; src.heads = k.heads; src.head_dim = k.head_dim;
                src.page_size = k.page_size; src.pooled_rows = k.pooled_rows; src.idx_dim = k.idx_dim;
                for (size_t part = 0; part < 5; ++part) src.sizes[part] = slot_kv[b][i++].size();
                const size_t first = i - 5;
                src.read = [&slot_kv, b, first](size_t part, size_t offset, void* dst, size_t n) {
                    const std::vector<uint8_t>& v = slot_kv[b][first + part];
                    if (offset > v.size() || n > v.size() - offset) return false;
                    std::memcpy(dst, v.data() + offset, n);
                    return true;
                };
                out.push_back(std::move(src));
            }
            return out;
        };
        std::vector<fs::path> files;
        for (int b = 0; b < kSlots; ++b) {
            const fs::path p = dir / ("slot-" + std::to_string(b) + ".bin");
            files.push_back(p);
            check(session_file_write(p.string(), slot_meta[b], sources_of(b), id, written, error),
                  "slots: each slot's file is written");
        }
        for (int b = 0; b < kSlots; ++b) {
            SavedConversation back;
            size_t n = 0;
            check(session_file_read(files[b].string(), id, back, n, error), "slots: each slot's file reads");
            check(back.live.ids == slot_meta[b].live.ids && back.live.gdn == slot_meta[b].live.gdn &&
                  back.cvec == slot_meta[b].cvec, "slots: a slot reads its own conversation back");
            for (int c = 0; c < kSlots; ++c)
                if (c != b) check(back.live.ids != slot_meta[c].live.ids, "slots: never another slot's conversation");
            bool own = back.kv.size() == original.kv.size();
            for (size_t j = 0; own && j < back.kv.size(); ++j) {
                const std::array<const ConversationBuffer*, 5> parts = {&back.kv[j].k, &back.kv[j].v,
                                                                       &back.kv[j].k_scale, &back.kv[j].v_scale,
                                                                       &back.kv[j].pooled};
                for (size_t part = 0; part < 5 && own; ++part) {
                    const std::vector<uint8_t>& want = slot_kv[b][j * 5 + part];
                    std::vector<uint8_t> got(want.size());
                    own = parts[part]->size() == want.size() &&
                          (want.empty() || (parts[part]->read(got.data(), 0, got.size()) && got == want));
                }
            }
            check(own, "slots: the K/V read back is the slot's own bytes");
        }
        // a slot's file written twice gives the same bytes, and two slots' files differ
        const fs::path again = dir / "slot-1-again.bin";
        check(session_file_write(again.string(), slot_meta[1], sources_of(1), id, written, error),
              "slots: a slot's file is written again");
        check(slurp(again) == slurp(files[1]), "slots: a slot's file is deterministic");
        check(slurp(files[0]) != slurp(files[1]) && slurp(files[1]) != slurp(files[2]),
              "slots: two slots' files differ");
    }
    //  : host-only background writer.  The same bytes as the synchronous write, progress and phases
    // reported from the writer thread, injected failures at each step, cooperative cancellation before the
    // rename, and the destructor joining a cancelled write (no detached thread, no temporary left).
    {
        const fs::path p = dir / "async.bin";
        SessionAsyncWriter w;
        std::mutex pmu;
        std::vector<std::pair<uint64_t, uint64_t>> reports;
        std::vector<std::string> phases;
        std::thread::id writer_thread{};
        const std::thread::id main_thread = std::this_thread::get_id();
        SessionWriteOptions opt;
        opt.progress = [&](uint64_t done, uint64_t total) {
            std::lock_guard<std::mutex> lk(pmu);
            reports.emplace_back(done, total);
            writer_thread = std::this_thread::get_id();
        };
        opt.phase = [&](const char* phase, uint64_t) {
            std::lock_guard<std::mutex> lk(pmu);
            phases.emplace_back(phase ? phase : "");
        };
        check(w.start(p.string(), original, id, opt), "async: start succeeds");
        size_t n = 0;
        std::string e;
        SessionStatus st;
        check(w.wait(n, e, &st), "async: wait succeeds");
        check(w.state() == SessionWriteState::succeeded && w.done(), "async: state succeeded and done");
        check(st.error == SessionError::none && st.published && !st.rolled_back, "async: status published");
        check(n == image.size() && slurp(p) == image, "async: bytes equal the synchronous deterministic file");
        check(w.bytes_done() == w.bytes_total() && w.bytes_total() == n, "async: bytes counters end at the total");
        check(w.phase() == "publish", "async: last phase is publish");
        bool saw_flush = false, saw_publish = false, monotonic = true;
        uint64_t last = 0;
        for (const auto& r : reports) {
            monotonic = monotonic && r.first >= last && r.first <= r.second;
            last = r.first;
        }
        for (const auto& ph : phases) {
            saw_flush = saw_flush || ph == "flush";
            saw_publish = saw_publish || ph == "publish";
        }
        check(!reports.empty() && monotonic && reports.back().first == n && reports.front().first == 0,
              "async: progress starts at 0, is monotonic and ends at the total");
        check(saw_flush && saw_publish, "async: blocking phases announced before they start");
        check(writer_thread != main_thread, "async: callbacks run on the writer thread");
        check(no_temp(dir), "async: no temporary left behind");
    }
    // a second start while the first is running is refused (a small paused write by a large sample is enough:
    // poll the state at once; if it already finished the retry is allowed, so only assert never two at once)
    {
        const fs::path p = dir / "async-once.bin";
        SessionAsyncWriter w;
        check(w.start(p.string(), original, id), "async once: first start");
        const SessionWriteState s0 = w.state();
        if (s0 == SessionWriteState::running) check(!w.start((dir / "async-two.bin").string(), original, id),
                                                    "async once: a running writer refuses another start");
        size_t n = 0;
        std::string e;
        check(w.wait(n, e), "async once: first finishes");
    }
    // injected failures at every step: no success, typed error, no temporary, old file kept unless published
    for (const char* step : {"write", "file_flush", "rename", "dir_flush"}) {
        const fs::path p = dir / (std::string("async-fail-") + step + ".bin");
        const std::vector<char> old_bytes = {'o', 'l', 'd'};
        spit(p, old_bytes);
        SessionAsyncWriter w;
        SessionWriteOptions opt;
        opt.fault = [step](const char* which) { return which && std::strcmp(which, step) == 0 ? EIO : 0; };
        check(w.start(p.string(), original, id, opt), "async fault: start");
        size_t n = 0;
        std::string e;
        SessionStatus st;
        check(!w.wait(n, e, &st), "async fault: write fails");
        check(w.state() == SessionWriteState::failed, "async fault: state failed");
        check(st.error == SessionError::io && !e.empty(), "async fault: typed io error with a message");
        check(no_temp(dir), "async fault: no temporary left behind");
        if (std::strcmp(step, "dir_flush") != 0)
            check(slurp(p) == old_bytes && !st.published, "async fault: old file kept before publication");
        else if (st.published)
            check(slurp(p) == image, "async fault: post-rename failure reports published and the new file");
        else
            check(slurp(p) == old_bytes, "async fault: post-rename rollback keeps the old file");
    }
    // cooperative cancellation before the rename: old file kept, temporary removed, state cancelled
    {
        const fs::path p = dir / "async-cancel.bin";
        const std::vector<char> old_bytes = {'o', 'l', 'd'};
        spit(p, old_bytes);
        SessionAsyncWriter w;
        SessionAsyncWriter* wp = &w;
        SessionWriteOptions opt;
        opt.progress = [wp](uint64_t, uint64_t) { wp->cancel(); };
        check(w.start(p.string(), original, id, opt), "async cancel: start");
        size_t n = 0;
        std::string e;
        SessionStatus st;
        check(!w.wait(n, e, &st), "async cancel: write fails");
        check(w.state() == SessionWriteState::cancelled, "async cancel: state cancelled");
        check(e.find("cancel") != std::string::npos && !st.published, "async cancel: cancelled before publication");
        check(slurp(p) == old_bytes && no_temp(dir), "async cancel: old file kept and no temporary");
    }
    // scope end runs the destructor on a cancelled write: it joins, never leaves a detached writer or a file
    {
        const fs::path p = dir / "async-dtor.bin";
        SessionAsyncWriter w;
        SessionAsyncWriter* wp = &w;
        SessionWriteOptions opt;
        opt.progress = [wp](uint64_t, uint64_t) { wp->cancel(); };
        check(w.start(p.string(), original, id, opt), "async destructor: start");
    }
    check(!fs::exists(dir / "async-dtor.bin") && no_temp(dir), "async destructor: cancelled write left no file");
    // the RAM preflight accounts for the full host K/V snapshot when kv_bytes is set
    {
        SessionSaveLive base;
        base.state_bytes = 1000;
        base.tokens = 10;
        base.kv_layers = 1;
        SessionSaveLive with_kv = base;
        with_kv.kv_bytes = uint64_t(1) << 20;
        check(session_save_peak_bytes(nullptr, with_kv) == session_save_peak_bytes(nullptr, base) + (uint64_t(1) << 20),
              "save peak includes the full K/V snapshot bytes");
    }
    fs::remove_all(dir);
    std::printf("conversation_file_test: %d checks passed\n", checks);
    return 0;
}
