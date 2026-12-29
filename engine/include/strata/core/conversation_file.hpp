// On-disk persistence of a conversation's state (SavedConversation): one file holding the running state, the
// checkpoints the caller passes (the engine passes only the deepest one), every QSA layer's authoritative K/V and
// the draft layer's K/V.  A layer split stores one shard per stage in the same file.  Pure host code: no CUDA.
//
// Both versions are little-endian, with fixed-width integers and IEEE-754 floats; a big-endian build is refused at
// compile time.  The hashes detect accidental corruption; they do not authenticate a file: restore trusted files only.
#pragma once

#include "strata/core/conversation_cache.hpp"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#ifndef _WIN32
#include <cerrno>
#include <cstring>
#include <sys/stat.h>
#include <sys/types.h>
#endif

namespace strata::core {

// : a consumer that is only in the directory's group must be able to read persisted slot/session files.  On POSIX
// every file of the publisher (the temporary, which becomes the final by rename, and the spill index sidecar) is set
// to exactly 0640 with fchmod on the descriptor right after creation, regardless of the process umask.  The file is
// never wider than 0640 at any point and never grants 'others' any bit; the process umask is never changed.  Windows
// access follows the parent directory's ACL.
//
// Transition and provisioning: files created by earlier builds stay 0600 until rewritten or chmod'ed; a rewrite
// replaces the inode, while the publish backup hard link (.old) keeps the previous inode and its old mode (including
// 0600) until the publish ends.  fchmod changes neither the owner GID nor the directory's traversal bits: the handoff
// directory must already be traversable by the group and its files must get the right GID (a setgid directory, for
// example).  The server's automatic slot_save_dir creation uses 0700 and is not group-provisioned.
#ifndef _WIN32
inline constexpr unsigned kSessionFileMode = 0640;
// Deterministic test seams, null in production: the probe runs after the file exists and before fchmod (with the
// directory fd and name so the mode can be checked by name), and the fault hook may return a nonzero errno to fail
// the mode adjustment without relying on timing.
using SessionFileModeProbe = void (*)(const char* what, int dirfd, const char* name, int fd);
using SessionFileModeFault = int (*)(const char* what, int dirfd, const char* name);
inline SessionFileModeProbe session_file_mode_probe = nullptr;
inline SessionFileModeFault session_file_mode_fault = nullptr;
inline bool session_file_set_mode(int fd, std::string& error, const char* what = "session file",
                                  int dirfd = -1, const char* name = nullptr) {
    if (session_file_mode_probe) session_file_mode_probe(what, dirfd, name, fd);
    int e = session_file_mode_fault ? session_file_mode_fault(what, dirfd, name) : 0;
    if (e == 0 && ::fchmod(fd, static_cast<mode_t>(kSessionFileMode)) != 0) e = errno;
    if (e != 0) {
        error = std::string(what) + ": fchmod 0640: " + std::strerror(e);
        errno = e;
        return false;
    }
    return true;
}
#endif

// What the file is bound to: the model files it was computed with, and the engine settings that change what the
// saved bytes mean.  A read with any other identity is refused before the payload is parsed.
// v3 (portable layout) additionally uses `portable`, the semantic config digest that omits the backend and the
// pipeline split, plus the explicit `tokenizer`/`kv_type`/`max_context` compatibility fields.  The first two
// members keep their v1/v2 meaning and aggregate initialization remains valid.
struct SessionFileIdentity {
    uint64_t model = 0, config = 0;
    uint64_t portable = 0;       // v3: session_portable_config_fingerprint(config) (0: fall back to config)
    uint64_t tokenizer = 0;      // v3: tokenizer digest (0: not recorded)
    std::string kv_type;         // v3: KV storage/quantization name ("int8", "fp16", ...); empty: unchecked
    int64_t max_context = 0;     // v3: configured context length; 0: unchecked
};

// Non-cryptographic 64-bit hash with xxHash64-style rounds (NOT the standard XXH64 stream): corruption and identity
// checks, not adversarial input.  Streaming and one-shot agree.
class SessionHasher {
public:
    explicit SessionHasher(uint64_t seed = 0);
    void update(const void* data, size_t n);
    uint64_t digest() const;
private:
    void block(const uint8_t* p);
    uint64_t lane_[4];
    uint8_t pending_[32];
    size_t npending_ = 0;
    uint64_t total_ = 0;
};
uint64_t session_hash64(const void* data, size_t n, uint64_t seed);

// Typed, length-delimited fields for an identity hash: each field is (tag, type, length, bytes), so two different
// field lists never give the same byte stream, and a double is hashed by its exact bits (no decimal rounding).
class SessionIdentityBuilder {
public:
    explicit SessionIdentityBuilder(uint64_t seed) : hash_(seed) {}
    void str(const std::string& tag, const std::string& value);
    void i64(const std::string& tag, int64_t value);
    void u64(const std::string& tag, uint64_t value);
    void f64(const std::string& tag, double value);
    void bytes(const std::string& tag, const void* data, size_t n);
    uint64_t digest() const { return hash_.digest(); }
private:
    void field(const std::string& tag, uint8_t type, const void* data, uint64_t n);
    SessionHasher hash_;
};

// The RESOLVED rope configuration (rope_scaling.hpp, after the CLI flags and the model file's keys met).  The cached
// K is post-RoPE, so a different rotation makes the saved K mean something else.
struct SessionRope {
    int64_t type = 0;
    double freq_base = 0, factor = 0, freq_scale = 0, orig_ctx = 0, ext_factor = 0, attn_factor = 0, beta_fast = 0,
           beta_slow = 0;
};

// Every engine setting that changes what the saved state means.  Sampling, seeds, draft tuning, the expert tier and
// the prompt-reading chunk are not here: they change what is computed next, not what the saved cells hold.
struct SessionConfig {
    std::string engine_version;     // a file is bound to one engine version
    std::string backend;            // "cuda" or "hip": no cross-backend restore (see split_handover_backends_compatible)
    std::string kv;                 // --kv
    int64_t max_context = 0, kv_resident = 0, mtp_window = 0;
    bool kv_rot = false;            // STRATA_KV_ROT
    SessionRope rope;
    // the control vectors as loaded: a digest of the tables the engine uploaded (every file's content x its exact
    // scale, summed), the mode, the layer range and the direction; 0 when none is loaded
    uint64_t cvec = 0;
    // the arithmetic switches that change the computed state (name, value), in a fixed order
    std::vector<std::pair<std::string, int64_t>> switches;
};
uint64_t session_config_fingerprint(const SessionConfig& config);
// v3 portable compatibility identity: the same semantic configuration WITHOUT the backend, the engine build
// version and any pipeline split (which is not part of SessionConfig anyway).  KV/quant, context, residency, MTP
// window, KV rotation, rope, control vectors and arithmetic switches remain strict.
uint64_t session_portable_config_fingerprint(const SessionConfig& config);

// Split serving reads the prompt on one engine and makes the answer on another.  When the two engines are different
// BUILDS (a heterogeneous pair of cards, each needing its own backend), their config fingerprints can differ in
// fields that do not change what the saved cells mean.  This says whether a hand-over from a file saved by
// `from_backend` may be restored by an engine with `to_backend`, when the engines are known to be a split pair:
//
//   * the same backend: always yes (the fingerprints agree, or the difference is another field and the ordinary
//     identity check refuses it);
//   * a different backend: yes, and the caller says so in its log, because the K/V format and the arithmetic
//     switches are still compared by the ordinary check of every other field (see split_backend_note).
//
// It does NOT relax the model fingerprint, the engine version, the K/V format or the rope: a file of another model or
// another K/V layout is refused as before.  The layout itself is checked by the reader (geometry, layer range,
// sizes), not by this hash.
bool split_handover_backends_compatible(const std::string& from_backend, const std::string& to_backend);
// One plain line for the log when the two backends differ ("" when they are the same): what a hand-over crosses.
std::string split_backend_note(const std::string& from_backend, const std::string& to_backend);

// One model input the engine loaded and the role it plays ("native shard 1", "expert blk.3.ffn_up", ...).  The role,
// not the path, enters the fingerprint, so a moved model folder still matches.  Every (role, file) pair counts: one
// file in two roles is two entries (its bytes are read once).  `optional`: a missing file is recorded as absent
// instead of failing (a pack without experts.bin).
struct SessionModelFile {
    std::string role, path;
    bool optional = false;
};
// Sampled fingerprint of the model inputs: role, size, first and last MiB of each entry, in the given order (a file
// listed under several roles is read once).  Paths are UTF-8 (wide APIs on Windows; invalid UTF-8 is refused).  An
// edit in the middle of a file that keeps its size is NOT detected: model files must not change while sessions saved
// with them are kept.  `beat` (optional) is called after each distinct file is read.
bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat = {});

// What the engine loaded, as its loaders resolved it (generate.cpp fills it).  `experts`: (role, file) of the expert
// source - the pack's experts.bin, or every expert tensor read from a GGUF in place, per layer and role, as
// native_experts.txt resolved it (ExpertSource::model_inputs).
struct SessionInputs {
    std::vector<std::string> native_shards, native_dense, native_head;
    std::string embedding, ple, pack, mtp;
    std::vector<std::pair<std::string, std::string>> experts;
};
// The fingerprint's list: every role with its file, none merged (a path in two roles is two entries).
std::vector<SessionModelFile> session_model_inputs(const SessionInputs& inputs);
// The drafter's files, exactly as their loaders resolved them (mtp.cpp, metal window.cpp) - never a pack layout the
// folder does not have.  `mtp` names a GGUF file: that GGUF.  It names a directory holding dense.bin or experts.bin:
// those with dense.txt.  A directory without either is an rt directory (tools/mtp_rt.py): the Metal engine reads the
// draft layer from the GGUF beside it - `mtp_gguf` if set (STRATA_METAL_MTP_GGUF), else <parent of mtp>/mtp-q2_0.gguf,
// the same path window.cpp opens.  A pack folder without any weights contributes no entry: nothing is opened for it,
// and a missing required file must not kill the fingerprint.  `draft_vocab` (--mtp-draft-vocab) when given; else
// <mtp>/draft_vocab.bin only when it exists (the draft head's token subset).  `mtp` empty (a cleared drafter, e.g.
// --draft dflash2 --draft-fallback none): no entry at all.
std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab = {},
                                                     const std::string& mtp_gguf = {});

// Why a session file operation failed, for the caller's answer (the server maps it to an HTTP status):
//   invalid   refused: not a session file, corrupt, another model or configuration, over this engine's limits, a
//             link, nothing to save (400; nothing changed)
//   storage   no room on the disk: the free-space preflight, or ENOSPC / EDQUOT / EFBIG (507)
//   memory    the RAM preflight refused it, or an allocation failed (503)
//   io        any other failure: permissions, read/write/flush/rename errors, a missing folder (500)
enum class SessionError { none, invalid, storage, memory, io };
const char* session_error_name(SessionError e);
struct SessionStatus {
    SessionError error = SessionError::none;
    // write: the new file has replaced `path` (the rename happened).  Together with a failure: the file's bytes are
    // complete and flushed, but the folder flush after the rename failed, so the new name may not survive a power loss
    bool published = false;
    // write (POSIX): this filesystem cannot flush a folder (fsync EINVAL); the save succeeded without that flush
    bool dir_flush_unsupported = false;
    // write (POSIX): the folder flush failed after the rename and the previous file was put back ( );
    // `published` is then false and the session at `path` is the old one
    bool rolled_back = false;
};

// Progress of a file transfer: (bytes done, bytes in the file).  A write reports once when its temporary file is
// created (0) and after every block it hands to the OS (16 MiB, or less for the last one: a small file reports too);
// a read reports after every block it reads (16 MiB, or what is left; the first one, which holds the header, too).
// Each report follows a completed transfer of at most 16 MiB: no step between two reports moves more.
using SessionProgress = std::function<void(uint64_t done, uint64_t total)>;
// A step that does not stream - one call that blocks until it is done, over far more than 16 MiB or on the OS's
// schedule (flushing the file, the rename and folder flush) - is announced before it starts, with the bytes it
// concerns.  The engine turns this into an explicit, bounded allowance (session_phase_limit_s) for its watchdog and
// for the server; when the allowance runs out the step is stuck.
using SessionPhase = std::function<void(const char* phase, uint64_t bytes)>;
// The longest a non-streaming step over `bytes` may take before both sides call it stuck: 60 s plus one second per
// 4 MiB (a slow disk or network folder at 4 MiB/s), at most an hour.  1.2 GB: 345 s.
int64_t session_phase_limit_s(uint64_t bytes);

// Optional knobs of a write.
struct SessionWriteOptions {
    // the free-space PREFLIGHT: refused when the disk has less than the new file plus this many bytes free before the
    // write starts.  Not a reservation: other writers can take the space afterwards.
    uint64_t min_free_bytes = 0;
    bool durable = true;            // flush the file before the rename and (POSIX) the folder after it
    SessionProgress progress;
    // "flush" (the file's flush, `bytes` = the file) and "publish" (rename and folder flush), before each starts
    SessionPhase phase;
    // tests: return an errno value to make a step fail ("write", "file_flush", "rename", "dir_flush"), 0 to go on
    std::function<int(const char* step)> fault;
    // optional cooperative cancellation, checked between 16 MiB blocks and immediately before the rename: true
    // makes the write fail without replacing `path` (the temporary file is removed).  A blocking write/flush/rename
    // already in progress is not interrupted.  The background writer sets this to its cancel flag.
    std::function<bool()> cancelled;
    // write STRSESS v3 (portable, layer-indexed) even when STRATA_STRSESS_PORTABLE is not set.  v3 is also
    // selected when the environment variable STRATA_STRSESS_PORTABLE=1.
    bool portable = false;
};

// Writes a temporary file beside `path` (a unique hidden name, created exclusively: never an existing file or link;
// mode 0640 on POSIX, set on the descriptor with fchmod), flushes it, renames it over `path` and, on POSIX, flushes the folder (Windows has no folder
// flush: the rename is MoveFileExW with MOVEFILE_WRITE_THROUGH).  A failure BEFORE the rename keeps an existing file
// at `path` and removes only this call's own temporary file.  A failure of the folder flush AFTER the rename returns
// false with `status->published`: the new file is at `path` (the old one is gone), its directory entry may not
// survive a power loss.  A filesystem that cannot flush a folder (EINVAL) is not a failure; `status` says so.
bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options = {},
                        SessionStatus* status = nullptr);

// One K/V layer read straight from where it lives (device or pinned host pool) into the file's staging buffer,
// without a full host copy first.  `read(part, offset, dst, n)` copies bytes [offset, offset+n) of part
// 0..4 = k, v, k_scale, v_scale, pooled; after a failed read `error()` (optional) says why.  The file bytes are
// identical to writing a captured ConversationKv.
struct SessionKvSource {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    std::array<size_t, 5> sizes{};
    std::function<bool(size_t part, size_t offset, void* dst, size_t n)> read;
    std::function<std::string()> error;
};
// `meta` carries everything but the K/V (meta.kv must be empty); `kv` supplies the layers in order.
bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options = {}, SessionStatus* status = nullptr);

// Stage 0 first, then the sources of each of meta.stage_images in order. Every shard's meta.kv must be empty.
bool session_file_write_staged(const std::string& path, const SavedConversation& meta,
                               const std::vector<std::vector<SessionKvSource>>& kv, const SessionFileIdentity& id,
                               size_t& bytes, std::string& error, const SessionWriteOptions& options = {},
                               SessionStatus* status = nullptr);

// Host-only background writer for a full SavedConversation image (CPU tests and callers that already captured the
// state in RAM; no CUDA).  `start` takes ownership of `image` by move and runs the same transactional write
// (temporary file beside `path`, flush, atomic rename/folder flush) on one background thread.  The task owns the
// image until the write returns; `wait` and the destructor join the thread (never detached).  `cancel()` is
// cooperative: it is checked between blocks and just before publication, so it prevents the rename when it sees the
// flag in time; after the rename the file is published and `SessionStatus::published` says so.  The callbacks in
// `options` (progress/phase) run on the background thread.  This does not capture any K/V from device pools: the
// caller must pass an image whose bytes it owns for the whole write.
enum class SessionWriteState { idle, running, succeeded, failed, cancelled };

class SessionAsyncWriter {
public:
    SessionAsyncWriter() = default;
    ~SessionAsyncWriter();
    SessionAsyncWriter(const SessionAsyncWriter&) = delete;
    SessionAsyncWriter& operator=(const SessionAsyncWriter&) = delete;

    // false when a write is still running or the thread could not be created; the task keeps no reference to the
    // arguments after it returns (the image was moved).
    bool start(const std::string& path, SavedConversation image, const SessionFileIdentity& id,
               SessionWriteOptions options = {});
    // asks the writer to stop before publication (best effort; see SessionWriteOptions::cancelled)
    void cancel();
    // joins the writer thread and returns the operation's result.  false: failed/cancelled or nothing started.
    bool wait(size_t& bytes, std::string& error, SessionStatus* status = nullptr);
    SessionWriteState state() const;
    bool done() const;
    uint64_t bytes_done() const;
    uint64_t bytes_total() const;   // 0 until the temporary file exists (the first progress report carries it)
    // last announced non-streaming phase ("flush", "publish") or empty
    std::string phase() const;

private:
    mutable std::mutex mu_;
    SessionWriteState state_ = SessionWriteState::idle;
    bool started_ = false;
    bool success_ = false;
    size_t bytes_ = 0;
    std::string error_;
    SessionStatus status_{};
    std::string phase_;
    std::atomic<uint64_t> done_bytes_{0};
    std::atomic<uint64_t> total_bytes_{0};
    std::atomic<bool> cancel_{false};
    std::thread worker_;
};

// The checkpoints worth a disk write: the deepest one (the next turn's resume point when the live tail was
// rewritten).  Earlier checkpoints only serve edits further back and cost ~118 MB each at this geometry.
std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain);
// The same choice without a copy (nullptr for an empty chain).
const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain);

// What a SAVE copies into RAM besides what the engine already holds, for its RAM preflight.
struct SessionSaveLive {
    uint64_t state_bytes = 0;   // the live running state (gdn + ple + every owned QSA layer's tail, dead, block_pos)
    uint64_t tokens = 0, images = 0;
    uint64_t kv_layers = 0;     // K/V sources (owned QSA layers + the draft)
    //  (): bytes of the full host K/V snapshot when the SAVE copies the K/V to RAM for a background write.
    // 0 for the synchronous streaming writer (K/V read straight from its pools into the file buffer).
    uint64_t kv_bytes = 0;
};
// The peak, with saturating arithmetic: two copies of the deepest checkpoint (the list handed to the capture and the
// one inside the captured image), the copied live state with its token and image lists, the K/V source directory,
// the full K/V snapshot when live.kv_bytes is set (background writer), the 16 MiB write buffer and 1 MiB for the
// small vectors.
uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live);
// The SAVE's RAM PREFLIGHT, BEFORE anything is copied: `admit` is asked for session_save_peak_bytes; only when it
// agrees is the deepest checkpoint copied into `out`.  On a refusal nothing was allocated, `out` is empty, `chain`
// and the live state are untouched and no file was opened.  Not a reservation.
bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why);

// What a read checks before it allocates.  Every count is checked against the bytes left in the payload and against
// these limits BEFORE its array is allocated; the defaults accept whatever the payload can hold.  The engine sets all
// of them from its runtime (conversation_session_read_limits), and then the file size is bounded too.
struct SessionReadLimits {
    uint64_t max_file_bytes = UINT64_MAX;
    uint64_t max_tokens = UINT64_MAX;       // token and image counts of the live state and of each checkpoint
    uint64_t max_checkpoints = UINT64_MAX;
    uint64_t max_kv_layers = UINT64_MAX;
    // the runtime's geometry and layer range: a file with others is refused before its state arrays are read
    std::optional<std::array<int64_t, 18>> geometry;
    std::optional<std::pair<int64_t, int64_t>> layer_range;
    // the most bytes of each running-state array (gdn, ple, tails, dead, block_pos), live and per checkpoint
    std::array<uint64_t, 5> max_state_bytes{UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX, UINT64_MAX};
    // per K/V layer (the QSA layers, then the draft): the most bytes of each part (k, v, k_scale, v_scale, pooled).
    // A layer past the end of the list is bounded by the payload only.
    std::vector<std::array<uint64_t, 5>> max_kv_bytes;
    // the RAM PREFLIGHT: asked before META is parsed and its vectors are allocated (with session_read_peak_bytes of
    // the file) and again after the header/identity and META are validated, before the state arrays or reconstructed
    // stage images are allocated, with what the parse holds at its peak (session_read_peak_bytes plus the v3
    // reconstructed-image replication); false refuses the file.  Not a reservation.
    std::function<bool(uint64_t need_bytes, std::string& why)> admit;
    SessionProgress progress;
    // Expected later stages in order. Empty means a v1 single-stage file; v2 must match this exact count.
    // Each entry bounds one shard. Only the outer admit and progress callbacks are used.
    // For v3 these are the requested local stage ranges: each stage's layer_range slices the canonical logical
    // layer records and reconstructs only its own local state (different counts/ranges from the writer are fine).
    std::vector<SessionReadLimits> stage_limits;
    // v3: which requested stage receives the draft/MTP K/V when stage_limits is non-empty (-1: the last stage;
    // a single-stage read always receives it in its only stage).
    int64_t draft_stage = -1;
};
// The largest file these limits admit (UINT64_MAX when one of them is open); session_file_read applies it.
uint64_t session_read_max_file_bytes(const SessionReadLimits& limits);
// What the RAM preflight is asked for a file of `file_bytes`: the parsed image (about the payload), the 16 MiB read
// buffer, and the per-allocation overhead of its arrays (a page per 16 MiB segment plus the small vectors).
uint64_t session_read_peak_bytes(uint64_t file_bytes);
// The default write format when SessionWriteOptions::portable is false: STRSESS v3 when
// STRATA_STRSESS_PORTABLE=1 (exact), else v1 on a single-stage image or v2 on a layer split.
bool session_write_portable_default();
// Full validation (a regular file with one link, size, header, identity, bounded parse, payload hash) before `image`
// is replaced.  The file is opened without following a symbolic link (or a reparse point) at its name, and the checks
// are made on the opened handle.  On failure `image` is unchanged and `status->error` says what kind of failure.
bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits = {},
                       SessionStatus* status = nullptr);

// The folder the free-space preflight asks about for `path`, by the rules of Windows or of POSIX (exposed so both can
// be tested anywhere).  Windows: backslashes and a trailing backslash, as GetDiskFreeSpaceExW requires for a UNC
// folder (\\server\share\dir\) and gives a drive root (C:\); empty for a bare file name (the current folder).
std::string session_free_space_dir(const std::string& path, bool windows_rules);

} // namespace strata::core
