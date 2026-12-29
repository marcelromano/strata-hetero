// : POSIX mode of persisted slot/session files (conversation_file.hpp / conversation_spill.hpp).
// CPU-only, no model, no GPU, no real slot files: uses its own temporary directory and restores the process umask.
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace strata::core;
namespace fs = std::filesystem;

#ifndef _WIN32
namespace {
int checks = 0;
int failures = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { ++failures; std::fprintf(stderr, "FAIL: %s\n", label); }
}

// Restores the umask even if a check aborts the process early.
struct Umask {
    mode_t saved;
    explicit Umask(mode_t m) : saved(::umask(m)) {}
    ~Umask() { ::umask(saved); }
};

unsigned normalize_mode(mode_t m) {
    return (m & 0777) | ((m & 07000) ? 01000u : 0u);   // fold any special bit into the check
}

unsigned mode_of(const fs::path& p) {
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return unsigned(-1);
    return normalize_mode(st.st_mode);
}

bool is_mode_ok(unsigned m) { return m != unsigned(-1) && (m & ~unsigned(kSessionFileMode)) == 0; }

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Deterministic observation at the creation seam, before fchmod: records the mode found by name (fstatat on the
// directory fd and name, never following links) and can force fchmod to fail with a chosen errno.
struct TempProbe {
    std::string what, name;
    unsigned mode_before = unsigned(-1);
    bool regular = false;
};
std::mutex hooks_mu;
std::vector<TempProbe> probe_events;
std::string fault_what;
int fault_errno = 0;

void probe_hook(const char* what, int dirfd, const char* name, int fd) {
    (void)fd;
    TempProbe o;
    o.what = what ? what : "";
    o.name = name ? name : "";
    struct stat st {};
    if (name && dirfd != -1 && ::fstatat(dirfd, name, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode)) {
        o.regular = true;
        o.mode_before = normalize_mode(st.st_mode);
    }
    std::lock_guard<std::mutex> lk(hooks_mu);
    probe_events.push_back(std::move(o));
}

int fault_hook(const char* what, int, const char*) {
    std::lock_guard<std::mutex> lk(hooks_mu);
    if (fault_errno != 0 && fault_what == (what ? what : "")) return fault_errno;
    return 0;
}

struct HookScope {
    HookScope() {
        {
            std::lock_guard<std::mutex> lk(hooks_mu);
            probe_events.clear();
            fault_what.clear();
            fault_errno = 0;
        }
        session_file_mode_probe = probe_hook;
        session_file_mode_fault = fault_hook;
    }
    ~HookScope() {
        session_file_mode_probe = nullptr;
        session_file_mode_fault = nullptr;
        std::lock_guard<std::mutex> lk(hooks_mu);
        probe_events.clear();
        fault_what.clear();
        fault_errno = 0;
    }
};

void set_fault(const char* what, int e) {
    std::lock_guard<std::mutex> lk(hooks_mu);
    fault_what = what;
    fault_errno = e;
}

std::vector<TempProbe> probes_snapshot() {
    std::lock_guard<std::mutex> lk(hooks_mu);
    return probe_events;
}

const TempProbe* find_probe(const std::vector<TempProbe>& ev, const std::string& what,
                            const std::string& suffix, const std::string& contains) {
    const TempProbe* found = nullptr;
    for (const auto& e : ev) {
        if (e.what == what && ends_with(e.name, suffix) &&
            (contains.empty() || e.name.find(contains) != std::string::npos))
            found = &e;
    }
    return found;
}

std::string read_file(const fs::path& p) {
    std::string out;
    std::FILE* fp = std::fopen(p.string().c_str(), "rb");
    if (!fp) return out;
    char buf[256];
    size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) out.append(buf, n);
    std::fclose(fp);
    return out;
}

void files_ending_recursive(const fs::path& dir, std::vector<fs::path>& out, bool tmp_only = false) {
    std::error_code ec;
    for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        if (!it->is_regular_file(ec)) continue;
        const std::string n = it->path().filename().string();
        if (ends_with(n, ".tmp") || (!tmp_only && (ends_with(n, ".meta") || ends_with(n, ".session"))))
            out.push_back(it->path());
    }
}

bool spit_0600(const fs::path& p) {
    const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0) return false;
    const char payload[] = "previous 0600 slot file";
    const bool ok = ::write(fd, payload, sizeof payload - 1) == (ssize_t)(sizeof payload - 1);
    return ::close(fd) == 0 && ok;
}

SavedConversation small_image() {
    SavedConversation s;
    for (size_t i = 0; i < s.geometry.size(); ++i) s.geometry[i] = int64_t(64 + i);
    s.layer_lo = 0;
    s.layer_hi = 16;
    s.live.ids = {10, 20, 30, 40};
    s.live.gdn = std::vector<uint8_t>(4096, 0x5a);
    s.live.ple = std::vector<uint8_t>(64, 0x33);
    return s;
}

// Watches every regular file in the directory for the whole write: no file may ever be wider than 0640.
// Exact temporary-inode modes are checked deterministically by name through the creation probe, not by sampling.
struct Watcher {
    fs::path dir;
    std::atomic<bool> stop{false};
    std::atomic<int> violations{0};
    std::thread thread;

    explicit Watcher(const fs::path& d) : dir(d) {
        stop.store(false);
        thread = std::thread([this] {
            while (!stop.load(std::memory_order_acquire)) {
                std::error_code ec;
                for (fs::recursive_directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
                    struct stat st {};
                    if (::stat(it->path().c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
                    if (!is_mode_ok(normalize_mode(st.st_mode))) violations.fetch_add(1, std::memory_order_relaxed);
                }
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        });
    }
    ~Watcher() { finish(); }
    void finish() {
        if (thread.joinable()) { stop.store(true, std::memory_order_release); thread.join(); }
    }
};

bool saw_temp_at_flush(const fs::path& dir, const char* suffix) {
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string n = it->path().filename().string();
        if (ends_with(n, suffix)) return mode_of(it->path()) == kSessionFileMode;
    }
    return false;
}

void test_umask(mode_t um) {
    const Umask guard(um);
    const fs::path dir = fs::temp_directory_path() /
        ("strata-test-mode-" + std::to_string(::getpid()) + "-" + std::to_string(um));
    std::error_code ec;
    fs::remove_all(dir, ec);
    fs::create_directories(dir, ec);
    check(!ec, "test directory created");

    const SessionFileIdentity id{0x1122334455667788ull, 0x99aabbccddeeff00ull};
    const SavedConversation image = small_image();
    char label[160];

    // 1. Direct helper check under this umask (create at 0600, widen on fd to 0640).
    {
        const fs::path p = dir / "helper.bin";
        const int fd = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        check(fd >= 0, "helper: open 0600");
        std::string err;
        const bool ok = fd >= 0 && session_file_set_mode(fd, err);
        if (fd >= 0) ::close(fd);
        check(ok, "helper: session_file_set_mode");
        std::snprintf(label, sizeof label, "umask %03o: helper gives 0640", unsigned(um));
        check(mode_of(p) == kSessionFileMode, label);
    }

    // 2. Synchronous real write path over a pre-existing 0600 file, watched during the whole write.
    {
        const fs::path p = dir / "slot.bin";
        check(spit_0600(p), "pre-existing slot file is 0600");
        std::snprintf(label, sizeof label, "umask %03o: pre-existing file starts 0600", unsigned(um));
        check(mode_of(p) == 0600, label);

        HookScope hk;
        Watcher w(dir);
        bool temp_at_flush = false;
        SessionWriteOptions opt;
        opt.phase = [&](const char* phase, uint64_t) {
            if (std::strcmp(phase, "flush") == 0) temp_at_flush = saw_temp_at_flush(dir, ".tmp");
        };
        size_t bytes = 0;
        std::string error;
        const bool saved = session_file_write(p.string(), image, id, bytes, error, opt);
        w.finish();
        const std::vector<TempProbe> probes = probes_snapshot();
        const TempProbe* temp = find_probe(probes, "session file", ".tmp", ".slot.");
        std::snprintf(label, sizeof label, "umask %03o: sync save over 0600 succeeded", unsigned(um));
        check(saved && bytes > 0, label);
        std::snprintf(label, sizeof label, "umask %03o: sync temporary probed by name before fchmod at <=0640", unsigned(um));
        check(temp && temp->regular && is_mode_ok(temp->mode_before), label);
        std::snprintf(label, sizeof label, "umask %03o: temporary observed at 0640 before rename", unsigned(um));
        check(temp_at_flush, label);
        std::snprintf(label, sizeof label, "umask %03o: no file wider than 0640 during sync save", unsigned(um));
        check(w.violations.load() == 0, label);
        std::snprintf(label, sizeof label, "umask %03o: final after rename is 0640 (was 0600)", unsigned(um));
        check(mode_of(p) == kSessionFileMode, label);
    }

    // 3. Synchronous real write path to a fresh name (no pre-existing file).
    {
        const fs::path p = dir / "fresh.bin";
        HookScope hk;
        Watcher w(dir);
        size_t bytes = 0;
        std::string error;
        const bool saved = session_file_write(p.string(), image, id, bytes, error);
        w.finish();
        const std::vector<TempProbe> probes = probes_snapshot();
        const TempProbe* temp = find_probe(probes, "session file", ".tmp", ".fresh.");
        std::snprintf(label, sizeof label, "umask %03o: fresh sync save succeeded", unsigned(um));
        check(saved && bytes > 0, label);
        std::snprintf(label, sizeof label, "umask %03o: fresh temporary probed by name before fchmod at <=0640", unsigned(um));
        check(temp && temp->regular && is_mode_ok(temp->mode_before), label);
        std::snprintf(label, sizeof label, "umask %03o: fresh final is 0640", unsigned(um));
        check(mode_of(p) == kSessionFileMode, label);
        std::snprintf(label, sizeof label, "umask %03o: no file wider than 0640 during fresh save", unsigned(um));
        check(w.violations.load() == 0, label);
    }

    // 4. Asynchronous real write path (SessionAsyncWriter), over a pre-existing 0600 file.
    {
        const fs::path p = dir / "async.bin";
        check(spit_0600(p), "async: pre-existing slot file is 0600");
        HookScope hk;
        Watcher w(dir);
        bool temp_at_flush = false;
        SessionWriteOptions opt;
        opt.phase = [&](const char* phase, uint64_t) {
            if (std::strcmp(phase, "flush") == 0) temp_at_flush = saw_temp_at_flush(dir, ".tmp");
        };
        SessionAsyncWriter writer;
        const bool started = writer.start(p.string(), image, id, opt);
        size_t bytes = 0;
        std::string error;
        const bool saved = started && writer.wait(bytes, error);
        w.finish();
        const std::vector<TempProbe> probes = probes_snapshot();
        const TempProbe* temp = find_probe(probes, "session file", ".tmp", ".async.");
        std::snprintf(label, sizeof label, "umask %03o: async save over 0600 succeeded", unsigned(um));
        check(saved && bytes > 0, label);
        std::snprintf(label, sizeof label, "umask %03o: async temporary probed by name before fchmod at <=0640", unsigned(um));
        check(temp && temp->regular && is_mode_ok(temp->mode_before), label);
        std::snprintf(label, sizeof label, "umask %03o: async temporary at 0640 before rename", unsigned(um));
        check(temp_at_flush, label);
        std::snprintf(label, sizeof label, "umask %03o: no file wider than 0640 during async save", unsigned(um));
        check(w.violations.load() == 0, label);
        std::snprintf(label, sizeof label, "umask %03o: async final after rename is 0640", unsigned(um));
        check(mode_of(p) == kSessionFileMode, label);
    }

    // 5. Spill sidecar (.meta.tmp -> .meta) and the spilled session file, through ConversationSpill::put.
    {
        const fs::path root = dir / "spill";
        fs::create_directories(root, ec);
        ConversationSpill spill;
        std::string error;
        const bool opened = spill.open(root, uint64_t(32) << 20, error, nullptr, &id);
        std::snprintf(label, sizeof label, "umask %03o: persistent spill opened", unsigned(um));
        check(opened, label);
        if (opened) {
            HookScope hk;
            Watcher w(dir);
            const bool put = spill.put(image, id, error);
            w.finish();
            const std::vector<TempProbe> probes = probes_snapshot();
            const TempProbe* sess_tmp = find_probe(probes, "session file", ".tmp", ".conv-1.session.");
            const TempProbe* meta_tmp = find_probe(probes, "session index file", ".meta.tmp", "conv-1.meta.tmp");
            std::snprintf(label, sizeof label, "umask %03o: spill put succeeded", unsigned(um));
            check(put, label);
            std::snprintf(label, sizeof label, "umask %03o: spilled session temporary probed by name before fchmod at <=0640", unsigned(um));
            check(sess_tmp && sess_tmp->regular && is_mode_ok(sess_tmp->mode_before), label);
            std::snprintf(label, sizeof label, "umask %03o: sidecar temporary probed by name before fchmod at <=0640", unsigned(um));
            check(meta_tmp && meta_tmp->regular && is_mode_ok(meta_tmp->mode_before), label);
            std::snprintf(label, sizeof label, "umask %03o: no file wider than 0640 in spill folder", unsigned(um));
            check(w.violations.load() == 0, label);
            if (put) {
                const std::filesystem::path f = spill.entry(0).file;
                const std::filesystem::path m = std::filesystem::path(f).replace_extension(".meta");
                std::snprintf(label, sizeof label, "umask %03o: spilled .session is 0640", unsigned(um));
                check(mode_of(f) == kSessionFileMode, label);
                std::snprintf(label, sizeof label, "umask %03o: spilled .meta sidecar is 0640", unsigned(um));
                check(mode_of(m) == kSessionFileMode, label);
            }
        }
    }

    // 6. Failure of fchmod on the session publisher: no temporary left behind, original file kept, errno classified.
    {
        const fs::path p = dir / "fail.bin";
        check(spit_0600(p), "fchmod failure: pre-existing slot file is 0600");
        std::string err;
        size_t bytes = 0;
        SessionStatus st;
        bool saved = false;
        {
            HookScope hk;
            set_fault("session file", EIO);
            saved = session_file_write(p.string(), image, id, bytes, err, {}, &st);
            std::vector<fs::path> tmps;
            files_ending_recursive(dir, tmps, true);
            std::snprintf(label, sizeof label, "umask %03o: fchmod failure returns false with EIO", unsigned(um));
            check(!saved && st.error == SessionError::io, label);
            std::snprintf(label, sizeof label, "umask %03o: fchmod failure reports the chmod error", unsigned(um));
            check(err.find("fchmod 0640") != std::string::npos &&
                  err.find(std::strerror(EIO)) != std::string::npos, label);
            std::snprintf(label, sizeof label, "umask %03o: fchmod failure removes its temporary", unsigned(um));
            check(tmps.empty(), label);
            std::snprintf(label, sizeof label, "umask %03o: fchmod failure keeps the previous 0600 file", unsigned(um));
            check(mode_of(p) == 0600 && read_file(p) == "previous 0600 slot file", label);
        }
        {
            HookScope hk;
            set_fault("session file", ENOSPC);
            st = {};
            err.clear();
            bytes = 0;
            saved = session_file_write(p.string(), image, id, bytes, err, {}, &st);
            std::snprintf(label, sizeof label, "umask %03o: fchmod failure preserves ENOSPC classification", unsigned(um));
            check(!saved && st.error == SessionError::storage, label);
            std::vector<fs::path> tmps;
            files_ending_recursive(dir, tmps, true);
            std::snprintf(label, sizeof label, "umask %03o: second fchmod failure also removes its temporary", unsigned(um));
            check(tmps.empty(), label);
        }
    }

    // 7. Failure of fchmod on the spill sidecar: temporary and spilled entry removed.
    {
        const fs::path rootf = dir / "spill-fail";
        fs::create_directories(rootf, ec);
        ConversationSpill spillf;
        std::string error;
        const bool opened = spillf.open(rootf, uint64_t(32) << 20, error, nullptr, &id);
        std::snprintf(label, sizeof label, "umask %03o: spill-fail persistent spill opened", unsigned(um));
        check(opened, label);
        if (opened) {
            HookScope hk;
            set_fault("session index file", EIO);
            const bool put = spillf.put(image, id, error);
            std::vector<fs::path> leftovers;
            files_ending_recursive(rootf, leftovers);
            std::snprintf(label, sizeof label, "umask %03o: sidecar fchmod failure fails the spill put", unsigned(um));
            check(!put && spillf.size() == 0, label);
            std::snprintf(label, sizeof label, "umask %03o: sidecar fchmod failure leaves no tmp/meta/session", unsigned(um));
            check(leftovers.empty(), label);
        }
    }

    // 8. A pre-existing wider .tmp is not reused, and a symlink .tmp is not followed.
    {
        const fs::path rootp = dir / "spill-preexist";
        fs::create_directories(rootp, ec);
        ConversationSpill spillp;
        std::string error;
        const bool opened = spillp.open(rootp, uint64_t(32) << 20, error, nullptr, &id);
        std::snprintf(label, sizeof label, "umask %03o: spill-preexist opened", unsigned(um));
        check(opened, label);
        if (opened) {
            const fs::path stale = spillp.dir() / "conv-1.meta.tmp";
            const int fd = ::open(stale.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
            check(fd >= 0, "preexisting .tmp created");
            if (fd >= 0) {
                const char payload[] = "stale-tmp";
                check(::write(fd, payload, sizeof payload - 1) == (ssize_t)(sizeof payload - 1), "preexisting .tmp written");
                check(::fchmod(fd, 0666) == 0, "preexisting .tmp widened to 0666");
                ::close(fd);
            }
            const bool put = spillp.put(image, id, error);
            std::snprintf(label, sizeof label, "umask %03o: existing wider .tmp is not reused", unsigned(um));
            check(!put && spillp.size() == 0, label);
            std::snprintf(label, sizeof label, "umask %03o: existing wider .tmp keeps its mode", unsigned(um));
            check(mode_of(stale) == 0666 && read_file(stale) == "stale-tmp", label);
            std::snprintf(label, sizeof label, "umask %03o: failed sidecar leaves no session or meta", unsigned(um));
            check(!fs::exists(spillp.dir() / "conv-1.session") && !fs::exists(spillp.dir() / "conv-1.meta"), label);
            fs::remove(stale, ec);
        }
    }
    {
        const fs::path roots = dir / "spill-symlink";
        fs::create_directories(roots, ec);
        ConversationSpill spills;
        std::string error;
        const bool opened = spills.open(roots, uint64_t(32) << 20, error, nullptr, &id);
        std::snprintf(label, sizeof label, "umask %03o: spill-symlink opened", unsigned(um));
        check(opened, label);
        if (opened) {
            const fs::path target = dir / "symlink-target.txt";
            {
                const int fd = ::open(target.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
                check(fd >= 0, "symlink target created");
                if (fd >= 0) {
                    const char payload[] = "target";
                    check(::write(fd, payload, sizeof payload - 1) == (ssize_t)(sizeof payload - 1), "symlink target written");
                    check(::fchmod(fd, 0644) == 0, "symlink target set to 0644");
                    ::close(fd);
                }
            }
            const fs::path link = spills.dir() / "conv-1.meta.tmp";
            check(::symlink(target.c_str(), link.c_str()) == 0, "symlink .tmp created");
            const bool put = spills.put(image, id, error);
            std::snprintf(label, sizeof label, "umask %03o: symlink .tmp is not followed", unsigned(um));
            check(!put && spills.size() == 0, label);
            std::snprintf(label, sizeof label, "umask %03o: symlink target keeps mode and content", unsigned(um));
            check(mode_of(target) == 0644 && read_file(target) == "target", label);
            std::snprintf(label, sizeof label, "umask %03o: symlink .tmp remains a symlink", unsigned(um));
            check(fs::is_symlink(link), label);
        }
    }

    fs::remove_all(dir, ec);
    std::printf("umask %03o: checks=%d failures=%d\n", unsigned(um), checks, failures);
}
}  // namespace
#endif

int main() {
#ifdef _WIN32
    std::printf("session_file_mode_test: POSIX-only test, skipped on Windows\n");
    return 0;
#else
    // Exercise the real paths with restrictive and permissive umasks; order does not matter (each has its own dir).
    test_umask(077);
    test_umask(027);
    test_umask(000);
    std::printf("session_file_mode_test: %d checks, %d failures\n", checks, failures);
    return failures == 0 ? 0 : 1;
#endif
}
