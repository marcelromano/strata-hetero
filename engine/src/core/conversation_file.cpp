#include "strata/core/conversation_file.hpp"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <unordered_map>
#include <optional>
#include <filesystem>
#include <limits>
#include <span>
#include <memory>
#include <random>
#include <string>
#include <system_error>
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <process.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/types.h>
#include <unistd.h>
#endif

// Format v1 stores integers and floats as this machine holds them in memory; it is defined as little-endian with
// IEEE-754 floats, so a build where that is not the memory layout is refused rather than writing another format.
static_assert(std::endian::native == std::endian::little, "session files (format v1) are little-endian only");
static_assert(std::numeric_limits<float>::is_iec559 && std::numeric_limits<double>::is_iec559,
              "session files (format v1) need IEEE-754 floats");

namespace strata::core {
namespace {
constexpr char kMagic[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x01'};
constexpr char kEnd[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x01'};
constexpr uint32_t kVersion = 1, kStagedVersion = 2, kPortableVersion = 3;
constexpr size_t kHeader = 64, kHeaderV3 = 128, kTrailer = 16, kSectionHeader = 24;
constexpr char kMagicV3[8] = {'S', 'T', 'R', 'S', 'E', 'S', 'S', '\x03'};
constexpr char kEndV3[8] = {'S', 'T', 'R', 'S', 'E', 'N', 'D', '\x03'};
constexpr uint32_t kV3FlagPortable = 1u, kV3FlagDraft = 2u, kV3AuxLive = 0xFFFFFFFFu;

// Progress for a transfer: one report after every block that was handed to (or read from) the OS, whatever its size
// - the last, partial block included - so a small file reports too, and each report follows real movement.
class Ticker {
public:
    explicit Ticker(const SessionProgress& fn) : fn_(fn) {}
    void operator()(uint64_t done, uint64_t total) { if (fn_) fn_(done, total); }
private:
    SessionProgress fn_;
};

SessionError errno_kind(int e) {
    switch (e) {
        case ENOSPC:
#ifdef EDQUOT
        case EDQUOT:
#endif
        case EFBIG: return SessionError::storage;
        case ENOMEM: return SessionError::memory;
        default: return SessionError::io;
    }
}

constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full, P3 = 0x165667B19E3779F9ull,
                   P4 = 0x85EBCA77C2B2AE63ull, P5 = 0x27D4EB2F165667C5ull;
uint64_t rotl(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
uint64_t round1(uint64_t acc, uint64_t w) { return rotl(acc + w * P2, 31) * P1; }
uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }

// ---- file I/O in aligned 16 MiB blocks.  Linux: O_DIRECT when the filesystem takes it (no page cache, so a
// 1.2 GB session neither evicts other files nor is charged to the engine's memory cgroup), buffered I/O otherwise
// (tmpfs, a filesystem that refuses an aligned direct transfer, or STRATA_SESSION_BUFFERED=1).  Windows and other
// systems: ordinary buffered I/O, same blocks.
constexpr size_t kAlign = 4096, kBlock = 16u << 20;
#ifdef _WIN32
struct AlignedFree { void operator()(uint8_t* p) const { _aligned_free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(_aligned_malloc(kBlock, kAlign))); }
#else
struct AlignedFree { void operator()(uint8_t* p) const { std::free(p); } };
using Aligned = std::unique_ptr<uint8_t, AlignedFree>;
Aligned aligned_block() { return Aligned(static_cast<uint8_t*>(std::aligned_alloc(kAlign, kBlock))); }
#endif

uint64_t random64() {
    std::random_device rd;
    uint64_t r = (uint64_t(rd()) << 32) ^ rd();
    r ^= (uint64_t) std::chrono::steady_clock::now().time_since_epoch().count() * P1;
#ifdef _WIN32
    r ^= (uint64_t) _getpid() * P2;
#else
    r ^= (uint64_t) ::getpid() * P2;
#endif
    return r;
}

// The temporary name beside the destination: hidden (a leading dot, which the server never accepts as a session
// name), unique, and short enough for any filesystem whatever the destination's length.
std::string temp_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;   // whole UTF-8 chars
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".tmp";
}

// The name of the previous file kept during a publish ( : the transactional write).  Same rules as
// temp_name: hidden, unique, short; the suffix says what it is if a crash leaves it behind.
std::string backup_name(const std::string& leaf) {
    size_t keep = std::min<size_t>(leaf.size(), 64);
    while (keep > 0 && keep < leaf.size() && (uint8_t(leaf[keep]) & 0xC0) == 0x80) --keep;
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", (unsigned long long) random64());
    return "." + leaf.substr(0, keep) + "." + hex + ".old";
}

// a test's injected failure at `step`: its errno value (0 = none)
int injected(const std::function<int(const char*)>* fault, const char* step) {
    return fault && *fault ? (*fault)(step) : 0;
}

bool split_path(const std::string& path, std::string& dir, std::string& leaf, std::string& error) {
    const size_t cut = path.find_last_of(
#ifdef _WIN32
        "/\\"
#else
        "/"
#endif
    );
    dir = cut == std::string::npos ? std::string() : path.substr(0, cut == 0 ? 1 : cut);
    leaf = cut == std::string::npos ? path : path.substr(cut + 1);
    if (leaf.empty() || leaf == "." || leaf == "..") { error = "session file: " + path + " names no file"; return false; }
    return true;
}

#ifdef _WIN32
// paths reach the engine as UTF-8 (the server writes its commands as UTF-8); invalid UTF-8 is refused, not replaced
bool wide(const std::string& s, std::wstring& w) {
    w.clear();
    if (s.empty()) return true;
    if (s.size() > (size_t) INT_MAX) return false;
    const int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), nullptr, 0);
    if (n <= 0) return false;
    w.assign((size_t) n, L'\0');
    return MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, s.data(), (int) s.size(), w.data(), n) == n;
}

SessionError win_kind(DWORD code) {
    switch (code) {
        case ERROR_DISK_FULL: case ERROR_HANDLE_DISK_FULL: case ERROR_FILE_TOO_LARGE: return SessionError::storage;
        case ERROR_NOT_ENOUGH_MEMORY: case ERROR_OUTOFMEMORY: return SessionError::memory;
        default: return SessionError::io;
    }
}

std::string last_error(DWORD code = GetLastError()) {
    char msg[256] = {};
    const DWORD n = FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr, code, 0, msg,
                                   sizeof msg, nullptr);
    std::string s(msg, n);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ' || s.back() == '.')) s.pop_back();
    return s.empty() ? "error " + std::to_string(code) : s;
}

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (CREATE_NEW: never an existing file or link)
    bool create_new(const std::wstring& path) {
        h_ = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                         FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        return true;
    }
    // a session to restore: the name itself is opened, never what a link or reparse point there points to; it must be
    // an ordinary disk file with one name
    bool open_session(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                         FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h_ == INVALID_HANDLE_VALUE) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h_, &info)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        if (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) { refused_ = true; error_ = "a link or reparse point, not a file"; return false; }
        if ((info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || GetFileType(h_) != FILE_TYPE_DISK) {
            refused_ = true;
            error_ = "not a regular file";
            return false;
        }
        if (info.nNumberOfLinks != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        size = (uint64_t(info.nFileSizeHigh) << 32) | info.nFileSizeLow;
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        std::wstring w;
        if (!wide(path, w)) { refused_ = true; error_ = "the path is not valid UTF-8"; return false; }
        h_ = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL,
                         nullptr);
        if (h_ == INVALID_HANDLE_VALUE) {
            const DWORD code = GetLastError();
            missing_ = code == ERROR_FILE_NOT_FOUND || code == ERROR_PATH_NOT_FOUND;
            kind_ = win_kind(code); error_ = last_error(code);
            return false;
        }
        LARGE_INTEGER s{};
        if (!GetFileSizeEx(h_, &s)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        size = (uint64_t) s.QuadPart;
        return true;
    }
    bool is_open() const { return h_ != INVALID_HANDLE_VALUE; }
    bool direct() const { return false; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            DWORD w = 0;
            const DWORD want = (DWORD) std::min<size_t>(n, size_t(1) << 30);
            if (!WriteFile(h_, p, want, &w, nullptr) || w == 0) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
            p += w; n -= w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        DWORD r = 0;
        if (!ReadFile(h_, p, (DWORD) std::min<size_t>(n, size_t(1) << 30), &r, nullptr)) {
            { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
            return -1;
        }
        return (long long) r;
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) offset;
        if (!SetFilePointerEx(h_, at, nullptr, FILE_BEGIN)) { { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); } return false; }
        while (n) {
            const long long r = read_some(p, n);
            if (r <= 0) { if (r == 0) error_ = "file ends early"; return false; }
            p += r; n -= (size_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        LARGE_INTEGER at{};
        at.QuadPart = (LONGLONG) n;
        if (SetFilePointerEx(h_, at, nullptr, FILE_BEGIN) && SetEndOfFile(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool sync() {
        if (FlushFileBuffers(h_)) return true;
        { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        return false;
    }
    bool close() {
        if (h_ == INVALID_HANDLE_VALUE) return true;
        const bool ok = CloseHandle(h_) != 0;
        if (!ok) { const DWORD c_ = GetLastError(); kind_ = win_kind(c_); error_ = last_error(c_); }
        h_ = INVALID_HANDLE_VALUE;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    HANDLE h_ = INVALID_HANDLE_VALUE;
    SessionError kind_ = SessionError::io;
    bool refused_ = false;
    bool missing_ = false;
    std::string error_;
};

// Where the file is published.  MoveFileExW replaces an existing destination (std::rename does not on Windows); the
// replacement is a rename on one volume, but Windows promises no transaction on every filesystem.  A directory cannot
// be flushed on Windows: the file's data was flushed (FlushFileBuffers) before the move, and the move is write-through.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir, leaf;
        if (!split_path(path, dir, leaf, error)) return false;
        std::wstring wdir, wleaf;
        if (!wide(dir, wdir) || !wide(leaf, wleaf)) { error = "session file: the path is not valid UTF-8"; return false; }
        prefix_ = wdir.empty() ? std::wstring() : (wdir.back() == L'\\' || wdir.back() == L'/' ? wdir : wdir + L"\\");
        final_ = prefix_ + wleaf;
        leaf_ = leaf;
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            std::wstring name;
            wide(temp_name(leaf_), name);
            temp_ = prefix_ + name;
            if (f.create_new(temp_)) { own_ = true; return true; }
            if (GetLastError() != ERROR_FILE_EXISTS && GetLastError() != ERROR_ALREADY_EXISTS) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool, SessionStatus& st, const std::function<int(const char*)>* fault) {
        if (const int e = injected(fault, "rename")) { error = std::strerror(e); st.error = errno_kind(e); return false; }
        if (MoveFileExW(temp_.c_str(), final_.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            own_ = false;
            st.published = true;
            // Windows has no folder flush; a test can still make this step fail after the move
            if (const int e = injected(fault, "dir_flush")) {
                error = std::string("flushing the directory: ") + std::strerror(e);
                st.error = errno_kind(e);
                return false;
            }
            return true;
        }
        const DWORD c = GetLastError();
        st.error = win_kind(c);
        error = last_error(c);
        return false;
    }
    SessionError kind() const { return SessionError::io; }
    ~Publisher() { if (own_) DeleteFileW(temp_.c_str()); }   // only the temporary file this call created
private:
    std::wstring prefix_, final_, temp_;
    std::string leaf_;
    bool own_ = false;
};

bool free_space(const std::string& path, uint64_t& out) {
    std::wstring w;
    if (!wide(session_free_space_dir(path, true), w)) return false;
    ULARGE_INTEGER avail{};
    if (!GetDiskFreeSpaceExW(w.empty() ? nullptr : w.c_str(), &avail, nullptr, nullptr)) return false;
    out = avail.QuadPart;
    return true;
}
#else
#ifndef O_DIRECT
#define O_DIRECT 0            // not offered by this system: buffered I/O
#endif

bool buffered_forced() {
    const char* e = std::getenv("STRATA_SESSION_BUFFERED");
    return e != nullptr && e[0] == '1';
}

static_assert(sizeof(off_t) >= 8, "session files need 64-bit file offsets (large-file support)");

class RawFile {
public:
    ~RawFile() { close(); }
    // a new file that did not exist (O_CREAT|O_EXCL: never an existing file or link), mode 0640 regardless of umask
    bool create_new(int dirfd, const std::string& name) {
        fd_ = ::openat(dirfd, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
        if (fd_ < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        if (!session_file_set_mode(fd_, error_, "session file", dirfd, name.c_str())) {
            const int e = errno;
            kind_ = errno_kind(e);
            ::close(fd_);
            fd_ = -1;
            ::unlinkat(dirfd, name.c_str(), 0);   // this attempt's own fresh inode: never leave it behind
            errno = e;                             // keep the original failure for classification/retry
            return false;
        }
        try_direct();
        return true;
    }
    // a session to restore: the name itself is opened, never what a symbolic link there points to; it must be a
    // regular file with one name (no hard link to a file elsewhere).  Checked on the opened descriptor.
    bool open_session(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);   // NONBLOCK: a FIFO cannot hang
        if (fd_ < 0) {
            refused_ = errno == ELOOP;
            kind_ = errno_kind(errno);
            error_ = errno == ELOOP ? std::string("a symbolic link, not a file") : std::string(std::strerror(errno));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { refused_ = true; error_ = "not a regular file"; return false; }
        if (st.st_nlink != 1) { refused_ = true; error_ = "the file has more than one name (hard link)"; return false; }
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl >= 0) ::fcntl(fd_, F_SETFL, fl & ~O_NONBLOCK);
        size = (uint64_t) st.st_size;
        try_direct();
        return true;
    }
    // a model input: links followed (model folders are often linked)
    bool open_model(const std::string& path, uint64_t& size) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) { missing_ = errno == ENOENT; kind_ = errno_kind(errno); error_ = std::strerror(errno); return false; }
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { error_ = std::strerror(errno); return false; }
        if (!S_ISREG(st.st_mode)) { error_ = "not a regular file"; return false; }
        size = (uint64_t) st.st_size;
        return true;
    }
    bool is_open() const { return fd_ >= 0; }
    bool direct() const { return direct_; }
    bool write_all(const uint8_t* p, size_t n) {
        while (n) {
            const ssize_t w = ::write(fd_, p, n);
            if (w < 0 && errno == EINTR) continue;
            // a filesystem that took O_DIRECT at open but refuses this transfer: nothing was written, go buffered
            if (w < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (w <= 0) { kind_ = w < 0 ? errno_kind(errno) : SessionError::io; error_ = w < 0 ? std::strerror(errno) : "short write"; return false; }
            p += w; n -= (size_t) w;
        }
        return true;
    }
    // bytes read, 0 at the end of the file, -1 on error
    long long read_some(uint8_t* p, size_t n) {
        for (;;) {
            const ssize_t r = ::read(fd_, p, n);
            if (r < 0 && errno == EINTR) continue;
            if (r < 0 && errno == EINVAL && direct_ && leave_direct()) continue;
            if (r < 0) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
            return (long long) r;
        }
    }
    bool read_at(uint64_t offset, uint8_t* p, size_t n) {
        while (n) {
            const ssize_t r = ::pread(fd_, p, n, (off_t) offset);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) { kind_ = r < 0 ? errno_kind(errno) : SessionError::io; error_ = r < 0 ? std::strerror(errno) : "file ends early"; return false; }
            p += r; n -= (size_t) r; offset += (uint64_t) r;
        }
        return true;
    }
    bool truncate(uint64_t n) {
        if (::ftruncate(fd_, (off_t) n) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool sync() {
        if (::fsync(fd_) == 0) return true;
        kind_ = errno_kind(errno);
        error_ = std::strerror(errno);
        return false;
    }
    bool close() {
        if (fd_ < 0) return true;
        const bool ok = ::close(fd_) == 0;
        if (!ok) { kind_ = errno_kind(errno); error_ = std::strerror(errno); }
        fd_ = -1;
        return ok;
    }
    const std::string& error() const { return error_; }
    bool missing() const { return missing_; }
    SessionError kind() const { return kind_; }
    // a validation refusal (a link, not a regular file, ...): bad input, not an I/O failure
    bool refused() const { return refused_; }
private:
    // O_DIRECT is switched on the open descriptor: a filesystem that refuses it (EINVAL, e.g. tmpfs) keeps buffered
    // I/O, and the file is never opened twice
    void try_direct() {
        if (O_DIRECT == 0 || buffered_forced()) return;
        const int fl = ::fcntl(fd_, F_GETFL);
        direct_ = fl >= 0 && ::fcntl(fd_, F_SETFL, fl | O_DIRECT) == 0;
    }
    bool leave_direct() {
        const int fl = ::fcntl(fd_, F_GETFL);
        if (fl < 0 || ::fcntl(fd_, F_SETFL, fl & ~O_DIRECT) != 0) return false;
        direct_ = false;
        return true;
    }
    int fd_ = -1;
    bool direct_ = false, missing_ = false, refused_ = false;
    SessionError kind_ = SessionError::io;
    std::string error_;
};

// The destination directory is opened once; the temporary file is created in it exclusively, renamed over the
// final name in the same directory (a symbolic link at the final name is replaced, never written through), and the
// directory is flushed after the rename so the new name survives a power loss.
class Publisher {
public:
    bool open(const std::string& path, std::string& error) {
        std::string dir;
        if (!split_path(path, dir, leaf_, error)) return false;
        dirfd_ = ::open(dir.empty() ? "." : dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dirfd_ < 0) {
            kind_ = errno_kind(errno);
            error = "session file: cannot open the directory of " + path + ": " + std::strerror(errno);
            return false;
        }
        backup_ = backup_name(leaf_);
        return true;
    }
    bool create_temp(RawFile& f, std::string& error) {
        for (int attempt = 0; attempt < 8; ++attempt) {
            temp_ = temp_name(leaf_);
            if (f.create_new(dirfd_, temp_)) { own_ = true; return true; }
            if (errno != EEXIST) break;
        }
        error = f.error();
        return false;
    }
    bool publish(std::string& error, bool durable, SessionStatus& st, const std::function<int(const char*)>* fault) {
        //  : the previous file is kept until the folder flush succeeds, so a failure after the rename
        // can be rolled back instead of leaving the new file with no durable folder entry
        int e = injected(fault, "rename");
        if (!e) {
            const int link_e = ::linkat(dirfd_, leaf_.c_str(), dirfd_, backup_.c_str(), 0);
            if (link_e == 0) {
                have_backup_ = true;
            } else if (errno != ENOENT) {                  // ENOENT: no previous file, nothing to keep
                const int be = errno;                     // (a filesystem without hard links still publishes)
                if (be != EPERM && be != EOPNOTSUPP && be != ENOTSUP && be != EXDEV) {
                    error = std::strerror(be);
                    st.error = errno_kind(be);
                    return false;
                }
            }
        }
        if (e || ::renameat(dirfd_, temp_.c_str(), dirfd_, leaf_.c_str()) != 0) {
            if (!e) e = errno;
            drop_backup();
            error = std::strerror(e);
            st.error = errno_kind(e);
            return false;
        }
        own_ = false;
        if (!durable) { drop_backup(); st.published = true; return true; }
        e = injected(fault, "dir_flush");
        if (!e && ::fsync(dirfd_) != 0) e = errno;
        if (e == EINVAL) { st.dir_flush_unsupported = true; drop_backup(); st.published = true; return true; }
        if (e) {
            // roll back: the old name comes back and the folder is flushed again for it
            const bool rolled = roll_back();
            error = std::string("flushing the directory: ") + std::strerror(e) +
                    (rolled ? " (the previous file was put back)" : " (the new file stays: the rollback failed too)");
            st.error = errno_kind(e);
            st.published = !rolled;
            st.rolled_back = rolled;
            return false;
        }
        drop_backup();
        st.published = true;   // the new file is at its name and its folder entry is flushed
        return true;
    }
    // the previous file back at its name (rename over the new one) and the folder flushed for it
    bool roll_back() {
        if (!have_backup_) return false;
        if (::renameat(dirfd_, backup_.c_str(), dirfd_, leaf_.c_str()) != 0) return false;
        have_backup_ = false;
        return ::fsync(dirfd_) == 0 || errno == EINVAL;
    }
    void drop_backup() {
        if (have_backup_) ::unlinkat(dirfd_, backup_.c_str(), 0);
        have_backup_ = false;
    }
    SessionError kind() const { return kind_; }
    ~Publisher() {
        if (own_) ::unlinkat(dirfd_, temp_.c_str(), 0);   // only the temporary file this call created
        drop_backup();                                   // and the kept previous file, if the publish ended
        if (dirfd_ >= 0) ::close(dirfd_);
    }
private:
    int dirfd_ = -1;
    std::string leaf_, temp_, backup_;
    bool own_ = false;
    bool have_backup_ = false;
    SessionError kind_ = SessionError::io;
};

bool free_space(const std::string& path, uint64_t& out) {
    struct statvfs s {};
    if (::statvfs(session_free_space_dir(path, false).c_str(), &s) != 0) return false;
    out = (uint64_t) s.f_bavail * (uint64_t) s.f_frsize;
    return true;
}
#endif

class FileSink {
public:
    explicit FileSink(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const {
        if (!buf_) return "out of memory for the write buffer";
        if (cancelled_) return "cancelled before publication";
        return fault_ ? fault_msg_ : f_.error();
    }
    SessionError kind() const { return buf_ ? (fault_ ? fault_kind_ : f_.kind()) : SessionError::memory; }
    // room in the block for in-place production (avoids a staging copy)
    uint8_t* span(size_t& room) { room = kBlock - used_; return buf_.get() + used_; }
    bool commit(size_t n) { used_ += n; total_ += n; return used_ < kBlock || drain(); }
    bool write(const void* p, size_t n) {
        const uint8_t* s = static_cast<const uint8_t*>(p);
        while (n) {
            size_t room = 0;
            uint8_t* d = span(room);
            const size_t c = std::min(room, n);
            std::memcpy(d, s, c);
            if (!commit(c)) return false;
            s += c; n -= c;
        }
        return true;
    }
    // last block padded to the alignment for direct I/O, then the file cut back to its exact size and flushed
    bool finish(bool durable) {
        if (!f_.is_open()) return false;
        if (fault_) { f_.close(); return false; }
        if (cancel_check && (*cancel_check)()) { cancelled_ = true; f_.close(); return false; }
        const size_t padded = f_.direct() ? (used_ + kAlign - 1) / kAlign * kAlign : used_;
        std::memset(buf_.get() + used_, 0, padded - used_);
        bool ok = f_.write_all(buf_.get(), padded);
        if (ok && used_ && progress) (*progress)(total_, expected);   // the last, partial block
        ok = ok && (padded == used_ || f_.truncate(total_));
        if (ok && durable && phase) phase("flush", total_);
        if (ok && durable && flush_fault) { fail_with(flush_fault); ok = false; }
        ok = ok && (!durable || f_.sync());
        ok = f_.close() && ok;
        return ok;
    }
    std::optional<Ticker> progress;
    SessionPhase phase;
    uint64_t expected = 0;
    int write_fault = 0, flush_fault = 0;   // tests: errno values injected at the first block write / the file flush
    const std::function<bool()>* cancel_check = nullptr;   // : cooperative cancellation before publication
    bool was_cancelled() const { return cancelled_; }
    void mark_cancelled() { cancelled_ = true; }
private:
    void fail_with(int e) { fault_ = true; fault_kind_ = errno_kind(e); fault_msg_ = std::strerror(e); }
    bool drain() {
        if (cancel_check && (*cancel_check)()) { cancelled_ = true; return false; }
        if (write_fault) { fail_with(write_fault); return false; }
        if (!f_.write_all(buf_.get(), used_)) return false;
        used_ = 0;
        if (progress) (*progress)(total_, expected);
        return true;
    }
    Aligned buf_;
    RawFile& f_;
    bool cancelled_ = false;
    bool fault_ = false;
    SessionError fault_kind_ = SessionError::io;
    std::string fault_msg_;
    size_t used_ = 0;
    uint64_t total_ = 0;
};

class FileSource {
public:
    explicit FileSource(RawFile& f) : buf_(aligned_block()), f_(f) {}
    bool ok() const { return buf_ != nullptr; }
    std::string error() const { return buf_ ? f_.error() : std::string("out of memory for the read buffer"); }
    SessionError kind() const { return buf_ ? f_.kind() : SessionError::memory; }
    bool read(void* p, size_t n) {
        uint8_t* d = static_cast<uint8_t*>(p);
        while (n) {
            if (at_ == have_ && !fill()) return false;
            const size_t c = std::min(n, have_ - at_);
            std::memcpy(d, buf_.get() + at_, c);
            at_ += c; d += c; n -= c;
        }
        return true;
    }
    std::optional<Ticker> progress;
    uint64_t expected = 0;
private:
    bool fill() {
        at_ = have_ = 0;
        while (have_ < kBlock) {
            const long long r = f_.read_some(buf_.get() + have_, kBlock - have_);
            if (r < 0) return false;
            if (r == 0) break;
            have_ += (size_t) r;
            if (f_.direct() && have_ % kAlign) break;   // short aligned read: end of file
        }
        const uint64_t before = total_;
        total_ += have_;
        if (progress && total_ > before) (*progress)(total_, expected);
        return have_ > 0;
    }
    Aligned buf_;
    RawFile& f_;
    size_t at_ = 0, have_ = 0;
    uint64_t total_ = 0;
};

// ---- serialization: the same walk counts (f == nullptr) and writes
struct Out {
    FileSink* f = nullptr;
    SessionHasher* hash = nullptr;
    uint64_t n = 0;
    bool ok = true, overflow = false;
    void count(uint64_t c) {
        if (c > UINT64_MAX - n) { overflow = true; ok = false; return; }
        n += c;
    }
    void raw(const void* p, size_t c) {
        count(c);
        if (!f || !ok || !c) return;
        if (hash) hash->update(p, c);
        ok = f->write(p, c);
    }
    void u64(uint64_t v) { raw(&v, 8); }
    void i64(int64_t v) { raw(&v, 8); }
    template<class T> void vec(const std::vector<T>& v) { u64(v.size()); raw(v.data(), v.size() * sizeof(T)); }
    void buffer(const ConversationBuffer& b) {
        u64(b.size());
        b.visit(0, b.size(), [&](const uint8_t* p, size_t c, size_t) { raw(p, c); return ok; });
    }
    // a K/V part pulled from its owner straight into the file block (sizing pass: counted, never read)
    void source(const SessionKvSource& s, size_t part) {
        const size_t size = s.sizes[part];
        u64(size);
        if (!f) { count(size); return; }
        for (size_t at = 0; at < size && ok;) {
            size_t room = 0;
            uint8_t* d = f->span(room);
            const size_t c = std::min(room, size - at);
            if (!s.read || !s.read(part, at, d, c)) {
                ok = false;
                read_failed = true;
                if (s.error) read_error = s.error();
                return;
            }
            if (hash) hash->update(d, c);
            count(c);
            ok = ok && f->commit(c);
            at += c;
        }
    }
    bool read_failed = false;
    std::string read_error;
};

void put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                   int64_t pooled_rows, int64_t idx_dim) {
    for (int64_t v : {int64_t(format), cells, heads, head_dim, page_size, pooled_rows, idx_dim}) o.i64(v);
}

void put_checkpoint(Out& o, const ConversationCheckpoint& c) {
    o.vec(c.ids);
    o.u64(c.imgs.size());
    for (const auto& k : c.imgs) { o.i64(k.start); o.u64(k.hash); }
    o.vec(ckpt_gdn(c)); o.vec(ckpt_ple(c)); o.vec(ckpt_tails(c)); o.vec(ckpt_dead(c)); o.vec(ckpt_block_pos(c));
    o.u64(c.used);
}

void put_payload(Out& o, const SavedConversation& s, const std::vector<SessionKvSource>* sources = nullptr) {
    for (int64_t g : s.geometry) o.i64(g);
    o.i64(s.layer_lo); o.i64(s.layer_hi); o.u64(s.cvec ? 1 : 0);
    put_checkpoint(o, s.live);
    o.u64(s.checkpoints.size());
    for (const auto& c : s.checkpoints) put_checkpoint(o, c);
#ifdef STRATA_WITH_LOOP
    constexpr uint64_t kLoopKeyMagic = 0x4c4f4f504b455931ull;   // "LOOPKEY1"
#endif
    if (sources) {
        o.u64(sources->size());
        for (const auto& k : *sources) {
            put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
            for (size_t part = 0; part < 5; ++part) o.source(k, part);
        }
#ifdef STRATA_WITH_LOOP
        if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
        return;
    }
    o.u64(s.kv.size());
    for (const auto& k : s.kv) {
        put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        o.buffer(k.k); o.buffer(k.v); o.buffer(k.k_scale); o.buffer(k.v_scale); o.buffer(k.pooled);
    }
#ifdef STRATA_WITH_LOOP
    if (s.loop_key != 0) { o.u64(kLoopKeyMagic); o.u64(s.loop_key); }
#endif
}

// ---- parsing: every count is checked against the bytes left and the caller's limits before anything is allocated
struct In {
    FileSource* f;
    SessionHasher hash;
    uint64_t left;
    std::string& error;
    const SessionReadLimits& limits;
    SessionError kind = SessionError::invalid;
    size_t kv_layer = 0;
    bool fail(const std::string& m) { if (error.empty()) error = "session file: " + m; return false; }
    bool raw(void* p, size_t c) {
        if (c > left) return fail("payload ends early");
        if (c && !f->read(p, c)) { kind = f->kind(); return fail("read error: " + f->error()); }
        hash.update(p, c);
        left -= c;
        return true;
    }
    bool skip(uint64_t n) {
        uint8_t tmp[512];
        while (n) {
            const size_t c = (size_t) std::min<uint64_t>(n, sizeof tmp);
            if (!raw(tmp, c)) return false;
            n -= c;
        }
        return true;
    }
    bool u64(uint64_t& v) { return raw(&v, 8); }
    bool i64(int64_t& v) { return raw(&v, 8); }
    // `elem`: the fewest file bytes one element takes; `limit`: the most elements the caller accepts
    bool count(uint64_t& n, size_t elem, uint64_t limit = UINT64_MAX) {
        if (!u64(n)) return false;
        if (elem && n > left / elem) return fail("element count exceeds the payload");
        if (n > limit) return fail("element count " + std::to_string(n) + " exceeds this engine's limit " +
                                   std::to_string(limit));
        if (n > (uint64_t) std::numeric_limits<size_t>::max() / (elem ? elem : 1)) return fail("element count too large");
        return true;
    }
    template<class T> bool vec(std::vector<T>& v, uint64_t limit = UINT64_MAX) {
        uint64_t n = 0;
        if (!count(n, sizeof(T), limit)) return false;
        v.resize((size_t) n);
        return raw(v.data(), (size_t) n * sizeof(T));
    }
    bool buffer(ConversationBuffer& b, size_t part) {
        uint64_t n = 0;
        const uint64_t limit = kv_layer < limits.max_kv_bytes.size() ? limits.max_kv_bytes[kv_layer][part] : UINT64_MAX;
        if (!count(n, 1, limit)) return false;
        b = {};
        b.resize((size_t) n);
        return b.visit(0, b.size(), [&](uint8_t* p, size_t c, size_t) { return raw(p, c); });
    }
};

bool get_checkpoint(In& in, ConversationCheckpoint& c) {
    if (!in.vec(c.ids, in.limits.max_tokens)) return false;
    uint64_t n = 0;
    if (!in.count(n, 16, in.limits.max_tokens)) return false;
    c.imgs.resize((size_t) n);
    for (auto& k : c.imgs) if (!in.i64(k.start) || !in.u64(k.hash)) return false;
    const auto& m = in.limits.max_state_bytes;   // byte arrays: element and byte counts are the same
    c.shared_payload.reset();
    return in.vec(c.gdn, m[0]) && in.vec(c.ple, m[1]) && in.vec(c.tails, m[2]) && in.vec(c.dead, m[3]) &&
           in.vec(c.block_pos, m[4]) && in.u64(c.used);
}

bool get_payload(In& in, SavedConversation& s) {
    for (auto& g : s.geometry) if (!in.i64(g)) return false;
    // checked before any state array is read: a file of another geometry allocates nothing
    if (in.limits.geometry && *in.limits.geometry != s.geometry)
        return in.fail("saved with another model geometry than this runtime's");
    uint64_t cvec = 0;
    if (!in.i64(s.layer_lo) || !in.i64(s.layer_hi) || !in.u64(cvec)) return false;
    if (in.limits.layer_range &&
        (in.limits.layer_range->first != s.layer_lo || in.limits.layer_range->second != s.layer_hi))
        return in.fail("saved with another layer range than this runtime's");
    if (cvec > 1) return in.fail("invalid cvec flag");
    s.cvec = cvec == 1;
    if (!get_checkpoint(in, s.live)) return false;
    uint64_t n = 0;
    // a checkpoint is at least 8 counts + used = 72 bytes; a K/V layer at least 7 + 5 = 96
    if (!in.count(n, 72, in.limits.max_checkpoints)) return false;
    s.checkpoints.resize((size_t) n);
    for (auto& c : s.checkpoints) if (!get_checkpoint(in, c)) return false;
    if (!in.count(n, 96, in.limits.max_kv_layers)) return false;
    s.kv.resize((size_t) n);
    for (auto& k : s.kv) {
        in.kv_layer = (size_t) (&k - s.kv.data());
        int64_t format = 0;
        if (!in.i64(format) || !in.i64(k.cells) || !in.i64(k.heads) || !in.i64(k.head_dim) ||
            !in.i64(k.page_size) || !in.i64(k.pooled_rows) || !in.i64(k.idx_dim)) return false;
        if (format < INT32_MIN || format > INT32_MAX) return in.fail("invalid K/V format");
        k.format = (int) format;
        if (!in.buffer(k.k, 0) || !in.buffer(k.v, 1) || !in.buffer(k.k_scale, 2) || !in.buffer(k.v_scale, 3) ||
            !in.buffer(k.pooled, 4)) return false;
    }
#ifdef STRATA_WITH_LOOP
    s.loop_key = 0;
    if (in.left == 16) {
        uint64_t magic = 0, lk = 0;
        if (!in.u64(magic) || !in.u64(lk)) return false;
        if (magic != 0x4c4f4f504b455931ull) return in.fail("invalid trailing payload bytes");
        s.loop_key = lk;
    }
#endif
    return true;
}

bool has_stage_parts(const SavedConversation& s) {
    if (!s.live.stage_parts.empty()) return true;
    for (const auto& c : s.checkpoints) if (!c.stage_parts.empty()) return true;
    return false;
}

bool valid_stages(const SavedConversation& s) {
    if (has_stage_parts(s)) return false;
    if (s.stage_images.empty()) return true;
    if (s.layer_lo != 0 || s.layer_hi <= 0) return false;
    int64_t next_layer = s.layer_hi;
    for (const auto& part : s.stage_images) {
        if (part.layer_lo != next_layer || part.layer_hi <= part.layer_lo || part.geometry != s.geometry ||
            !part.stage_images.empty() || has_stage_parts(part) || part.cvec != s.cvec ||
            part.live.ids != s.live.ids || part.live.imgs != s.live.imgs ||
            part.checkpoints.size() != s.checkpoints.size()) return false;
#ifdef STRATA_WITH_LOOP
        if (part.loop_key != s.loop_key) return false;
#endif
        for (size_t i = 0; i < s.checkpoints.size(); ++i)
            if (part.checkpoints[i].ids != s.checkpoints[i].ids || part.checkpoints[i].imgs != s.checkpoints[i].imgs)
                return false;
        next_layer = part.layer_hi;
    }
    return next_layer == s.geometry[1];   // the geometry key's layer count
}

// v2 payload: length:u64 followed by a v1 payload for each stage, including stage 0.
// The outer checksum covers every shard and its length, and each parser is confined to its own shard.
bool get_stage(In& in, const SessionReadLimits& limits, SavedConversation& stage) {
    uint64_t size = 0;
    if (!in.count(size, 1)) return false;
    In shard{in.f, in.hash, size, in.error, limits};
    if (!get_payload(shard, stage)) { in.kind = shard.kind; return false; }
    if (shard.left) return in.fail("unparsed bytes in stage shard");
    in.hash = shard.hash;
    in.left -= size;
    return true;
}

// Little-endian header: magic[8] version:u32 header_size:u32 model:u64 config:u64 payload:u64 stages:u64 reserved:u64
// The stages field is zero in v1 (reserved) and includes stage 0 in v2.
// header_hash:u64 (session_hash64 of bytes 0..55, seed 0)
void header_bytes(uint8_t* h, const SessionFileIdentity& id, uint64_t payload, uint64_t stages) {
    std::memset(h, 0, kHeader);
    std::memcpy(h, kMagic, 8);
    const uint32_t version = stages ? kStagedVersion : kVersion, size = kHeader;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &size, 4);
    std::memcpy(h + 16, &id.model, 8);
    std::memcpy(h + 24, &id.config, 8);
    std::memcpy(h + 32, &payload, 8);
    std::memcpy(h + 40, &stages, 8);
    const uint64_t hh = session_hash64(h, 56, 0);
    std::memcpy(h + 56, &hh, 8);
}
} // namespace

SessionHasher::SessionHasher(uint64_t seed)
    : lane_{seed + P1 + P2, seed + P2, seed, seed - P1}, pending_{} {}

void SessionHasher::block(const uint8_t* p) {
    for (int i = 0; i < 4; ++i) lane_[i] = round1(lane_[i], load64(p + 8 * i));
}

void SessionHasher::update(const void* data, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    total_ += n;
    if (npending_) {
        const size_t take = std::min(n, sizeof pending_ - npending_);
        std::memcpy(pending_ + npending_, p, take);
        npending_ += take; p += take; n -= take;
        if (npending_ < sizeof pending_) return;
        block(pending_);
        npending_ = 0;
    }
    for (; n >= 32; p += 32, n -= 32) block(p);
    if (n) std::memcpy(pending_, p, n);
    npending_ = n;
}

uint64_t SessionHasher::digest() const {
    uint64_t h = rotl(lane_[0], 1) + rotl(lane_[1], 7) + rotl(lane_[2], 12) + rotl(lane_[3], 18);
    for (uint64_t l : lane_) { h ^= round1(0, l); h = h * P1 + P4; }
    h += total_;
    size_t i = 0;
    for (; i + 8 <= npending_; i += 8) { h ^= round1(0, load64(pending_ + i)); h = rotl(h, 27) * P1 + P4; }
    for (; i < npending_; ++i) { h ^= pending_[i] * P5; h = rotl(h, 11) * P1; }
    h ^= h >> 33; h *= P2; h ^= h >> 29; h *= P3; h ^= h >> 32;
    return h;
}

uint64_t session_hash64(const void* data, size_t n, uint64_t seed) {
    SessionHasher h(seed);
    h.update(data, n);
    return h.digest();
}

void SessionIdentityBuilder::field(const std::string& tag, uint8_t type, const void* data, uint64_t n) {
    const uint64_t tn = tag.size();
    hash_.update(&tn, 8);
    hash_.update(tag.data(), tag.size());
    hash_.update(&type, 1);
    hash_.update(&n, 8);
    if (n) hash_.update(data, (size_t) n);
}
void SessionIdentityBuilder::str(const std::string& tag, const std::string& v) { field(tag, 's', v.data(), v.size()); }
void SessionIdentityBuilder::i64(const std::string& tag, int64_t v) { field(tag, 'i', &v, 8); }
void SessionIdentityBuilder::u64(const std::string& tag, uint64_t v) { field(tag, 'u', &v, 8); }
void SessionIdentityBuilder::f64(const std::string& tag, double v) {
    uint64_t bits = 0;
    std::memcpy(&bits, &v, 8);
    field(tag, 'f', &bits, 8);
}
void SessionIdentityBuilder::bytes(const std::string& tag, const void* data, size_t n) { field(tag, 'b', data, n); }

uint64_t session_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x434f4e4649473031ull);   // "CONFIG01"
    b.str("engine", c.engine_version);
    b.str("backend", c.backend);
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

uint64_t session_portable_config_fingerprint(const SessionConfig& c) {
    SessionIdentityBuilder b(0x504f5254303031ull);   // "PORT001": portable across backend/build/split
    b.str("kv", c.kv);
    b.i64("max_context", c.max_context);
    b.i64("kv_resident", c.kv_resident);
    b.i64("mtp_window", c.mtp_window);
    b.i64("kv_rot", c.kv_rot ? 1 : 0);
    b.i64("rope.type", c.rope.type);
    b.f64("rope.freq_base", c.rope.freq_base);
    b.f64("rope.factor", c.rope.factor);
    b.f64("rope.freq_scale", c.rope.freq_scale);
    b.f64("rope.orig_ctx", c.rope.orig_ctx);
    b.f64("rope.ext_factor", c.rope.ext_factor);
    b.f64("rope.attn_factor", c.rope.attn_factor);
    b.f64("rope.beta_fast", c.rope.beta_fast);
    b.f64("rope.beta_slow", c.rope.beta_slow);
    b.u64("cvec", c.cvec);
    b.u64("switches", c.switches.size());
    for (const auto& [name, value] : c.switches) b.i64("switch." + name, value);
    return b.digest();
}

bool split_handover_backends_compatible(const std::string& from_backend, const std::string& to_backend) {
    // Every pair is allowed when the engines are a split pair: the differences that matter (model, K/V format, rope,
    // arithmetic switches) are still in the config fingerprint and are checked by the ordinary read.  Kept as a
    // function so the rule has one home and can be tightened without touching the reader.
    (void) from_backend;
    (void) to_backend;
    return true;
}

std::string split_backend_note(const std::string& from_backend, const std::string& to_backend) {
    if (from_backend == to_backend) return std::string();
    return "split hand-over across builds: the session was saved by a " + from_backend + " engine and is restored by a " +
           to_backend + " engine; the model, K/V format, rope and arithmetic switches are still checked";
}

const char* session_error_name(SessionError e) {
    switch (e) {
        case SessionError::none: return "none";
        case SessionError::invalid: return "invalid";
        case SessionError::storage: return "storage";
        case SessionError::memory: return "memory";
        case SessionError::io: return "io";
    }
    return "io";
}

std::string session_free_space_dir(const std::string& path, bool windows_rules) {
    if (!windows_rules) {
        const size_t cut = path.find_last_of('/');
        if (cut == std::string::npos) return ".";
        return path.substr(0, cut == 0 ? 1 : cut);
    }
    std::string p = path;
    for (char& c : p) if (c == '/') c = '\\';
    const size_t cut = p.find_last_of('\\');
    if (cut == std::string::npos) {
        // "C:chat.bin" (drive-relative): the drive root answers for the same volume
        if (p.size() >= 2 && p[1] == ':') return p.substr(0, 2) + "\\";
        return std::string();   // the current folder
    }
    return p.substr(0, cut + 1);   // with its trailing backslash: "\\server\share\dir\", "C:\"
}

std::vector<SessionModelFile> session_model_inputs(const SessionInputs& in) {
    std::vector<SessionModelFile> f;
    for (size_t i = 0; i < in.native_shards.size(); ++i) f.push_back({"native shard " + std::to_string(i), in.native_shards[i]});
    for (size_t i = 0; i < in.native_dense.size(); ++i) f.push_back({"native dense " + std::to_string(i), in.native_dense[i]});
    for (size_t i = 0; i < in.native_head.size(); ++i) f.push_back({"native head " + std::to_string(i), in.native_head[i]});
    if (!in.embedding.empty()) f.push_back({"embedding", in.embedding});
    if (!in.ple.empty()) f.push_back({"ple", in.ple});
    // the drafter's files come from session_mtp_pack_files below, resolved like the loaders resolve them;
    // nothing is listed here (a directory without dense.bin is an rt directory, not a missing pack file)
    if (!in.pack.empty()) f.push_back({"pack native_experts.txt", in.pack + "/native_experts.txt", true});
    for (const auto& [role, path] : in.experts) f.push_back({role, path});
    return f;
}

std::vector<SessionModelFile> session_mtp_pack_files(const std::string& mtp, const std::string& draft_vocab,
                                                     const std::string& mtp_gguf) {
    std::vector<SessionModelFile> f;
    if (mtp.empty()) return f;   // no drafter loaded (--draft-fallback none clears --mtp): nothing to hash
    std::error_code ec;
    if (!draft_vocab.empty()) f.push_back({"mtp draft_vocab", draft_vocab});   // --mtp-draft-vocab FILE, always the given file
    if (std::filesystem::is_regular_file(mtp, ec)) {   // --mtp names the drafter's GGUF itself: that is the whole drafter.
        f.insert(f.begin(), {"mtp gguf", mtp});
        // its draft-head subset sits in the rt folder beside it (window.cpp reads <gguf dir>/rt/draft_vocab.bin)
        if (draft_vocab.empty()) {
            const std::string beside = (std::filesystem::path(mtp).parent_path() / "rt" / "draft_vocab.bin").string();
            if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
        }
        return f;
    }
    // a directory.  The CUDA/HIP loader (mtp.cpp) reads dense.txt + dense.bin + experts.bin from it; when those are
    // absent it is an rt directory (tools/mtp_rt.py, draft_vocab.bin only) and the Metal engine (window.cpp) opens the
    // GGUF beside it instead - STRATA_METAL_MTP_GGUF, else <parent>/mtp-q2_0.gguf.  Hash what is opened, nothing else.
    const bool pack_dir = std::filesystem::is_regular_file(mtp + "/dense.bin", ec) ||
                          std::filesystem::is_regular_file(mtp + "/experts.bin", ec);
    if (pack_dir) {
        f.push_back({"mtp dense.txt", mtp + "/dense.txt"});
        if (std::filesystem::is_regular_file(mtp + "/dense.bin", ec)) f.push_back({"mtp dense.bin", mtp + "/dense.bin"});
        if (std::filesystem::is_regular_file(mtp + "/experts.bin", ec)) f.push_back({"mtp experts.bin", mtp + "/experts.bin"});
        // the pack folder's own subset, when it has one
        if (draft_vocab.empty() && std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
            f.push_back({"mtp draft_vocab.bin", mtp + "/draft_vocab.bin"});
        return f;
    }
    if (mtp_gguf.empty() && !std::filesystem::is_regular_file(mtp + "/draft_vocab.bin", ec))
        return f;   // neither a pack folder nor an rt folder: nothing is opened, and a name that resolves to no
                    // drafter must not kill the fingerprint either
    std::string gguf = mtp_gguf;
    if (gguf.empty()) {   // the same path window.cpp resolves: strip trailing slashes, cut at the last '/'
        std::string d = mtp;
        while (!d.empty() && d.back() == '/') d.pop_back();
        const size_t s = d.rfind('/');
#if defined(_WIN32)
        const size_t w = d.rfind('\\');
        gguf = (w == std::string::npos ? std::string(".") : d.substr(0, w)) + "\\mtp-q2_0.gguf";
        if (s != std::string::npos && (w == std::string::npos || s > w))
            gguf = d.substr(0, s) + "/mtp-q2_0.gguf";
#else
        gguf = (s == std::string::npos ? std::string(".") : d.substr(0, s)) + "/mtp-q2_0.gguf";
#endif
    }
    f.push_back({"mtp gguf", gguf});
    // an rt directory: window.cpp reads the draft head's subset from <gguf dir>/rt/draft_vocab.bin beside the
    // GGUF it opened (its own default when that is absent hashes as nothing); a --mtp-draft-vocab FILE above wins.
    if (draft_vocab.empty()) {
        const std::string beside = (std::filesystem::path(gguf).parent_path() / "rt" / "draft_vocab.bin").string();
        if (std::filesystem::is_regular_file(beside, ec)) f.push_back({"mtp draft_vocab.bin", beside});
    }
    return f;
}

bool session_model_fingerprint(const std::vector<SessionModelFile>& files, uint64_t& fingerprint, std::string& error,
                               const std::function<void()>& beat) {
    SessionIdentityBuilder h(0x5354524154414d44ull);
    std::vector<uint8_t> buf(1u << 20);
    // a file in several roles is read once; its sample enters the fingerprint under every role
    std::unordered_map<std::string, std::pair<bool, uint64_t>> seen;   // path -> (present, sample digest)
    h.u64("files", files.size());
    for (const auto& file : files) {
        auto it = seen.find(file.path);
        if (it == seen.end()) {
            RawFile f;
            uint64_t size = 0;
            std::pair<bool, uint64_t> d{false, 0};
            if (!f.open_model(file.path, size)) {
                if (!(file.optional && f.missing())) {
                    error = "session fingerprint: " + file.role + " " + file.path + ": " + f.error();
                    return false;
                }
            } else {
                SessionIdentityBuilder one(0x46494c4553414d50ull);   // "FILESAMP"
                one.u64("size", size);
                const uint64_t head = std::min<uint64_t>(size, buf.size());
                if (!f.read_at(0, buf.data(), (size_t) head)) {
                    error = "session fingerprint: reading " + file.path + ": " + f.error();
                    return false;
                }
                one.bytes("head", buf.data(), (size_t) head);
                if (size > buf.size()) {
                    const uint64_t tail = std::min<uint64_t>(size - head, buf.size());
                    if (!f.read_at(size - tail, buf.data(), (size_t) tail)) {
                        error = "session fingerprint: reading " + file.path + ": " + f.error();
                        return false;
                    }
                    one.bytes("tail", buf.data(), (size_t) tail);
                }
                d = {true, one.digest()};
            }
            it = seen.emplace(file.path, d).first;
            if (beat) beat();
        }
        if (!it->second.first) {
            if (!file.optional) { error = "session fingerprint: " + file.role + " " + file.path + " is missing"; return false; }
            h.str("absent", file.role);
            continue;
        }
        h.str("role", file.role);
        h.u64("sample", it->second.second);
    }
    fingerprint = h.digest();
    return true;
}

namespace {
uint64_t sat_add(uint64_t a, uint64_t b) { return a > UINT64_MAX - b ? UINT64_MAX : a + b; }
uint64_t sat_mul(uint64_t a, uint64_t b) { return a && b > UINT64_MAX / a ? UINT64_MAX : a * b; }
} // namespace

namespace {
uint64_t max_shard_bytes(const SessionReadLimits& l) {
    const uint64_t open = UINT64_MAX;
    if (l.max_tokens == open || l.max_checkpoints == open || l.max_kv_layers == open) return open;
    for (uint64_t b : l.max_state_bytes) if (b == open) return open;
    if (l.max_kv_bytes.size() < l.max_kv_layers) return open;
    // one checkpoint: ids (8 + 4 per token), images (8 + 16 per image), five state arrays (8 + bytes), used (8)
    uint64_t cp = sat_add(16, sat_mul(l.max_tokens, 4 + 16));
    for (uint64_t b : l.max_state_bytes) cp = sat_add(cp, sat_add(8, b));
    cp = sat_add(cp, 8);
    uint64_t n = 18 * 8 + 3 * 8;                                   // geometry, layer range, cvec
    n = sat_add(n, cp);                                            // live
    n = sat_add(n, sat_add(8, sat_mul(l.max_checkpoints, cp)));    // checkpoints
    n = sat_add(n, 8);
    for (uint64_t i = 0; i < l.max_kv_layers; ++i) {
        n = sat_add(n, 7 * 8);
        for (uint64_t b : l.max_kv_bytes[(size_t) i]) n = sat_add(n, sat_add(8, b));
    }
#ifdef STRATA_WITH_LOOP
    n = sat_add(n, 16);                                            // optional loop key
#endif
    return n;
}
} // namespace

uint64_t session_read_max_file_bytes(const SessionReadLimits& l) {
    uint64_t n = sat_add(kHeader + kTrailer, max_shard_bytes(l));
    if (!l.stage_limits.empty()) n = sat_add(n, 8);
    for (const auto& stage : l.stage_limits)
        n = sat_add(n, sat_add(8, max_shard_bytes(stage)));
    // v3 portable container: 128-byte header, 24-byte section headers, per-layer state records.  Generous
    // saturating bound (still clamped by max_file_bytes); never smaller than a valid v3 file under these limits.
    uint64_t layers = sat_add(l.max_kv_layers, 1);
    if (l.geometry) layers = sat_add(layers, (uint64_t) std::max<int64_t>((*l.geometry)[1], 0));
    const uint64_t stages = 1 + (uint64_t) l.stage_limits.size();
    const uint64_t ckpts = sat_add(1, l.max_checkpoints);
    const uint64_t secs = sat_mul(stages, sat_add(sat_add(layers, sat_mul(ckpts, sat_add(layers, 2))), 8));
    n = sat_add(n, sat_add(kHeaderV3 - kHeader, sat_mul(kSectionHeader, secs)));
    return std::min(n, l.max_file_bytes);
}

uint64_t session_read_peak_bytes(uint64_t file_bytes) {
    const uint64_t segments = file_bytes / kBlock + 1;
    // the parsed image (about the payload), the read buffer, a page per buffer segment, the small vectors
    return sat_add(sat_add(sat_add(file_bytes, kBlock), sat_mul(segments, 4096)), uint64_t(1) << 20);
}

bool session_write_portable_default() {
    const char* portable_env = std::getenv("STRATA_STRSESS_PORTABLE");
    return portable_env && portable_env[0] == '1' && portable_env[1] == '\0';
}


namespace {
// ---- STRSESS v3 (strata-strsess-v3-portable): canonical, layer-indexed, split/backend independent ----
// Header: magic[8]="STRSESS\x03" version:u32=3 header_size:u32=128 flags:u64 model:u64 portable:u64 config:u64
// tokenizer:u64 n_layers:i64 head_dim:i64 max_context:i64 n_tokens:i64 kv_type[16] payload:u64 sections:u64
// header_hash:u64 (hash of bytes 0..119).  Payload is a sequence of sections; each section has a 24-byte header
// (tag:u32 aux:u32 index:i64 length:u64) and `length` bytes of body.  Layer records are indexed by logical layer_idx
// 0..n_layers-1, never by pipeline stage.  Shared/recurrent state is in named sections (META, PLE, GDN, QSA, KV,
// DRAF) so any requested local stage range slices only its own logical layers.
constexpr uint32_t v3tag(char a, char b, char c, char d) {
    return uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8) | (uint32_t(uint8_t(c)) << 16) |
           (uint32_t(uint8_t(d)) << 24);
}
constexpr uint32_t kTagMeta = v3tag('M', 'E', 'T', 'A');
constexpr uint32_t kTagPle = v3tag('P', 'L', 'E', ' ');
constexpr uint32_t kTagGdn = v3tag('G', 'D', 'N', ' ');
constexpr uint32_t kTagQsa = v3tag('Q', 'S', 'A', ' ');
constexpr uint32_t kTagKv = v3tag('K', 'V', 'L', 'Y');
constexpr uint32_t kTagDraft = v3tag('D', 'R', 'A', 'F');

bool v3_is_qsa(int64_t l, int64_t I) { return l % I == I - 1; }
std::vector<int64_t> v3_qsa_layers(int64_t lo, int64_t hi, int64_t I) {
    std::vector<int64_t> v;
    for (int64_t l = lo; l < hi; ++l) if (v3_is_qsa(l, I)) v.push_back(l);
    return v;
}
void v3_put_imgs(Out& o, const std::vector<ConversationImageKey>& imgs) {
    o.u64(imgs.size());
    for (const auto& k : imgs) { o.i64(k.start); o.u64(k.hash); }
}
void v3_put_kv_header(Out& o, int format, int64_t cells, int64_t heads, int64_t head_dim, int64_t page_size,
                      int64_t pooled_rows, int64_t idx_dim) {
    put_kv_header(o, format, cells, heads, head_dim, page_size, pooled_rows, idx_dim);
}

struct V3KvBody {
    const ConversationKv* kv = nullptr;
    const SessionKvSource* src = nullptr;
};
void v3_put_kv(Out& o, const V3KvBody& b) {
    if (b.src) {
        const auto& k = *b.src;
        v3_put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
        for (size_t part = 0; part < 5; ++part) o.source(k, part);
        return;
    }
    const auto& k = *b.kv;
    v3_put_kv_header(o, k.format, k.cells, k.heads, k.head_dim, k.page_size, k.pooled_rows, k.idx_dim);
    o.buffer(k.k); o.buffer(k.v); o.buffer(k.k_scale); o.buffer(k.v_scale); o.buffer(k.pooled);
}

struct V3StateRef {
    const uint8_t* gdn = nullptr; size_t gdn_n = 0;
    const uint8_t* tail = nullptr; size_t tail_n = 0;
    const uint8_t* dead = nullptr; size_t dead_n = 0;
    const uint8_t* block = nullptr; size_t block_n = 0;
};
struct V3Section {
    uint32_t tag = 0, aux = 0;
    int64_t index = 0;
    uint64_t length = 0;
    std::function<void(Out&)> body;
};
struct V3Plan {
    std::array<int64_t, 18> geometry{};
    bool cvec = false;
    uint64_t loop_key = 0;
    uint64_t per_gdn = 0, per_tail = 0, per_dead = 0, per_block = 0, ple_bytes = 0;
    std::vector<int32_t> live_ids;
    std::vector<ConversationImageKey> live_imgs;
    uint64_t live_used = 0;
    struct CkptMeta { std::vector<int32_t> ids; std::vector<ConversationImageKey> imgs; uint64_t used = 0; };
    std::vector<CkptMeta> checkpoints;
    std::vector<V3StateRef> live_layers;
    std::vector<std::vector<V3StateRef>> ckpt_layers;
    const uint8_t* live_ple = nullptr;
    std::vector<const uint8_t*> ckpt_ple;
    std::vector<V3KvBody> kv_by_layer;
    bool has_draft = false;
    V3KvBody draft;
    std::vector<V3Section> sections;
};

bool v3_meta_equal(const SavedConversation& a, const SavedConversation& b) {
    if (a.geometry != b.geometry || a.cvec != b.cvec) return false;
#ifdef STRATA_WITH_LOOP
    if (a.loop_key != b.loop_key) return false;
#endif
    if (a.live.ids != b.live.ids || a.live.imgs != b.live.imgs || a.live.used != b.live.used) return false;
    if (a.checkpoints.size() != b.checkpoints.size()) return false;
    for (size_t i = 0; i < a.checkpoints.size(); ++i) {
        const auto& x = a.checkpoints[i]; const auto& y = b.checkpoints[i];
        if (x.ids != y.ids || x.imgs != y.imgs || x.used != y.used) return false;
    }
    return true;
}

bool v3_make_plan(const SavedConversation& image, std::span<const std::vector<SessionKvSource>> sources,
                  V3Plan& p, std::string& err) {
    err.clear();
    if (!valid_stages(image)) { err = "session file: invalid layer-split stage images or checkpoint parts"; return false; }
    std::vector<const SavedConversation*> stages;
    stages.push_back(&image);
    for (const auto& s : image.stage_images) stages.push_back(&s);
    if (!sources.empty() && sources.size() != stages.size()) {
        err = "session file: missing stage K/V sources";
        return false;
    }
    if (has_stage_parts(*stages[0])) { err = "session file: running checkpoint stage parts belong in stage images"; return false; }
    p = {};
    p.geometry = stages[0]->geometry;
    const int64_t n_layers = p.geometry[1], I = p.geometry[2];
    if (n_layers <= 0 || I <= 0) { err = "session file: invalid geometry for portable layout"; return false; }
    p.cvec = stages[0]->cvec;
#ifdef STRATA_WITH_LOOP
    p.loop_key = stages[0]->loop_key;
#endif
    int64_t next = 0;
    for (const auto* st : stages) {
        if (st->layer_lo != next || st->layer_hi <= st->layer_lo || st->layer_hi > n_layers) {
            err = "session file: portable layout needs contiguous stages covering 0..n_layers";
            return false;
        }
        if (!v3_meta_equal(*stages[0], *st)) {
            err = "session file: layer-split stages disagree on shared metadata";
            return false;
        }
        if (v3_qsa_layers(st->layer_lo, st->layer_hi, I).empty()) {
            err = "session file: portable layout does not support a stage without an attention layer";
            return false;
        }
        next = st->layer_hi;
    }
    if (next != n_layers) { err = "session file: stage ranges do not cover n_layers"; return false; }

    bool have_gdn = false, have_tail = false, have_dead = false, have_block = false;
    auto derive = [&](size_t total, size_t count, uint64_t& per, bool& have, const char* what) -> bool {
        if (count == 0) {
            if (total != 0) { err = std::string("session file: portable layout has ") + what + " state on a stage without such layers"; return false; }
            return true;
        }
        if (total % count != 0) { err = std::string("session file: ") + what + " state is not partitionable by layer"; return false; }
        const uint64_t v = total / count;
        if (!have) { per = v; have = true; }
        else if (per != v) { err = std::string("session file: inconsistent per-layer ") + what + " size"; return false; }
        return true;
    };
    bool ple_set = false;
    for (const auto* st : stages) {
        const size_t qn = v3_qsa_layers(st->layer_lo, st->layer_hi, I).size();
        const size_t gn = (size_t) (st->layer_hi - st->layer_lo) - qn;
        const auto& live_gdn = ckpt_gdn(st->live);
        const auto& live_ple = ckpt_ple(st->live);
        const auto& live_tails = ckpt_tails(st->live);
        const auto& live_dead = ckpt_dead(st->live);
        const auto& live_block = ckpt_block_pos(st->live);
        if (!derive(live_gdn.size(), gn, p.per_gdn, have_gdn, "GDN") ||
            !derive(live_tails.size(), qn, p.per_tail, have_tail, "QSA tails") ||
            !derive(live_dead.size(), qn, p.per_dead, have_dead, "QSA dead") ||
            !derive(live_block.size(), qn, p.per_block, have_block, "QSA block_pos"))
            return false;
        if (!ple_set) { p.ple_bytes = live_ple.size(); ple_set = true; }
        else if (live_ple.size() != p.ple_bytes) { err = "session file: inconsistent PLE state size across stages"; return false; }
        for (const auto& c : st->checkpoints) {
            if (!derive(ckpt_gdn(c).size(), gn, p.per_gdn, have_gdn, "GDN") ||
                !derive(ckpt_tails(c).size(), qn, p.per_tail, have_tail, "QSA tails") ||
                !derive(ckpt_dead(c).size(), qn, p.per_dead, have_dead, "QSA dead") ||
                !derive(ckpt_block_pos(c).size(), qn, p.per_block, have_block, "QSA block_pos")) return false;
            if (ckpt_ple(c).size() != p.ple_bytes) { err = "session file: inconsistent checkpoint PLE size"; return false; }
        }
    }
    if (!have_gdn) p.per_gdn = 0;
    if (!have_tail) p.per_tail = 0;
    if (!have_dead) p.per_dead = 0;
    if (!have_block) p.per_block = 0;

    p.live_ids = stages[0]->live.ids;
    p.live_imgs = stages[0]->live.imgs;
    p.live_used = stages[0]->live.used;
    p.checkpoints.resize(stages[0]->checkpoints.size());
    for (size_t c = 0; c < p.checkpoints.size(); ++c) {
        p.checkpoints[c].ids = stages[0]->checkpoints[c].ids;
        p.checkpoints[c].imgs = stages[0]->checkpoints[c].imgs;
        p.checkpoints[c].used = stages[0]->checkpoints[c].used;
    }
    p.live_layers.assign((size_t) n_layers, {});
    p.ckpt_layers.assign(p.checkpoints.size(), std::vector<V3StateRef>((size_t) n_layers));
    const auto& root_live_ple = ckpt_ple(stages[0]->live);
    p.live_ple = root_live_ple.empty() ? nullptr : root_live_ple.data();
    p.ckpt_ple.resize(p.checkpoints.size());
    for (size_t c = 0; c < p.checkpoints.size(); ++c) {
        const auto& ple = ckpt_ple(stages[0]->checkpoints[c]);
        p.ckpt_ple[c] = ple.empty() ? nullptr : ple.data();
    }
    auto slice_ptr = [](const std::vector<uint8_t>& v, size_t off) -> const uint8_t* {
        return v.empty() ? nullptr : v.data() + off;
    };

    for (const auto* st : stages) {
        size_t qi = 0, gi = 0;
        const auto& live_gdn = ckpt_gdn(st->live);
        const auto& live_tails = ckpt_tails(st->live);
        const auto& live_dead = ckpt_dead(st->live);
        const auto& live_block = ckpt_block_pos(st->live);
        for (int64_t l = st->layer_lo; l < st->layer_hi; ++l) {
            if (v3_is_qsa(l, I)) {
                V3StateRef& live = p.live_layers[(size_t) l];
                live.tail = slice_ptr(live_tails, qi * (size_t) p.per_tail); live.tail_n = (size_t) p.per_tail;
                live.dead = slice_ptr(live_dead, qi * (size_t) p.per_dead); live.dead_n = (size_t) p.per_dead;
                live.block = slice_ptr(live_block, qi * (size_t) p.per_block); live.block_n = (size_t) p.per_block;
                for (size_t c = 0; c < p.checkpoints.size(); ++c) {
                    const auto& cc = st->checkpoints[c];
                    const auto& cc_tails = ckpt_tails(cc);
                    const auto& cc_dead = ckpt_dead(cc);
                    const auto& cc_block = ckpt_block_pos(cc);
                    V3StateRef& rr = p.ckpt_layers[c][(size_t) l];
                    rr.tail = slice_ptr(cc_tails, qi * (size_t) p.per_tail); rr.tail_n = (size_t) p.per_tail;
                    rr.dead = slice_ptr(cc_dead, qi * (size_t) p.per_dead); rr.dead_n = (size_t) p.per_dead;
                    rr.block = slice_ptr(cc_block, qi * (size_t) p.per_block); rr.block_n = (size_t) p.per_block;
                }
                ++qi;
            } else {
                V3StateRef& live = p.live_layers[(size_t) l];
                live.gdn = slice_ptr(live_gdn, gi * (size_t) p.per_gdn); live.gdn_n = (size_t) p.per_gdn;
                for (size_t c = 0; c < p.checkpoints.size(); ++c) {
                    const auto& cc = st->checkpoints[c];
                    const auto& cc_gdn = ckpt_gdn(cc);
                    V3StateRef& rr = p.ckpt_layers[c][(size_t) l];
                    rr.gdn = slice_ptr(cc_gdn, gi * (size_t) p.per_gdn); rr.gdn_n = (size_t) p.per_gdn;
                }
                ++gi;
            }
        }
    }
    p.kv_by_layer.assign((size_t) n_layers, {});
    std::vector<uint8_t> kv_seen((size_t) n_layers, 0);
    bool draft_seen = false;
    for (size_t si = 0; si < stages.size(); ++si) {
        const auto* st = stages[si];
        const auto* srcv = sources.empty() ? nullptr : &sources[si];
        if (srcv && !st->kv.empty()) { err = "session file: K/V given both in the image and as sources"; return false; }
        const size_t qsl = v3_qsa_layers(st->layer_lo, st->layer_hi, I).size();
        const size_t have = srcv ? srcv->size() : st->kv.size();
        if (have != qsl && have != qsl + 1) {
            err = "session file: K/V layer count does not match the stage's logical layers";
            return false;
        }
        size_t qi = 0;
        for (int64_t l = st->layer_lo; l < st->layer_hi; ++l) {
            if (!v3_is_qsa(l, I)) continue;
            if (kv_seen[(size_t) l]) { err = "session file: duplicate K/V layer record"; return false; }
            V3KvBody b;
            if (srcv) b.src = &(*srcv)[qi]; else b.kv = &st->kv[qi];
            p.kv_by_layer[(size_t) l] = b;
            kv_seen[(size_t) l] = 1;
            ++qi;
        }
        if (have == qsl + 1) {
            if (draft_seen) { err = "session file: more than one draft/MTP K/V record"; return false; }
            if (srcv) p.draft.src = &(*srcv)[qsl]; else p.draft.kv = &st->kv[qsl];
            draft_seen = true;
        }
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        if (v3_is_qsa(l, I) && !kv_seen[(size_t) l]) {
            err = "session file: missing K/V record for a logical attention layer";
            return false;
        }
    }
    p.has_draft = draft_seen;

    auto add = [&](uint32_t tag, uint32_t aux, int64_t index, std::function<void(Out&)> body) -> bool {
        Out s;
        body(s);
        if (s.overflow || !s.ok) { err = "session file: section size overflow"; return false; }
        p.sections.push_back({tag, aux, index, s.n, std::move(body)});
        return true;
    };
    if (!add(kTagMeta, 0, 0, [&p](Out& o) {
            for (int64_t g : p.geometry) o.i64(g);
            o.u64(p.cvec ? 1 : 0); o.u64(p.loop_key);
            o.u64(p.per_gdn); o.u64(p.per_tail); o.u64(p.per_dead); o.u64(p.per_block); o.u64(p.ple_bytes);
            o.vec(p.live_ids); v3_put_imgs(o, p.live_imgs); o.u64(p.live_used);
            o.u64(p.checkpoints.size());
            for (const auto& c : p.checkpoints) { o.vec(c.ids); v3_put_imgs(o, c.imgs); o.u64(c.used); }
        })) return false;
    if (!add(kTagPle, kV3AuxLive, 0, [&p](Out& o) { o.raw(p.live_ple, (size_t) p.ple_bytes); })) return false;
    for (int64_t l = 0; l < n_layers; ++l) {
        if (v3_is_qsa(l, I)) {
            const V3StateRef r = p.live_layers[(size_t) l];
            if (!add(kTagQsa, kV3AuxLive, l, [r](Out& o) {
                    o.raw(r.tail, r.tail_n); o.raw(r.dead, r.dead_n); o.raw(r.block, r.block_n);
                })) return false;
        } else {
            const V3StateRef r = p.live_layers[(size_t) l];
            if (!add(kTagGdn, kV3AuxLive, l, [r](Out& o) { o.raw(r.gdn, r.gdn_n); })) return false;
        }
    }
    for (size_t c = 0; c < p.checkpoints.size(); ++c) {
        const size_t ci = c;
        const uint8_t* ple = p.ckpt_ple[c];
        if (!add(kTagPle, (uint32_t) ci, 0, [p, ple](Out& o) { o.raw(ple, (size_t) p.ple_bytes); })) return false;
        for (int64_t l = 0; l < n_layers; ++l) {
            if (v3_is_qsa(l, I)) {
                const V3StateRef r = p.ckpt_layers[ci][(size_t) l];
                if (!add(kTagQsa, (uint32_t) ci, l, [r](Out& o) {
                        o.raw(r.tail, r.tail_n); o.raw(r.dead, r.dead_n); o.raw(r.block, r.block_n);
                    })) return false;
            } else {
                const V3StateRef r = p.ckpt_layers[ci][(size_t) l];
                if (!add(kTagGdn, (uint32_t) ci, l, [r](Out& o) { o.raw(r.gdn, r.gdn_n); })) return false;
            }
        }
    }
    for (int64_t l = 0; l < n_layers; ++l) {
        if (!v3_is_qsa(l, I)) continue;
        const V3KvBody b = p.kv_by_layer[(size_t) l];
        if (!add(kTagKv, 0, l, [b](Out& o) { v3_put_kv(o, b); })) return false;
    }
    if (p.has_draft) {
        const V3KvBody b = p.draft;
        if (!add(kTagDraft, 0, 0, [b](Out& o) { v3_put_kv(o, b); })) return false;
    }
    return true;
}

void v3_header_bytes(uint8_t* h, const SessionFileIdentity& id, const V3Plan& p, uint64_t payload, uint64_t sections) {
    std::memset(h, 0, kHeaderV3);
    std::memcpy(h, kMagicV3, 8);
    const uint32_t version = kPortableVersion, hsize = (uint32_t) kHeaderV3;
    std::memcpy(h + 8, &version, 4);
    std::memcpy(h + 12, &hsize, 4);
    const uint64_t flags = kV3FlagPortable | (p.has_draft ? kV3FlagDraft : 0u);
    std::memcpy(h + 16, &flags, 8);
    std::memcpy(h + 24, &id.model, 8);
    const uint64_t portable = id.portable ? id.portable : id.config;
    std::memcpy(h + 32, &portable, 8);
    std::memcpy(h + 40, &id.config, 8);
    std::memcpy(h + 48, &id.tokenizer, 8);
    const int64_t n_layers = p.geometry[1], head_dim = p.geometry[11];
    std::memcpy(h + 56, &n_layers, 8);
    std::memcpy(h + 64, &head_dim, 8);
    std::memcpy(h + 72, &id.max_context, 8);
    const int64_t n_tokens = (int64_t) p.live_ids.size();
    std::memcpy(h + 80, &n_tokens, 8);
    const size_t kt = std::min<size_t>(id.kv_type.size(), 15);
    if (kt) std::memcpy(h + 88, id.kv_type.data(), kt);
    std::memcpy(h + 104, &payload, 8);
    std::memcpy(h + 112, &sections, 8);
    const uint64_t hh = session_hash64(h, 120, 0);
    std::memcpy(h + 120, &hh, 8);
}

bool v3_write_impl(const std::string& path, const SavedConversation& image,
                   std::span<const std::vector<SessionKvSource>> sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error,
                   const SessionWriteOptions& opt, SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;
    if (id.kv_type.size() > 15) { error = "session file: kv_type name is too long"; return false; }
    V3Plan plan;
    if (!v3_make_plan(image, sources, plan, error)) return false;
    uint64_t payload = 0;
    for (const auto& sec : plan.sections) {
        payload = sat_add(payload, kSectionHeader);
        payload = sat_add(payload, sec.length);
    }
    if (payload > UINT64_MAX - kHeaderV3 - kTrailer ||
        payload + kHeaderV3 + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t total = kHeaderV3 + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.cancelled && opt.cancelled()) {
        error = "session file: writing " + path + " cancelled before publication";
        return false;
    }
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) + " MiB free)";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.cancel_check = opt.cancelled ? &opt.cancelled : nullptr;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeaderV3];
    v3_header_bytes(h, id, plan, payload, plan.sections.size());
    bool ok = f.write(h, kHeaderV3);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    for (const auto& sec : plan.sections) {
        if (!ok || !out.ok) break;
        const uint32_t tag = sec.tag, aux = sec.aux;
        const int64_t index = sec.index;
        const uint64_t length = sec.length;
        out.raw(&tag, 4); out.raw(&aux, 4); out.i64(index); out.u64(length);
        if (out.ok) sec.body(out);
    }
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEndV3, 8);
    }
    ok = f.finish(opt.durable) && ok;
    if (ok && opt.cancelled && opt.cancelled()) { f.mark_cancelled(); ok = false; }
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    if (st.rolled_back) error += " (the previous file was put back)";
    return false;
}
} // namespace

namespace {
bool write_impl(const std::string& path, const SavedConversation& image,
                std::span<const std::vector<SessionKvSource>> sources,
                const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                SessionStatus& st) {
    st = {};
    st.error = SessionError::invalid;   // refusals before any disk access
    if (!valid_stages(image)) { error = "session file: invalid layer-split stage images or checkpoint parts"; return false; }
    if (opt.portable || session_write_portable_default())
        return v3_write_impl(path, image, sources, id, bytes, error, opt, st);
    const size_t count = 1 + image.stage_images.size();
    const bool staged = count > 1;
    if (!sources.empty() && sources.size() != count) {
        error = "session file: missing stage K/V sources";
        return false;
    }
    auto shard = [&](size_t i) -> const SavedConversation& { return i == 0 ? image : image.stage_images[i - 1]; };
    auto kv = [&](size_t i) -> const std::vector<SessionKvSource>* { return sources.empty() ? nullptr : &sources[i]; };
    std::vector<uint64_t> lengths;
    lengths.reserve(count);
    uint64_t payload = 0;
    for (size_t i = 0; i < count; ++i) {
        if (kv(i) && !shard(i).kv.empty()) {
            error = "session file: K/V given both in the image and as sources";
            return false;
        }
        Out sizing;
        put_payload(sizing, shard(i), kv(i));
        lengths.push_back(sizing.n);
        payload = sat_add(payload, sizing.overflow ? UINT64_MAX : sizing.n);
        if (staged) payload = sat_add(payload, 8);
    }
    if (payload > UINT64_MAX - kHeader - kTrailer ||
        payload + kHeader + kTrailer > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: the state is too large for this build";
        return false;
    }
    const uint64_t total = kHeader + payload + kTrailer;
    st.error = SessionError::io;
    if (opt.cancelled && opt.cancelled()) {
        st.error = SessionError::io;
        error = "session file: writing " + path + " cancelled before publication";
        return false;
    }
    if (opt.min_free_bytes) {
        uint64_t avail = 0;
        if (!free_space(path, avail)) { error = "session file: cannot read the free disk space for " + path; return false; }
        if (avail < total || avail - total < opt.min_free_bytes) {
            st.error = SessionError::storage;
            error = "session file: not enough disk space (" + std::to_string(total >> 20) + " MiB plus a reserve of " +
                    std::to_string(opt.min_free_bytes >> 20) + " MiB needed, " + std::to_string(avail >> 20) +
                    " MiB free)";
            return false;
        }
    }
    Publisher pub;
    if (!pub.open(path, error)) { st.error = pub.kind(); return false; }
    RawFile raw;
    if (!pub.create_temp(raw, error)) {
        st.error = raw.kind();
        error = "session file: cannot create a temporary file beside " + path + ": " + error;
        return false;
    }
    FileSink f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    if (opt.progress) f.progress.emplace(opt.progress);
    f.phase = opt.phase;
    f.cancel_check = opt.cancelled ? &opt.cancelled : nullptr;
    f.expected = total;
    if (f.progress) (*f.progress)(0, total);   // the temporary file exists: the transfer starts
    const std::function<int(const char*)>* fault = opt.fault ? &opt.fault : nullptr;
    f.write_fault = injected(fault, "write");
    f.flush_fault = injected(fault, "file_flush");
    uint8_t h[kHeader];
    header_bytes(h, id, payload, staged ? count : 0);
    bool ok = f.write(h, kHeader);
    SessionHasher hash(0);
    Out out;
    out.f = &f;
    out.hash = &hash;
    for (size_t i = 0; i < count && ok && out.ok; ++i) {
        if (staged) out.u64(lengths[i]);
        put_payload(out, shard(i), kv(i));
    }
    ok = ok && out.ok && out.n == payload;
    if (ok) {
        const uint64_t ph = hash.digest();
        ok = f.write(&ph, 8) && f.write(kEnd, 8);
    }
    ok = f.finish(opt.durable) && ok;
    if (ok && opt.cancelled && opt.cancelled()) { f.mark_cancelled(); ok = false; }
    std::string why;
    if (!ok) {
        why = out.read_failed ? "K/V source read" + (out.read_error.empty() ? std::string() : ": " + out.read_error)
                              : f.error();
        st.error = out.read_failed ? SessionError::io : f.kind();
    } else {
        if (opt.phase) opt.phase("publish", total);
        if (pub.publish(why, opt.durable, st, fault)) {
            st.error = SessionError::none;
            bytes = (size_t) total;
            return true;
        }
    }
    error = "session file: writing " + path + " failed" + (why.empty() ? std::string() : ": " + why);
    if (st.published) error += " (the new file has already replaced the old one; its folder entry may not survive a power loss)";
    if (st.rolled_back) error += " (the previous file was put back)";
    return false;   // Publisher removes this call's temporary file, and only that
}

bool write_guarded(const std::string& path, const SavedConversation& image,
                   std::span<const std::vector<SessionKvSource>> sources,
                   const SessionFileIdentity& id, size_t& bytes, std::string& error, const SessionWriteOptions& opt,
                   SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = write_impl(path, image, sources, id, bytes, error, opt, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while writing " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}
} // namespace

SessionAsyncWriter::~SessionAsyncWriter() {
    cancel();
    if (worker_.joinable()) worker_.join();
}

bool SessionAsyncWriter::start(const std::string& path, SavedConversation image, const SessionFileIdentity& id,
                               SessionWriteOptions options) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (state_ == SessionWriteState::running) return false;
    }
    if (worker_.joinable()) worker_.join();
    cancel_.store(false, std::memory_order_release);
    done_bytes_.store(0, std::memory_order_relaxed);
    total_bytes_.store(0, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = SessionWriteState::running;
        started_ = true;
        success_ = false;
        bytes_ = 0;
        error_.clear();
        status_ = {};
        phase_.clear();
    }
    SessionProgress user_progress = std::move(options.progress);
    SessionPhase user_phase = std::move(options.phase);
    std::function<bool()> prior_cancel = std::move(options.cancelled);
    options.progress = [this, user_progress = std::move(user_progress)](uint64_t done, uint64_t total) {
        done_bytes_.store(done, std::memory_order_relaxed);
        total_bytes_.store(total, std::memory_order_relaxed);
        if (user_progress) user_progress(done, total);
    };
    options.phase = [this, user_phase = std::move(user_phase)](const char* phase, uint64_t bytes) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            phase_ = phase ? phase : "";
        }
        if (user_phase) user_phase(phase, bytes);
    };
    options.cancelled = [this, prior_cancel = std::move(prior_cancel)] {
        return cancel_.load(std::memory_order_acquire) || (prior_cancel && prior_cancel());
    };
    try {
        worker_ = std::thread([this, path, image = std::move(image), id, options = std::move(options)]() mutable {
            size_t bytes = 0;
            std::string error;
            SessionStatus status;
            bool ok = false;
            SessionError kind = SessionError::io;
            try {
                ok = write_guarded(path, image, {}, id, bytes, error, options, &status);
                kind = status.error;
            } catch (const std::bad_alloc&) {
                error = "session file: out of memory while writing " + path;
                status = {};
                status.error = SessionError::memory;
                kind = status.error;
            } catch (...) {
                error = "session file: unexpected failure while writing " + path;
                status = {};
                status.error = SessionError::io;
                kind = status.error;
            }
            if (!ok && kind == SessionError::none) status.error = SessionError::io;
            const bool cancel_seen = !ok && !status.published &&
                                     error.find("cancel") != std::string::npos;
            {
                std::lock_guard<std::mutex> lk(mu_);
                success_ = ok;
                bytes_ = bytes;
                error_ = error;
                status_ = status;
                if (ok) state_ = SessionWriteState::succeeded;
                else if (cancel_seen) state_ = SessionWriteState::cancelled;
                else state_ = SessionWriteState::failed;
            }
        });
    } catch (...) {
        std::lock_guard<std::mutex> lk(mu_);
        state_ = SessionWriteState::failed;
        error_ = "session file: could not start the background writer";
        status_ = {};
        status_.error = SessionError::memory;
        return false;
    }
    return true;
}

void SessionAsyncWriter::cancel() {
    cancel_.store(true, std::memory_order_release);
}

bool SessionAsyncWriter::wait(size_t& bytes, std::string& error, SessionStatus* status) {
    if (worker_.joinable()) worker_.join();
    std::lock_guard<std::mutex> lk(mu_);
    bytes = bytes_;
    error = error_;
    if (status) *status = status_;
    return started_ && success_;
}

SessionWriteState SessionAsyncWriter::state() const {
    std::lock_guard<std::mutex> lk(mu_);
    return state_;
}

bool SessionAsyncWriter::done() const {
    std::lock_guard<std::mutex> lk(mu_);
    return started_ && state_ != SessionWriteState::running;
}

uint64_t SessionAsyncWriter::bytes_done() const {
    return done_bytes_.load(std::memory_order_relaxed);
}

uint64_t SessionAsyncWriter::bytes_total() const {
    return total_bytes_.load(std::memory_order_relaxed);
}

std::string SessionAsyncWriter::phase() const {
    std::lock_guard<std::mutex> lk(mu_);
    return phase_;
}

std::vector<ConversationCheckpoint> session_checkpoints_to_save(const std::vector<ConversationCheckpoint>& chain) {
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (!deepest) return {};
    return {*deepest};
}

const ConversationCheckpoint* session_deepest_checkpoint(const std::vector<ConversationCheckpoint>& chain) {
    // A pinned shared prefix (pin=N) is the resume point the next queries want, so with one in the chain the file
    // keeps the deepest PINNED checkpoint, not a deeper periodic one a long private suffix made past it.  No pin:
    // the deepest, as before.
    const ConversationCheckpoint* deepest = nullptr;
    bool any_pinned = false;
    for (const auto& c : chain) any_pinned = any_pinned || c.pinned;
    for (const auto& c : chain)
        if ((!any_pinned || c.pinned) && (!deepest || c.ids.size() > deepest->ids.size())) deepest = &c;
    return deepest;
}

uint64_t session_save_peak_bytes(const ConversationCheckpoint* deepest, const SessionSaveLive& live) {
    uint64_t n = sat_add(kBlock, uint64_t(1) << 20);                          // write buffer, small vectors
    if (deepest) n = sat_add(n, sat_mul(2, deepest->bytes()));                // the list and the image's copy
    n = sat_add(n, live.state_bytes);                                         // the live running state
    n = sat_add(n, sat_mul(live.tokens, sizeof(int32_t)));                    // its token list
    n = sat_add(n, sat_mul(live.images, sizeof(ConversationImageKey)));       // its images
    n = sat_add(n, sat_mul(live.kv_layers, sizeof(SessionKvSource) + 256));   // the K/V source directory
    n = sat_add(n, live.kv_bytes);                                            // : full K/V snapshot in RAM
    return n;
}

bool session_save_checkpoints(const std::vector<ConversationCheckpoint>& chain, const SessionSaveLive& live,
                              const std::function<bool(uint64_t need_bytes, std::string& why)>& admit,
                              std::vector<ConversationCheckpoint>& out, std::string& why) {
    out.clear();
    const ConversationCheckpoint* deepest = session_deepest_checkpoint(chain);
    if (admit && !admit(session_save_peak_bytes(deepest, live), why)) return false;
    if (deepest) out.push_back(*deepest);
    return true;
}

int64_t session_phase_limit_s(uint64_t bytes) {
    return std::min<int64_t>(3600, 60 + (int64_t) std::min<uint64_t>(bytes >> 22, 3600));
}

bool session_file_write(const std::string& path, const SavedConversation& meta, const std::vector<SessionKvSource>& kv,
                        const SessionFileIdentity& id, size_t& bytes, std::string& error,
                        const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, meta, {&kv, 1}, id, bytes, error, options, status);
}

bool session_file_write_staged(const std::string& path, const SavedConversation& meta,
                               const std::vector<std::vector<SessionKvSource>>& kv, const SessionFileIdentity& id,
                               size_t& bytes, std::string& error, const SessionWriteOptions& options,
                               SessionStatus* status) {
    return write_guarded(path, meta, kv, id, bytes, error, options, status);
}

bool session_file_write(const std::string& path, const SavedConversation& image, const SessionFileIdentity& id,
                        size_t& bytes, std::string& error, const SessionWriteOptions& options, SessionStatus* status) {
    return write_guarded(path, image, {}, id, bytes, error, options, status);
}


namespace {
struct V3ReqStage {
    int64_t lo = 0, hi = 0;
    const SessionReadLimits* lim = nullptr;
};

// Reads a STRSESS v3 portable container.  `h` holds the first 64 header bytes already read from `f`; the
// remaining 64 header bytes, all sections, and the trailer are consumed here.
bool v3_read_impl(FileSource& f, uint64_t size, const SessionFileIdentity& id, SavedConversation& image,
                  size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st,
                  const uint8_t* h) {
    auto fail = [&](const std::string& m) -> bool { error = "session file: " + m; return false; };
    if (size < kHeaderV3 + kTrailer) return fail("v3 file is below the minimum");
    uint8_t hv[kHeaderV3];
    std::memcpy(hv, h, 64);
    if (!f.read(hv + 64, 64)) {
        st.error = f.kind();
        return fail("v3 header read error: " + f.error());
    }
    if (std::memcmp(hv, kMagicV3, 8) != 0) return fail("not a v3 session file (magic)");
    uint32_t version = 0, hsize = 0;
    uint64_t flags = 0, model = 0, portable = 0, config = 0, tokenizer = 0;
    int64_t hdr_layers = 0, hdr_head_dim = 0, hdr_max_context = 0, hdr_tokens = 0;
    char kv_buf[16] = {};
    uint64_t payload = 0, sections = 0, hh = 0;
    std::memcpy(&version, hv + 8, 4); std::memcpy(&hsize, hv + 12, 4);
    std::memcpy(&flags, hv + 16, 8); std::memcpy(&model, hv + 24, 8);
    std::memcpy(&portable, hv + 32, 8); std::memcpy(&config, hv + 40, 8);
    std::memcpy(&tokenizer, hv + 48, 8);
    std::memcpy(&hdr_layers, hv + 56, 8); std::memcpy(&hdr_head_dim, hv + 64, 8);
    std::memcpy(&hdr_max_context, hv + 72, 8); std::memcpy(&hdr_tokens, hv + 80, 8);
    std::memcpy(kv_buf, hv + 88, 16);
    std::memcpy(&payload, hv + 104, 8); std::memcpy(&sections, hv + 112, 8);
    std::memcpy(&hh, hv + 120, 8);
    if (hh != session_hash64(hv, 120, 0)) return fail("v3 header checksum mismatch");
    if (version != kPortableVersion) return fail("unsupported version " + std::to_string(version));
    if (hsize != kHeaderV3) return fail("invalid header fields");
    if (!(flags & kV3FlagPortable) || (flags & ~(kV3FlagPortable | kV3FlagDraft)))
        return fail("invalid header flags");
    if (hdr_layers <= 0 || hdr_head_dim <= 0) return fail("invalid header geometry");
    if (model != id.model) return fail("saved with another model (model fingerprint differs)");
    const uint64_t want_portable = id.portable ? id.portable : id.config;
    if (portable != want_portable)
        return fail("saved with another engine configuration (portable fingerprint differs)");
    if (tokenizer != id.tokenizer)
        return fail("saved with another tokenizer (tokenizer digest differs)");
    if (id.max_context != 0 && hdr_max_context != 0 && id.max_context != hdr_max_context)
        return fail("saved with another max_context (max_context differs)");
    if (id.kv_type.size() > 15) return fail("invalid kv_type identity");
    std::array<char, 16> want_kv{};
    if (!id.kv_type.empty()) std::memcpy(want_kv.data(), id.kv_type.data(), id.kv_type.size());
    if (std::memcmp(kv_buf, want_kv.data(), 16) != 0)
        return fail("saved with another kv_type (kv_type differs)");
    if (limits.geometry) {
        if ((*limits.geometry)[1] != hdr_layers)
            return fail("saved with another n_layers than this runtime's geometry (model geometry differs)");
        if ((*limits.geometry)[11] != hdr_head_dim)
            return fail("saved with another head_dim than this runtime's geometry (head_dim differs)");
    }
    if (payload > size || size - kHeaderV3 - kTrailer != payload) {
        return fail("size " + std::to_string(size) + " does not match the header (" +
                    std::to_string(kHeaderV3 + payload + kTrailer) + "; truncated or corrupt)");
    }
    if (sections > payload / kSectionHeader || sections > UINT64_MAX / kSectionHeader)
        return fail("invalid section count");
    std::vector<V3ReqStage> req;
    {
        int64_t prev = 0;
        const size_t nst = 1 + limits.stage_limits.size();
        req.reserve(nst);
        for (size_t i = 0; i < nst; ++i) {
            const SessionReadLimits& lim = i == 0 ? limits : limits.stage_limits[i - 1];
            int64_t lo = 0, hi = 0;
            if (lim.layer_range) {
                lo = lim.layer_range->first; hi = lim.layer_range->second;
            } else if (i == 0) {
                lo = 0; hi = hdr_layers;
            } else {
                return fail("later stage limits need a layer_range");
            }
            if (lo != prev || hi <= lo || hi > hdr_layers)
                return fail("requested local stages are not contiguous over 0..n_layers");
            req.push_back({lo, hi, &lim});
            prev = hi;
        }
        if (prev != hdr_layers) return fail("requested local stages do not cover n_layers");
    }
    // META allocates its token/image/checkpoint vectors while the section is parsed, so the RAM floor is consulted
    // before that parse starts; the peak with the reconstructed stage images is checked again in setup_outputs()
    // before the stages are materialized.
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            return fail(why);
        }
    }

    std::array<int64_t, 18> file_geometry{};
    bool meta_done = false;
    bool cvec = false;
    uint64_t loop_key = 0;
    uint64_t per_gdn = 0, per_tail = 0, per_dead = 0, per_block = 0, ple_bytes = 0;
    std::vector<int32_t> live_ids;
    std::vector<ConversationImageKey> live_imgs;
    uint64_t live_used = 0;
    struct CkptMeta { std::vector<int32_t> ids; std::vector<ConversationImageKey> imgs; uint64_t used = 0; };
    std::vector<CkptMeta> ckm;
    std::vector<SavedConversation> out(req.size());
    std::vector<uint8_t> seen_live, seen_kv;
    std::vector<std::vector<uint8_t>> seen_ckpt;
    std::vector<uint8_t> seen_ckpt_ple;
    bool seen_live_ple = false, seen_draft = false;
    int64_t I = 0;
    uint64_t per_qsa_body = 0;
    In in{&f, SessionHasher(0), payload, error, limits};

    auto setup_outputs = [&]() -> bool {
        if (!meta_done) return fail("section before META");
        I = file_geometry[2];
        if (I <= 0 || file_geometry[1] != hdr_layers || file_geometry[11] != hdr_head_dim)
            return fail("saved with another model geometry than this runtime's (head_dim/n_layers)");
        if (per_tail > UINT64_MAX - per_dead || per_tail + per_dead > UINT64_MAX - per_block)
            return fail("layer state chunk size overflow");
        per_qsa_body = per_tail + per_dead + per_block;
        if ((int64_t) live_ids.size() != hdr_tokens)
            return fail("n_tokens does not match the live token list");
        const bool hdr_draft = (flags & kV3FlagDraft) != 0;
        const size_t all_qsa = v3_qsa_layers(0, hdr_layers, I).size();
        const uint64_t all_gdn = (uint64_t) hdr_layers - (uint64_t) all_qsa;
        const uint64_t state_per_cp = sat_add(sat_mul(all_qsa, per_qsa_body), sat_mul(all_gdn, per_gdn));
        const uint64_t per_cp_body = sat_add(ple_bytes, state_per_cp);
        const uint64_t layer_records = (uint64_t) hdr_layers + 1;   // PLE + one state record per logical layer
        const uint64_t expected_rest = sat_add(sat_add(layer_records, sat_mul((uint64_t) ckm.size(), layer_records)),
                                               sat_add((uint64_t) all_qsa, hdr_draft ? 1u : 0u));
        if (expected_rest == UINT64_MAX || sections != sat_add(1, expected_rest))
            return fail("section count does not match the file's metadata");
        // Every section is mandatory and its non-KV body has the exact size META declares.  Refuse before allocating
        // when the remaining payload cannot hold them all; the K/V records have a 96-byte header minimum.
        const uint64_t rem_headers = sat_mul(expected_rest, kSectionHeader);
        const uint64_t non_kv_body = sat_mul((uint64_t) ckm.size() + 1, per_cp_body);
        const uint64_t kv_min = sat_mul((uint64_t) all_qsa + (hdr_draft ? 1u : 0u), 96);
        const uint64_t required = sat_add(sat_add(rem_headers, non_kv_body), kv_min);
        if (required == UINT64_MAX || required > in.left)
            return fail("payload is too small for the mandatory sections");
        uint64_t meta_bytes = sat_add(sat_mul(live_ids.size(), sizeof(int32_t)),
                                      sat_mul(live_imgs.size(), sizeof(ConversationImageKey)));
        for (const auto& c : ckm)
            meta_bytes = sat_add(meta_bytes, sat_add(sat_mul(c.ids.size(), sizeof(int32_t)),
                                                     sat_mul(c.imgs.size(), sizeof(ConversationImageKey))));
        uint64_t recon_extra = meta_bytes;   // temporary META vectors stay alive while the images are reconstructed
        for (const auto& rs : req) {
            if (rs.lim->geometry && *rs.lim->geometry != file_geometry)
                return fail("saved with another model geometry than this runtime's");
            if (live_ids.size() > rs.lim->max_tokens || live_imgs.size() > rs.lim->max_tokens)
                return fail("token or image count exceeds this engine's limit");
            if (ckm.size() > rs.lim->max_checkpoints)
                return fail("checkpoint count exceeds this engine's limit");
            const size_t qsl = v3_qsa_layers(rs.lo, rs.hi, I).size();
            const size_t gdn = (size_t) (rs.hi - rs.lo) - qsl;
            if (qsl == 0) return fail("requested stage without an attention layer is unsupported");
            auto mul = [&](size_t count, uint64_t per, uint64_t& total) -> bool {
                if (count && per > UINT64_MAX / count) return false;
                total = per * count;
                return true;
            };
            uint64_t tg = 0, tt = 0, td = 0, tb = 0;
            if (!mul(gdn, per_gdn, tg) || !mul(qsl, per_tail, tt) || !mul(qsl, per_dead, td) ||
                !mul(qsl, per_block, tb)) return fail("running-state byte count overflow");
            if (tg > rs.lim->max_state_bytes[0] || ple_bytes > rs.lim->max_state_bytes[1] ||
                tt > rs.lim->max_state_bytes[2] || td > rs.lim->max_state_bytes[3] ||
                tb > rs.lim->max_state_bytes[4])
                return fail("running-state size exceeds this engine's limit");
            if (qsl > rs.lim->max_kv_layers)
                return fail("K/V layer count exceeds this engine's limit");
            if (ckm.size() && (tg > UINT64_MAX / ckm.size() || tt > UINT64_MAX / ckm.size() ||
                td > UINT64_MAX / ckm.size() || tb > UINT64_MAX / ckm.size()))
                return fail("checkpoint state byte count overflow");
            const uint64_t state_live = sat_add(sat_add(sat_add(tg, ple_bytes), sat_add(tt, td)), tb);
            const uint64_t state_all = sat_add(state_live, sat_mul(state_live, (uint64_t) ckm.size()));
            const uint64_t containers = sat_add(
                sat_mul((uint64_t) qsl + 1, sizeof(ConversationKv)),
                sat_mul((uint64_t) ckm.size() + 1, sizeof(ConversationCheckpoint)));
            recon_extra = sat_add(recon_extra, sat_add(meta_bytes, sat_add(state_all, containers)));
        }
        if (recon_extra == UINT64_MAX) return fail("session read peak byte count overflow");
        if (limits.admit) {
            const uint64_t peak = sat_add(session_read_peak_bytes(size), recon_extra);
            if (peak == UINT64_MAX) return fail("session read peak byte count overflow");
            std::string why;
            if (!limits.admit(peak, why)) {
                st.error = SessionError::memory;
                return fail(why);
            }
        }
        for (size_t i = 0; i < req.size(); ++i) {
            const auto& rs = req[i];
            SavedConversation& s = out[i];
            s.geometry = file_geometry;
            s.layer_lo = rs.lo; s.layer_hi = rs.hi;
            s.cvec = cvec;
#ifdef STRATA_WITH_LOOP
            s.loop_key = loop_key;
#endif
            s.live.ids = live_ids; s.live.imgs = live_imgs; s.live.used = live_used;
            const size_t qsl = v3_qsa_layers(rs.lo, rs.hi, I).size();
            const size_t gdn = (size_t) (rs.hi - rs.lo) - qsl;
            s.live.gdn.resize(gdn * (size_t) per_gdn);
            s.live.ple.resize((size_t) ple_bytes);
            s.live.tails.resize(qsl * (size_t) per_tail);
            s.live.dead.resize(qsl * (size_t) per_dead);
            s.live.block_pos.resize(qsl * (size_t) per_block);
            s.checkpoints.resize(ckm.size());
            for (size_t c = 0; c < ckm.size(); ++c) {
                auto& cp = s.checkpoints[c];
                cp.ids = ckm[c].ids; cp.imgs = ckm[c].imgs; cp.used = ckm[c].used;
                cp.gdn.resize(gdn * (size_t) per_gdn);
                cp.ple.resize((size_t) ple_bytes);
                cp.tails.resize(qsl * (size_t) per_tail);
                cp.dead.resize(qsl * (size_t) per_dead);
                cp.block_pos.resize(qsl * (size_t) per_block);
            }
            s.kv.resize(qsl);
        }
        seen_live.assign((size_t) hdr_layers, 0);
        seen_kv.assign((size_t) hdr_layers, 0);
        seen_ckpt.assign(ckm.size(), std::vector<uint8_t>((size_t) hdr_layers, 0));
        seen_ckpt_ple.assign(ckm.size(), 0);
        return true;
    };

    for (uint64_t si = 0; si < sections; ++si) {
        uint32_t tag = 0, aux = 0;
        int64_t index = 0;
        uint64_t len = 0;
        if (!in.raw(&tag, 4) || !in.raw(&aux, 4) || !in.i64(index) || !in.u64(len)) {
            st.error = in.kind;
            return false;
        }
        if (len > in.left) return fail("section length exceeds the payload (truncated)");
        if (si == 0 && tag != kTagMeta) return fail("META section must be first");
        if (tag == kTagMeta) {
            if (meta_done || aux != 0 || index != 0) return fail("duplicate or invalid META section");
            In sec{&f, in.hash, len, error, limits};
            for (auto& g : file_geometry) if (!sec.i64(g)) { st.error = sec.kind; return false; }
            uint64_t cv = 0, plen = 0;
            if (!sec.u64(cv) || !sec.u64(loop_key)) { st.error = sec.kind; return false; }
            if (cv > 1) return fail("invalid cvec flag");
            cvec = cv == 1;
            if (!sec.u64(per_gdn) || !sec.u64(per_tail) || !sec.u64(per_dead) || !sec.u64(per_block) ||
                !sec.u64(ple_bytes)) { st.error = sec.kind; return false; }
            if (!sec.vec(live_ids, limits.max_tokens)) { st.error = sec.kind; return false; }
            if (!sec.count(plen, 16, limits.max_tokens)) { st.error = sec.kind; return false; }
            live_imgs.resize((size_t) plen);
            for (auto& k : live_imgs) if (!sec.i64(k.start) || !sec.u64(k.hash)) { st.error = sec.kind; return false; }
            if (!sec.u64(live_used)) { st.error = sec.kind; return false; }
            uint64_t ncp = 0;
            if (!sec.count(ncp, 24, limits.max_checkpoints)) { st.error = sec.kind; return false; }
            ckm.resize((size_t) ncp);
            for (auto& c : ckm) {
                if (!sec.vec(c.ids, limits.max_tokens)) { st.error = sec.kind; return false; }
                uint64_t ni = 0;
                if (!sec.count(ni, 16, limits.max_tokens)) { st.error = sec.kind; return false; }
                c.imgs.resize((size_t) ni);
                for (auto& k : c.imgs) if (!sec.i64(k.start) || !sec.u64(k.hash)) { st.error = sec.kind; return false; }
                if (!sec.u64(c.used)) { st.error = sec.kind; return false; }
            }
            if (sec.left) return fail("unparsed bytes in META section");
            in.hash = sec.hash; in.left -= len;
            meta_done = true;
            if (!setup_outputs()) return false;
            continue;
        }
        if (!meta_done) return fail("section before META");
        const bool live = aux == kV3AuxLive;
        if (tag != kTagKv && tag != kTagDraft && !live && aux >= ckm.size()) return fail("section with invalid checkpoint index");
        if (tag == kTagPle) {
            if (index != 0 || len != ple_bytes) return fail("invalid PLE section");
            if (live) {
                if (seen_live_ple) return fail("duplicate live PLE section");
                seen_live_ple = true;
                In sec{&f, in.hash, len, error, *req[0].lim};
                if (len && !sec.raw(out[0].live.ple.data(), (size_t) len)) { st.error = sec.kind; return false; }
                in.hash = sec.hash;
                for (size_t i = 1; i < out.size(); ++i)
                    if (len) std::memcpy(out[i].live.ple.data(), out[0].live.ple.data(), (size_t) len);
                in.left -= len;
            } else {
                const size_t ci = aux;
                if (seen_ckpt_ple[ci]) return fail("duplicate checkpoint PLE section");
                seen_ckpt_ple[ci] = 1;
                In sec{&f, in.hash, len, error, *req[0].lim};
                if (len && !sec.raw(out[0].checkpoints[ci].ple.data(), (size_t) len)) { st.error = sec.kind; return false; }
                in.hash = sec.hash;
                for (size_t i = 1; i < out.size(); ++i)
                    if (len) std::memcpy(out[i].checkpoints[ci].ple.data(), out[0].checkpoints[ci].ple.data(), (size_t) len);
                in.left -= len;
            }
            continue;
        }
        if (tag == kTagKv) {
            if (aux != 0 || index < 0 || index >= hdr_layers) return fail("invalid KV layer record");
            const int64_t l = index;
            if (!v3_is_qsa(l, I)) return fail("KV record for a non-attention logical layer");
            if (seen_kv[(size_t) l]) return fail("duplicate KV layer record");
            seen_kv[(size_t) l] = 1;
            size_t k = 0;
            while (k < req.size() && !(req[k].lo <= l && l < req[k].hi)) ++k;
            if (k == req.size()) return fail("KV layer outside requested stages");
            size_t qi = 0;
            for (int64_t x = req[k].lo; x < l; ++x) if (v3_is_qsa(x, I)) ++qi;
            SessionReadLimits slim = *req[k].lim;
            In sec{&f, in.hash, len, error, slim};
            sec.kv_layer = qi;
            ConversationKv& kv = out[k].kv[qi];
            int64_t format = 0;
            if (!sec.i64(format) || !sec.i64(kv.cells) || !sec.i64(kv.heads) || !sec.i64(kv.head_dim) ||
                !sec.i64(kv.page_size) || !sec.i64(kv.pooled_rows) || !sec.i64(kv.idx_dim)) {
                st.error = sec.kind; return false;
            }
            if (format < INT32_MIN || format > INT32_MAX) return fail("invalid K/V format");
            kv.format = (int) format;
            if (!sec.buffer(kv.k, 0) || !sec.buffer(kv.v, 1) || !sec.buffer(kv.k_scale, 2) ||
                !sec.buffer(kv.v_scale, 3) || !sec.buffer(kv.pooled, 4)) { st.error = sec.kind; return false; }
            if (sec.left) return fail("unparsed bytes in KV section");
            in.hash = sec.hash; in.left -= len;
            continue;
        }
        if (tag == kTagDraft) {
            if (aux != 0 || index != 0) return fail("invalid draft/MTP section");
            if (seen_draft) return fail("duplicate draft/MTP section");
            const size_t dk = req.size() == 1 ? 0
                : (limits.draft_stage >= 0 ? (size_t) limits.draft_stage : req.size() - 1);
            if (dk >= req.size()) return fail("invalid draft_stage limit");
            if (out[dk].kv.size() + 1 > req[dk].lim->max_kv_layers)
                return fail("K/V layer count exceeds this engine's limit");
            SessionReadLimits slim = *req[dk].lim;
            In sec{&f, in.hash, len, error, slim};
            sec.kv_layer = out[dk].kv.size();
            ConversationKv kv;
            int64_t format = 0;
            if (!sec.i64(format) || !sec.i64(kv.cells) || !sec.i64(kv.heads) || !sec.i64(kv.head_dim) ||
                !sec.i64(kv.page_size) || !sec.i64(kv.pooled_rows) || !sec.i64(kv.idx_dim)) {
                st.error = sec.kind; return false;
            }
            if (format < INT32_MIN || format > INT32_MAX) return fail("invalid K/V format");
            kv.format = (int) format;
            if (!sec.buffer(kv.k, 0) || !sec.buffer(kv.v, 1) || !sec.buffer(kv.k_scale, 2) ||
                !sec.buffer(kv.v_scale, 3) || !sec.buffer(kv.pooled, 4)) { st.error = sec.kind; return false; }
            if (sec.left) return fail("unparsed bytes in draft/MTP section");
            in.hash = sec.hash; in.left -= len;
            out[dk].kv.push_back(std::move(kv));
            seen_draft = true;
            continue;
        }
        if (tag == kTagGdn || tag == kTagQsa) {
            if (index < 0 || index >= hdr_layers) return fail("layer state record out of range");
            const int64_t l = index;
            const bool qsa_tag = tag == kTagQsa;
            if (qsa_tag != v3_is_qsa(l, I)) return fail("layer state record kind does not match geometry");
            auto& seen = live ? seen_live : seen_ckpt[aux];
            if (seen[(size_t) l]) return fail("duplicate layer state record");
            seen[(size_t) l] = 1;
            size_t k = 0;
            while (k < req.size() && !(req[k].lo <= l && l < req[k].hi)) ++k;
            if (k == req.size()) return fail("layer state outside requested stages");
            if (qsa_tag) {
                if (len != per_qsa_body) return fail("invalid QSA layer state section length");
                size_t qi = 0;
                for (int64_t x = req[k].lo; x < l; ++x) if (v3_is_qsa(x, I)) ++qi;
                ConversationCheckpoint& dst = live ? out[k].live : out[k].checkpoints[aux];
                In sec{&f, in.hash, len, error, *req[k].lim};
                if (!sec.raw(dst.tails.data() + qi * (size_t) per_tail, (size_t) per_tail) ||
                    !sec.raw(dst.dead.data() + qi * (size_t) per_dead, (size_t) per_dead) ||
                    !sec.raw(dst.block_pos.data() + qi * (size_t) per_block, (size_t) per_block)) {
                    st.error = sec.kind; return false;
                }
                in.hash = sec.hash; in.left -= len;
            } else {
                if (len != per_gdn) return fail("invalid GDN layer state section length");
                size_t gi = 0;
                for (int64_t x = req[k].lo; x < l; ++x) if (!v3_is_qsa(x, I)) ++gi;
                ConversationCheckpoint& dst = live ? out[k].live : out[k].checkpoints[aux];
                In sec{&f, in.hash, len, error, *req[k].lim};
                if (!sec.raw(dst.gdn.data() + gi * (size_t) per_gdn, (size_t) per_gdn)) {
                    st.error = sec.kind; return false;
                }
                in.hash = sec.hash; in.left -= len;
            }
            continue;
        }
        return fail("unknown section tag");
    }
    if (!meta_done) return fail("missing META section");
    if (in.left) return fail("payload has " + std::to_string(in.left) + " unparsed bytes");
    for (int64_t l = 0; l < hdr_layers; ++l) {
        if (!seen_live[(size_t) l]) return fail("missing live layer state record");
        if (v3_is_qsa(l, I) && !seen_kv[(size_t) l]) return fail("missing KV layer record");
        for (size_t c = 0; c < ckm.size(); ++c)
            if (!seen_ckpt[c][(size_t) l]) return fail("missing checkpoint layer state record");
    }
    if (!seen_live_ple) return fail("missing live PLE section");
    for (size_t c = 0; c < ckm.size(); ++c)
        if (!seen_ckpt_ple[c]) return fail("missing checkpoint PLE section");
    const bool hdr_draft = (flags & kV3FlagDraft) != 0;
    if (hdr_draft != seen_draft) return fail("draft/MTP section does not match header flag");
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); return fail("trailer read error: " + f.error()); }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) return fail("payload checksum mismatch");
    if (std::memcmp(t + 8, kEndV3, 8) != 0) return fail("bad end marker");
    if (out.size() == 1) {
        image = std::move(out[0]);
    } else {
        image = std::move(out[0]);
        image.stage_images.clear();
        for (size_t i = 1; i < out.size(); ++i) image.stage_images.push_back(std::move(out[i]));
    }
    if (!valid_stages(image)) return fail("inconsistent layer-split stage images");
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

namespace {
bool read_impl(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
               size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus& st) {
    error.clear();
    st = {};
    st.error = SessionError::invalid;   // every refusal below, unless the step says otherwise
    RawFile raw;
    uint64_t size = 0;
    if (!raw.open_session(path, size)) {
        st.error = raw.refused() ? SessionError::invalid : raw.kind();
        error = "session file: " + path + ": " + raw.error();
        return false;
    }
    if (size < kHeader + kTrailer) { error = "session file: size " + std::to_string(size) + " is below the minimum"; return false; }
    const uint64_t max_size = session_read_max_file_bytes(limits);
    if (size > max_size || size > (uint64_t) std::numeric_limits<size_t>::max()) {
        error = "session file: size " + std::to_string(size) + " exceeds this engine's limit" +
                (max_size == UINT64_MAX ? std::string() : " of " + std::to_string(max_size));
        return false;
    }
    FileSource f(raw);
    if (!f.ok()) { st.error = SessionError::memory; error = "session file: " + f.error(); return false; }
    // installed before the first block (the header's) is read: every block reports, the first one included
    if (limits.progress) f.progress.emplace(limits.progress);
    f.expected = size;
    uint8_t h[kHeader];
    if (!f.read(h, kHeader)) { st.error = f.kind(); error = "session file: header read error: " + f.error(); return false; }
    if (std::memcmp(h, kMagicV3, 8) == 0)
        return v3_read_impl(f, size, id, image, bytes, error, limits, st, h);
    uint32_t version = 0, hsize = 0;
    uint64_t model = 0, config = 0, payload = 0, r0 = 0, r1 = 0, hh = 0;
    std::memcpy(&version, h + 8, 4); std::memcpy(&hsize, h + 12, 4);
    std::memcpy(&model, h + 16, 8); std::memcpy(&config, h + 24, 8); std::memcpy(&payload, h + 32, 8);
    std::memcpy(&r0, h + 40, 8); std::memcpy(&r1, h + 48, 8); std::memcpy(&hh, h + 56, 8);
    if (std::memcmp(h, kMagic, 8) != 0) { error = "session file: not a Strata session file (magic)"; return false; }
    if (hh != session_hash64(h, 56, 0)) { error = "session file: header checksum mismatch"; return false; }
    if (version != kVersion && version != kStagedVersion) {
        error = "session file: unsupported version " + std::to_string(version); return false;
    }
    const bool staged = version == kStagedVersion;
    if (hsize != kHeader || r1 || (staged ? r0 < 2 : r0 != 0)) {
        error = "session file: invalid header fields"; return false;
    }
    if (r0 != (limits.stage_limits.empty() ? 0 : 1 + limits.stage_limits.size())) {
        error = "session file: saved with another layer split (stage count differs)"; return false;
    }
    if (model != id.model) { error = "session file: saved with another model (model fingerprint differs)"; return false; }
    if (config != id.config) { error = "session file: saved with another engine configuration (config fingerprint differs)"; return false; }
    if (payload > size || size - kHeader - kTrailer != payload) {
        error = "session file: size " + std::to_string(size) + " does not match the header (" +
                std::to_string(kHeader + payload + kTrailer) + ")";
        return false;
    }
    if (limits.admit) {
        std::string why;
        if (!limits.admit(session_read_peak_bytes(size), why)) {
            st.error = SessionError::memory;
            error = "session file: " + why;
            return false;
        }
    }
    SavedConversation parsed;
    In in{&f, SessionHasher(0), payload, error, limits};
    if (staged) {
        if (!get_stage(in, limits, parsed)) { st.error = in.kind; return false; }
        parsed.stage_images.resize(limits.stage_limits.size());
        for (size_t i = 0; i < parsed.stage_images.size(); ++i)
            if (!get_stage(in, limits.stage_limits[i], parsed.stage_images[i])) {
                st.error = in.kind;
                return false;
            }
    } else if (!get_payload(in, parsed)) { st.error = in.kind; return false; }
    if (in.left) { error = "session file: payload has " + std::to_string(in.left) + " unparsed bytes"; return false; }
    uint8_t t[kTrailer];
    if (!f.read(t, kTrailer)) { st.error = f.kind(); error = "session file: trailer read error: " + f.error(); return false; }
    uint64_t ph = 0;
    std::memcpy(&ph, t, 8);
    if (ph != in.hash.digest()) { error = "session file: payload checksum mismatch"; return false; }
    if (std::memcmp(t + 8, kEnd, 8) != 0) { error = "session file: bad end marker"; return false; }
    if (!valid_stages(parsed)) { error = "session file: inconsistent layer-split stage images"; return false; }
    image = std::move(parsed);
    bytes = (size_t) size;
    st.error = SessionError::none;
    return true;
}
} // namespace

bool session_file_read(const std::string& path, const SessionFileIdentity& id, SavedConversation& image,
                       size_t& bytes, std::string& error, const SessionReadLimits& limits, SessionStatus* status) {
    SessionStatus st;
    bool ok = false;
    try {
        ok = read_impl(path, id, image, bytes, error, limits, st);
    } catch (const std::bad_alloc&) {
        error = "session file: out of memory while reading " + path;
        st.error = SessionError::memory;
        ok = false;
    }
    if (status) *status = st;
    return ok;
}

} // namespace strata::core
