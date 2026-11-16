#pragma once
// file_io.h: the file operations of the recording layer, POSIX only for now
// (cmake/CaliperRecording.cmake builds this folder off Windows): appending
// writes, the writer's exclusive lock, syncs with a counter, read-only
// mappings, and the atomic replacement of a file by rename.
//
// Every sync goes through sync_file() or sync_dir(), which count into a
// SyncCounter, so the tests can check that durability calls happen only at the
// commit points of design/recordings.md ("Guarantees").
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace caliper_rec {

struct SyncCounter {
    std::atomic<uint64_t> file_syncs{0};   // fsync or F_FULLFSYNC on a data or manifest file
    std::atomic<uint64_t> dir_syncs{0};    // fsync of a folder after a rename or a create
};

class File {
public:
    File() = default;
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;
    File(File&& o) noexcept;
    File& operator=(File&& o) noexcept;

    // A new file, refused when the path exists (O_EXCL).
    static bool create_new(const std::string& path, File* out, std::string* err);
    // An existing file for reading and writing, or for reading only.
    static bool open_rw(const std::string& path, File* out, std::string* err);
    static bool open_ro(const std::string& path, File* out, std::string* err);
    // LOCK in a recording's folder: created when missing, never truncated.
    static bool open_lock_file(const std::string& path, File* out, std::string* err);

    bool valid() const { return fd_ >= 0; }
    int fd() const { return fd_; }
    void close();

    // The exclusive writer's lock (flock LOCK_EX | LOCK_NB). False with
    // *busy = true when another open file holds it, in this process or another.
    bool try_lock(bool* busy, std::string* err);

    // All of [p, p + n) at the end of the file.
    bool append(const void* p, size_t n, std::string* err);
    bool append2(const void* a, size_t na, const void* b, size_t nb, std::string* err);
    bool read_at(uint64_t offset, void* p, size_t n, std::string* err) const;
    bool size(uint64_t* out, std::string* err) const;
    bool truncate(uint64_t size, std::string* err);
    // fsync, or with `full` on macOS fcntl(F_FULLFSYNC); counted.
    bool sync(bool full, SyncCounter* counter, std::string* err);

private:
    static bool open_with(const std::string& path, int flags, File* out, std::string* err, const char* what);
    int fd_ = -1;
};

// A read-only mapping of a whole file as it is now. Shared, so that a frame
// read from it keeps it alive.
class Mapping {
public:
    ~Mapping();
    static std::shared_ptr<Mapping> map(const std::string& path, std::string* err);
    static std::shared_ptr<Mapping> map_fd(int fd, uint64_t size, std::string* err);
    const uint8_t* data() const { return data_; }
    uint64_t size() const { return size_; }

private:
    Mapping() = default;
    const uint8_t* data_ = nullptr;
    uint64_t size_ = 0;
    void* base_ = nullptr;
    size_t mapped_ = 0;
    std::unique_ptr<uint8_t[]> empty_;
};

bool path_exists(const std::string& path);
bool is_directory(const std::string& path);
bool make_directory(const std::string& path, std::string* err);
// rename(2), which replaces `to` atomically when it is a file.
bool rename_path(const std::string& from, const std::string& to, std::string* err);
bool remove_file(const std::string& path, std::string* err);
// Removes a folder and the plain files directly inside it.
bool remove_flat_dir(const std::string& path, std::string* err);
// The names in a folder, sorted, without "." and "..".
bool list_dir(const std::string& path, std::vector<std::string>* names, std::string* err);
// fsync of a folder, so that a rename or a create in it is durable; counted.
bool sync_dir(const std::string& path, SyncCounter* counter, std::string* err);
// Writes `data` to `path`.tmp, syncs it, renames it over `path` and syncs the
// folder: the manifest's replacement of design/recordings.md.
bool replace_file(const std::string& path, const std::string& data, SyncCounter* counter, std::string* err);
std::string parent_dir(const std::string& path);
std::string base_name(const std::string& path);
std::string join_path(const std::string& dir, const std::string& name);

}  // namespace caliper_rec
