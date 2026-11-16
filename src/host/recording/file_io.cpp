#include "recording/file_io.h"

#include <cerrno>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>

namespace caliper_rec {

namespace {

bool fail_errno(std::string* err, const std::string& what) {
    if (err) *err = what + ": " + std::strerror(errno);
    return false;
}

}  // namespace

File::~File() { close(); }

File::File(File&& o) noexcept : fd_(o.fd_) { o.fd_ = -1; }

File& File::operator=(File&& o) noexcept {
    if (this != &o) {
        close();
        fd_ = o.fd_;
        o.fd_ = -1;
    }
    return *this;
}

void File::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool File::open_with(const std::string& path, int flags, File* out, std::string* err, const char* what) {
    int fd;
    do {
        fd = ::open(path.c_str(), flags | O_CLOEXEC, 0644);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) return fail_errno(err, std::string(what) + " " + path);
    out->close();
    out->fd_ = fd;
    return true;
}

bool File::create_new(const std::string& path, File* out, std::string* err) {
    return open_with(path, O_RDWR | O_CREAT | O_EXCL, out, err, "cannot create");
}

bool File::open_rw(const std::string& path, File* out, std::string* err) {
    return open_with(path, O_RDWR, out, err, "cannot open");
}

bool File::open_ro(const std::string& path, File* out, std::string* err) {
    return open_with(path, O_RDONLY, out, err, "cannot open");
}

bool File::open_lock_file(const std::string& path, File* out, std::string* err) {
    return open_with(path, O_RDWR | O_CREAT, out, err, "cannot open");
}

bool File::try_lock(bool* busy, std::string* err) {
    *busy = false;
    int r;
    do {
        r = ::flock(fd_, LOCK_EX | LOCK_NB);
    } while (r < 0 && errno == EINTR);
    if (r == 0) return true;
    if (errno == EWOULDBLOCK) {
        *busy = true;
        if (err) *err = "locked";
        return false;
    }
    return fail_errno(err, "flock");
}

bool File::append(const void* p, size_t n, std::string* err) {
    const uint8_t* b = static_cast<const uint8_t*>(p);
    while (n) {
        const ssize_t w = ::write(fd_, b, std::min<size_t>(n, (size_t)1 << 30));
        if (w < 0) {
            if (errno == EINTR) continue;
            return fail_errno(err, "write");
        }
        b += w;
        n -= (size_t)w;
    }
    return true;
}

bool File::append2(const void* a, size_t na, const void* b, size_t nb, std::string* err) {
    // writev for the common case of a head and a payload; falls back to two
    // appends after a short write.
    struct iovec iov[2];
    iov[0].iov_base = const_cast<void*>(a);
    iov[0].iov_len = na;
    iov[1].iov_base = const_cast<void*>(b);
    iov[1].iov_len = nb;
    ssize_t w;
    do {
        w = ::writev(fd_, iov, 2);
    } while (w < 0 && errno == EINTR);
    if (w < 0) return fail_errno(err, "write");
    size_t done = (size_t)w;
    if (done >= na) return append(static_cast<const uint8_t*>(b) + (done - na), nb - (done - na), err);
    return append(static_cast<const uint8_t*>(a) + done, na - done, err) && append(b, nb, err);
}

bool File::read_at(uint64_t offset, void* p, size_t n, std::string* err) const {
    uint8_t* b = static_cast<uint8_t*>(p);
    while (n) {
        const ssize_t r = ::pread(fd_, b, std::min<size_t>(n, (size_t)1 << 30), (off_t)offset);
        if (r < 0) {
            if (errno == EINTR) continue;
            return fail_errno(err, "read");
        }
        if (r == 0) {
            if (err) *err = "read: unexpected end of file";
            return false;
        }
        b += r;
        n -= (size_t)r;
        offset += (uint64_t)r;
    }
    return true;
}

bool File::size(uint64_t* out, std::string* err) const {
    struct stat st;
    if (::fstat(fd_, &st) != 0) return fail_errno(err, "fstat");
    *out = (uint64_t)st.st_size;
    return true;
}

bool File::truncate(uint64_t size, std::string* err) {
    if (::ftruncate(fd_, (off_t)size) != 0) return fail_errno(err, "ftruncate");
    if (::lseek(fd_, 0, SEEK_END) < 0) return fail_errno(err, "lseek");
    return true;
}

bool File::sync(bool full, SyncCounter* counter, std::string* err) {
    if (counter) counter->file_syncs.fetch_add(1);
#if defined(F_FULLFSYNC)
    if (full) {
        if (::fcntl(fd_, F_FULLFSYNC) == 0) return true;
        // Some file systems refuse F_FULLFSYNC; fsync is then the best there is.
    }
#else
    (void)full;
#endif
    if (::fsync(fd_) != 0) return fail_errno(err, "fsync");
    return true;
}

Mapping::~Mapping() {
    if (base_) ::munmap(base_, mapped_);
}

std::shared_ptr<Mapping> Mapping::map_fd(int fd, uint64_t size, std::string* err) {
    std::shared_ptr<Mapping> m(new Mapping());
    if (size == 0) {
        m->empty_.reset(new uint8_t[1]);
        m->data_ = m->empty_.get();
        return m;
    }
    void* p = ::mmap(nullptr, (size_t)size, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) {
        fail_errno(err, "mmap");
        return nullptr;
    }
    m->base_ = p;
    m->mapped_ = (size_t)size;
    m->data_ = static_cast<const uint8_t*>(p);
    m->size_ = size;
    return m;
}

std::shared_ptr<Mapping> Mapping::map(const std::string& path, std::string* err) {
    File f;
    if (!File::open_ro(path, &f, err)) return nullptr;
    uint64_t size = 0;
    if (!f.size(&size, err)) return nullptr;
    return map_fd(f.fd(), size, err);
}

bool path_exists(const std::string& path) {
    struct stat st;
    return ::lstat(path.c_str(), &st) == 0;
}

bool is_directory(const std::string& path) {
    struct stat st;
    return ::stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool make_directory(const std::string& path, std::string* err) {
    if (::mkdir(path.c_str(), 0755) != 0) return fail_errno(err, "cannot create " + path);
    return true;
}

bool rename_path(const std::string& from, const std::string& to, std::string* err) {
    if (::rename(from.c_str(), to.c_str()) != 0) return fail_errno(err, "cannot rename " + from + " to " + to);
    return true;
}

bool remove_file(const std::string& path, std::string* err) {
    if (::unlink(path.c_str()) != 0) return fail_errno(err, "cannot remove " + path);
    return true;
}

bool list_dir(const std::string& path, std::vector<std::string>* names, std::string* err) {
    DIR* d = ::opendir(path.c_str());
    if (!d) return fail_errno(err, "cannot list " + path);
    names->clear();
    while (struct dirent* e = ::readdir(d)) {
        const std::string n = e->d_name;
        if (n != "." && n != "..") names->push_back(n);
    }
    ::closedir(d);
    std::sort(names->begin(), names->end());
    return true;
}

bool remove_flat_dir(const std::string& path, std::string* err) {
    std::vector<std::string> names;
    if (!list_dir(path, &names, err)) return false;
    for (const auto& n : names)
        if (!remove_file(join_path(path, n), err)) return false;
    if (::rmdir(path.c_str()) != 0) return fail_errno(err, "cannot remove " + path);
    return true;
}

bool sync_dir(const std::string& path, SyncCounter* counter, std::string* err) {
    if (counter) counter->dir_syncs.fetch_add(1);
    const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return fail_errno(err, "cannot open " + path);
    const int r = ::fsync(fd);
    const int e = errno;
    ::close(fd);
    if (r != 0) {
        errno = e;
        return fail_errno(err, "fsync " + path);
    }
    return true;
}

bool replace_file(const std::string& path, const std::string& data, SyncCounter* counter, std::string* err) {
    const std::string tmp = path + ".tmp";
    if (path_exists(tmp)) remove_file(tmp, nullptr);
    File f;
    if (!File::create_new(tmp, &f, err)) return false;
    if (!f.append(data.data(), data.size(), err) || !f.sync(false, counter, err)) return false;
    f.close();
    if (!rename_path(tmp, path, err)) return false;
    return sync_dir(parent_dir(path), counter, err);
}

std::string parent_dir(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    if (slash == std::string::npos) return ".";
    if (slash == 0) return "/";
    return path.substr(0, slash);
}

std::string base_name(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

std::string join_path(const std::string& dir, const std::string& name) {
    if (dir.empty()) return name;
    if (dir.back() == '/') return dir + name;
    return dir + "/" + name;
}

}  // namespace caliper_rec
