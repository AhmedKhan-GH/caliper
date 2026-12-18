#pragma once

#include <duckdb.hpp>

#if defined(__APPLE__) || defined(__linux__)
#include <duckdb/common/file_opener.hpp>
#include <duckdb/common/local_file_system.hpp>
#include <duckdb/common/virtual_file_system.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace caliper_host {
inline constexpr const char* kRemoteQueryState = "caliper_remote_query";

#if defined(__APPLE__) || defined(__linux__)
// At the local filesystem boundary DuckDB has resolved views, globs and SQL
// parameters. Its virtual filesystem still handles caching and compression.
class RegularQueryFiles final : public duckdb::LocalFileSystem {
public:
    duckdb::unique_ptr<duckdb::FileHandle> OpenFile(const duckdb::string& path, duckdb::FileOpenFlags flags,
                                                    duckdb::optional_ptr<duckdb::FileOpener> opener) override {
        auto context = duckdb::FileOpener::TryGetClientContext(opener);
        if (!context || !context->registered_state->Get<duckdb::ClientContextState>(kRemoteQueryState))
            return LocalFileSystem::OpenFile(path, flags, opener);

        const auto expanded = ExpandPath(path, opener);
        struct stat info{};
        if (stat(expanded.c_str(), &info) == 0 && !S_ISREG(info.st_mode))
            throw duckdb::IOException("Instrument queries require a regular file.");
        if (flags.Lock() != duckdb::FileLockType::NO_LOCK) {
            // A POSIX record lock belongs to the process and the file, and closing any descriptor
            // of the file drops it. A probe descriptor closed after DuckDB locks the file would
            // thus leave a database file unlocked. A locked open therefore uses the path, as
            // DuckDB does in process, and checks the opened file again. A path that changes to a
            // pipe between the stat and this open can still block the open. That needs a deliberate
            // swap, and the host process contains faults, not a hostile instrument (trust-model.md).
            auto handle = LocalFileSystem::OpenFile(path, flags, opener);
            if (handle && GetFileType(*handle) != duckdb::FileType::FILE_TYPE_REGULAR)
                throw duckdb::IOException("Instrument queries require a regular file.");
            return handle;
        }

        int mode = flags.OpenForWriting() ? (flags.OpenForReading() ? O_RDWR : O_WRONLY) : O_RDONLY;
        if (flags.CreateFileIfNotExists() || flags.OverwriteExistingFile()) mode |= O_CREAT;
        if (flags.CreatePrivateFile() || flags.ExclusiveCreate()) mode |= O_EXCL;
        if (flags.OpenForAppending()) mode |= O_APPEND;
        // A path can change after stat. Open without waiting, then check the
        // descriptor and pass that same file to DuckDB through Darwin's fd device.
        // On Linux, /dev/fd/N opens the file of the descriptor again (proc(5),
        // /proc/pid/fd), with a file status of its own.
        struct Descriptor {
            int fd;
            ~Descriptor() { if (fd >= 0) close(fd); }
        } file{open(expanded.c_str(), mode | O_NONBLOCK | O_CLOEXEC | O_NOCTTY,
                    flags.CreatePrivateFile() ? 0600 : 0666)};
        if (file.fd < 0) {
            const int error = errno;
            if ((flags.ReturnNullIfNotExists() && error == ENOENT) ||
                (flags.ReturnNullIfExists() && error == EEXIST)) return nullptr;
            throw duckdb::IOException("Cannot open instrument file %s: %s", path, strerror(error));
        }
        if (fstat(file.fd, &info) != 0 || !S_ISREG(info.st_mode))
            throw duckdb::IOException("Instrument queries require a regular file.");
        if (flags.OverwriteExistingFile() && ftruncate(file.fd, 0) != 0)
            throw duckdb::IOException("Cannot truncate instrument file %s", path);

        auto access = flags.OpenForReading() ? duckdb::FileFlags::FILE_FLAGS_READ : duckdb::FileOpenFlags{};
        if (flags.OpenForWriting()) access |= duckdb::FileFlags::FILE_FLAGS_WRITE;
        if (flags.DirectIO()) access |= duckdb::FileFlags::FILE_FLAGS_DIRECT_IO;
#ifdef __linux__
        // Darwin shares the append flag of the descriptor. Linux does not.
        if (flags.OpenForAppending()) access |= duckdb::FileFlags::FILE_FLAGS_APPEND;
#endif
        auto handle = LocalFileSystem::OpenFile("/dev/fd/" + std::to_string(file.fd), access, opener);
        handle->path = path;
        handle->flags = flags;
        return handle;
    }
};
#endif

inline void configure_query_files(duckdb::DBConfig& config) {
#if defined(__APPLE__) || defined(__linux__)
    config.file_system = duckdb::make_uniq<duckdb::VirtualFileSystem>(duckdb::make_uniq<RegularQueryFiles>());
#endif
}
} // namespace caliper_host
