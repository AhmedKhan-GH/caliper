#include "pages/recent_projects.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>
#ifdef _WIN32
#include <windows.h>
#include <cwctype>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace caliper_host {

namespace fs = std::filesystem;

namespace {

// The directory remains in place across the atomic file replacement. Its lock
// therefore covers both the read and the write without another file on disk.
class RecentLock {
public:
    explicit RecentLock(const std::string& file, std::string* why, bool* busy) {
        if (busy) *busy = false;
        if (file.empty()) { locked_ = true; return; }
        std::error_code ec;
        const auto dir = fs::absolute(fs::path(file).parent_path(), ec);
        if (!ec) fs::create_directories(dir, ec);
        if (ec) { if (why) *why = ec.message(); return; }
#ifdef _WIN32
        auto name = fs::weakly_canonical(dir, ec).wstring();
        if (ec) { if (why) *why = ec.message(); return; }
        std::uint64_t hash = 14695981039346656037ull;
        for (wchar_t c : name) { hash ^= static_cast<std::uint64_t>(std::towlower(c)); hash *= 1099511628211ull; }
        const auto mutex_name = L"Local\\CaliperRecentProjects-" + std::to_wstring(hash);
        handle_ = CreateMutexW(nullptr, FALSE, mutex_name.c_str());
        if (handle_) {
            const DWORD result = WaitForSingleObject(handle_, busy ? 0 : INFINITE);
            locked_ = result == WAIT_OBJECT_0 || result == WAIT_ABANDONED;
            if (busy && result == WAIT_TIMEOUT) *busy = true;
        }
        if (!locked_ && why) *why = std::system_category().message(static_cast<int>(GetLastError()));
#else
        fd_ = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ >= 0) {
            int result;
            do { result = ::flock(fd_, LOCK_EX | (busy ? LOCK_NB : 0)); } while (result < 0 && errno == EINTR);
            locked_ = result == 0;
            if (busy && result < 0 && (errno == EWOULDBLOCK || errno == EAGAIN)) *busy = true;
        }
        if (!locked_ && why) *why = std::generic_category().message(errno);
#endif
    }
    ~RecentLock() {
#ifdef _WIN32
        if (handle_) { if (locked_) ReleaseMutex(handle_); CloseHandle(handle_); }
#else
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    bool locked() const { return locked_; }
private:
    bool locked_ = false;
#ifdef _WIN32
    HANDLE handle_ = nullptr;
#else
    int fd_ = -1;
#endif
};

void json_string(std::string& out, const std::string& s) {
    out += '"';
    for (const unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    out += b;
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
}

// A reader for the file's one shape, as live/live_shm.h reads the session
// files: the host has no JSON library when the builder is not built. Keys it
// does not know may hold a string, a whole number, true, false or null.
class Reader {
public:
    explicit Reader(const std::string& s) : s_(s) {}

    bool parse(std::vector<RecentProject>* out) {
        ws();
        if (!eat('{')) return false;
        ws();
        if (eat('}')) return end();
        for (;;) {
            std::string key;
            ws();
            if (!str(&key)) return false;
            ws();
            if (!eat(':')) return false;
            ws();
            if (key == "projects") {
                if (!projects(out)) return false;
            } else if (!skip_scalar()) {
                return false;
            }
            ws();
            if (eat(',')) continue;
            if (eat('}')) return end();
            return false;
        }
    }

private:
    bool projects(std::vector<RecentProject>* out) {
        if (!eat('[')) return false;
        ws();
        if (eat(']')) return true;
        for (;;) {
            ws();
            RecentProject p;
            if (!project(&p)) return false;
            if (!p.path.empty()) out->push_back(std::move(p));
            ws();
            if (eat(',')) continue;
            return eat(']');
        }
    }

    bool project(RecentProject* p) {
        if (!eat('{')) return false;
        ws();
        if (eat('}')) return true;
        for (;;) {
            std::string key;
            ws();
            if (!str(&key)) return false;
            ws();
            if (!eat(':')) return false;
            ws();
            if (key == "path") {
                if (!str(&p->path)) return false;
            } else if (key == "opened_unix_ms") {
                if (!num(&p->opened_unix_ms)) return false;
            } else if (!skip_scalar()) {
                return false;
            }
            ws();
            if (eat(',')) continue;
            return eat('}');
        }
    }

    bool skip_scalar() {
        std::string s;
        int64_t n = 0;
        if (peek() == '"') return str(&s);
        if (peek() == '-' || (peek() >= '0' && peek() <= '9')) return num(&n);
        for (const char* word : {"true", "false", "null"}) {
            const size_t len = std::char_traits<char>::length(word);
            if (s_.compare(i_, len, word) == 0) {
                i_ += len;
                return true;
            }
        }
        return false;
    }

    bool end() {
        ws();
        return i_ == s_.size();
    }
    char peek() const { return i_ < s_.size() ? s_[i_] : '\0'; }
    bool eat(char c) {
        if (peek() != c) return false;
        ++i_;
        return true;
    }
    void ws() {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    bool num(int64_t* out) {
        const bool negative = eat('-');
        const size_t start = i_;
        int64_t v = 0;
        while (i_ < s_.size() && s_[i_] >= '0' && s_[i_] <= '9') {
            if (i_ - start >= 18) return false;   // stays inside int64_t
            v = v * 10 + (s_[i_] - '0');
            ++i_;
        }
        *out = negative ? -v : v;
        return i_ > start;
    }
    bool hex4(unsigned* out) {
        if (i_ + 4 > s_.size()) return false;
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = s_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= unsigned(c - '0');
            else if (c >= 'a' && c <= 'f') v |= unsigned(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= unsigned(c - 'A' + 10);
            else return false;
        }
        *out = v;
        return true;
    }
    static void utf8(std::string* out, unsigned cp) {
        if (cp < 0x80) {
            *out += static_cast<char>(cp);
        } else if (cp < 0x800) {
            *out += static_cast<char>(0xC0 | (cp >> 6));
            *out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            *out += static_cast<char>(0xE0 | (cp >> 12));
            *out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            *out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            *out += static_cast<char>(0xF0 | (cp >> 18));
            *out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            *out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            *out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }
    bool str(std::string* out) {
        if (!eat('"')) return false;
        out->clear();
        while (i_ < s_.size()) {
            const char c = s_[i_++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return false;
            if (c != '\\') {
                *out += c;
                continue;
            }
            if (i_ >= s_.size()) return false;
            switch (s_[i_++]) {
                case '"': *out += '"'; break;
                case '\\': *out += '\\'; break;
                case '/': *out += '/'; break;
                case 'b': *out += '\b'; break;
                case 'f': *out += '\f'; break;
                case 'n': *out += '\n'; break;
                case 'r': *out += '\r'; break;
                case 't': *out += '\t'; break;
                case 'u': {
                    unsigned cp = 0;
                    if (!hex4(&cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {   // a surrogate pair
                        unsigned low = 0;
                        if (!eat('\\') || !eat('u') || !hex4(&low) || low < 0xDC00 || low > 0xDFFF) return false;
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (low - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return false;
                    }
                    utf8(out, cp);
                    break;
                }
                default: return false;
            }
        }
        return false;
    }

    const std::string& s_;
    size_t i_ = 0;
};

}  // namespace

std::string project_folder(const std::string& folder) {
    std::error_code ec;
    fs::path p = fs::absolute(fs::path(folder), ec);
    if (ec) p = fs::path(folder);
    p = p.lexically_normal();
    if (!p.has_filename() && p.has_relative_path()) p = p.parent_path();
    return p.string();
}

bool same_project(const std::string& a, const std::string& b) {
    if (a.empty() || b.empty()) return false;
    std::error_code ec;
    if (fs::exists(a, ec) && fs::exists(b, ec)) {
        const bool same = fs::equivalent(a, b, ec);
        if (!ec) return same;
    }
    return project_folder(a) == project_folder(b);
}

bool RecentProjects::load(std::string* why) {
    list_.clear();
    ++revision_;
    if (file_.empty()) return true;
    std::error_code ec;
    if (!fs::exists(file_, ec)) return true;
    std::ifstream in(file_, std::ios::binary);
    if (!in) {
        if (why) *why = "cannot read " + fs::path(file_).filename().string();
        return false;
    }
    std::stringstream text;
    text << in.rdbuf();
    std::vector<RecentProject> read;
    if (!Reader(text.str()).parse(&read)) {
        if (why) *why = fs::path(file_).filename().string() + " is not a recent-projects list";
        return false;
    }
    // Newest first, one entry per folder.
    std::stable_sort(read.begin(), read.end(),
                     [](const RecentProject& x, const RecentProject& y) { return x.opened_unix_ms > y.opened_unix_ms; });
    for (RecentProject& p : read) {
        p.path = project_folder(p.path);
        const bool seen = std::any_of(list_.begin(), list_.end(),
                                      [&](const RecentProject& q) { return q.path == p.path; });
        if (!seen) list_.push_back(std::move(p));
    }
    return true;
}

bool RecentProjects::add(const std::string& folder, int64_t opened_unix_ms, std::string* why, bool* busy) {
    if (folder.empty()) return false;
    RecentLock lock(file_, why, busy);
    if (!lock.locked()) return false;
    if (!file_.empty()) load();
    const std::string path = project_folder(folder);
    const auto existing = std::find_if(list_.begin(), list_.end(),
                                       [&](const RecentProject& p) { return same_project(p.path, path); });
    if (existing != list_.end()) {
        // Another app may record a later open before this write gets the lock.
        if (existing->opened_unix_ms > opened_unix_ms) return true;
        list_.erase(std::remove_if(existing, list_.end(),
                                   [&](const RecentProject& p) { return same_project(p.path, path); }),
                    list_.end());
    }
    const auto position = std::lower_bound(list_.begin(), list_.end(), opened_unix_ms,
        [](const RecentProject& p, int64_t opened) { return p.opened_unix_ms > opened; });
    list_.insert(position, RecentProject{path, opened_unix_ms});
    ++revision_;
    return save(why);
}

bool RecentProjects::remove(const std::string& folder, std::string* why, bool* busy) {
    RecentLock lock(file_, why, busy);
    if (!lock.locked()) return false;
    if (!file_.empty()) load();
    const size_t before = list_.size();
    list_.erase(std::remove_if(list_.begin(), list_.end(),
                               [&](const RecentProject& p) { return p.path == folder || same_project(p.path, folder); }),
                list_.end());
    if (list_.size() == before) return true;
    ++revision_;
    return save(why);
}

bool RecentProjects::save(std::string* why) const {
    if (file_.empty()) return true;
    std::string text = "{\n  \"projects\": [";
    for (size_t i = 0; i < list_.size(); ++i) {
        text += i ? ",\n    {\"path\": " : "\n    {\"path\": ";
        json_string(text, list_[i].path);
        text += ", \"opened_unix_ms\": " + std::to_string(list_[i].opened_unix_ms) + "}";
    }
    text += list_.empty() ? "]\n}\n" : "\n  ]\n}\n";
    // Written beside itself and renamed over, so a reader never sees half a file.
    std::error_code ec;
    fs::create_directories(fs::path(file_).parent_path(), ec);
    const std::string tmp = file_ + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!(out << text) || !out.flush()) {
            if (why) *why = "cannot write " + fs::path(file_).filename().string();
            return false;
        }
    }
    fs::rename(tmp, file_, ec);
    if (ec) {
        if (why) *why = ec.message();
        fs::remove(tmp, ec);
        return false;
    }
    return true;
}

LaunchChoice launch_choice(bool chosen, const std::string& chosen_dir, const std::string& fallback,
                           const std::vector<RecentProject>& recent, const LastDemo& demo,
                           const std::string& demo_root) {
    LaunchChoice c;
    if (chosen) {
        c.workspace = chosen_dir;
        return c;
    }
    c.workspace = fallback;
    const RecentProject* project = recent.empty() ? nullptr : &recent.front();
    if (!demo.id.empty() && (!project || demo.opened_unix_ms > project->opened_unix_ms)) {
        c.workspace = (fs::path(demo_root) / demo.id / "workspace").string();
        c.reopen = true;
        c.demo = demo.id;
        return c;
    }
    if (!project) return c;
    std::error_code ec;
    if (fs::is_directory(project->path, ec)) {
        c.workspace = project->path;
        c.reopen = true;
    } else {
        c.missing = project->path;
    }
    return c;
}

bool check_project_folder(const std::string& name, const std::string& location, std::string* folder,
                          std::string* why) {
    auto fail = [why](std::string reason) {
        if (why) *why = std::move(reason);
        return false;
    };
    if (name.empty()) return fail("The project needs a name.");
    if (name == "." || name == ".." || fs::path(name).has_root_name() ||
        name.find('/') != std::string::npos || name.find('\\') != std::string::npos ||
        name.find('\0') != std::string::npos)
        return fail("The name is one folder name, without / or \\.");
    if (location.empty()) return fail("The project needs a location.");
    std::error_code ec;
    if (!fs::is_directory(location, ec)) return fail("The location is not a folder.");
    const fs::path target = fs::path(project_folder(location)) / name;
    if (fs::exists(fs::symlink_status(target, ec))) return fail("A folder named " + name + " is already there.");
    if (folder) *folder = target.string();
    return true;
}

bool create_project_folder(const std::string& name, const std::string& location, std::string* folder,
                           std::string* why) {
    auto fail = [why](std::string reason) {
        if (why) *why = std::move(reason);
        return false;
    };
    std::string checked;
    if (!check_project_folder(name, location, &checked, why)) return false;
    const fs::path target = checked;
    std::error_code ec;
    if (!fs::create_directory(target, ec) || ec)
        return fail(ec ? ec.message() : std::string("The folder was not made."));
    if (folder) *folder = target.string();
    return true;
}

}  // namespace caliper_host
