// cli_demo.cpp: Demo Manager catalog loader, local install/update/remove engine,
// and `caliper demo` CLI driver.
#include "cli_demo.h"

#include "../app_paths.h"
#include "cli_setup.h"
#include "demos_gen.h"
#include "env_gen.h"
#include "host_cli.h"
#include "host_version.h"
#include "net/json.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#ifdef __APPLE__
#include <crt_externs.h>
#else
extern char** environ;
#endif
#endif

namespace caliper_host {

namespace fs = std::filesystem;

namespace {

constexpr int kGitProbeTimeoutMs = 10000;
constexpr size_t kMaxProbeOutputBytes = 256u * 1024u;

std::string safe_str(const char* s) { return s ? std::string(s) : std::string(); }

std::string trim_copy(const std::string& s) {
    size_t start = 0;
    while (start < s.size() && std::isspace(static_cast<unsigned char>(s[start]))) ++start;
    size_t end = s.size();
    while (end > start && std::isspace(static_cast<unsigned char>(s[end - 1]))) --end;
    return s.substr(start, end - start);
}

std::string lower_copy(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string join_strings(const std::vector<std::string>& items, const char* sep) {
    std::string out;
    for (size_t i = 0; i < items.size(); ++i) {
        if (i > 0) out += sep;
        out += items[i];
    }
    return out;
}

std::string pad_right(const std::string& s, size_t width) {
    return s + std::string(width > s.size() ? width - s.size() : 0, ' ');
}

bool is_safe_demo_id(const std::string& id) {
    if (id.empty() || id[0] == '.') return false;
    for (char c : id) {
        if (c == '/' || c == '\\' || c == '\0' || std::isspace(static_cast<unsigned char>(c))) {
            return false;
        }
    }
    if (id.find("..") != std::string::npos) return false;
    return true;
}

bool is_safe_relative_subpath(const std::string& rel) {
    if (rel.empty()) return false;
    if (rel.find('\0') != std::string::npos) return false;
    const fs::path p(rel);
    if (p.is_absolute()) return false;
    for (const fs::path& part : p) {
        if (part == "..") return false;
    }
    return true;
}

bool is_program(const fs::path& p) {
    std::error_code ec;
    if (!fs::is_regular_file(p, ec)) return false;
#ifdef _WIN32
    return true;
#else
    return ::access(p.c_str(), X_OK) == 0;
#endif
}

std::string find_git_executable() {
#ifdef _WIN32
    const char sep = ';';
    const char* name = "git.exe";
#else
    const char sep = ':';
    const char* name = "git";
#endif
    if (const char* path_env = std::getenv("PATH"); path_env && *path_env) {
        const std::string path(path_env);
        size_t at = 0;
        while (at <= path.size()) {
            size_t end = path.find(sep, at);
            if (end == std::string::npos) end = path.size();
            const std::string dir = path.substr(at, end - at);
            if (!dir.empty()) {
                const fs::path candidate = fs::path(dir) / name;
                if (is_program(candidate)) return candidate.string();
            }
            if (end == path.size()) break;
            at = end + 1;
        }
    }
#ifndef _WIN32
    for (const char* fallback : {"/usr/bin/git", "/opt/homebrew/bin/git", "/usr/local/bin/git"}) {
        if (is_program(fs::path(fallback))) return fallback;
    }
#endif
    return {};
}

bool parse_semver_prefix(const std::string& s, int& maj, int& min, int& pat) {
    size_t i = 0;
    auto read_uint = [&](int& out_val) -> bool {
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        long long v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i] - '0');
            if (v > 100000000) return false;
            ++i;
        }
        out_val = static_cast<int>(v);
        return true;
    };
    if (!read_uint(maj)) return false;
    if (i >= s.size() || s[i] != '.') return false;
    ++i;
    if (!read_uint(min)) return false;
    if (i >= s.size() || s[i] != '.') return false;
    ++i;
    if (!read_uint(pat)) return false;
    return true;
}

bool check_caliper_min(const DemoSpec& demo, const std::string& host_version, std::string* error) {
    if (demo.caliper_min.empty()) return true;
    int req_maj = 0, req_min = 0, req_pat = 0;
    if (!parse_semver_prefix(demo.caliper_min, req_maj, req_min, req_pat)) {
        // Commit pins (for example "d1665162") are not compared as semver.
        return true;
    }
    const std::string actual_ver = host_version.empty() ? std::string(kHostVersionStr) : host_version;
    int host_maj = 0, host_min = 0, host_pat = 0;
    if (!parse_semver_prefix(actual_ver, host_maj, host_min, host_pat)) {
        return true;
    }
    const bool too_old = (host_maj < req_maj) ||
                         (host_maj == req_maj && host_min < req_min) ||
                         (host_maj == req_maj && host_min == req_min && host_pat < req_pat);
    if (too_old) {
        if (error) {
            *error = "demo '" + demo.id + "' requires host compatibility version " + demo.caliper_min +
                     " or newer (this Caliper App has " + actual_ver + ")";
        }
        return false;
    }
    return true;
}

std::vector<std::string> compute_combined_licenses(const DemoSpec& spec) {
    std::vector<std::string> out;
    std::set<std::string> seen;
    auto add = [&](const std::string& lic) {
        const std::string trimmed = trim_copy(lic);
        if (!trimmed.empty() && seen.insert(trimmed).second) {
            out.push_back(trimmed);
        }
    };
    add(spec.license);
    for (const DemoDownloadSpec& d : spec.downloads) {
        add(d.license);
    }
    return out;
}

bool read_file_text(const fs::path& path, std::string* out, std::string* error) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        if (error) *error = "cannot read " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    if (f.bad()) {
        if (error) *error = "failed reading " + path.string();
        return false;
    }
    *out = ss.str();
    return true;
}

bool write_file_atomic(const fs::path& path, const std::string& text, std::string* error) {
    std::error_code ec;
    fs::create_directories(path.parent_path(), ec);
    const fs::path tmp = path.string() + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) {
            if (error) *error = "cannot open " + tmp.string();
            return false;
        }
        f << text;
        f.flush();
        if (!f) {
            if (error) *error = "failed writing " + tmp.string();
            return false;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        std::error_code rm_ec;
        fs::remove(tmp, rm_ec);
        if (error) *error = "cannot rename " + tmp.string() + " to " + path.string() + ": " + ec.message();
        return false;
    }
    return true;
}

std::string shell_single_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') {
            out += "'\\''";
        } else {
            out.push_back(c);
        }
    }
    out.push_back('\'');
    return out;
}

bool parse_json_string_opt(const caliper_net::Json& obj, const char* key, std::string* dst, std::string* error) {
    const caliper_net::Json* v = obj.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_string()) {
        if (error) *error = std::string("field '") + key + "' must be a string";
        return false;
    }
    *dst = v->as_string();
    return true;
}

bool parse_json_string_array_opt(const caliper_net::Json& obj,
                                 const char* key,
                                 std::vector<std::string>* dst,
                                 std::string* error) {
    const caliper_net::Json* v = obj.find(key);
    if (!v || v->is_null()) return true;
    if (!v->is_array()) {
        if (error) *error = std::string("field '") + key + "' must be an array";
        return false;
    }
    for (const caliper_net::Json& item : v->items()) {
        if (!item.is_string()) {
            if (error) *error = std::string("field '") + key + "' items must be strings";
            return false;
        }
        dst->push_back(item.as_string());
    }
    return true;
}

bool parse_demo_runs(const caliper_net::Json& runs, DemoSpec* spec, std::string* error) {
    auto bad = [&] {
        if (error) *error = "invalid launch metadata for demo '" + spec->id + "'";
        return false;
    };
    if (!runs.is_array()) return bad();
    std::set<std::string> ids, instruments;
    for (const auto& item : runs.items()) {
        DemoRunSpec run;
        if (!item.is_object() ||
            !parse_json_string_opt(item, "id", &run.id, error) ||
            !parse_json_string_opt(item, "script", &run.script, error) ||
            !parse_json_string_opt(item, "fork_id", &run.fork_id, error) ||
            !parse_json_string_array_opt(item, "instruments", &run.instruments, error) ||
            !parse_json_string_array_opt(item, "args", &run.args, error)) return bad();
        if (!is_safe_demo_id(run.id) || !ids.insert(run.id).second ||
            !is_safe_relative_subpath(run.script) || run.instruments.empty()) return bad();
        for (const auto& id : run.instruments)
            if (!is_safe_demo_id(id) || !instruments.insert(id).second) return bad();
        for (const auto& field : {std::make_pair("params", &run.params_json),
                                  std::make_pair("fork_params", &run.fork_params_json)}) {
            if (const auto* params = item.find(field.first)) {
                if (!params->is_object()) return bad();
                *field.second = params->dump();
            }
        }
        if (const auto* step = item.find("fork_step"))
            if (!step->get_u64(&run.fork_step) || run.fork_step == 0) return bad();
        if (!run.fork_id.empty() && (!is_safe_demo_id(run.fork_id) || !ids.insert(run.fork_id).second || !run.fork_step))
            return bad();
        if (run.fork_step && run.fork_id.empty()) return bad();
        spec->runs.push_back(std::move(run));
    }
    if (!spec->runs.empty() && (!instruments.count(spec->default_instrument) || !spec->launch_unavailable.empty())) return bad();
    return true;
}

bool parse_catalog_json(const std::string& text,
                        const std::string& source_name,
                        std::vector<DemoSpec>* out,
                        std::string* error) {
    caliper_net::Json root;
    std::string parse_err;
    if (!caliper_net::Json::parse(text.data(), text.size(), &root, &parse_err)) {
        if (error) *error = "invalid demo catalog JSON (" + source_name + "): " + parse_err;
        return false;
    }
    if (!root.is_object()) {
        if (error) *error = "demo catalog (" + source_name + ") must be a JSON object";
        return false;
    }
    const caliper_net::Json* sv = root.find("schema_version");
    std::int64_t schema_version = 0;
    if (!sv || !sv->get_i64(&schema_version) || schema_version != 1) {
        if (error) *error = "demo catalog (" + source_name + ") must have integer schema_version 1";
        return false;
    }
    const caliper_net::Json* demos = root.find("demos");
    if (!demos || !demos->is_array()) {
        if (error) *error = "demo catalog (" + source_name + ") must contain a 'demos' array";
        return false;
    }

    std::vector<DemoSpec> parsed;
    std::set<std::string> seen_ids;
    for (size_t i = 0; i < demos->size(); ++i) {
        const caliper_net::Json& item = demos->at(i);
        if (!item.is_object()) {
            if (error) *error = "demo catalog entry #" + std::to_string(i) + " must be an object";
            return false;
        }
        DemoSpec spec;
        std::string field_err;
        if (!parse_json_string_opt(item, "id", &spec.id, &field_err) ||
            !parse_json_string_opt(item, "example_id", &spec.example_id, &field_err) ||
            !parse_json_string_opt(item, "title", &spec.title, &field_err) ||
            !parse_json_string_opt(item, "kind", &spec.kind, &field_err) ||
            !parse_json_string_opt(item, "summary", &spec.summary, &field_err) ||
            !parse_json_string_opt(item, "bundled_path", &spec.bundled_path, &field_err) ||
            !parse_json_string_opt(item, "repository", &spec.repository, &field_err) ||
            !parse_json_string_opt(item, "commit", &spec.commit, &field_err) ||
            !parse_json_string_opt(item, "caliper_min", &spec.caliper_min, &field_err) ||
            !parse_json_string_opt(item, "python_version", &spec.python_version, &field_err) ||
            !parse_json_string_opt(item, "license", &spec.license, &field_err) ||
            !parse_json_string_opt(item, "default_instrument", &spec.default_instrument, &field_err) ||
            !parse_json_string_opt(item, "launch_unavailable", &spec.launch_unavailable, &field_err) ||
            !parse_json_string_array_opt(item, "install_args", &spec.install_args, &field_err) ||
            !parse_json_string_array_opt(item, "python_features", &spec.python_features, &field_err)) {
            if (error) *error = "demo catalog (" + source_name + "): " + field_err;
            return false;
        }
        if (!is_safe_demo_id(spec.id)) {
            if (error) *error = "demo catalog (" + source_name + ") has invalid demo id '" + spec.id + "'";
            return false;
        }
        if (!seen_ids.insert(spec.id).second) {
            if (error) *error = "demo catalog (" + source_name + ") has duplicate demo id '" + spec.id + "'";
            return false;
        }
        if (spec.title.empty()) {
            if (error) *error = "demo catalog entry '" + spec.id + "' is missing title";
            return false;
        }
        if (spec.kind != "built in" && spec.kind != "external") {
            if (error) {
                *error = "demo catalog entry '" + spec.id + "' has invalid kind '" + spec.kind +
                         "' (expected 'built in' or 'external')";
            }
            return false;
        }
        if (const caliper_net::Json* downloads = item.find("downloads")) {
            if (!downloads->is_array()) {
                if (error) *error = "demo '" + spec.id + "' downloads field must be an array";
                return false;
            }
            for (const caliper_net::Json& dl : downloads->items()) {
                if (!dl.is_object()) {
                    if (error) *error = "demo '" + spec.id + "' download entry must be an object";
                    return false;
                }
                DemoDownloadSpec d;
                if (!parse_json_string_opt(dl, "id", &d.id, &field_err) ||
                    !parse_json_string_opt(dl, "title", &d.title, &field_err) ||
                    !parse_json_string_opt(dl, "kind", &d.kind, &field_err) ||
                    !parse_json_string_opt(dl, "source_repo", &d.source_repo, &field_err) ||
                    !parse_json_string_opt(dl, "size_source", &d.size_source, &field_err) ||
                    !parse_json_string_opt(dl, "license", &d.license, &field_err)) {
                    if (error) *error = "demo '" + spec.id + "' download: " + field_err;
                    return false;
                }
                if (const caliper_net::Json* b = dl.find("approximate_bytes")) {
                    std::uint64_t bytes = 0;
                    if (!b->get_u64(&bytes)) {
                        if (error) *error = "demo '" + spec.id + "' download approximate_bytes must be uint64";
                        return false;
                    }
                    d.approximate_bytes = bytes;
                }
                if (const caliper_net::Json* est = dl.find("estimate")) {
                    if (!est->is_bool()) {
                        if (error) *error = "demo '" + spec.id + "' download estimate must be bool";
                        return false;
                    }
                    d.estimate = est->as_bool();
                }
                if (const caliper_net::Json* g = dl.find("gated")) {
                    if (!g->is_bool()) {
                        if (error) *error = "demo '" + spec.id + "' download gated must be bool";
                        return false;
                    }
                    d.gated = g->as_bool();
                }
                spec.downloads.push_back(std::move(d));
            }
        }
        if (const auto* runs = item.find("runs"))
            if (!parse_demo_runs(*runs, &spec, error)) return false;
        parsed.push_back(std::move(spec));
    }

    *out = std::move(parsed);
    return true;
}

std::vector<DemoSpec> load_builtin_demos() {
    std::vector<DemoSpec> out;
    out.reserve(caliper_demos::kDemosCount);
    for (std::size_t i = 0; i < caliper_demos::kDemosCount; ++i) {
        const caliper_demos::DemoDef& src = caliper_demos::kDemos[i];
        DemoSpec spec;
        spec.id = safe_str(src.id);
        spec.example_id = safe_str(src.example_id);
        spec.title = safe_str(src.title);
        spec.kind = safe_str(src.kind);
        spec.summary = safe_str(src.summary);
        spec.bundled_path = safe_str(src.bundled_path);
        spec.repository = safe_str(src.repository);
        spec.commit = safe_str(src.commit);
        spec.caliper_min = safe_str(src.caliper_min);
        spec.python_version = safe_str(src.python_version);
        spec.license = safe_str(src.license);
        spec.default_instrument = safe_str(src.default_instrument);
        spec.launch_unavailable = safe_str(src.launch_unavailable);
        caliper_net::Json runs;
        const std::string raw_runs = safe_str(src.runs_json);
        if (caliper_net::Json::parse(raw_runs.data(), raw_runs.size(), &runs, nullptr)) parse_demo_runs(runs, &spec, nullptr);
        if (src.install_args) {
            for (std::size_t j = 0; j < src.install_args_count; ++j) {
                if (src.install_args[j]) spec.install_args.emplace_back(src.install_args[j]);
            }
        }
        if (src.python_features) {
            for (std::size_t j = 0; j < src.python_features_count; ++j) {
                if (src.python_features[j]) spec.python_features.emplace_back(src.python_features[j]);
            }
        }
        if (src.downloads) {
            for (std::size_t j = 0; j < src.downloads_count; ++j) {
                const caliper_demos::DemoDownloadDef& dsrc = src.downloads[j];
                DemoDownloadSpec d;
                d.id = safe_str(dsrc.id);
                d.title = safe_str(dsrc.title);
                d.kind = safe_str(dsrc.kind);
                d.source_repo = safe_str(dsrc.source_repo);
                d.approximate_bytes = dsrc.approximate_bytes;
                d.estimate = dsrc.estimate;
                d.size_source = safe_str(dsrc.size_source);
                d.license = safe_str(dsrc.license);
                d.gated = dsrc.gated;
                spec.downloads.push_back(std::move(d));
            }
        }
        out.push_back(std::move(spec));
    }
    return out;
}

struct DemoReceipt {
    bool present = false;
    std::string id;
    std::string installed_commit;
    std::string pinned_commit;
    std::vector<std::string> accepted_licenses;
    bool models_downloaded = false;
    std::string hf_home;
    std::string torch_home;
};

DemoReceipt read_demo_receipt(const fs::path& demo_dir) {
    DemoReceipt r;
    const fs::path p = demo_dir / "demo.json";
    std::string raw;
    if (!read_file_text(p, &raw, nullptr)) return r;
    caliper_net::Json j;
    std::string err;
    if (!caliper_net::Json::parse(raw.data(), raw.size(), &j, &err) || !j.is_object()) return r;
    r.present = true;
    parse_json_string_opt(j, "id", &r.id, nullptr);
    parse_json_string_opt(j, "installed_commit", &r.installed_commit, nullptr);
    parse_json_string_opt(j, "pinned_commit", &r.pinned_commit, nullptr);
    parse_json_string_array_opt(j, "accepted_licenses", &r.accepted_licenses, nullptr);
    if (const caliper_net::Json* md = j.find("models_downloaded"); md && md->is_bool()) {
        r.models_downloaded = md->as_bool();
    }
    parse_json_string_opt(j, "hf_home", &r.hf_home, nullptr);
    parse_json_string_opt(j, "torch_home", &r.torch_home, nullptr);
    return r;
}

bool write_demo_env_and_receipt(const fs::path& demo_dir,
                                const DemoSpec& demo,
                                const std::string& installed_commit,
                                const std::vector<std::string>& accepted_licenses,
                                bool models_downloaded,
                                std::string* error) {
    const fs::path hf_home = demo_dir / "models" / "hf";
    const fs::path torch_home = demo_dir / "models" / "torch";
    const fs::path venv_dir = demo_dir / "venv";
    const fs::path venv_bin = venv_dir / "bin";

    std::ostringstream env_sh;
    env_sh << "#!/bin/sh\n"
           << "# Generated by caliper demo; source this file to activate the demo environment.\n"
           << "export HF_HOME=" << shell_single_quote(hf_home.string()) << "\n"
           << "export TORCH_HOME=" << shell_single_quote(torch_home.string()) << "\n"
           << "export VIRTUAL_ENV=" << shell_single_quote(venv_dir.string()) << "\n"
           << "export PATH=" << shell_single_quote(venv_bin.string()) << ":\"$PATH\"\n";
    if (!write_file_atomic(demo_dir / "env.sh", env_sh.str(), error)) {
        return false;
    }

    using caliper_net::Json;
    Json j = Json::object();
    j.set("id", demo.id);
    j.set("installed_commit", installed_commit);
    j.set("pinned_commit", demo.commit);
    Json lics = Json::array();
    for (const std::string& lic : accepted_licenses) lics.push(lic);
    j.set("accepted_licenses", std::move(lics));
    j.set("models_downloaded", models_downloaded);
    j.set("hf_home", hf_home.string());
    j.set("torch_home", torch_home.string());

    return write_file_atomic(demo_dir / "demo.json", j.dump() + "\n", error);
}

#ifndef _WIN32

struct ScopedFd {
    int fd = -1;
    explicit ScopedFd(int f = -1) : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int next = -1) {
        if (fd >= 0) ::close(fd);
        fd = next;
    }
};

char** current_environ() {
#ifdef __APPLE__
    return *_NSGetEnviron();
#else
    return environ;
#endif
}

bool set_cloexec(int fd) { return fd >= 0 && ::fcntl(fd, F_SETFD, FD_CLOEXEC) == 0; }

bool set_nonblock(int fd) {
    if (fd < 0) return false;
    const int flags = ::fcntl(fd, F_GETFL, 0);
    return flags >= 0 && ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

bool move_above_stdio(ScopedFd& fd) {
    if (fd.fd < 0 || fd.fd >= 3) return true;
    const int duped = ::fcntl(fd.fd, F_DUPFD_CLOEXEC, 3);
    if (duped < 0) return false;
    fd.reset(duped);
    return true;
}

void kill_and_reap(pid_t pid) {
    if (pid <= 0) return;
    ::kill(-pid, SIGKILL);
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
}

bool add_chdir(posix_spawn_file_actions_t* actions, const std::string& dir) {
#if defined(__APPLE__) || (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 29)))
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
    return posix_spawn_file_actions_addchdir_np(actions, dir.c_str()) == 0;
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#else
    (void)actions;
    (void)dir;
    return false;
#endif
}

std::vector<std::string> build_child_env(const std::vector<std::pair<std::string, std::string>>& overrides,
                                         const std::set<std::string>& unset_keys) {
    std::set<std::string> replaced;
    for (const auto& kv : overrides) replaced.insert(kv.first);

    std::vector<std::string> env_storage;
    if (char** raw_env = current_environ()) {
        for (char** e = raw_env; *e; ++e) {
            const std::string entry(*e);
            const size_t eq = entry.find('=');
            const std::string key = eq == std::string::npos ? entry : entry.substr(0, eq);
            if (unset_keys.count(key) > 0 || replaced.count(key) > 0) continue;
            env_storage.push_back(entry);
        }
    }
    for (const auto& kv : overrides) {
        env_storage.push_back(kv.first + "=" + kv.second);
    }
    return env_storage;
}

// Runs a short probe process (such as `git rev-parse HEAD`) with a timeout and captures stdout.
bool run_capture_stdout(const std::vector<std::string>& args,
                        const std::set<std::string>& unset_env,
                        std::string* output) {
    output->clear();
    if (args.empty()) return false;

    std::vector<std::string> copy = args;
    std::vector<char*> argv;
    argv.reserve(copy.size() + 1);
    for (std::string& a : copy) argv.push_back(a.data());
    argv.push_back(nullptr);

    std::vector<std::string> env_storage = build_child_env({}, unset_env);
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& e : env_storage) envp.push_back(e.data());
    envp.push_back(nullptr);

    int pipe_fds[2] = {-1, -1};
    if (::pipe(pipe_fds) != 0) return false;
    ScopedFd read_fd(pipe_fds[0]);
    ScopedFd write_fd(pipe_fds[1]);
    if (!set_cloexec(read_fd.fd) || !set_cloexec(write_fd.fd) ||
        !move_above_stdio(write_fd) || !set_nonblock(read_fd.fd)) {
        return false;
    }

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) return false;
    struct ActionsGuard {
        posix_spawn_file_actions_t* ptr;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(ptr); }
    } actions_guard{&actions};

    if (::posix_spawn_file_actions_adddup2(&actions, write_fd.fd, STDOUT_FILENO) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDERR_FILENO, "/dev/null", O_WRONLY, 0) != 0) {
        return false;
    }

    posix_spawnattr_t attr;
    if (::posix_spawnattr_init(&attr) != 0) return false;
    struct AttrGuard {
        posix_spawnattr_t* ptr;
        ~AttrGuard() { ::posix_spawnattr_destroy(ptr); }
    } attr_guard{&attr};

    short flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    if (::posix_spawnattr_setflags(&attr, flags) != 0 ||
        ::posix_spawnattr_setpgroup(&attr, 0) != 0) {
        return false;
    }

    pid_t pid = 0;
    const int spawn_rc = ::posix_spawn(&pid, argv[0], &actions, &attr, argv.data(), envp.data());
    write_fd.reset();
    if (spawn_rc != 0) return false;

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(kGitProbeTimeoutMs);

    bool eof = false;
    bool failed = false;
    while (!eof) {
        const auto now = Clock::now();
        if (now >= deadline) {
            failed = true;
            break;
        }
        const auto remaining_ms =
            std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int wait_ms = 1;
        if (remaining_ms >= static_cast<long long>(std::numeric_limits<int>::max())) {
            wait_ms = std::numeric_limits<int>::max();
        } else if (remaining_ms > 0) {
            wait_ms = static_cast<int>(remaining_ms);
        }

        struct pollfd pfd{};
        pfd.fd = read_fd.fd;
        pfd.events = POLLIN;
        const int prc = ::poll(&pfd, 1, wait_ms);
        if (prc < 0) {
            if (errno == EINTR) continue;
            failed = true;
            break;
        }
        if (prc == 0) continue;

        if (pfd.revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL)) {
            for (;;) {
                char buf[4096];
                const ssize_t n = ::read(read_fd.fd, buf, sizeof(buf));
                if (n > 0) {
                    const size_t chunk = static_cast<size_t>(n);
                    if (output->size() + chunk > kMaxProbeOutputBytes) {
                        failed = true;
                        break;
                    }
                    output->append(buf, chunk);
                    continue;
                }
                if (n == 0) {
                    eof = true;
                    break;
                }
                if (errno == EINTR) continue;
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                failed = true;
                break;
            }
            if (failed) break;
        }
    }

    read_fd.reset();
    if (failed) {
        kill_and_reap(pid);
        output->clear();
        return false;
    }

    int status = 0;
    bool reaped = false;
    for (;;) {
        const pid_t w = ::waitpid(pid, &status, WNOHANG);
        if (w == pid) {
            reaped = true;
            break;
        }
        if (w < 0) {
            if (errno == EINTR) continue;
            output->clear();
            return false;
        }
        if (Clock::now() >= deadline) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    if (!reaped) {
        kill_and_reap(pid);
        output->clear();
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

bool is_cancelled(const DemoInstallOptions& opts) {
    return opts.cancel && opts.cancel->load();
}

void emit_progress(const DemoInstallOptions& opts, const std::string& msg) {
    if (opts.on_progress && !msg.empty()) opts.on_progress(msg);
}

// Runs a child command with optional working directory and environment overrides,
// streaming output to `out`/`err` (or capturing into `captured_output` when quiet),
// with optional async cancellation and progress-line forwarding from `opts`.
int run_process_ex(const std::vector<std::string>& args,
                   const std::string& cwd,
                   const std::vector<std::pair<std::string, std::string>>& env_overrides,
                   const std::set<std::string>& env_unset,
                   const DemoInstallOptions& opts,
                   std::ostream& out,
                   std::ostream& err,
                   std::string* captured_output = nullptr) {
    if (args.empty()) return 1;
    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return 1;
    }

    const bool quiet = opts.json_output;
    std::vector<std::string> copy = args;
    std::vector<char*> argv;
    argv.reserve(copy.size() + 1);
    for (std::string& a : copy) argv.push_back(a.data());
    argv.push_back(nullptr);

    std::vector<std::string> env_storage = build_child_env(env_overrides, env_unset);
    std::vector<char*> envp;
    envp.reserve(env_storage.size() + 1);
    for (std::string& e : env_storage) envp.push_back(e.data());
    envp.push_back(nullptr);

    int out_fds[2] = {-1, -1};
    int err_fds[2] = {-1, -1};
    if (::pipe(out_fds) != 0) {
        err << "caliper: pipe failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    ScopedFd out_read(out_fds[0]);
    ScopedFd out_write(out_fds[1]);
    if (::pipe(err_fds) != 0) {
        err << "caliper: pipe failed: " << std::strerror(errno) << "\n";
        return 1;
    }
    ScopedFd err_read(err_fds[0]);
    ScopedFd err_write(err_fds[1]);

    if (!set_cloexec(out_read.fd) || !set_cloexec(out_write.fd) ||
        !set_cloexec(err_read.fd) || !set_cloexec(err_write.fd) ||
        !move_above_stdio(out_write) || !move_above_stdio(err_write) ||
        !set_nonblock(out_read.fd) || !set_nonblock(err_read.fd)) {
        err << "caliper: failed to configure pipes for " << args[0] << "\n";
        return 1;
    }

    posix_spawn_file_actions_t actions;
    if (::posix_spawn_file_actions_init(&actions) != 0) {
        err << "caliper: failed to initialize process actions for " << args[0] << "\n";
        return 1;
    }
    struct ActionsGuard {
        posix_spawn_file_actions_t* ptr;
        ~ActionsGuard() { ::posix_spawn_file_actions_destroy(ptr); }
    } actions_guard{&actions};

    if (::posix_spawn_file_actions_adddup2(&actions, out_write.fd, STDOUT_FILENO) != 0 ||
        ::posix_spawn_file_actions_adddup2(&actions, err_write.fd, STDERR_FILENO) != 0 ||
        ::posix_spawn_file_actions_addopen(&actions, STDIN_FILENO, "/dev/null", O_RDONLY, 0) != 0) {
        err << "caliper: failed to attach stdio for " << args[0] << "\n";
        return 1;
    }
    if (!cwd.empty() && !add_chdir(&actions, cwd)) {
        err << "caliper: failed to set working directory " << cwd << "\n";
        return 1;
    }

    posix_spawnattr_t attr;
    if (::posix_spawnattr_init(&attr) != 0) {
        err << "caliper: failed to initialize process attributes for " << args[0] << "\n";
        return 1;
    }
    struct AttrGuard {
        posix_spawnattr_t* ptr;
        ~AttrGuard() { ::posix_spawnattr_destroy(ptr); }
    } attr_guard{&attr};
    short flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
    flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
    if (::posix_spawnattr_setflags(&attr, flags) != 0 ||
        ::posix_spawnattr_setpgroup(&attr, 0) != 0) {
        err << "caliper: failed to configure process group for " << args[0] << "\n";
        return 1;
    }

    pid_t pid = 0;
    const int spawn_rc = ::posix_spawn(&pid, argv[0], &actions, &attr, argv.data(), envp.data());
    out_write.reset();
    err_write.reset();
    if (spawn_rc != 0) {
        err << "caliper: could not run " << args[0] << ": " << std::strerror(spawn_rc) << "\n";
        return 1;
    }
    if (opts.on_child_pid) opts.on_child_pid(static_cast<std::int64_t>(pid));

    std::string out_line, err_line;
    auto feed_progress = [&](std::string& line_buf, const char* data, size_t len) {
        if (!opts.on_progress) return;
        for (size_t i = 0; i < len; ++i) {
            const char c = data[i];
            if (c == '\n' || c == '\r') {
                const std::string line = trim_copy(line_buf);
                if (!line.empty()) opts.on_progress(line);
                line_buf.clear();
            } else if (line_buf.size() < 512) {
                line_buf.push_back(c);
            }
        }
    };

    auto drain_fd = [&](ScopedFd& sfd, std::ostream& dst, std::string& line_buf) {
        char buf[4096];
        for (;;) {
            const ssize_t n = ::read(sfd.fd, buf, sizeof(buf));
            if (n > 0) {
                if (captured_output) captured_output->append(buf, static_cast<size_t>(n));
                feed_progress(line_buf, buf, static_cast<size_t>(n));
                if (!quiet) {
                    dst.write(buf, n);
                    dst.flush();
                }
                continue;
            }
            if (n == 0) {
                if (opts.on_progress && !line_buf.empty()) {
                    const std::string line = trim_copy(line_buf);
                    if (!line.empty()) opts.on_progress(line);
                    line_buf.clear();
                }
                sfd.reset();
                return;
            }
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) return;
            sfd.reset();
            return;
        }
    };

    bool cancelled = is_cancelled(opts);
    while (!cancelled && (out_read.fd >= 0 || err_read.fd >= 0)) {
        struct pollfd pfds[2]{};
        int idx_out = -1;
        int idx_err = -1;
        nfds_t count = 0;
        if (out_read.fd >= 0) {
            idx_out = static_cast<int>(count);
            pfds[count].fd = out_read.fd;
            pfds[count].events = POLLIN;
            ++count;
        }
        if (err_read.fd >= 0) {
            idx_err = static_cast<int>(count);
            pfds[count].fd = err_read.fd;
            pfds[count].events = POLLIN;
            ++count;
        }
        const int prc = ::poll(pfds, count, opts.cancel ? 50 : -1);
        if (prc < 0) {
            if (errno == EINTR) {
                cancelled = is_cancelled(opts);
                continue;
            }
            break;
        }
        if (idx_out >= 0 && (pfds[idx_out].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            drain_fd(out_read, out, out_line);
        }
        if (idx_err >= 0 && (pfds[idx_err].revents & (POLLIN | POLLHUP | POLLERR | POLLNVAL))) {
            drain_fd(err_read, err, err_line);
        }
        cancelled = is_cancelled(opts);
    }

    out_read.reset();
    err_read.reset();

    if (opts.on_child_pid) opts.on_child_pid(0);
    if (cancelled || is_cancelled(opts)) {
        kill_and_reap(pid);
        err << "caliper: cancelled\n";
        return 1;
    }

    int status = 0;
    if (opts.cancel) {
        for (;;) {
            const pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) break;
            if (w < 0) {
                if (errno == EINTR) continue;
                return 1;
            }
            if (is_cancelled(opts)) {
                kill_and_reap(pid);
                err << "caliper: cancelled\n";
                return 1;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    } else {
        while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
    }
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return 1;
}

const std::set<std::string>& git_unset_env() {
    static const std::set<std::string> kUnset = {"GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"};
    return kUnset;
}

std::string git_rev_parse_head(const std::string& git_exe, const fs::path& repo_dir) {
    if (git_exe.empty()) return {};
    std::error_code ec;
    if (!fs::is_directory(repo_dir, ec)) return {};
    std::string raw;
    if (!run_capture_stdout({git_exe, "-C", repo_dir.string(), "rev-parse", "HEAD"}, git_unset_env(), &raw)) {
        return {};
    }
    return trim_copy(raw);
}

#endif  // _WIN32

std::string resolve_runtime_dir_for_demos(const std::string& override_runtime_dir) {
    if (!override_runtime_dir.empty()) return override_runtime_dir;
    return caliper::managed_runtime_dir();
}

std::string find_managed_python_for_runtime(const std::string& override_runtime_dir,
                                            const std::string& runtime_dir) {
    if (runtime_dir.empty()) return {};
    if (!override_runtime_dir.empty()) {
#ifdef _WIN32
        const fs::path py = fs::path(runtime_dir) / "venv" / "Scripts" / "python.exe";
#else
        const fs::path py = fs::path(runtime_dir) / "venv" / "bin" / "python";
#endif
        std::error_code ec;
        return fs::is_regular_file(py, ec) ? py.string() : std::string();
    }
    return caliper::managed_python_executable();
}

std::string find_caliper_source_root(const std::string& exe_dir) {
    const std::string start = exe_dir.empty() ? caliper::executable_dir() : exe_dir;
    if (start.empty()) return {};
    fs::path cur(start);
    for (int depth = 0; depth <= 3 && !cur.empty(); ++depth) {
        const fs::path pyproject = cur / "pyproject.toml";
        std::error_code ec;
        if (fs::is_regular_file(pyproject, ec)) {
            std::string text;
            if (read_file_text(pyproject, &text, nullptr) &&
                text.find("name = \"caliper\"") != std::string::npos) {
                return cur.string();
            }
        }
        const fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return {};
}

std::string build_caliper_package_spec(const std::string& bundled_wheel,
                                       const std::string& exe_dir,
                                       const std::vector<std::string>& python_features) {
    std::string base = bundled_wheel;
    if (base.empty()) {
        base = find_caliper_source_root(exe_dir);
    }
    if (base.empty()) return {};
    if (!python_features.empty()) {
        base += "[" + join_strings(python_features, ",") + "]";
    }
    return base;
}

bool check_or_prompt_licenses(const DemoSpec& demo,
                              const std::vector<std::string>& required_licenses,
                              const DemoInstallOptions& opts,
                              std::ostream& out,
                              std::ostream& err) {
    if (required_licenses.empty() || opts.accept_license) return true;
    const std::string lic_str = join_strings(required_licenses, ", ");
    if (!opts.input_is_tty || !opts.input) {
        err << "caliper: demo '" << demo.id << "' requires license acceptance (" << lic_str
            << "); re-run interactively or pass --accept-license\n";
        return false;
    }
    std::ostream& prompt_out = opts.json_output ? err : out;
    prompt_out << "Accept license (" << lic_str << ") for " << demo.title << "? [y/N]: ";
    prompt_out.flush();
    std::string line;
    if (!std::getline(*opts.input, line)) {
        err << "caliper: license not accepted for demo '" << demo.id << "'\n";
        return false;
    }
    const std::string ans = lower_copy(trim_copy(line));
    if (ans != "y" && ans != "yes") {
        err << "caliper: license not accepted for demo '" << demo.id << "'\n";
        return false;
    }
    return true;
}

#ifndef _WIN32

std::vector<std::pair<std::string, std::string>> build_uv_env(const std::string& runtime_dir,
                                                              const fs::path& demo_dir) {
    std::vector<std::pair<std::string, std::string>> env;
    const char* existing_py_dir = std::getenv("UV_PYTHON_INSTALL_DIR");
    if ((!existing_py_dir || !*existing_py_dir) && !runtime_dir.empty()) {
        env.emplace_back("UV_PYTHON_INSTALL_DIR", (fs::path(runtime_dir) / "python").string());
    }
    env.emplace_back("HF_HOME", (demo_dir / "models" / "hf").string());
    env.emplace_back("TORCH_HOME", (demo_dir / "models" / "torch").string());
    return env;
}

bool all_downloads_eager(const DemoSpec& demo) {
    if (demo.downloads.empty()) return false;
    for (const DemoDownloadSpec& dl : demo.downloads) {
        if (dl.kind != "file" && dl.kind != "huggingface") return false;
    }
    return true;
}

bool download_demo_models(const DemoSpec& demo,
                          const fs::path& demo_dir,
                          const fs::path& demo_python,
                          const std::string& runtime_dir,
                          const DemoInstallOptions& opts,
                          std::ostream& out,
                          std::ostream& err) {
    const fs::path repo_dir = demo_dir / "repo";
    const fs::path models_dir = demo_dir / "models";
    const auto uv_env = build_uv_env(runtime_dir, demo_dir);

    for (const DemoDownloadSpec& dl : demo.downloads) {
        if (is_cancelled(opts)) {
            err << "caliper: cancelled\n";
            return false;
        }
        if (!is_safe_relative_subpath(dl.id)) {
            err << "caliper: invalid download id '" << dl.id << "' in demo '" << demo.id << "'\n";
            return false;
        }
        if (dl.kind == "diffusers" || dl.kind == "torchvision") {
            // Downloaded on first run into HF_HOME / TORCH_HOME under <demo_dir>/models/.
            continue;
        }
        emit_progress(opts, "Downloading " + (dl.title.empty() ? dl.id : dl.title) + "...");
        const fs::path dst = models_dir / dl.id;
        std::error_code ec;
        if (dl.kind == "file") {
            if (!is_safe_relative_subpath(dl.source_repo)) {
                err << "caliper: invalid file download path '" << dl.source_repo << "' in demo '" << demo.id << "'\n";
                return false;
            }
            const fs::path src = repo_dir / dl.source_repo;
            if (!fs::exists(src, ec)) {
                err << "caliper: demo '" << demo.id << "' download file missing: " << src.string() << "\n";
                return false;
            }
            fs::create_directories(dst.parent_path(), ec);
            if (ec) {
                err << "caliper: could not create model directory " << dst.parent_path().string()
                    << ": " << ec.message() << "\n";
                return false;
            }
            if (fs::is_directory(src, ec)) {
                fs::remove_all(dst, ec);
                ec.clear();
                fs::copy(src, dst, fs::copy_options::recursive | fs::copy_options::overwrite_existing, ec);
            } else {
                fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
            }
            if (ec) {
                err << "caliper: could not copy model file " << src.string() << " to " << dst.string()
                    << ": " << ec.message() << "\n";
                return false;
            }
        } else if (dl.kind == "huggingface") {
            fs::create_directories(dst, ec);
            if (ec) {
                err << "caliper: could not create model directory " << dst.string() << ": " << ec.message() << "\n";
                return false;
            }
            static const char kHfCode[] =
                "from huggingface_hub import snapshot_download; import sys; "
                "snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])";
            std::string captured;
            const int rc = run_process_ex(
                {demo_python.string(), "-c", kHfCode, dl.source_repo, dst.string()},
                repo_dir.string(),
                uv_env,
                {},
                opts,
                out,
                err,
                &captured);
            if (rc != 0) {
                if (is_cancelled(opts)) return false;
                if (opts.json_output && !captured.empty()) err << captured;
                err << "caliper: failed to download Hugging Face repo '" << dl.source_repo
                    << "' for demo '" << demo.id << "'\n";
                return false;
            }
        } else {
            err << "caliper: unsupported download kind '" << dl.kind << "' in demo '" << demo.id << "'\n";
            return false;
        }
    }
    return true;
}

bool install_demo_packages(const DemoSpec& demo,
                           const fs::path& demo_dir,
                           const fs::path& demo_python,
                           const std::string& runtime_dir,
                           const std::string& uv_exe,
                           const std::string& bundled_wheel,
                           const DemoInstallOptions& opts,
                           std::ostream& out,
                           std::ostream& err) {
    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return false;
    }
    // uv does not compile bytecode by default; pip does. The app starts its agents with
    // PYTHONDONTWRITEBYTECODE, so without this option they import these packages from source at every start.
    const std::vector<std::string> pip_prefix = {uv_exe, "pip", "install", "--python", demo_python.string(),
                                                 "--compile-bytecode"};
    std::vector<std::string> pip_argv = pip_prefix;
    const std::string caliper_spec = build_caliper_package_spec(bundled_wheel, opts.exe_dir, demo.python_features);
    if (!caliper_spec.empty()) {
        pip_argv.push_back(caliper_spec);
    }
    for (const std::string& arg : demo.install_args) {
        pip_argv.push_back(arg);
    }
    if (pip_argv.size() == pip_prefix.size()) {
        // Nothing to install.
        return true;
    }
    emit_progress(opts, "Installing packages for " + demo.title + "...");
    const auto uv_env = build_uv_env(runtime_dir, demo_dir);
    std::string captured;
    const int rc = run_process_ex(
        pip_argv,
        (demo_dir / "repo").string(),
        uv_env,
        {},
        opts,
        out,
        err,
        &captured);
    if (rc != 0) {
        if (is_cancelled(opts)) return false;
        if (opts.json_output && !captured.empty()) err << captured;
        err << "caliper: uv pip install failed for demo '" << demo.id << "' with exit status " << rc << "\n";
        return false;
    }
    return true;
}

bool update_single_demo(const DemoStatus& st,
                        const std::string& runtime_dir,
                        const std::string& git_exe,
                        const std::string& uv_exe,
                        const std::string& managed_python,
                        const std::string& bundled_wheel,
                        const DemoInstallOptions& opts,
                        std::ostream& out,
                        std::ostream& err,
                        caliper_net::Json* json_item_out) {
    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return false;
    }
    const DemoSpec& demo = st.spec;
    std::string ver_err;
    if (!check_caliper_min(demo, opts.host_version, &ver_err)) {
        err << "caliper: " << ver_err << "\n";
        return false;
    }
    if (demo.repository.empty() || demo.commit.empty()) {
        err << "caliper: demo '" << demo.id << "' is missing repository or commit pin\n";
        return false;
    }

    const fs::path demo_dir(st.demo_dir);
    const fs::path repo_dir = demo_dir / "repo";
    const fs::path venv_dir = demo_dir / "venv";
    const fs::path demo_python = venv_dir / "bin" / "python";

    const DemoReceipt prev = read_demo_receipt(demo_dir);
    const std::vector<std::string> combined_licenses = compute_combined_licenses(demo);
    std::set<std::string> prev_lics(prev.accepted_licenses.begin(), prev.accepted_licenses.end());
    std::vector<std::string> unaccepted;
    for (const std::string& lic : combined_licenses) {
        if (prev_lics.count(lic) == 0) unaccepted.push_back(lic);
    }
    if (!check_or_prompt_licenses(demo, unaccepted, opts, out, err)) {
        return false;
    }

    std::error_code ec;
    fs::create_directories(demo_dir / "models" / "hf", ec);
    fs::create_directories(demo_dir / "models" / "torch", ec);
    if (ec) {
        err << "caliper: cannot prepare demo folders in " << demo_dir.string() << ": " << ec.message() << "\n";
        return false;
    }

    std::string captured;
    if (!fs::is_directory(repo_dir, ec)) {
        emit_progress(opts, "Cloning " + demo.title + " repository...");
        const int clone_rc = run_process_ex(
            {git_exe, "clone", "--no-checkout", demo.repository, repo_dir.string()},
            "",
            {},
            git_unset_env(),
            opts,
            out,
            err,
            &captured);
        if (clone_rc != 0) {
            if (is_cancelled(opts)) return false;
            if (opts.json_output && !captured.empty()) err << captured;
            err << "caliper: git clone failed for demo '" << demo.id << "'\n";
            return false;
        }
    } else {
        emit_progress(opts, "Fetching " + demo.title + " updates...");
        captured.clear();
        const int fetch_rc = run_process_ex(
            {git_exe, "-C", repo_dir.string(), "fetch", demo.repository},
            "",
            {},
            git_unset_env(),
            opts,
            out,
            err,
            &captured);
        if (fetch_rc != 0) {
            if (is_cancelled(opts)) return false;
            // Try fetching the specific commit directly before giving up.
            captured.clear();
            const int fetch_commit_rc = run_process_ex(
                {git_exe, "-C", repo_dir.string(), "fetch", demo.repository, demo.commit},
                "",
                {},
                git_unset_env(),
                opts,
                out,
                err,
                &captured);
            if (fetch_commit_rc != 0) {
                if (is_cancelled(opts)) return false;
                if (opts.json_output && !captured.empty()) err << captured;
                err << "caliper: git fetch failed for demo '" << demo.id << "'\n";
                return false;
            }
        }
    }

    emit_progress(opts, "Checking out pinned commit...");
    captured.clear();
    int co_rc = run_process_ex(
        {git_exe, "-C", repo_dir.string(), "checkout", "--detach", demo.commit},
        "",
        {},
        git_unset_env(),
        opts,
        out,
        err,
        &captured);
    if (co_rc != 0) {
        if (is_cancelled(opts)) return false;
        captured.clear();
        const int fetch_commit_rc = run_process_ex(
            {git_exe, "-C", repo_dir.string(), "fetch", demo.repository, demo.commit},
            "",
            {},
            git_unset_env(),
            opts,
            out,
            err,
            &captured);
        if (fetch_commit_rc == 0) {
            captured.clear();
            co_rc = run_process_ex(
                {git_exe, "-C", repo_dir.string(), "checkout", "--detach", demo.commit},
                "",
                {},
                git_unset_env(),
                opts,
                out,
                err,
                &captured);
        }
    }
    if (co_rc != 0) {
        if (is_cancelled(opts)) return false;
        if (opts.json_output && !captured.empty()) err << captured;
        err << "caliper: failed to check out pinned commit " << demo.commit << " for demo '" << demo.id << "'\n";
        return false;
    }

    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return false;
    }
    const std::string actual_commit = git_rev_parse_head(git_exe, repo_dir);
    if (actual_commit != demo.commit) {
        err << "caliper: commit pin mismatch for demo '" << demo.id << "': expected " << demo.commit
            << ", got " << (actual_commit.empty() ? "<unknown>" : actual_commit) << "\n";
        return false;
    }

    // A checkout at the same pin leaves deleted worktree files absent.
    // Restore only those files, without overwriting edits to existing files.
    std::string deleted;
    if (!run_capture_stdout({git_exe, "-C", repo_dir.string(), "ls-files", "--deleted", "-z"}, git_unset_env(), &deleted)) {
        err << "caliper: cannot inspect missing demo files\n";
        return false;
    }
    std::vector<std::string> missing;
    for (std::size_t begin = 0, end; (end = deleted.find('\0', begin)) != std::string::npos; begin = end + 1)
        missing.push_back(deleted.substr(begin, end - begin));
    for (std::size_t begin = 0; begin < missing.size(); begin += 128) {
        std::vector<std::string> args = {git_exe, "--literal-pathspecs", "-C", repo_dir.string(),
                                         "restore", "--source", demo.commit, "--worktree", "--"};
        args.insert(args.end(), missing.begin() + begin, missing.begin() + std::min(begin + 128, missing.size()));
        if (run_process_ex(args, "", {}, git_unset_env(), opts, out, err, nullptr) != 0) {
            err << "caliper: cannot restore missing demo files\n";
            return false;
        }
    }

    if (!fs::is_regular_file(demo_python, ec)) {
        emit_progress(opts, "Creating Python environment...");
        const std::string requested_py = demo.python_version.empty() ? std::string("3.12") : demo.python_version;
        const std::string py_arg =
            (!managed_python.empty() && requested_py == "3.12") ? managed_python : requested_py;
        captured.clear();
        const int venv_rc = run_process_ex(
            {uv_exe, "venv", "--python", py_arg, venv_dir.string()},
            "",
            build_uv_env(runtime_dir, demo_dir),
            {},
            opts,
            out,
            err,
            &captured);
        if (venv_rc != 0 || !fs::is_regular_file(demo_python, ec)) {
            if (is_cancelled(opts)) return false;
            if (opts.json_output && !captured.empty()) err << captured;
            err << "caliper: uv venv failed for demo '" << demo.id << "'\n";
            return false;
        }
    }

    if (!install_demo_packages(demo, demo_dir, demo_python, runtime_dir, uv_exe, bundled_wheel, opts, out, err)) {
        return false;
    }

    const bool should_download_models = !opts.no_models && !demo.downloads.empty();
    if (should_download_models) {
        if (!download_demo_models(demo, demo_dir, demo_python, runtime_dir, opts, out, err)) {
            return false;
        }
    }
    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return false;
    }
    const bool models_downloaded =
        (!opts.no_models && all_downloads_eager(demo)) ? true : prev.models_downloaded;

    std::string write_err;
    if (!write_demo_env_and_receipt(demo_dir, demo, actual_commit, combined_licenses, models_downloaded, &write_err)) {
        err << "caliper: " << write_err << "\n";
        return false;
    }

    if (json_item_out) {
        using caliper_net::Json;
        Json item = Json::object();
        item.set("id", demo.id);
        item.set("status", "installed");
        item.set("installed_commit", actual_commit);
        item.set("pinned_commit", demo.commit);
        item.set("demo_dir", demo_dir.string());
        item.set("models_downloaded", models_downloaded);
        item.set("hf_home", (demo_dir / "models" / "hf").string());
        item.set("torch_home", (demo_dir / "models" / "torch").string());
        *json_item_out = std::move(item);
    } else if (!opts.json_output) {
        out << "updated demo " << demo.id << " to " << actual_commit << " in " << demo_dir.string() << "\n";
    }
    return true;
}

#endif  // _WIN32

caliper_net::Json demo_status_to_json(const DemoStatus& st) {
    using caliper_net::Json;
    Json item = Json::object();
    item.set("id", st.spec.id);
    item.set("example_id", st.spec.example_id);
    item.set("title", st.spec.title);
    item.set("kind", st.spec.kind);
    item.set("status", demo_status_word(st.status));
    item.set("summary", st.spec.summary);
    item.set("bundled_path", st.spec.bundled_path);
    item.set("repository", st.spec.repository);
    item.set("pinned_commit", st.spec.commit);
    item.set("installed_commit", st.installed_commit);
    item.set("caliper_min", st.spec.caliper_min);
    item.set("python_version", st.spec.python_version);
    item.set("license", st.spec.license);
    Json lics = Json::array();
    for (const std::string& lic : st.combined_licenses) lics.push(lic);
    item.set("licenses", std::move(lics));
    item.set("download_bytes", st.total_download_bytes);
    item.set("size_estimate", st.any_size_estimate);
    item.set("size", format_demo_size(st.total_download_bytes, st.any_size_estimate));
    Json feats = Json::array();
    for (const std::string& f : st.spec.python_features) feats.push(f);
    item.set("python_features", std::move(feats));
    item.set("features_installed", st.features_installed);
    item.set("demo_dir", st.demo_dir);
    item.set("models_downloaded", st.models_downloaded);
    Json dls = Json::array();
    for (const DemoDownloadSpec& dl : st.spec.downloads) {
        Json dj = Json::object();
        dj.set("id", dl.id);
        dj.set("title", dl.title);
        dj.set("kind", dl.kind);
        dj.set("source_repo", dl.source_repo);
        dj.set("approximate_bytes", dl.approximate_bytes);
        dj.set("estimate", dl.estimate);
        dj.set("size_source", dl.size_source);
        dj.set("license", dl.license);
        dj.set("gated", dl.gated);
        dls.push(std::move(dj));
    }
    item.set("downloads", std::move(dls));
    return item;
}

}  // namespace

const char* demo_status_word(DemoInstallStatus status) {
    switch (status) {
        case DemoInstallStatus::BuiltIn: return "built in";
        case DemoInstallStatus::NotInstalled: return "not installed";
        case DemoInstallStatus::Installed: return "installed";
        case DemoInstallStatus::UpdateAvailable: return "update available";
    }
    return "not installed";
}

bool load_demo_catalog(std::vector<DemoSpec>* out,
                       std::string* source_out,
                       std::string* error,
                       const std::string& override_catalog_path,
                       const std::string& override_resources_dir) {
    if (!out) return false;
    out->clear();

    if (!override_catalog_path.empty()) {
        std::string raw;
        if (!read_file_text(fs::path(override_catalog_path), &raw, error)) return false;
        if (!parse_catalog_json(raw, override_catalog_path, out, error)) return false;
        if (source_out) *source_out = override_catalog_path;
        return true;
    }

    if (const char* env_path = std::getenv(caliper_env::kDemoCatalog); env_path && *env_path) {
        const std::string path_str(env_path);
        std::string raw;
        if (!read_file_text(fs::path(path_str), &raw, error)) return false;
        if (!parse_catalog_json(raw, path_str, out, error)) return false;
        if (source_out) *source_out = path_str;
        return true;
    }

    const std::string res_dir =
        override_resources_dir.empty() ? caliper::bundle_resources_dir() : override_resources_dir;
    if (!res_dir.empty()) {
        const fs::path bundled_json = fs::path(res_dir) / "demos.json";
        std::error_code ec;
        if (fs::is_regular_file(bundled_json, ec)) {
            std::string raw;
            if (!read_file_text(bundled_json, &raw, error)) return false;
            if (!parse_catalog_json(raw, bundled_json.string(), out, error)) return false;
            if (source_out) *source_out = bundled_json.string();
            return true;
        }
    }

    *out = load_builtin_demos();
    if (source_out) *source_out = "built-in";
    return true;
}

const DemoSpec* find_demo_by_id(const std::vector<DemoSpec>& catalog,
                                const std::string& id_or_example_id) {
    for (const DemoSpec& spec : catalog) {
        if (spec.id == id_or_example_id) return &spec;
    }
    for (const DemoSpec& spec : catalog) {
        if (!spec.example_id.empty() && spec.example_id == id_or_example_id) return &spec;
    }
    for (const DemoSpec& spec : catalog) {
        if (!spec.id.empty() && ("ai.caliperapp." + spec.id) == id_or_example_id) return &spec;
    }
    return nullptr;
}

std::string format_demo_size(std::uint64_t bytes, bool estimate) {
    if (bytes == 0) return "0 B";
    const std::string prefix = estimate ? "~" : "";
    if (bytes < 1000ULL) {
        return prefix + std::to_string(bytes) + " B";
    }
    static const char* const kUnits[] = {"KB", "MB", "GB", "TB"};
    double value = static_cast<double>(bytes) / 1000.0;
    size_t unit = 0;
    while (unit + 1 < 4 && value >= 999.95) {
        value /= 1000.0;
        ++unit;
    }
    char buf[64];
    if (value >= 99.95) {
        const long long rounded = static_cast<long long>(std::llround(value));
        std::snprintf(buf, sizeof(buf), "%lld %s", rounded, kUnits[unit]);
    } else {
        const long long tenths = static_cast<long long>(std::llround(value * 10.0));
        if (tenths % 10 == 0) {
            std::snprintf(buf, sizeof(buf), "%lld %s", tenths / 10, kUnits[unit]);
        } else {
            std::snprintf(buf, sizeof(buf), "%lld.%lld %s", tenths / 10, tenths % 10, kUnits[unit]);
        }
    }
    return prefix + std::string(buf);
}

DemoCatalogState probe_demos(const std::string& override_runtime_dir,
                             const std::string& override_catalog_path,
                             const SetupEnvironmentState* probed_setup,
                             std::string* error) {
    DemoCatalogState state;
    std::vector<DemoSpec> catalog;
    if (!load_demo_catalog(&catalog, &state.catalog_source, error, override_catalog_path)) {
        return state;
    }

    state.runtime_dir = resolve_runtime_dir_for_demos(override_runtime_dir);
    if (!state.runtime_dir.empty()) {
        state.demos_dir = (fs::path(state.runtime_dir) / "demos").string();
    }

    SetupEnvironmentState local_setup;
    const SetupEnvironmentState* setup = probed_setup;
    if (!setup) {
        local_setup = probe_setup_environment(override_runtime_dir);
        setup = &local_setup;
    }

    const std::string git_exe = find_git_executable();

    for (const DemoSpec& spec : catalog) {
        DemoStatus st;
        st.spec = spec;
        st.combined_licenses = compute_combined_licenses(spec);
        for (const DemoDownloadSpec& dl : spec.downloads) {
            st.total_download_bytes += dl.approximate_bytes;
            if (dl.estimate) st.any_size_estimate = true;
        }

        bool all_feats = true;
        for (const std::string& feat_id : spec.python_features) {
            bool found = false;
            for (const SetupFeatureStatus& sf : setup->features) {
                if (sf.id == feat_id && sf.installed) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                all_feats = false;
                break;
            }
        }
        st.features_installed = all_feats;

        if (spec.kind == "built in") {
            st.status = DemoInstallStatus::BuiltIn;
        } else if (state.demos_dir.empty()) {
            st.status = DemoInstallStatus::NotInstalled;
        } else {
            const fs::path demo_dir = fs::path(state.demos_dir) / spec.id;
            st.demo_dir = demo_dir.string();
            std::error_code ec;
            if (!fs::exists(demo_dir, ec)) {
                st.status = DemoInstallStatus::NotInstalled;
            } else {
                const DemoReceipt receipt = read_demo_receipt(demo_dir);
                st.models_downloaded = receipt.models_downloaded;
#ifndef _WIN32
                const fs::path repo_dir = demo_dir / "repo";
                const fs::path venv_py = demo_dir / "venv" / "bin" / "python";
                if (fs::is_directory(repo_dir, ec)) {
                    st.installed_commit = git_rev_parse_head(git_exe, repo_dir);
                }
                const bool has_venv = fs::is_regular_file(venv_py, ec);
                if (fs::is_directory(repo_dir, ec) && !spec.commit.empty() &&
                    receipt.present && receipt.installed_commit == spec.commit &&
                    st.installed_commit == spec.commit && has_venv) {
                    st.status = DemoInstallStatus::Installed;
                } else {
                    st.status = DemoInstallStatus::UpdateAvailable;
                }
#else
                (void)git_exe;
                st.status = DemoInstallStatus::UpdateAvailable;
#endif
            }
        }
        state.demos.push_back(std::move(st));
    }
    return state;
}

int install_demo(const std::string& id_or_example_id,
                 const DemoInstallOptions& opts,
                 std::ostream& out,
                 std::ostream& err) {
#ifdef _WIN32
    (void)id_or_example_id;
    (void)opts;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper demo") << "\n";
    return 1;
#else
    std::vector<DemoSpec> catalog;
    std::string cat_err;
    if (!load_demo_catalog(&catalog, nullptr, &cat_err, opts.override_catalog_path)) {
        err << "caliper: " << cat_err << "\n";
        return 1;
    }

    const DemoSpec* demo_ptr = find_demo_by_id(catalog, id_or_example_id);
    if (!demo_ptr) {
        err << "caliper: unknown demo: " << id_or_example_id << "\n";
        return 1;
    }
    const DemoSpec& demo = *demo_ptr;

    if (demo.kind == "built in") {
        err << "caliper: demo '" << demo.id
            << "' is built into Caliper App; run 'caliper setup examples' for its Python dependencies\n";
        return 1;
    }

    std::string ver_err;
    if (!check_caliper_min(demo, opts.host_version, &ver_err)) {
        err << "caliper: " << ver_err << "\n";
        return 1;
    }

    if (demo.repository.empty() || demo.commit.empty()) {
        err << "caliper: demo '" << demo.id << "' is missing repository or commit pin\n";
        return 1;
    }

    const std::string runtime_dir = resolve_runtime_dir_for_demos(opts.override_runtime_dir);
    if (runtime_dir.empty()) {
        err << "caliper: runtime folder is unknown (set " << caliper_env::kDataDir << ")\n";
        return 1;
    }

    const fs::path runtime_path(runtime_dir);
    const fs::path demos_root = runtime_path / "demos";
    const fs::path demo_dir = demos_root / demo.id;
    std::error_code ec;
    if (fs::exists(demo_dir, ec) || fs::is_symlink(demo_dir, ec)) {
        err << "caliper: demo '" << demo.id << "' already exists in " << demo_dir.string()
            << "; run 'caliper demo update " << demo.id << "' or 'caliper demo remove " << demo.id << "'\n";
        return 1;
    }

    const std::vector<std::string> combined_licenses = compute_combined_licenses(demo);
    if (!check_or_prompt_licenses(demo, combined_licenses, opts, out, err)) {
        return 1;
    }

    const std::string git_exe = find_git_executable();
    if (git_exe.empty()) {
        err << "caliper: git was not found on PATH\n";
        return 1;
    }
    const std::string uv_exe = find_setup_uv(runtime_dir, std::getenv("PATH"));
    if (uv_exe.empty()) {
        err << "caliper: uv was not found in the runtime folder or on PATH\n";
        return 1;
    }
    const std::string managed_python = find_managed_python_for_runtime(opts.override_runtime_dir, runtime_dir);
    const std::string bundled_wheel = find_bundled_wheel(caliper::bundle_resources_dir(), runtime_dir);

    const bool created_runtime_root = !fs::exists(runtime_path, ec);
    struct FreshInstallCleanup {
        fs::path demo_dir;
        fs::path demos_root;
        fs::path runtime_path;
        bool created_runtime_root = false;
        bool armed = true;
        ~FreshInstallCleanup() {
            if (!armed) return;
            std::error_code rm_ec;
            fs::remove_all(demo_dir, rm_ec);
            rm_ec.clear();
            if (fs::is_directory(demos_root, rm_ec) && fs::is_empty(demos_root, rm_ec)) {
                fs::remove(demos_root, rm_ec);
            }
            rm_ec.clear();
            if (created_runtime_root && fs::is_directory(runtime_path, rm_ec) && fs::is_empty(runtime_path, rm_ec)) {
                fs::remove(runtime_path, rm_ec);
            }
        }
    } cleanup{demo_dir, demos_root, runtime_path, created_runtime_root, true};

    fs::create_directories(demo_dir / "models" / "hf", ec);
    if (!ec) fs::create_directories(demo_dir / "models" / "torch", ec);
    if (ec) {
        err << "caliper: could not create " << demo_dir.string() << ": " << ec.message() << "\n";
        return 1;
    }

    const fs::path repo_dir = demo_dir / "repo";
    emit_progress(opts, "Cloning " + demo.title + " repository...");
    std::string captured;
    const int clone_rc = run_process_ex(
        {git_exe, "clone", "--no-checkout", demo.repository, repo_dir.string()},
        "",
        {},
        git_unset_env(),
        opts,
        out,
        err,
        &captured);
    if (clone_rc != 0) {
        if (is_cancelled(opts)) return 1;
        if (opts.json_output && !captured.empty()) err << captured;
        err << "caliper: git clone failed for demo '" << demo.id << "'\n";
        return 1;
    }

    emit_progress(opts, "Checking out pinned commit...");
    captured.clear();
    int co_rc = run_process_ex(
        {git_exe, "-C", repo_dir.string(), "checkout", "--detach", demo.commit},
        "",
        {},
        git_unset_env(),
        opts,
        out,
        err,
        &captured);
    if (co_rc != 0) {
        if (is_cancelled(opts)) return 1;
        captured.clear();
        const int fetch_rc = run_process_ex(
            {git_exe, "-C", repo_dir.string(), "fetch", "origin", demo.commit},
            "",
            {},
            git_unset_env(),
            opts,
            out,
            err,
            &captured);
        if (fetch_rc == 0) {
            captured.clear();
            co_rc = run_process_ex(
                {git_exe, "-C", repo_dir.string(), "checkout", "--detach", demo.commit},
                "",
                {},
                git_unset_env(),
                opts,
                out,
                err,
                &captured);
        }
    }
    if (co_rc != 0) {
        if (is_cancelled(opts)) return 1;
        if (opts.json_output && !captured.empty()) err << captured;
        err << "caliper: commit pin mismatch for demo '" << demo.id << "': could not check out " << demo.commit << "\n";
        return 1;
    }

    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return 1;
    }
    const std::string actual_commit = git_rev_parse_head(git_exe, repo_dir);
    if (actual_commit != demo.commit) {
        err << "caliper: commit pin mismatch for demo '" << demo.id << "': expected " << demo.commit
            << ", got " << (actual_commit.empty() ? "<unknown>" : actual_commit) << "\n";
        return 1;
    }

    const fs::path venv_dir = demo_dir / "venv";
    const fs::path demo_python = venv_dir / "bin" / "python";
    const std::string requested_py = demo.python_version.empty() ? std::string("3.12") : demo.python_version;
    const std::string py_arg =
        (!managed_python.empty() && requested_py == "3.12") ? managed_python : requested_py;

    emit_progress(opts, "Creating Python environment...");
    captured.clear();
    const int venv_rc = run_process_ex(
        {uv_exe, "venv", "--python", py_arg, venv_dir.string()},
        "",
        build_uv_env(runtime_dir, demo_dir),
        {},
        opts,
        out,
        err,
        &captured);
    if (venv_rc != 0 || !fs::is_regular_file(demo_python, ec)) {
        if (is_cancelled(opts)) return 1;
        if (opts.json_output && !captured.empty()) err << captured;
        err << "caliper: uv venv failed for demo '" << demo.id << "'\n";
        return 1;
    }

    if (!install_demo_packages(demo, demo_dir, demo_python, runtime_dir, uv_exe, bundled_wheel, opts, out, err)) {
        return 1;
    }

    const bool run_downloads = !opts.no_models && !demo.downloads.empty();
    if (run_downloads) {
        if (!download_demo_models(demo, demo_dir, demo_python, runtime_dir, opts, out, err)) {
            return 1;
        }
    }
    if (is_cancelled(opts)) {
        err << "caliper: cancelled\n";
        return 1;
    }
    const bool models_downloaded = !opts.no_models && all_downloads_eager(demo);

    std::string write_err;
    if (!write_demo_env_and_receipt(demo_dir, demo, actual_commit, combined_licenses, models_downloaded, &write_err)) {
        err << "caliper: " << write_err << "\n";
        return 1;
    }

    cleanup.armed = false;

    if (opts.json_output) {
        using caliper_net::Json;
        Json j = Json::object();
        j.set("action", "install");
        j.set("id", demo.id);
        j.set("status", "installed");
        j.set("installed_commit", actual_commit);
        j.set("pinned_commit", demo.commit);
        j.set("demo_dir", demo_dir.string());
        j.set("models_downloaded", models_downloaded);
        j.set("hf_home", (demo_dir / "models" / "hf").string());
        j.set("torch_home", (demo_dir / "models" / "torch").string());
        out << j.dump() << "\n";
    } else {
        out << "installed demo " << demo.id << " at " << actual_commit << " in " << demo_dir.string() << "\n";
    }
    return 0;
#endif
}

int update_demos(const std::string& optional_id_or_example_id,
                 const DemoInstallOptions& opts,
                 std::ostream& out,
                 std::ostream& err) {
#ifdef _WIN32
    (void)optional_id_or_example_id;
    (void)opts;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper demo") << "\n";
    return 1;
#else
    std::string probe_err;
    const SetupEnvironmentState empty_setup;
    const DemoCatalogState catalog_state =
        probe_demos(opts.override_runtime_dir, opts.override_catalog_path, &empty_setup, &probe_err);
    if (!probe_err.empty()) {
        err << "caliper: " << probe_err << "\n";
        return 1;
    }

    const std::string runtime_dir = catalog_state.runtime_dir;
    if (runtime_dir.empty()) {
        err << "caliper: runtime folder is unknown (set " << caliper_env::kDataDir << ")\n";
        return 1;
    }

    const std::string git_exe = find_git_executable();
    const std::string uv_exe = find_setup_uv(runtime_dir, std::getenv("PATH"));
    const std::string managed_python = find_managed_python_for_runtime(opts.override_runtime_dir, runtime_dir);
    const std::string bundled_wheel = find_bundled_wheel(caliper::bundle_resources_dir(), runtime_dir);

    if (!optional_id_or_example_id.empty()) {
        const DemoStatus* target = nullptr;
        for (const DemoStatus& st : catalog_state.demos) {
            if (st.spec.id == optional_id_or_example_id ||
                (!st.spec.example_id.empty() && st.spec.example_id == optional_id_or_example_id) ||
                (!st.spec.id.empty() && ("ai.caliperapp." + st.spec.id) == optional_id_or_example_id)) {
                target = &st;
                break;
            }
        }
        if (!target) {
            err << "caliper: unknown demo: " << optional_id_or_example_id << "\n";
            return 1;
        }
        if (target->spec.kind == "built in") {
            err << "caliper: demo '" << target->spec.id
                << "' is built into Caliper App and cannot be updated separately\n";
            return 1;
        }
        if (target->status == DemoInstallStatus::NotInstalled) {
            err << "caliper: demo '" << target->spec.id << "' is not installed; run 'caliper demo install "
                << target->spec.id << "' first\n";
            return 1;
        }
        if (git_exe.empty()) {
            err << "caliper: git was not found on PATH\n";
            return 1;
        }
        if (uv_exe.empty()) {
            err << "caliper: uv was not found in the runtime folder or on PATH\n";
            return 1;
        }
        caliper_net::Json item;
        if (!update_single_demo(*target, runtime_dir, git_exe, uv_exe, managed_python, bundled_wheel, opts, out, err,
                                opts.json_output ? &item : nullptr)) {
            return 1;
        }
        if (opts.json_output) {
            item.set("action", "update");
            out << item.dump() << "\n";
        }
        return 0;
    }

    std::vector<const DemoStatus*> pending;
    for (const DemoStatus& st : catalog_state.demos) {
        if (st.spec.kind == "external" && st.status == DemoInstallStatus::UpdateAvailable) {
            pending.push_back(&st);
        }
    }
    if (pending.empty()) {
        if (opts.json_output) {
            using caliper_net::Json;
            Json j = Json::object();
            j.set("action", "update");
            j.set("updated", Json::array());
            out << j.dump() << "\n";
        } else {
            out << "all installed demos are up to date\n";
        }
        return 0;
    }

    if (git_exe.empty()) {
        err << "caliper: git was not found on PATH\n";
        return 1;
    }
    if (uv_exe.empty()) {
        err << "caliper: uv was not found in the runtime folder or on PATH\n";
        return 1;
    }

    caliper_net::Json updated_arr = caliper_net::Json::array();
    for (const DemoStatus* target : pending) {
        caliper_net::Json item;
        if (!update_single_demo(*target, runtime_dir, git_exe, uv_exe, managed_python, bundled_wheel, opts, out, err,
                                opts.json_output ? &item : nullptr)) {
            return 1;
        }
        if (opts.json_output) updated_arr.push(std::move(item));
    }

    if (opts.json_output) {
        using caliper_net::Json;
        Json j = Json::object();
        j.set("action", "update");
        j.set("updated", std::move(updated_arr));
        out << j.dump() << "\n";
    }
    return 0;
#endif
}

int remove_demo(const std::string& id_or_example_id,
                const DemoInstallOptions& opts,
                std::ostream& out,
                std::ostream& err) {
#ifdef _WIN32
    (void)id_or_example_id;
    (void)opts;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper demo") << "\n";
    return 1;
#else
    std::vector<DemoSpec> catalog;
    std::string cat_err;
    if (!load_demo_catalog(&catalog, nullptr, &cat_err, opts.override_catalog_path)) {
        err << "caliper: " << cat_err << "\n";
        return 1;
    }

    const DemoSpec* demo_ptr = find_demo_by_id(catalog, id_or_example_id);
    if (!demo_ptr) {
        err << "caliper: unknown demo: " << id_or_example_id << "\n";
        return 1;
    }
    const DemoSpec& demo = *demo_ptr;
    if (demo.kind == "built in") {
        err << "caliper: demo '" << demo.id << "' is built into Caliper App and cannot be removed\n";
        return 1;
    }

    const std::string runtime_dir = resolve_runtime_dir_for_demos(opts.override_runtime_dir);
    if (runtime_dir.empty()) {
        err << "caliper: demo '" << demo.id << "' is not installed\n";
        return 1;
    }

    const fs::path demos_root = fs::path(runtime_dir) / "demos";
    const fs::path demo_dir = demos_root / demo.id;
    std::error_code ec;
    if (!fs::exists(demo_dir, ec) && !fs::is_symlink(demo_dir, ec)) {
        err << "caliper: demo '" << demo.id << "' is not installed\n";
        return 1;
    }

    emit_progress(opts, "Removing " + demo.title + "...");
    fs::remove_all(demo_dir, ec);
    if (ec) {
        err << "caliper: could not remove " << demo_dir.string() << ": " << ec.message() << "\n";
        return 1;
    }
    ec.clear();
    if (fs::is_directory(demos_root, ec) && fs::is_empty(demos_root, ec)) {
        fs::remove(demos_root, ec);
    }

    if (opts.json_output) {
        using caliper_net::Json;
        Json j = Json::object();
        j.set("action", "remove");
        j.set("id", demo.id);
        j.set("status", "not installed");
        j.set("demo_dir", demo_dir.string());
        out << j.dump() << "\n";
    } else {
        out << "removed demo " << demo.id << " from " << demo_dir.string() << "\n";
    }
    return 0;
#endif
}

int run_demo(const CommandLine& cl, const CliContext& ctx, std::ostream& out, std::ostream& err) {
#ifdef _WIN32
    (void)cl;
    (void)ctx;
    (void)out;
    err << "caliper: " << windows_unavailable_message("caliper demo") << "\n";
    return 1;
#else
    const std::string action = cl.operands.empty() ? std::string("list") : cl.operands[0];

    if (action == "list") {
        std::string probe_err;
        const DemoCatalogState state =
            probe_demos(ctx.setup_runtime_dir, ctx.demo_catalog_path, nullptr, &probe_err);
        if (!probe_err.empty()) {
            err << "caliper: " << probe_err << "\n";
            return 1;
        }
        if (cl.demo_json) {
            using caliper_net::Json;
            Json j = Json::object();
            j.set("demos_dir", state.demos_dir);
            Json arr = Json::array();
            for (const DemoStatus& st : state.demos) {
                arr.push(demo_status_to_json(st));
            }
            j.set("demos", std::move(arr));
            out << j.dump() << "\n";
            return 0;
        }
        if (state.demos.empty()) {
            out << "no demos available\n";
            return 0;
        }

        struct Row {
            std::string id;
            std::string kind;
            std::string status;
            std::string size;
            std::string license;
            std::string title;
        };
        std::vector<Row> rows;
        rows.reserve(state.demos.size());
        size_t w_id = std::strlen("id");
        size_t w_kind = std::strlen("kind");
        size_t w_status = std::strlen("status");
        size_t w_size = std::strlen("size");
        size_t w_lic = std::strlen("license");
        for (const DemoStatus& st : state.demos) {
            Row r;
            r.id = st.spec.id;
            r.kind = st.spec.kind;
            r.status = demo_status_word(st.status);
            r.size = format_demo_size(st.total_download_bytes, st.any_size_estimate);
            r.license = st.combined_licenses.empty() ? "-" : join_strings(st.combined_licenses, ", ");
            r.title = st.spec.title;
            w_id = std::max(w_id, r.id.size());
            w_kind = std::max(w_kind, r.kind.size());
            w_status = std::max(w_status, r.status.size());
            w_size = std::max(w_size, r.size.size());
            w_lic = std::max(w_lic, r.license.size());
            rows.push_back(std::move(r));
        }

        out << pad_right("id", w_id) << "  "
            << pad_right("kind", w_kind) << "  "
            << pad_right("status", w_status) << "  "
            << pad_right("size", w_size) << "  "
            << pad_right("license", w_lic) << "  "
            << "title\n";
        for (const Row& r : rows) {
            out << pad_right(r.id, w_id) << "  "
                << pad_right(r.kind, w_kind) << "  "
                << pad_right(r.status, w_status) << "  "
                << pad_right(r.size, w_size) << "  "
                << pad_right(r.license, w_lic) << "  "
                << r.title << "\n";
        }
        return 0;
    }

    DemoInstallOptions opts;
    opts.accept_license = cl.demo_accept_license;
    opts.no_models = cl.demo_no_models;
    opts.json_output = cl.demo_json;
    opts.override_runtime_dir = ctx.setup_runtime_dir;
    opts.override_catalog_path = ctx.demo_catalog_path;
    opts.exe_dir = ctx.exe_dir;
    opts.host_version = ctx.caps.version;
    opts.input = ctx.input;
    opts.input_is_tty = ctx.input_is_tty;

    if (action == "install") {
        return install_demo(cl.operands[1], opts, out, err);
    }
    if (action == "update") {
        const std::string target = cl.operands.size() > 1 ? cl.operands[1] : std::string();
        return update_demos(target, opts, out, err);
    }
    if (action == "remove") {
        return remove_demo(cl.operands[1], opts, out, err);
    }

    err << "caliper: unknown demo action: " << action << "\n";
    return 2;
#endif
}

}  // namespace caliper_host
