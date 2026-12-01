#include "demo_workspace.h"

#include <toml++/toml.hpp>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <set>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace caliper_host {

namespace fs = std::filesystem;

namespace {

constexpr std::uintmax_t kMaxManifestBytes = 64u * 1024u;
constexpr std::size_t kMaxDemoSubdirs = 512u;
constexpr std::size_t kMaxWalkEntries = 4096u;
constexpr char kInstrumentManifestSuffix[] = ".caliper.toml";

std::string ascii_lower(std::string s) {
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

bool ends_with(const std::string& s, const std::string& suffix) {
    return s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool is_safe_segment(const std::string& seg) {
    if (seg.empty() || seg == "." || seg == ".." || seg.size() > 128) return false;
    for (char c : seg) {
        if (c == '/' || c == '\\' || static_cast<unsigned char>(c) < 32) return false;
    }
    return true;
}

bool is_safe_relative_path(const std::string& rel) {
    if (rel.empty()) return false;
    const fs::path p(rel);
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) return false;
    bool has_part = false;
    for (const fs::path& part : p) {
        const std::string s = part.string();
        if (s.empty() || s == ".") continue;
        if (s == "..") return false;
        has_part = true;
    }
    return has_part;
}

bool should_skip_name(const std::string& name) {
    if (name.empty() || name[0] == '.') return true;
    if (name == "__pycache__" || name == "build") return true;
    if (name.rfind("cmake-build", 0) == 0) return true;
    if (ends_with(name, ".pyc") || ends_with(name, ".pyo")) return true;
    return false;
}

bool is_regular_non_symlink(const fs::path& p, std::uintmax_t max_bytes = 0) {
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(p, ec);
    if (ec || fs::is_symlink(st) || !fs::is_regular_file(st)) return false;
    if (max_bytes > 0) {
        const std::uintmax_t sz = fs::file_size(p, ec);
        if (ec || sz > max_bytes) return false;
    }
    return true;
}

std::vector<std::string> discover_part_names(const fs::path& demo_dir,
                                             const std::string& default_instrument) {
    const fs::path instruments_dir = demo_dir / "instruments";
    std::error_code ec;
    const fs::file_status root_st = fs::symlink_status(instruments_dir, ec);
    if (ec || fs::is_symlink(root_st) || !fs::is_directory(root_st)) return {};

    std::vector<fs::path> subfolders;
    fs::directory_iterator it(instruments_dir, ec);
    for (const fs::directory_iterator end;
         !ec && it != end && subfolders.size() < kMaxDemoSubdirs;
         it.increment(ec)) {
        const fs::path p = it->path();
        const std::string fname = p.filename().string();
        if (should_skip_name(fname)) continue;
        std::error_code sec;
        const fs::file_status st = fs::symlink_status(p, sec);
        if (sec || fs::is_symlink(st) || !fs::is_directory(st)) continue;
        subfolders.push_back(p);
    }
    std::sort(subfolders.begin(), subfolders.end());

    struct PartEntry {
        std::string folder;
        std::string name;
    };
    std::vector<PartEntry> parts;
    for (const fs::path& sub : subfolders) {
        const std::string folder_name = sub.filename().string();
        std::vector<fs::path> manifests;
        std::error_code mec;
        fs::directory_iterator mit(sub, mec);
        for (const fs::directory_iterator mend; !mec && mit != mend; mit.increment(mec)) {
            const fs::path mp = mit->path();
            const std::string mname = mp.filename().string();
            if (!ends_with(mname, kInstrumentManifestSuffix)) continue;
            if (!is_regular_non_symlink(mp, kMaxManifestBytes)) continue;
            manifests.push_back(mp);
        }
        if (manifests.empty()) continue;
        std::sort(manifests.begin(), manifests.end());

        std::string display_name;
        for (const fs::path& mp : manifests) {
            try {
                const toml::table tbl = toml::parse_file(mp.string());
                if (const auto* inst = tbl["instrument"].as_table()) {
                    if (const auto n = (*inst)["name"].value<std::string>(); n && !n->empty()) {
                        display_name = *n;
                        break;
                    }
                }
            } catch (const toml::parse_error&) {
                continue;
            }
        }
        if (display_name.empty()) display_name = folder_name;
        parts.push_back({folder_name, std::move(display_name)});
    }

    std::sort(parts.begin(), parts.end(), [&](const PartEntry& a, const PartEntry& b) {
        const bool a_def = !default_instrument.empty() && a.folder == default_instrument;
        const bool b_def = !default_instrument.empty() && b.folder == default_instrument;
        if (a_def != b_def) return a_def;
        const std::string la = ascii_lower(a.name);
        const std::string lb = ascii_lower(b.name);
        if (la != lb) return la < lb;
        return a.folder < b.folder;
    });

    std::vector<std::string> out;
    std::set<std::string> seen;
    for (PartEntry& p : parts) {
        if (seen.insert(p.name).second) out.push_back(std::move(p.name));
    }
    return out;
}

bool copy_regular_file(const fs::path& src, const fs::path& dst, std::string* err) {
    std::error_code ec;
    const fs::file_status src_st = fs::symlink_status(src, ec);
    if (ec) {
        if (err) *err = "cannot inspect " + src.string() + ": " + ec.message();
        return false;
    }
    if (fs::is_symlink(src_st)) return true;  // never follow or copy symlinks
    if (!fs::is_regular_file(src_st)) return true;

    const fs::file_status dst_st = fs::symlink_status(dst, ec);
    if (!ec && fs::is_symlink(dst_st)) {
        if (err) *err = "refusing to overwrite symbolic link: " + dst.string();
        return false;
    }
    ec.clear();

    if (dst.has_parent_path()) {
        fs::create_directories(dst.parent_path(), ec);
        if (ec) {
            if (err) *err = "cannot create folder " + dst.parent_path().string() + ": " + ec.message();
            return false;
        }
    }

    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (err) *err = "cannot copy " + src.filename().string() + ": " + ec.message();
        return false;
    }
    return true;
}

bool copy_tree_regular(const fs::path& src_root,
                       const fs::path& dst_root,
                       std::size_t* copied_count,
                       std::string* err) {
    std::error_code ec;
    const fs::file_status root_st = fs::symlink_status(src_root, ec);
    if (ec || fs::is_symlink(root_st) || !fs::is_directory(root_st)) return true;

    fs::create_directories(dst_root, ec);
    if (ec) {
        if (err) *err = "cannot create folder " + dst_root.string() + ": " + ec.message();
        return false;
    }

    std::vector<fs::path> stack{src_root};
    while (!stack.empty()) {
        const fs::path cur = stack.back();
        stack.pop_back();
        std::error_code dit_ec;
        fs::directory_iterator it(cur, dit_ec);
        if (dit_ec) {
            if (err) *err = "cannot read folder " + cur.string() + ": " + dit_ec.message();
            return false;
        }
        std::vector<fs::path> entries;
        for (const fs::directory_iterator end; !dit_ec && it != end; it.increment(dit_ec)) {
            entries.push_back(it->path());
        }
        std::sort(entries.begin(), entries.end());
        for (const fs::path& p : entries) {
            if (*copied_count >= kMaxWalkEntries) break;
            const std::string fname = p.filename().string();
            if (should_skip_name(fname)) continue;
            std::error_code st_ec;
            const fs::file_status st = fs::symlink_status(p, st_ec);
            if (st_ec || fs::is_symlink(st)) continue;
            const fs::path rel = p.lexically_relative(src_root);
            if (rel.empty() || !is_safe_relative_path(rel.generic_string())) continue;
            const fs::path target = dst_root / rel;
            if (fs::is_directory(st)) {
                const fs::file_status target_st = fs::symlink_status(target, st_ec);
                if (!st_ec && fs::is_symlink(target_st)) {
                    if (err) *err = "refusing to traverse symbolic link: " + target.string();
                    return false;
                }
                st_ec.clear();
                fs::create_directories(target, st_ec);
                if (st_ec) {
                    if (err) *err = "cannot create folder " + target.string() + ": " + st_ec.message();
                    return false;
                }
                stack.push_back(p);
            } else if (fs::is_regular_file(st)) {
                ++(*copied_count);
                if (!copy_regular_file(p, target, err)) return false;
            }
        }
    }
    return true;
}

}  // namespace

bool is_valid_demo_id(const std::string& id) {
    if (id.empty() || id.size() > 64) return false;
    for (char c : id) {
        const bool ok = (c >= 'a' && c <= 'z') ||
                        (c >= '0' && c <= '9') ||
                        c == '_' || c == '-';
        if (!ok) return false;
    }
    return true;
}

std::vector<BuiltInDemo> discover_builtin_demos(const std::string& examples_root) {
    std::vector<BuiltInDemo> demos;
    if (examples_root.empty()) return demos;

    std::error_code ec;
    const fs::path root(examples_root);
    if (!fs::is_directory(root, ec) || ec) return demos;

    std::vector<fs::path> subdirs;
    fs::directory_iterator it(root, ec);
    for (const fs::directory_iterator end;
         !ec && it != end && subdirs.size() < kMaxDemoSubdirs;
         it.increment(ec)) {
        const fs::path p = it->path();
        if (should_skip_name(p.filename().string())) continue;
        std::error_code sec;
        const fs::file_status st = fs::symlink_status(p, sec);
        if (sec || fs::is_symlink(st) || !fs::is_directory(st)) continue;
        subdirs.push_back(p);
    }
    std::sort(subdirs.begin(), subdirs.end());

    std::set<std::string> seen_ids;
    for (const fs::path& sub : subdirs) {
        const fs::path manifest = sub / "demo.toml";
        if (!is_regular_non_symlink(manifest, kMaxManifestBytes)) continue;

        toml::table tbl;
        try {
            tbl = toml::parse_file(manifest.string());
        } catch (const toml::parse_error&) {
            continue;
        }

        const auto version = tbl["caliper_demo"].value<std::int64_t>();
        if (!version || *version != 1) continue;

        const auto id_opt = tbl["id"].value<std::string>();
        if (!id_opt || !is_valid_demo_id(*id_opt)) continue;
        if (!seen_ids.insert(*id_opt).second) continue;

        BuiltInDemo demo;
        demo.id = *id_opt;
        demo.title = tbl["title"].value_or(demo.id);
        if (demo.title.empty()) demo.title = demo.id;
        demo.summary = tbl["summary"].value_or(std::string());
        if (const auto def = tbl["default_instrument"].value<std::string>();
            def && is_safe_segment(*def)) {
            demo.default_instrument = *def;
        }

        if (const auto* feats = tbl["python_features"].as_array()) {
            std::set<std::string> seen_feats;
            for (const toml::node& node : *feats) {
                if (const auto f = node.value<std::string>();
                    f && !f->empty() && seen_feats.insert(*f).second) {
                    demo.python_features.push_back(*f);
                }
            }
        }

        if (const auto* run = tbl["run"].as_table()) {
            if (const auto script = (*run)["script"].value<std::string>();
                script && is_safe_relative_path(*script)) {
                demo.run_script = *script;
            }
            if (const auto* args = (*run)["args"].as_array()) {
                for (const toml::node& node : *args) {
                    if (const auto a = node.value<std::string>()) {
                        demo.run_args.push_back(*a);
                    }
                }
            }
        }

        std::error_code can_ec;
        const fs::path canon = fs::weakly_canonical(sub, can_ec);
        demo.source_dir = (can_ec ? sub.lexically_normal() : canon).string();
        demo.part_names = discover_part_names(sub, demo.default_instrument);
        demos.push_back(std::move(demo));
    }

    std::sort(demos.begin(), demos.end(), [](const BuiltInDemo& a, const BuiltInDemo& b) {
        const std::string la = ascii_lower(a.title);
        const std::string lb = ascii_lower(b.title);
        if (la != lb) return la < lb;
        return a.id < b.id;
    });
    return demos;
}

bool materialize_demo_workspace(const BuiltInDemo& demo,
                                const std::string& demos_root,
                                std::string* workspace_out,
                                std::string* err) {
    if (!is_valid_demo_id(demo.id)) {
        if (err) *err = "invalid demo id: " + demo.id;
        return false;
    }
    if (demo.source_dir.empty()) {
        if (err) *err = "demo source directory is empty";
        return false;
    }
    if (demos_root.empty()) {
        if (err) *err = "demos root directory is empty";
        return false;
    }

    const fs::path src_dir(demo.source_dir);
    std::error_code ec;
    if (!fs::is_directory(src_dir, ec) || ec) {
        if (err) *err = "demo source directory does not exist: " + demo.source_dir;
        return false;
    }

    const fs::path target = (fs::path(demos_root) / demo.id / "workspace").lexically_normal();
    fs::create_directories(target, ec);
    if (ec) {
        if (err) *err = "cannot create demo workspace " + target.string() + ": " + ec.message();
        return false;
    }

    const fs::path src_manifest = src_dir / "demo.toml";
    if (!is_regular_non_symlink(src_manifest, kMaxManifestBytes)) {
        if (err) *err = "demo manifest is missing or not a regular file: " + src_manifest.string();
        return false;
    }
    if (!copy_regular_file(src_manifest, target / "demo.toml", err)) return false;

    if (!demo.run_script.empty()) {
        if (!is_safe_relative_path(demo.run_script)) {
            if (err) *err = "demo run script is not a safe relative path: " + demo.run_script;
            return false;
        }
        const fs::path src_script = src_dir / fs::path(demo.run_script);
        if (!is_regular_non_symlink(src_script)) {
            if (err) *err = "demo run script is missing or not a regular file: " + src_script.string();
            return false;
        }
        if (!copy_regular_file(src_script, target / fs::path(demo.run_script), err)) return false;
    }

    // Copy any sibling top-level .py helpers and train.ipynb if present as regular non-symlink files.
    {
        std::error_code dit_ec;
        fs::directory_iterator it(src_dir, dit_ec);
        std::vector<fs::path> top_files;
        for (const fs::directory_iterator end; !dit_ec && it != end; it.increment(dit_ec)) {
            top_files.push_back(it->path());
        }
        std::sort(top_files.begin(), top_files.end());
        for (const fs::path& p : top_files) {
            const std::string fname = p.filename().string();
            if (should_skip_name(fname)) continue;
            if (fname == "train.ipynb" || ends_with(fname, ".py")) {
                if (is_regular_non_symlink(p)) {
                    if (!copy_regular_file(p, target / fname, err)) return false;
                }
            }
        }
    }

    std::size_t copied = 0;
    if (!copy_tree_regular(src_dir / "instruments", target / "instruments", &copied, err)) return false;
    if (!copy_tree_regular(src_dir / "pieces", target / "pieces", &copied, err)) return false;

    if (workspace_out) *workspace_out = target.string();
    return true;
}

}  // namespace caliper_host
