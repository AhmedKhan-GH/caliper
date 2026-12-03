#include "demo_workspace.h"

#include <toml++/toml.hpp>
#include "net/json.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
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
    for (char c : rel) {
        if (c == '\\' || static_cast<unsigned char>(c) < 32) return false;
    }
    const fs::path p(rel);
    if (p.is_absolute() || p.has_root_name() || p.has_root_directory()) return false;
    bool has_part = false;
    for (const fs::path& part : p) {
        const std::string s = part.string();
        if (s.empty() || s == ".") continue;
        if (s == ".." || !is_safe_segment(s)) return false;
        has_part = true;
    }
    return has_part;
}

std::string path_to_utf8(const fs::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

bool parse_toml_file(const fs::path& path, toml::table* out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    try {
        *out = toml::parse(ifs, path_to_utf8(path));
        return true;
    } catch (const toml::parse_error&) {
        return false;
    }
}

bool ensure_dir_no_symlinks(const fs::path& base, const fs::path& rel_dir, std::string* err) {
    fs::path cur = base;
    for (const fs::path& part : rel_dir) {
        const std::string s = part.string();
        if (s.empty() || s == ".") continue;
        if (s == "..") {
            if (err) *err = "refusing unsafe relative path component: " + rel_dir.string();
            return false;
        }
        cur /= part;
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(cur, ec);
        if (st.type() == fs::file_type::not_found) {
            ec.clear();
            fs::create_directory(cur, ec);
            if (ec) {
                if (err) *err = "cannot create folder " + cur.string() + ": " + ec.message();
                return false;
            }
        } else if (ec) {
            if (err) *err = "cannot inspect folder " + cur.string() + ": " + ec.message();
            return false;
        } else if (fs::is_symlink(st)) {
            if (err) *err = "refusing to traverse symbolic link: " + cur.string();
            return false;
        } else if (!fs::is_directory(st)) {
            if (err) *err = "expected folder but found non-directory: " + cur.string();
            return false;
        }
    }
    return true;
}

bool verify_source_file_no_symlinks(const fs::path& src_root,
                                    const fs::path& rel_file,
                                    std::uintmax_t max_bytes,
                                    std::string* err) {
    fs::path cur = src_root;
    if (rel_file.has_parent_path()) {
        for (const fs::path& part : rel_file.parent_path()) {
            const std::string s = part.string();
            if (s.empty() || s == ".") continue;
            if (s == "..") {
                if (err) *err = "refusing unsafe source relative path: " + rel_file.string();
                return false;
            }
            cur /= part;
            std::error_code ec;
            const fs::file_status st = fs::symlink_status(cur, ec);
            if (st.type() == fs::file_type::not_found) {
                if (err) *err = "source folder does not exist: " + cur.string();
                return false;
            }
            if (ec) {
                if (err) *err = "cannot inspect source folder " + cur.string() + ": " + ec.message();
                return false;
            }
            if (fs::is_symlink(st)) {
                if (err) *err = "refusing to traverse symbolic link: " + cur.string();
                return false;
            }
            if (!fs::is_directory(st)) {
                if (err) *err = "expected source folder but found non-directory: " + cur.string();
                return false;
            }
        }
    }
    const fs::path leaf = src_root / rel_file;
    std::error_code ec;
    const fs::file_status st = fs::symlink_status(leaf, ec);
    if (ec || st.type() == fs::file_type::not_found) {
        if (err) *err = "source file is missing: " + leaf.string();
        return false;
    }
    if (fs::is_symlink(st)) {
        if (err) *err = "refusing symbolic link source file: " + leaf.string();
        return false;
    }
    if (!fs::is_regular_file(st)) {
        if (err) *err = "source path is not a regular file: " + leaf.string();
        return false;
    }
    if (max_bytes > 0) {
        const std::uintmax_t sz = fs::file_size(leaf, ec);
        if (ec || sz > max_bytes) {
            if (err) *err = "source file exceeds size limit: " + leaf.string();
            return false;
        }
    }
    return true;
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
            toml::table tbl;
            if (!parse_toml_file(mp, &tbl)) continue;
            if (const auto* inst = tbl["instrument"].as_table()) {
                if (const auto n = (*inst)["name"].value<std::string>(); n && !n->empty()) {
                    display_name = *n;
                    break;
                }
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

bool copy_regular_file(const fs::path& src,
                       const fs::path& dst_root,
                       const fs::path& rel_dst,
                       std::string* err) {
    std::error_code ec;
    const fs::file_status src_st = fs::symlink_status(src, ec);
    if (ec) {
        if (err) *err = "cannot inspect " + src.string() + ": " + ec.message();
        return false;
    }
    if (fs::is_symlink(src_st)) return true;  // never follow or copy symlinks
    if (!fs::is_regular_file(src_st)) return true;

    if (rel_dst.has_parent_path()) {
        if (!ensure_dir_no_symlinks(dst_root, rel_dst.parent_path(), err)) return false;
    }

    const fs::path dst = dst_root / rel_dst;
    const fs::file_status dst_st = fs::symlink_status(dst, ec);
    if (dst_st.type() != fs::file_type::not_found) {
        if (ec) {
            if (err) *err = "cannot inspect " + dst.string() + ": " + ec.message();
            return false;
        }
        if (fs::is_symlink(dst_st)) {
            if (err) *err = "refusing to overwrite symbolic link: " + dst.string();
            return false;
        }
        if (!fs::is_regular_file(dst_st)) {
            if (err) *err = "refusing to overwrite non-regular file: " + dst.string();
            return false;
        }
        // Make existing regular destination writable and remove it so read-only
        // (0444) bundle copies never fail on second materialization.
        std::error_code perm_ec;
        fs::permissions(dst, fs::perms::owner_write, fs::perm_options::add, perm_ec);
        std::error_code rm_ec;
        fs::remove(dst, rm_ec);
        if (rm_ec) {
            if (err) *err = "cannot replace " + dst.string() + ": " + rm_ec.message();
            return false;
        }
    }
    ec.clear();

    fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
    if (ec) {
        if (err) *err = "cannot copy " + src.filename().string() + ": " + ec.message();
        return false;
    }
    std::error_code perm_ec;
    fs::permissions(dst, fs::perms::owner_write, fs::perm_options::add, perm_ec);
    return true;
}

bool copy_tree_regular(const fs::path& src_root,
                       const fs::path& dst_base,
                       const fs::path& rel_tree,
                       std::size_t* copied_count,
                       std::string* err) {
    std::error_code ec;
    const fs::file_status root_st = fs::symlink_status(src_root, ec);
    if (ec || fs::is_symlink(root_st) || !fs::is_directory(root_st)) return true;

    if (!ensure_dir_no_symlinks(dst_base, rel_tree, err)) return false;
    const fs::path dst_root = dst_base / rel_tree;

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
            const std::string fname = p.filename().string();
            if (should_skip_name(fname)) continue;
            std::error_code st_ec;
            const fs::file_status st = fs::symlink_status(p, st_ec);
            if (st_ec || fs::is_symlink(st)) continue;
            const fs::path rel = p.lexically_relative(src_root);
            if (rel.empty() || !is_safe_relative_path(rel.generic_string())) continue;
            if (fs::is_directory(st)) {
                if (!ensure_dir_no_symlinks(dst_root, rel, err)) return false;
                stack.push_back(p);
            } else if (fs::is_regular_file(st)) {
                if (*copied_count >= kMaxWalkEntries) {
                    if (err) {
                        *err = "demo workspace exceeds maximum file count (" +
                               std::to_string(kMaxWalkEntries) + ")";
                    }
                    return false;
                }
                ++(*copied_count);
                if (!copy_regular_file(p, dst_root, rel, err)) return false;
            }
        }
    }
    return true;
}

// The registry names every script and instrument required for launch.
bool launch_files_present(const fs::path& repo, const DemoSpec& spec) {
    for (const auto& run : spec.runs) {
        if (!is_safe_relative_path(run.script) ||
            !verify_source_file_no_symlinks(repo, run.script, UINT64_MAX, nullptr)) return false;
        for (const auto& instrument : run.instruments) {
            if (!is_safe_segment(instrument)) return false;
            const fs::path folder = fs::path("instruments") / instrument;
            std::error_code ec;
            bool found = false;
            for (fs::directory_iterator it(repo / folder, ec), end; !ec && it != end; it.increment(ec)) {
                if (!ends_with(it->path().filename().string(), kInstrumentManifestSuffix)) continue;
                const auto manifest = folder / it->path().filename();
                toml::table table;
                if (!verify_source_file_no_symlinks(repo, manifest, kMaxManifestBytes, nullptr) ||
                    !parse_toml_file(repo / manifest, &table)) return false;
                const auto blueprint = table["instrument"]["blueprint"].value<std::string>();
                if (!blueprint || !is_safe_relative_path(*blueprint) ||
                    !verify_source_file_no_symlinks(repo, folder / *blueprint, UINT64_MAX, nullptr)) return false;
                toml::table view;
                if (!parse_toml_file(repo / folder / *blueprint, &view)) return false;
                if (const auto* programs = view["program"].as_array()) {
                    for (const auto& program : *programs) {
                        const auto* item = program.as_table();
                        if (!item) return false;
                        const auto piece = (*item)["piece"];
                        if (piece["from"].value_or<std::string>("") != "workspace") continue;
                        const auto name = piece["name"].value_or<std::string>("");
                        const auto version = piece["version"].value_or<int64_t>(0);
                        if (!is_safe_segment(name) || version <= 0) return false;
                        const auto path = fs::path("pieces") / name / std::to_string(version);
                        toml::table definition;
                        if (!verify_source_file_no_symlinks(repo, path / "piece.toml", kMaxManifestBytes, nullptr) ||
                            !parse_toml_file(repo / path / "piece.toml", &definition)) return false;
                        for (const char* phase : {"derive", "draw", "ui"}) {
                            if (!definition.contains(phase)) continue;
                            const auto file = std::string(phase) + (std::string(phase) == "ui" ? ".luau" : ".wgsl");
                            if (!verify_source_file_no_symlinks(repo, path / file, UINT64_MAX, nullptr)) return false;
                        }
                    }
                }
                found = true;
            }
            if (ec || !found) return false;
        }
    }
    return true;
}

}  // namespace

std::vector<BuiltInDemo> discover_external_demos(const std::string& demos_root,
                                                const std::vector<DemoSpec>& catalog) {
    std::vector<BuiltInDemo> demos;
    for (const DemoSpec& spec : catalog) {
        if (spec.kind != "external" || !is_valid_demo_id(spec.id)) continue;
        BuiltInDemo demo;
        demo.id = spec.id;
        demo.title = spec.title;
        demo.summary = spec.summary;
        demo.default_instrument = spec.default_instrument;
        demo.runs = spec.runs;
        demo.demo_dir = (fs::path(demos_root) / spec.id).string();
        demo.source_dir = (fs::path(demo.demo_dir) / "repo").string();
#ifdef _WIN32
        demo.python = (fs::path(demo.demo_dir) / "venv/Scripts/python.exe").string();
#else
        demo.python = (fs::path(demo.demo_dir) / "venv/bin/python").string();
#endif
        demo.status = "Not installed";
        demo.launchable = false;
        demo.launch_note = "Install with caliper demo install " + spec.id + ".";
        const fs::path receipt_path = fs::path(demo.demo_dir) / "demo.json";
        if (!is_regular_non_symlink(receipt_path, kMaxManifestBytes)) {
            demos.push_back(std::move(demo));
            continue;
        }
        caliper_net::Json receipt;
        std::ifstream input(receipt_path);
        const std::string text((std::istreambuf_iterator<char>(input)), {});
        std::error_code ec;
        if (text.size() <= kMaxManifestBytes && caliper_net::Json::parse(text.data(), text.size(), &receipt, nullptr) &&
            receipt.is_object() && receipt.find("id") && receipt.find("id")->as_string() == spec.id) {
            if (!fs::is_directory(demo.source_dir, ec) || !fs::is_regular_file(demo.python, ec)) {
                demo.status = "Update required";
                demo.update_required = true;
                demo.launch_note = "Update this demo before launch.";
                demos.push_back(std::move(demo));
                continue;
            }
            const auto* downloaded = receipt.find("models_downloaded");
            demo.status = downloaded && downloaded->as_bool() ? "Ready" : "Needs model download";
            demo.launchable = !spec.runs.empty();
            demo.launch_note = spec.launch_unavailable;
            const auto* accepted = receipt.find("accepted_licenses");
            std::set<std::string> licenses;
            if (accepted && accepted->is_array())
                for (const auto& license : accepted->items()) if (license.is_string()) licenses.insert(license.as_string());
            for (const auto& download : spec.downloads) {
                if (!download.license.empty() && !licenses.count(download.license)) {
                    demo.launchable = false;
                    demo.launch_note = "Accept the model license in Settings > Demos before launch.";
                }
            }
            // env.sh contains literal paths from Demo Manager. Read only its
            // cache variables. Never execute the file or expand shell code.
            std::ifstream env(fs::path(demo.demo_dir) / "env.sh");
            std::string line;
            while (std::getline(env, line)) {
                for (const char* key : {"HF_HOME", "TORCH_HOME"}) {
                    const std::string prefix = std::string("export ") + key + "=";
                    if (line.rfind(prefix, 0) != 0) continue;
                    std::string value;
                    bool quoted = false, valid = true;
                    for (std::size_t i = prefix.size(); i < line.size(); ++i) {
                        const char c = line[i];
                        if (c == '\'') quoted = !quoted;
                        else if (!quoted && c == '\\' && i + 1 < line.size()) value += line[++i];
                        else if (!quoted && (c == '$' || c == '`' || c == ';' || c == '"' || std::isspace(static_cast<unsigned char>(c)))) valid = false;
                        else value += c;
                    }
                    if (valid && !quoted && !value.empty()) demo.environment.emplace_back(key, value);
                }
            }
            if (demo.environment.size() != 2) {
                demo.update_required = true;
                demo.launchable = false;
                demo.launch_note = "The demo environment is incomplete. Run caliper demo update " + spec.id + ".";
            }
            const auto hf = std::find_if(demo.environment.begin(), demo.environment.end(),
                [](const auto& item) { return item.first == "HF_HOME"; });
            if (hf != demo.environment.end()) {
                const auto home = fs::path(hf->second);
                demo.environment.emplace_back("HF_HUB_CACHE", (home / "hub").string());
                demo.environment.emplace_back("HF_XET_CACHE", (home / "xet").string());
            }
            demo.environment.emplace_back("VIRTUAL_ENV", (fs::path(demo.demo_dir) / "venv").string());
            demo.part_names = discover_part_names(demo.source_dir, demo.default_instrument);
            const auto* installed = receipt.find("installed_commit");
            if (demo.update_required || !installed || installed->as_string() != spec.commit ||
                !launch_files_present(demo.source_dir, spec)) {
                demo.status = "Update required";
                demo.launchable = false;
                demo.update_required = true;
                demo.launch_note = "Update this demo before launch.";
            }
        }
        demos.push_back(std::move(demo));
    }
    return demos;
}

std::vector<std::string> installed_demo_instrument_dirs(const std::vector<BuiltInDemo>& demos) {
    std::vector<std::string> dirs;
    for (const auto& demo : demos)
        if (!demo.demo_dir.empty() && demo.status != "Not installed")
            dirs.push_back((fs::path(demo.source_dir) / "instruments").string());
    return dirs;
}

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
        if (!parse_toml_file(manifest, &tbl)) continue;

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
    {
        std::error_code ec;
        const fs::file_status src_st = fs::symlink_status(src_dir, ec);
        if (src_st.type() == fs::file_type::not_found) {
            if (err) *err = "demo source directory does not exist: " + demo.source_dir;
            return false;
        }
        if (ec) {
            if (err) *err = "cannot inspect demo source directory " + demo.source_dir + ": " + ec.message();
            return false;
        }
        if (fs::is_symlink(src_st)) {
            if (err) *err = "refusing symbolic link demo source directory: " + demo.source_dir;
            return false;
        }
        if (!fs::is_directory(src_st)) {
            if (err) *err = "demo source directory is not a folder: " + demo.source_dir;
            return false;
        }
    }

    const fs::path demos_root_path(demos_root);
    {
        std::error_code ec;
        const fs::file_status root_st = fs::symlink_status(demos_root_path, ec);
        if (root_st.type() == fs::file_type::not_found) {
            ec.clear();
            fs::create_directories(demos_root_path, ec);
            if (ec) {
                if (err) *err = "cannot create demos root " + demos_root_path.string() + ": " + ec.message();
                return false;
            }
        } else if (ec) {
            if (err) *err = "cannot inspect demos root " + demos_root_path.string() + ": " + ec.message();
            return false;
        } else if (fs::is_symlink(root_st)) {
            if (err) *err = "refusing symbolic link demos root: " + demos_root_path.string();
            return false;
        } else if (!fs::is_directory(root_st)) {
            if (err) *err = "demos root is not a folder: " + demos_root_path.string();
            return false;
        }
    }

    if (!ensure_dir_no_symlinks(demos_root_path, fs::path(demo.id) / "workspace", err)) return false;
    const fs::path target = (demos_root_path / demo.id / "workspace").lexically_normal();

    if (demo.demo_dir.empty()) {
        if (!verify_source_file_no_symlinks(src_dir, fs::path("demo.toml"), kMaxManifestBytes, err)) return false;
        if (!copy_regular_file(src_dir / "demo.toml", target, fs::path("demo.toml"), err)) return false;
    }

    for (const auto& run : demo.runs) {
        if (!is_safe_relative_path(run.script) || !verify_source_file_no_symlinks(src_dir, run.script, 0, err)) return false;
        if (!copy_regular_file(src_dir / run.script, target, run.script, err)) return false;
    }

    if (!demo.run_script.empty()) {
        if (!is_safe_relative_path(demo.run_script)) {
            if (err) *err = "demo run script is not a safe relative path: " + demo.run_script;
            return false;
        }
        const fs::path rel_script(demo.run_script);
        if (!verify_source_file_no_symlinks(src_dir, rel_script, 0, err)) return false;
        if (!copy_regular_file(src_dir / rel_script, target, rel_script, err)) return false;
    }

    // Copy any sibling top-level .py helpers and .ipynb notebooks if present as regular non-symlink files.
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
            if (ends_with(fname, ".ipynb") || ends_with(fname, ".py")) {
                if (is_regular_non_symlink(p)) {
                    if (!copy_regular_file(p, target, fs::path(fname), err)) return false;
                }
            }
        }
    }

    std::size_t copied = 0;
    if (!copy_tree_regular(src_dir / "instruments", target, fs::path("instruments"), &copied, err)) return false;
    if (!copy_tree_regular(src_dir / "pieces", target, fs::path("pieces"), &copied, err)) return false;

    if (workspace_out) *workspace_out = target.string();
    return true;
}

}  // namespace caliper_host
