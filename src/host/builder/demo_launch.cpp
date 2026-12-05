#include "demo_launch.h"
#include "../instrument_loader.h"
#include "../../builder/workspace_files.h"
#include "../sha256.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/piece_commands.h>

#include <algorithm>
#include <filesystem>

namespace caliper_host {
namespace cb = caliper_builder;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {
void replace_all(std::string& text, const std::string& from, const std::string& to) {
    std::size_t at = 0;
    while ((at = text.find(from, at)) != std::string::npos) {
        text.replace(at, from.size(), to);
        at += to.size();
    }
}
}  // namespace

bool prepare_demo_launch(BuiltInDemo& demo, const std::string& workspace,
                         cb::blueprint::Blueprint* capture, std::string* error) {
    try {
        std::map<std::string, std::string> ids;
        for (auto& run : demo.runs) {
            for (std::string* id : {&run.id, &run.fork_id}) {
                if (id->empty()) continue;
                const std::string original = *id;
                for (int n = 1; fs::exists(fs::path(workspace) / "runs" / *id); ++n)
                    *id = original + "-" + std::to_string(n);
                ids[original] = *id;
            }
        }
        const auto& library = cb::PieceLibrary::builtin();
        std::set<std::string> captured;
        std::vector<std::string> instruments = demo.part_ids;
        for (const auto& run : demo.runs)
            for (const auto& id : run.instruments)
                if (std::find(instruments.begin(), instruments.end(), id) == instruments.end())
                    instruments.push_back(id);
        for (const auto& instrument : instruments) {
            const fs::path folder = fs::path(workspace) / "instruments" / instrument;
            for (const auto& file : fs::directory_iterator(folder)) {
                const auto manifest_path = file.path().lexically_relative(workspace);
                if (manifest_path.stem().extension() != ".caliper" || manifest_path.extension() != ".toml") continue;
                std::string manifest_text;
                if (auto ec = caliper_workspace::read_regular(workspace, manifest_path, kMaxBlueprintManifestBytes, manifest_text)) {
                    *error = "Cannot read the manifest of " + instrument + ": " + ec.message();
                    return false;
                }
                const auto manifest = parse_manifest_text(manifest_text);
                if (!manifest.ok) { *error = manifest.error; return false; }
                if (manifest.manifest.kind != InstrumentKind::Blueprint) continue;
                const auto relative = manifest_path.parent_path() / manifest.manifest.blueprint;
                std::string original;
                if (auto ec = caliper_workspace::read_regular(workspace, relative, kMaxBlueprintFileBytes, original)) {
                    *error = "Cannot read demo instrument " + instrument + ": " + ec.message();
                    return false;
                }
                std::string text = original;
                for (const auto& [from, to] : ids)
                    if (from != to) replace_all(text, "run:" + from + "/", "run:" + to + "/");
                auto parsed = cb::blueprint::parse_toml(text);
                if (!parsed.ok()) {
                    *error = "The demo instrument does not parse: " + instrument;
                    return false;
                }
                bool changed = text != original;
                for (auto& program : parsed.blueprint.programs) {
                    std::string hash;
                    if (program.piece) {
                        auto piece = cb::find_piece(library, workspace, parsed.blueprint, program.piece->from,
                                                    program.piece->name, program.piece->version);
                        if (piece.error) { *error = piece.error.message; return false; }
                        if (!demo.runs.empty()) {
                            const auto checked = cb::check_piece_json(cb::blueprint::to_json(piece.piece), false, nullptr);
                            if (!checked.value("ok", false)) {
                                *error = "The demo piece failed validation: " + program.piece->name + ". " + checked.dump();
                                return false;
                            }
                            changed |= program.piece->hash != piece.piece.hash;
                            program.piece->hash = piece.piece.hash;
                        }
                        if (!piece.piece.derive && !piece.piece.draw) continue;
                        hash = piece.piece.hash.substr(piece.piece.hash.find(':') + 1);
                        if (program.piece->from == cb::blueprint::PieceFrom::inline_piece &&
                            std::none_of(capture->pieces.begin(), capture->pieces.end(), [&](const auto& existing) {
                                return existing.name == piece.piece.name && existing.version == piece.piece.version;
                            }))
                            capture->pieces.push_back(piece.piece);
                    } else {
                        hash = sha256_hex(program.wgsl.data(), program.wgsl.size());
                    }
                    if (!cb::programs::check_provenance(parsed.blueprint.provenance,
                            cb::blueprint::program_target(program), hash).ok() || !captured.insert(program.id).second)
                        continue;
                    capture->programs.push_back(program);
                    const auto* panel = parsed.blueprint.find_panel(program.panel.value_or(program.output.panel));
                    if (panel && !capture->find_panel(panel->id)) capture->panels.push_back(*panel);
                }
                if (changed) {
                    if (auto ec = caliper_workspace::write_regular(workspace, relative, cb::blueprint::to_toml(parsed.blueprint))) {
                        *error = "Cannot save demo instrument " + instrument + ": " + ec.message();
                        return false;
                    }
                }
            }
        }
        return true;
    } catch (const std::exception& e) {
        *error = e.what();
        return false;
    }
}

bool review_demo_run(const BuiltInDemo& demo, const std::string& instrument,
                     RunsPanel& panel, cb::ModelRunner& runner,
                     const std::function<void(const std::string&)>& restore) {
    DemoRunSpec wanted;
    if (demo.demo_dir.empty()) {
        wanted.script = demo.run_script;
        wanted.args = demo.run_args;
    } else {
        for (const auto& run : demo.runs)
            if (std::find(run.instruments.begin(), run.instruments.end(), instrument) != run.instruments.end()) wanted = run;
    }
    if (wanted.script.empty()) return true;
    for (const auto& run : runner.list()) {
        if (run.managed && ((!wanted.id.empty() && run.id == wanted.id) ||
            (wanted.id.empty() && run.script == wanted.script && run.args == wanted.args))) {
            if (restore && (run.state == "exited" || run.state == "failed")) restore(run.id);
            return true;
        }
    }
    if (panel.busy()) return false;
    json params = json::parse(wanted.params_json);
    if (!wanted.fork_id.empty()) {
        params["fork_id"] = wanted.fork_id;
        params["fork_step"] = wanted.fork_step;
        const auto fork_params = json::parse(wanted.fork_params_json);
        for (const auto& [key, value] : fork_params.items()) params["fork_" + key] = value;
    }
    std::string args;
    for (const auto& arg : wanted.args) {
        if (!args.empty()) args += ' ';
        args += json(arg).dump();
    }
    panel.set_open(true);
    panel.cancel_fork();
    panel.set_id(wanted.id);
    panel.set_script(wanted.script);
    panel.set_args(args);
    panel.set_params(cb::run_params_text(params));
    return panel.review();
}

std::string advance_demo_forks(const BuiltInDemo& demo, cb::ModelRunner& runner,
                               std::set<std::string>& attempted) {
    const auto runs = runner.list();
    for (const auto& spec : demo.runs) {
        if (spec.fork_id.empty() || attempted.count(spec.fork_id)) continue;
        for (const auto& parent : runs) {
            if (parent.id != spec.id || !parent.step || *parent.step < spec.fork_step ||
                (parent.state != "running" && parent.state != "paused" && parent.state != "finished")) continue;
            const auto id = parent.params.find("fork_id");
            const auto step = parent.params.find("fork_step");
            if (id == parent.params.end() || !id->is_string() || *id != spec.fork_id ||
                step == parent.params.end() || !step->is_number_integer() || *step != spec.fork_step) continue;
            if (std::any_of(runs.begin(), runs.end(), [&](const auto& run) { return run.id == spec.fork_id; })) {
                attempted.insert(spec.fork_id);
                continue;
            }
            cb::RunForkRequest request;
            request.parent = parent.id;
            request.id = spec.fork_id;
            request.step = spec.fork_step;
            request.require_exact_step = true;
            request.params = json::parse(spec.fork_params_json);
            for (auto& [key, value] : request.params.items()) {
                const auto approved = parent.params.find("fork_" + key);
                if (approved == parent.params.end()) return "The approved run has no fork parameter " + key + ".";
                value = *approved;
            }
            cb::RunEntry started;
            const auto error = runner.fork(request, &started);
            // The step notification can arrive before the producer saves its checkpoint.
            if (error.code == cb::kRunNotReady) continue;
            attempted.insert(spec.fork_id);
            if (error) return error.message;
        }
    }
    return {};
}
}  // namespace caliper_host
