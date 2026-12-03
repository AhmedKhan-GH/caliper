#include "demo_launch.h"

#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/session/piece_commands.h>

#include <algorithm>
#include <filesystem>
#include <fstream>

namespace caliper_host {
namespace cb = caliper_builder;
namespace fs = std::filesystem;
using nlohmann::json;

namespace {
std::string read(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), {}};
}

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
        for (const auto& run : demo.runs) {
            for (const auto& instrument : run.instruments) {
                const fs::path folder = fs::path(workspace) / "instruments" / instrument;
                for (const auto& file : fs::directory_iterator(folder)) {
                    if (file.path().filename().string().find(".blueprint.toml") == std::string::npos) continue;
                    std::string text = read(file.path());
                    for (const auto& [from, to] : ids) replace_all(text, "run:" + from + "/", "run:" + to + "/");
                    auto parsed = cb::blueprint::parse_toml(text);
                    if (!parsed.ok()) {
                        *error = "The demo instrument does not parse: " + instrument;
                        return false;
                    }
                    for (auto& program : parsed.blueprint.programs) {
                        if (!program.piece) continue;
                        auto piece = cb::find_piece(library, workspace, parsed.blueprint, program.piece->from,
                                                    program.piece->name, program.piece->version);
                        if (piece.error) { *error = piece.error.message; return false; }
                        const auto checked = cb::check_piece_json(cb::blueprint::to_json(piece.piece), false, nullptr);
                        if (!checked.value("ok", false)) {
                            *error = "The demo piece failed validation: " + program.piece->name + ". " + checked.dump();
                            return false;
                        }
                        // The installed copy owns the checked hash. The source
                        // repository stays unchanged, as in piece registration.
                        program.piece->hash = piece.piece.hash;
                        if (piece.piece.derive && captured.insert(program.id).second) {
                            capture->programs.push_back(program);
                            if (program.panel) {
                                const auto* panel = parsed.blueprint.find_panel(*program.panel);
                                if (panel && !capture->find_panel(panel->id)) capture->panels.push_back(*panel);
                            }
                        }
                    }
                    std::ofstream out(file.path(), std::ios::binary | std::ios::trunc);
                    out << cb::blueprint::to_toml(parsed.blueprint);
                    if (!out) { *error = "Cannot save demo instrument " + instrument + "."; return false; }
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
                (parent.state != "running" && parent.state != "paused")) continue;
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
