// caliper-blueprint-shot: a development tool that draws a blueprint with the blueprint
// runtime into an offscreen canvas and writes a PNG, as `caliper shot` does
// for an instrument page. It opens no window and is not installed.
//
//   caliper-blueprint-shot --workspace <dir> --instrument <id> [options]
//   caliper-blueprint-shot --blueprint <file> [--workspace <dir>] [options]
//
// Options: --size WxH (1440x900), --out <file.png> (blueprint-shot.png),
// --frames N (4), --text-scale S (1), and --tab <path>=<index>, repeated,
// to show another tab of a tabs node (the path is the node's child indices
// from the root joined by '.', "" or "root" for the root).
//
// With --instrument it reads the saved instrument instruments/<id>/ of the
// workspace, through its manifest, without changing the workspace: the blueprint
// is not made the open blueprint and no command runs. It resolves each panel over
// the workspace's loader outputs with a builder Session. A blueprint given with
// --blueprint and no workspace draws each panel's state.
#include "blueprint_runtime/blueprint_offscreen.h"
#include "blueprint_runtime/blueprint_runtime.h"

#include "export_service.h"

#if defined(__APPLE__)
#include "gfx/metal_backend.h"
#include "gfx/shaders/generated/programs_metal.h"
#endif

#include <caliper_builder/session/session.h>
#include <caliper_builder/blueprint/format.h>

#include <toml++/toml.hpp>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace blueprint = caliper_builder::blueprint;
using namespace caliper_host;

namespace {

int usage(const char* why) {
    std::fprintf(stderr, "caliper-blueprint-shot: %s\n", why);
    std::fprintf(stderr,
                 "usage: caliper-blueprint-shot (--workspace <dir> --instrument <id> | --blueprint <file> [--workspace <dir>])\n"
                 "                         [--size WxH] [--out <file.png>] [--frames N] [--text-scale S]\n"
                 "                         [--tab <path>=<index>]...\n");
    return 2;
}

int fail(const std::string& message) {
    std::fprintf(stderr, "caliper-blueprint-shot: %s\n", message.c_str());
    return 1;
}

bool read_file(const fs::path& path, std::string* out, size_t max_bytes) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec)) return false;
    if (fs::file_size(path, ec) > max_bytes) return false;
    std::ifstream in(path, std::ios::binary);
    std::stringstream ss;
    ss << in.rdbuf();
    *out = ss.str();
    return (bool)in || in.eof();
}

// The blueprint file of a saved instrument written as a blueprint, through its manifest.
bool instrument_blueprint_path(const fs::path& workspace, const std::string& id, fs::path* out, std::string* why) {
    if (!std::regex_match(id, std::regex("[a-z][a-z0-9_-]{0,63}"))) {
        *why = "the instrument id " + id + " is not a workspace id";
        return false;
    }
    const fs::path dir = workspace / "instruments" / id;
    std::string text;
    if (!read_file(dir / (id + ".caliper.toml"), &text, 64 << 10)) {
        *why = "the workspace has no instrument " + id + " (no manifest " + (dir / (id + ".caliper.toml")).string() + ")";
        return false;
    }
    toml::table parsed;
#if TOML_EXCEPTIONS
    try {
        parsed = toml::parse(text);
    } catch (const toml::parse_error&) {
        *why = "the manifest of " + id + " is not TOML";
        return false;
    }
#else
    toml::parse_result result = toml::parse(text);
    if (!result) {
        *why = "the manifest of " + id + " is not TOML";
        return false;
    }
    parsed = std::move(result).table();
#endif
    const auto kind = parsed["instrument"]["kind"].value<std::string>();
    const auto file = parsed["instrument"]["blueprint"].value<std::string>();
    if (!kind || *kind != "blueprint" || !file) {
        *why = id + " is not written as a blueprint";
        return false;
    }
    if (file->empty() || file->find('/') != std::string::npos || file->find('\\') != std::string::npos ||
        file->find("..") != std::string::npos) {
        *why = "the manifest of " + id + " names a blueprint file outside its folder";
        return false;
    }
    *out = dir / *file;
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    std::string workspace, instrument, blueprint_file, out = "blueprint-shot.png";
    int width = 1440, height = 900, frames = 4;
    float text_scale = 1.0f;
    BlueprintTabChoice tabs;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* name) -> const char* {
            if (i + 1 >= argc) return nullptr;
            (void)name;
            return argv[++i];
        };
        const char* v = nullptr;
        if (a == "--workspace" && (v = next("--workspace"))) workspace = v;
        else if (a == "--instrument" && (v = next("--instrument"))) instrument = v;
        else if (a == "--blueprint" && (v = next("--blueprint"))) blueprint_file = v;
        else if (a == "--out" && (v = next("--out"))) out = v;
        else if (a == "--frames" && (v = next("--frames"))) frames = std::atoi(v);
        else if (a == "--text-scale" && (v = next("--text-scale"))) text_scale = (float)std::atof(v);
        else if (a == "--size" && (v = next("--size"))) {
            if (std::sscanf(v, "%dx%d", &width, &height) != 2) return usage("--size takes WxH, such as 1440x900");
        } else if (a == "--tab" && (v = next("--tab"))) {
            const std::string t = v;
            const size_t eq = t.rfind('=');
            if (eq == std::string::npos) return usage("--tab takes <path>=<index>");
            std::string path = t.substr(0, eq);
            if (path == "root") path.clear();
            tabs[path] = std::atoi(t.c_str() + eq + 1);
        } else {
            return usage(("unknown or incomplete option " + a).c_str());
        }
    }
    if (instrument.empty() == blueprint_file.empty()) return usage("give either --instrument with --workspace, or --blueprint");
    if (!instrument.empty() && workspace.empty()) return usage("--instrument needs --workspace");
    if (width < 64 || height < 64 || width > 8192 || height > 8192) return usage("--size must be from 64x64 to 8192x8192");
    if (frames < 1 || frames > 120) return usage("--frames must be from 1 to 120");
    if (!(text_scale >= 0.5f && text_scale <= 4.0f)) return usage("--text-scale must be from 0.5 to 4");

    std::error_code ec;
    const fs::path out_path = fs::absolute(out, ec).lexically_normal();
    if (ec || !out_path.has_filename() || !fs::is_directory(out_path.parent_path(), ec))
        return fail("cannot write " + out + ": its folder does not exist");

    // The blueprint.
    fs::path blueprint_path = blueprint_file;
    if (!instrument.empty()) {
        std::string why;
        if (!instrument_blueprint_path(workspace, instrument, &blueprint_path, &why)) return fail(why);
    }
    std::string text;
    if (!read_file(blueprint_path, &text, 512 << 10)) return fail("cannot read the blueprint " + blueprint_path.string());
    blueprint::ParseResult parsed = blueprint::parse_toml(text);
    if (!parsed.ok()) {
        std::string first = parsed.diagnostics.empty() ? "" : parsed.diagnostics[0].code + ": " + parsed.diagnostics[0].message;
        return fail("the blueprint " + blueprint_path.string() + " does not parse: " + first);
    }

    // The data: a session over the workspace, which resolves each panel.
    std::unique_ptr<caliper_builder::Session> session;
    std::unique_ptr<SessionPanelSource> source;
    if (!workspace.empty()) {
        auto opened = caliper_builder::Session::open(workspace);
        if (opened.error) return fail("cannot open the workspace " + workspace + ": " + opened.error.message);
        session = std::move(opened.session);
        source = std::make_unique<SessionPanelSource>(*session);
    }
    caliper_builder::ValueStore local_values;
    caliper_builder::StepHistory local_history;
    if (!session) {
        local_values.reset(parsed.blueprint);
        local_history.configure(parsed.blueprint);
    }

    std::string why;
    std::unique_ptr<BlueprintOffscreen> canvas = BlueprintOffscreen::create(width, height, text_scale, &why);
    if (!canvas) return fail("cannot draw offscreen: " + why);
    struct ProgramWorkspaceReset {
        ~ProgramWorkspaceReset() { set_program_workspace({}); }
    };
    const fs::path blueprint_dir = [&]() {
        std::error_code bec;
        const fs::path abs = fs::absolute(blueprint_path, bec).lexically_normal();
        return (!bec && !abs.parent_path().empty()) ? abs.parent_path() : blueprint_path.parent_path();
    }();
    set_program_workspace([&]() -> std::string {
        if (session) return session->workspace();
        if (!workspace.empty()) return workspace;
        return blueprint_dir.string();
    });
    ProgramWorkspaceReset reset_program_workspace;
    std::vector<uint8_t> rgba;
    std::vector<std::string> bounds;
    {
        std::unique_ptr<BlueprintRuntime> runtime;
        canvas->with_context([&] {
            runtime = std::make_unique<BlueprintRuntime>(canvas->textures());
            runtime->set_source(source.get());
            runtime->set_instrument_state(
                session ? &session->values() : &local_values,
                session ? &session->history() : &local_history);
#if defined(__APPLE__)
            if (canvas->native_device() && canvas->native_queue()) {
                runtime->set_scene_layer([dev = canvas->native_device(), q = canvas->native_queue()](
                                             std::unique_ptr<caliper_gfx::Backend>* owned,
                                             caliper_gfx::Backend** gfx,
                                             const caliper_gfx::ProgramDesc** programs,
                                             std::string* err) {
                    *owned = caliper_gfx::make_metal_backend(dev, q);
                    if (!*owned) {
                        if (err) *err = "no Metal backend";
                        return false;
                    }
                    *gfx = owned->get();
                    *programs = caliper_gfx::shaders::kMetalPrograms;
                    return true;
                });
            }
#endif
            runtime->set_blueprint(parsed.blueprint);
            runtime->tabs() = tabs;
        });
        if (!canvas->render(frames, [&](const ImRect& area) { runtime->draw(area, canvas->look()); }, &rgba, &why))
            return fail(why);
        for (const auto& p : parsed.blueprint.panels)
            if (const PreparedPanel* pp = runtime->prepared(p.id)) {
                for (const auto& b : pp->bounds) bounds.push_back(p.id + ": " + b);
                if (!pp->state.ready())
                    bounds.push_back(p.id + ": " + pp->state.label + " (" + pp->state.detail + ")");
            }
        canvas->with_context([&] { runtime.reset(); });
    }
    if (!export_write_png_atomic(out_path.string(), rgba.data(), (uint32_t)width, (uint32_t)height, &why))
        return fail("cannot write " + out_path.string() + (why.empty() ? "" : ": " + why));
    std::printf("wrote %s: %s at %dx%d with the %s renderer\n", out_path.string().c_str(),
                parsed.blueprint.instrument.title.value_or("blueprint").c_str(), width, height, canvas->renderer_name());
    for (const auto& b : bounds) std::printf("  %s\n", b.c_str());
    canvas.reset();
    set_program_workspace({});
    if (session) session->close();
    return 0;
}
