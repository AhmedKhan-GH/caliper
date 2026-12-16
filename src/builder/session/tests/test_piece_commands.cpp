// Tests of the sources of pieces and the piece commands (piece_commands.h,
// design/programmable-graphics.md: Piece Files, Piece Sources, Versions and
// Pins, Piece Commands): the seven commands on the library, the workspace and
// the inline pieces, the hash and the pins of program.create and
// program.patch, and a test for each refusal of a path that would leave the
// workspace's pieces folder.
#include "helpers.h"

#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/programs/pieces.h>
#include <caliper_builder/programs/sandbox.h>
#include <caliper_builder/session/events.h>
#include <caliper_builder/session/page_snapshot.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/session.h>
#include "caliper_codes.gen.h"

#include <doctest/doctest.h>

#include <fstream>
#include <set>

using namespace caliper_builder;
using namespace session_test;

namespace {

const char* const kFieldDraw =
    "@fragment\nfn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {\n"
    "    return colormap::magma(in.uv.x * params.gain);\n}\n";

// A draw-only piece with one parameter, as an agent writes it for piece.update.
json uv_field(const std::string& name = "uv_field") {
    return {{"name", name},
            {"description", "A field of the uv coordinates"},
            {"imports", {"colormap@1"}},
            {"params", {{{"name", "gain"}, {"default", 1.0}, {"min", 0.0}, {"max", 4.0}}}},
            {"draw", {{"camera", "none"}, {"passes", {{{"kind", "render"}, {"fragment", "fs"}}}}}},
            {"files", {{"draw", kFieldDraw}}}};
}

// A piece with a tensor input and a published buffer that a second piece reads.
json rows_piece() {
    return {{"name", "rows"},
            {"inputs", {{{"name", "w"}, {"kind", "tensor"}, {"rank_min", 2}, {"rank_max", 2}}}},
            {"resources", {{{"id", "row"}, {"kind", "buffer"}, {"element", "f32"}, {"count", 64}}}},
            {"derive", {{"passes", {{{"entry", "copy"}, {"writes", {"row"}}}}}}},
            {"files",
             {{"derive", "@compute @workgroup_size(64)\nfn copy(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                         "    row[id.x] = w[id.x];\n}\n"}}}};
}

json bars_piece() {
    return {{"name", "bars"},
            {"inputs", {{{"name", "values"}, {"kind", "buffer"}, {"element", "f32"}}}},
            {"draw", {{"camera", "none"}, {"passes", {{{"kind", "render"}, {"fragment", "fs"}}}}}},
            {"files",
             {{"draw", "@fragment\nfn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {\n"
                       "    return vec4<f32>(values[0], in.uv, 1.0);\n}\n"}}}};
}

std::unique_ptr<Session> piece_session(const std::string& name, std::string* workspace = nullptr) {
    const std::string ws = fresh_dir(name) + "/workspace";
    if (workspace) *workspace = ws;
    auto s = open_session(ws);
    ok(*s, "blueprint.new");
    ok(*s, "panel.create", {{"id", "world"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    return s;
}

// A small library for the commands that read it: one piece, two versions.
const PieceLibrary& test_library() {
    static const std::string v1 =
        "name = \"glow\"\nversion = 1\ndescription = \"A glow\"\n\n[draw]\ncamera = \"none\"\n"
        "passes = [{ kind = \"render\", fragment = \"fs\" }]\n";
    static const std::string v2 =
        "name = \"glow\"\nversion = 2\ndescription = \"A brighter glow\"\n\n[draw]\ncamera = \"none\"\n"
        "passes = [{ kind = \"render\", fragment = \"fs\" }]\n";
    static const std::string draw =
        "@fragment\nfn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> { return vec4<f32>(in.uv, 0.0, 1.0); }\n";
    static const PieceLibrary library({{"lib/colormap/1.wgsl", "// x\n"},
                                       {"pieces/glow/1/draw.wgsl", draw},
                                       {"pieces/glow/1/piece.toml", v1},
                                       {"pieces/glow/2/draw.wgsl", draw},
                                       {"pieces/glow/2/piece.toml", v2},
                                       {"pieces/stray/1/piece.toml", "name = \"other\"\n"}});
    return library;
}

CommandOutput with_library(const std::string& name, const json& args, const blueprint::Blueprint& blueprint,
                           const std::string& workspace) {
    CommandInvocation inv;
    inv.name = name;
    inv.args = args;
    const CommandDescriptor* d = find_command_descriptor(name);
    REQUIRE(d);
    CommandContext ctx{inv, *d};
    return piece_command(ctx, blueprint, workspace, test_library());
}

bool has_code(const json& messages, const std::string& code) {
    for (const json& m : messages)
        if (m.value("code", "") == code) return true;
    return false;
}

PageSnapshot read_page_snapshot(const json& reply) {
    PageSnapshotDecode decoded = page_snapshot_from_json(reply);
    REQUIRE_MESSAGE(decoded.ok(), decoded.why);
    return std::move(decoded.snapshot);
}

void check_snapshot_refusal(const PageSnapshot& snapshot, const char* code) {
    REQUIRE(snapshot.blueprint_text);
    REQUIRE(snapshot.pieces.size() == 1);
    const SnapshotPiece& piece = snapshot.pieces.front();
    CHECK(piece.name == "uv_field");
    CHECK(piece.version == 1);
    CHECK(piece.error.code == code);
    CHECK(piece.manifest.empty());
    CHECK(piece.files.empty());
}

}  // namespace

TEST_CASE("pieces: piece.check checks a piece alone and gives its hash and messages by file") {
    auto s = piece_session("piece_check");
    json r = ok(*s, "piece.check", {{"piece", uv_field()}});
    CHECK(r["ok"] == true);
    CHECK(r["hash"].get<std::string>().rfind("sha256:", 0) == 0);
    json bad = uv_field();
    bad["files"]["draw"] = std::string(kFieldDraw) + "fn caliper_x() {}\n";
    r = ok(*s, "piece.check", {{"piece", bad}});
    CHECK(r["ok"] == false);
    REQUIRE(has_code(r["messages"], "program.reserved_name"));
    for (const json& m : r["messages"])
        if (m["code"] == "program.reserved_name") {
            CHECK(m["file"] == "draw.wgsl");
            CHECK(m["line"] == 5);
        }
    bad = uv_field();
    bad["files"]["draw"] = "fn f() -> vec4<f32> { return colormap::plasma(0.5); }\n";
    r = ok(*s, "piece.check", {{"piece", bad}});
    CHECK(has_code(r["messages"], "piece.unknown_import"));
    bad = uv_field();
    bad["draw"]["passes"][0]["target"] = "glow";
    r = ok(*s, "piece.check", {{"piece", bad}});
    CHECK(has_code(r["messages"], "program.bad_pass"));
    bad = uv_field();
    bad["hash"] = "sha256:" + std::string(64, '0');
    r = ok(*s, "piece.check", {{"piece", bad}});
    CHECK(has_code(r["messages"], "piece.hash_mismatch"));
}

// A derive half of six tensor inputs, two counted resources and one plain resource: eleven
// storage buffers, of which pass `a` binds eight and pass `b` four. With `wide`, pass `a` also
// writes r2 and binds nine.
json wide_derive(bool wide) {
    json inputs = json::array();
    for (int i = 0; i < 6; ++i) inputs.push_back({{"name", "t" + std::to_string(i)}, {"kind", "tensor"}});
    std::string derive =
        "@compute @workgroup_size(64)\nfn a(@builtin(global_invocation_id) id: vec3<u32>) {\n"
        "    let v = t0[id.x] + t1[id.x] + t2[id.x] + t3[id.x] + t4[id.x] + t5[id.x];\n"
        "    r0[atomicAdd(&r0_count, 1u)] = v;\n";
    if (wide) derive += "    r2[id.x] = v;\n";
    derive += "}\n@compute @workgroup_size(64)\nfn b(@builtin(global_invocation_id) id: vec3<u32>) {\n"
              "    r1[atomicAdd(&r1_count, 1u)] = r0[id.x];\n    r2[id.x] = r0[id.x] * 2.0;\n}\n";
    return {{"name", "wide"},
            {"inputs", inputs},
            {"resources",
             {{{"id", "r0"}, {"kind", "buffer"}, {"element", "f32"}, {"count", 64}, {"counted", true}},
              {{"id", "r1"}, {"kind", "buffer"}, {"element", "f32"}, {"count", 64}, {"counted", true}},
              {{"id", "r2"}, {"kind", "buffer"}, {"element", "f32"}, {"count", 64}}}},
            {"derive", {{"passes", {{{"entry", "a"}, {"writes", {"r0"}}}, {{"entry", "b"}, {"writes", {"r1", "r2"}}}}}}},
            {"files", {{"derive", derive}}}};
}

TEST_CASE("pieces: piece.check binds each derive pass alone, at most 8 storage buffers, and no workgroup memory") {
    if (!programs::compiler_available()) {
        MESSAGE("skipped: this build has no WGSL compiler, so piece.check compiles no pass");
        return;
    }
    auto s = piece_session("piece_check_passes");
    // Eleven storage buffers in the piece, eight and four in its passes.
    json r = ok(*s, "piece.check", {{"piece", wide_derive(false)}});
    INFO(r.dump());
    CHECK(r["ok"] == true);
    REQUIRE(r["passes"].size() == 2);
    CHECK(r["passes"][0]["ok"] == true);
    CHECK(r["passes"][1]["ok"] == true);
    // Nine in pass a: refused there, with its place, and pass b stays ok.
    r = ok(*s, "piece.check", {{"piece", wide_derive(true)}});
    CHECK(r["ok"] == false);
    REQUIRE(has_code(r["messages"], "program.over_web_limits"));
    for (const json& m : r["messages"])
        if (m["code"] == "program.over_web_limits") CHECK(m["where"] == "derive.passes[0]");
    CHECK(r["passes"][0]["ok"] == false);
    CHECK(r["passes"][1]["ok"] == true);
    // A derive pass entry that derive.wgsl lacks.
    json missing = wide_derive(false);
    missing["derive"]["passes"][1]["entry"] = "c";
    r = ok(*s, "piece.check", {{"piece", missing}});
    CHECK(r["ok"] == false);
    CHECK(has_code(r["messages"], "program.compile_failed"));

    // var<workgroup> in a derive pass and in a compute pass of the draw half.
    json shared = rows_piece();
    shared["files"]["derive"] =
        "var<workgroup> part: array<f32, 64>;\n@compute @workgroup_size(64)\n"
        "fn copy(@builtin(local_invocation_index) i: u32) {\n    part[i] = w[i];\n    workgroupBarrier();\n"
        "    row[i] = part[63u - i];\n}\n";
    r = ok(*s, "piece.check", {{"piece", shared}});
    CHECK(r["ok"] == false);
    CHECK(has_code(r["messages"], "program.workgroup_memory"));
    json drawn = {{"name", "sums"},
                  {"draw",
                   {{"camera", "none"},
                    {"buffers", {{{"id", "acc"}, {"element", "f32"}, {"count", 64}}}},
                    {"passes",
                     {{{"kind", "compute"}, {"entry", "sum"}, {"writes", {"acc"}}},
                      {{"kind", "render"}, {"fragment", "fs"}}}}}},
                  {"files",
                   {{"draw",
                     "var<workgroup> part: array<f32, 64>;\n@compute @workgroup_size(64)\n"
                     "fn sum(@builtin(local_invocation_index) i: u32) {\n    part[i] = f32(i);\n"
                     "    workgroupBarrier();\n    acc[i] = part[63u - i];\n}\n"
                     "@fragment\nfn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {\n"
                     "    return vec4<f32>(acc[0], in.uv, 1.0);\n}\n"}}}};
    r = ok(*s, "piece.check", {{"piece", drawn}});
    CHECK(r["ok"] == false);
    REQUIRE(has_code(r["messages"], "program.workgroup_memory"));
    for (const json& m : r["messages"])
        if (m["code"] == "program.workgroup_memory") CHECK(m["where"] == "draw.passes[0]");
    // The same pass without workgroup memory checks.
    drawn["files"]["draw"] =
        "@compute @workgroup_size(64)\nfn sum(@builtin(local_invocation_index) i: u32) {\n    acc[i] = f32(i);\n}\n"
        "@fragment\nfn fs(in: CaliperFullscreen) -> @location(0) vec4<f32> {\n"
        "    return vec4<f32>(acc[0], in.uv, 1.0);\n}\n";
    r = ok(*s, "piece.check", {{"piece", drawn}});
    INFO(r.dump());
    CHECK(r["ok"] == true);
}

TEST_CASE("pieces: piece.update writes the next version, and saved versions never change") {
    std::string ws;
    auto s = piece_session("piece_update", &ws);
    json r = ok(*s, "piece.update", {{"piece", uv_field()}});
    CHECK(r["version"] == 1);
    CHECK(r["path"] == "pieces/uv_field/1");
    const std::string hash1 = r["hash"];
    CHECK(fs::exists(ws + "/pieces/uv_field/1/piece.toml"));
    CHECK(read_text(ws + "/pieces/uv_field/1/draw.wgsl") == kFieldDraw);
    CHECK(read_text(ws + "/pieces/uv_field/1/piece.toml").find(hash1) != std::string::npos);
    json next = uv_field();
    next["params"][0]["default"] = 2.0;
    r = ok(*s, "piece.update", {{"piece", next}});
    CHECK(r["version"] == 2);
    CHECK(r["hash"] != hash1);
    next["version"] = 2;
    CHECK(err(*s, "piece.update", {{"piece", next}}) == "piece.exists");
    next["version"] = 1;
    CHECK(err(*s, "piece.update", {{"piece", next}}) == "piece.exists");
    json bad = uv_field();
    bad["files"]["draw"] = "@group(0) @binding(9) var<uniform> u: f32;\n";
    CHECK(err(*s, "piece.update", {{"piece", bad}}) == "program.binding_not_allowed");

    r = ok(*s, "piece.show", {{"name", "uv_field"}});
    CHECK(r["from"] == "workspace");
    CHECK(r["piece"]["version"] == 2);
    CHECK(r["path"] == "pieces/uv_field/2");
    CHECK(r["piece"]["files"]["draw"] == kFieldDraw);
    r = ok(*s, "piece.show", {{"name", "uv_field"}, {"version", 1}, {"from", "workspace"}});
    CHECK(r["piece"]["hash"] == hash1);
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 3}}) == "piece.not_found");

    r = ok(*s, "piece.list", {{"from", "workspace"}});
    REQUIRE(r["pieces"].size() == 2);
    CHECK(r["pieces"][1]["version"] == 2);
    CHECK(r["pieces"][0]["params"] == json::array({"gain"}));
    CHECK(r["pieces"][0]["draws"] == true);
    std::set<std::string> modules;
    for (const json& m : r["modules"]) modules.insert(m.get<std::string>());
    CHECK(modules == std::set<std::string>{"camera@1", "colormap@1", "easing@1", "pick@1", "pick@2"});
}

TEST_CASE("pieces: piece.update writes a sample whose bytes match its shape") {
    std::string ws;
    auto s = piece_session("piece_sample", &ws);
    json p = rows_piece();
    p["sample"] = {{{"input", "w"}, {"shape", {2, 2}}, {"data", "AACAPwAAAEAAAEBAAACAQA=="}}};  // 1, 2, 3, 4
    ok(*s, "piece.update", {{"piece", p}});
    CHECK(fs::file_size(ws + "/pieces/rows/1/sample/w.bin") == 16);
    ok(*s, "piece.copy", {{"from", "workspace"}, {"name", "rows"}, {"as", "fork_rows"}});
    json next = p;
    next["sample"][0].erase("data");
    ok(*s, "piece.update", {{"base_version", 1}, {"piece", next}});
    const auto sample = read_text(ws + "/pieces/rows/1/sample/w.bin");
    CHECK(read_text(ws + "/pieces/fork_rows/1/sample/w.bin") == sample);
    CHECK(read_text(ws + "/pieces/rows/2/sample/w.bin") == sample);
    p["sample"][0]["shape"] = {2, 3};
    CHECK(err(*s, "piece.update", {{"piece", p}}) == "piece.bad_manifest");
    p["sample"][0]["data"] = "not base64!";
    CHECK(err(*s, "piece.update", {{"piece", p}}) == "piece.bad_manifest");
}

TEST_CASE("pieces: a write leaves the half-written versions of other processes on the workspace alone") {
    std::string ws;
    auto s = piece_session("piece_tmp", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});
    // Another app process on the same workspace writes version 2 under every name that a counter of its own
    // could give; a write of this process never removes one of them.
    const fs::path dir = fs::path(ws) / "pieces" / "uv_field";
    for (int k = 0; k <= 512; ++k) {
        const fs::path other = dir / (".tmp-2-" + std::to_string(k));
        REQUIRE(fs::create_directory(other));
        std::ofstream(other / "piece.toml") << "half";
    }
    json next = uv_field();
    next["params"][0]["default"] = 2.0;
    CHECK(ok(*s, "piece.update", {{"piece", next}})["version"] == 2);
    int left = 0;
    for (const auto& entry : fs::directory_iterator(dir))
        left += entry.path().filename().string().rfind(".tmp-", 0) == 0;
    CHECK(left == 513);   // its own temporary folder became version 2, and no other one went
    int intact = 0;
    for (int k = 0; k <= 512; ++k)
        intact += read_text((dir / (".tmp-2-" + std::to_string(k)) / "piece.toml").string()) == "half";
    CHECK(intact == 513);
    CHECK(fs::exists(dir / "2" / "piece.toml"));
}

TEST_CASE("pieces: names and versions that would leave the pieces folder are refused") {
    std::string ws;
    auto s = piece_session("piece_names", &ws);
    for (const char* name : {"../x", "..", "/etc", "a/b", "UV", ".hidden"}) {
        CAPTURE(name);
        CHECK(err(*s, "piece.show", {{"name", name}}) == "command.invalid_args");
        CHECK(err(*s, "piece.remove", {{"name", name}, {"version", 1}}) == "command.invalid_args");
        json p = uv_field();
        p["name"] = name;
        CHECK(err(*s, "piece.update", {{"piece", p}}) == "command.invalid_args");
    }
    const blueprint::Blueprint empty;
    for (const char* name : {"../x", "..", "a/../../b", "x\\y"}) {
        CAPTURE(name);
        CHECK(find_piece(test_library(), ws, empty, blueprint::PieceFrom::workspace, name, std::nullopt).error.code ==
              "piece.bad_name");
    }
    CHECK(find_piece(test_library(), ws, empty, blueprint::PieceFrom::workspace, "uv", 0).error.code == "piece.bad_name");
    CHECK(!fs::exists(ws + "/x"));
}

#ifndef _WIN32
TEST_CASE("pieces: a link anywhere in the pieces folder is refused, and nothing outside is read or removed") {
    std::string ws;
    auto s = piece_session("piece_links", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});
    const std::string outside = fresh_dir("piece_links_outside");
    write_text(outside + "/secret.wgsl", "fn secret() {}\n");
    // A piece folder that is a link to a copy outside the workspace.
    fs::create_directories(outside + "/copy");
    fs::copy(ws + "/pieces/uv_field/1", outside + "/copy/1", fs::copy_options::recursive);
    fs::create_directory_symlink(outside + "/copy", ws + "/pieces/linked");
    const blueprint::Blueprint empty;
    CHECK(find_piece(test_library(), ws, empty, blueprint::PieceFrom::workspace, "linked", 1).error.code ==
          "piece.bad_path");
    // A version folder that is a link.
    fs::create_directory_symlink(outside + "/copy/1", ws + "/pieces/uv_field/7");
    CHECK(find_piece(test_library(), ws, empty, blueprint::PieceFrom::workspace, "uv_field", 7).error.code ==
          "piece.bad_path");
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 7}}) == "piece.bad_path");
    // A file of a version that is a link to a file outside.
    fs::create_directories(ws + "/pieces/uv_field/8");
    fs::copy(ws + "/pieces/uv_field/1/piece.toml", ws + "/pieces/uv_field/8/piece.toml");
    fs::create_symlink(outside + "/secret.wgsl", ws + "/pieces/uv_field/8/draw.wgsl");
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 8}}) == "piece.bad_path");
    // A link in the sample folder.
    fs::create_directories(ws + "/pieces/uv_field/9/sample");
    fs::copy(ws + "/pieces/uv_field/1/piece.toml", ws + "/pieces/uv_field/9/piece.toml");
    fs::copy(ws + "/pieces/uv_field/1/draw.wgsl", ws + "/pieces/uv_field/9/draw.wgsl");
    fs::create_symlink(outside + "/secret.wgsl", ws + "/pieces/uv_field/9/sample/w.bin");
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 9}}) == "piece.bad_path");
    // Removing a version removes the link, never the file it names.
    fs::remove(ws + "/pieces/uv_field/7");
    ok(*s, "piece.remove", {{"name", "uv_field"}, {"version", 9}});
    CHECK(!fs::exists(ws + "/pieces/uv_field/9"));
    CHECK(fs::exists(outside + "/secret.wgsl"));
    CHECK(err(*s, "piece.remove", {{"name", "linked"}, {"version", 1}}) == "piece.bad_path");
    CHECK(fs::exists(outside + "/copy/1/draw.wgsl"));
    // A cleanup that cannot unlink a child must still remove the whole public version.
    ok(*s, "piece.update", {{"piece", uv_field("retired")}});
    fs::path locked = fs::path(ws) / "pieces/retired/1/locked";
    fs::create_directory(locked);
    write_text((locked / "child").string(), "retained");
    fs::permissions(locked, fs::perms::owner_read | fs::perms::owner_exec);
    ok(*s, "piece.remove", {{"name", "retired"}, {"version", 1}});
    CHECK_FALSE(fs::exists(locked.parent_path()));
    CHECK(err(*s, "piece.show", {{"name", "retired"}, {"version", 1}}) == "piece.not_found");
    // Restore test-directory permissions if the operating system denied cleanup.
    for (const auto& entry : fs::directory_iterator(fs::path(ws) / "pieces")) {
        auto child = entry.path() / "removed/locked";
        if (fs::is_directory(child)) fs::permissions(child, fs::perms::owner_all);
    }
    // The pieces folder itself as a link.
    const std::string ws2 = fresh_dir("piece_links_root") + "/workspace";
    fs::create_directories(ws2);
    fs::create_directory_symlink(outside + "/copy", ws2 + "/pieces");
    auto s2 = open_session(ws2);
    CHECK(err(*s2, "piece.show", {{"name", "uv_field"}, {"from", "workspace"}}) == "piece.bad_path");
    CHECK(err(*s2, "piece.update", {{"piece", uv_field()}}) == "piece.bad_path");
    CHECK(!fs::exists(outside + "/copy/uv_field"));
}
#endif

TEST_CASE("pieces: a saved version whose manifest, size or hash changed is refused") {
    std::string ws;
    auto s = piece_session("piece_tamper", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});
    ok(*s, "piece.update", {{"piece", uv_field()}});
    write_text(ws + "/pieces/uv_field/2/draw.wgsl", std::string(kFieldDraw) + "// changed\n");
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 2}}) == "piece.hash_mismatch");
    write_text(ws + "/pieces/uv_field/2/draw.wgsl", std::string(70000, ' '));
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 2}}) == "piece.bad_path");
    std::string manifest = read_text(ws + "/pieces/uv_field/1/piece.toml");
    manifest.replace(manifest.find("version = 1"), 11, "version = 5");
    write_text(ws + "/pieces/uv_field/1/piece.toml", manifest);
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 1}}) == "piece.bad_manifest");
    write_text(ws + "/pieces/uv_field/3/draw.wgsl", kFieldDraw);
    CHECK(err(*s, "piece.show", {{"name", "uv_field"}, {"version", 3}}) == "piece.bad_manifest");
}

namespace {

// A saved version as its folder holds it, put into a memory form of the workspace.
void put_folder(MemoryWorkspacePieces& memory, const std::string& ws, const std::string& name, std::uint32_t version) {
    const std::string folder = ws + "/pieces/" + name + "/" + std::to_string(version);
    std::map<std::string, std::string> files;
    for (const char* file : blueprint::kPieceFiles)
        if (fs::exists(folder + "/" + file)) files[file] = read_text(folder + "/" + file);
    memory.put(name, version, fs::exists(folder + "/piece.toml") ? read_text(folder + "/piece.toml") : std::string(), files);
}

// Both forms give the same answer: the same error, or the same piece with its hash, files and path.
void same_answer(const FoundPiece& folder, const FoundPiece& memory) {
    CHECK(memory.error.code == folder.error.code);
    CHECK(memory.error.message == folder.error.message);
    CHECK(memory.error.where == folder.error.where);
    CHECK(memory.from == folder.from);
    CHECK(memory.path == folder.path);
    CHECK(memory.piece.hash == folder.piece.hash);
    CHECK(memory.piece.files == folder.piece.files);
    CHECK(memory.piece == folder.piece);
}

}  // namespace

// The browser module holds the workspace's pieces in memory (MemoryWorkspacePieces), as the page's
// snapshot carries them, and resolves pins through it as the app resolves them through the folder.
TEST_CASE("pieces: the memory form of the workspace answers as the folder form") {
    std::string ws;
    auto s = piece_session("piece_memory", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});
    json next = uv_field();
    next["params"][0]["default"] = 2.0;
    const std::string hash2 = ok(*s, "piece.update", {{"piece", next}})["hash"];
    const WorkspaceFolderPieces folder(ws);
    MemoryWorkspacePieces memory;
    put_folder(memory, ws, "uv_field", 1);
    put_folder(memory, ws, "uv_field", 2);
    REQUIRE(memory.size() == 2);

    same_answer(folder.find("uv_field", 1), memory.find("uv_field", 1));
    same_answer(folder.find("uv_field", std::nullopt), memory.find("uv_field", std::nullopt));
    CHECK(memory.find("uv_field", std::nullopt).piece.version == 2);
    same_answer(folder.find("uv_field", 3), memory.find("uv_field", 3));
    CHECK(memory.find("uv_field", 3).error.code == "piece.not_found");
    same_answer(folder.find("absent", std::nullopt), memory.find("absent", std::nullopt));
    CHECK(memory.find("absent", std::nullopt).error.code == "piece.not_found");

    // A pin resolves through either form alike: found, missing, or another hash than the pin's.
    const auto open = s->open_blueprint();
    REQUIRE(open);
    const blueprint::Blueprint& bp = open->blueprint;
    blueprint::PieceRef pin{"uv_field", 2, hash2, blueprint::PieceFrom::workspace};
    same_answer(resolve_pin(PieceLibrary::builtin(), folder, bp, pin), resolve_pin(PieceLibrary::builtin(), memory, bp, pin));
    CHECK(resolve_pin(PieceLibrary::builtin(), memory, bp, pin).error.ok());
    pin.version = 3;
    same_answer(resolve_pin(PieceLibrary::builtin(), folder, bp, pin), resolve_pin(PieceLibrary::builtin(), memory, bp, pin));
    CHECK(resolve_pin(PieceLibrary::builtin(), memory, bp, pin).error.code == "piece.missing");
    pin.version = 1;
    same_answer(resolve_pin(PieceLibrary::builtin(), folder, bp, pin), resolve_pin(PieceLibrary::builtin(), memory, bp, pin));
    CHECK(resolve_pin(PieceLibrary::builtin(), memory, bp, pin).error.code == "piece.hash_mismatch");

    // A changed file, a manifest that names another version and a folder without a manifest.
    write_text(ws + "/pieces/uv_field/2/draw.wgsl", std::string(kFieldDraw) + "// changed\n");
    put_folder(memory, ws, "uv_field", 2);
    same_answer(folder.find("uv_field", 2), memory.find("uv_field", 2));
    CHECK(memory.find("uv_field", 2).error.code == "piece.hash_mismatch");
    std::string manifest = read_text(ws + "/pieces/uv_field/1/piece.toml");
    manifest.replace(manifest.find("version = 1"), 11, "version = 5");
    write_text(ws + "/pieces/uv_field/1/piece.toml", manifest);
    put_folder(memory, ws, "uv_field", 1);
    same_answer(folder.find("uv_field", 1), memory.find("uv_field", 1));
    CHECK(memory.find("uv_field", 1).error.code == "piece.bad_manifest");
}

TEST_CASE("pieces: the library is read-only; piece.copy forks it into the workspace as version 1") {
    std::string ws;
    auto s = piece_session("piece_copy", &ws);
    const blueprint::Blueprint open = s->open_blueprint()->blueprint;
    REQUIRE(test_library().pieces().size() == 2);  // the stray manifest names another folder
    CommandOutput r = with_library("piece.show", {{"name", "glow"}}, open, ws);
    REQUIRE(r.error.ok());
    CHECK(r.result["from"] == "library");
    CHECK(r.result["piece"]["version"] == 2);
    CHECK(r.result["path"] == "caliper://library/pieces/glow/2/");
    r = with_library("piece.copy", {{"name", "glow"}, {"version", 1}, {"as", "my_glow"}}, open, ws);
    REQUIRE_MESSAGE(r.error.ok(), r.error.message);
    CHECK(r.result["version"] == 1);
    CHECK(r.result["path"] == "pieces/my_glow/1");
    CHECK(fs::exists(ws + "/pieces/my_glow/1/draw.wgsl"));
    CHECK(with_library("piece.copy", {{"name", "glow"}, {"as", "my_glow"}}, open, ws).error.code == "piece.exists");
    CHECK(with_library("piece.copy", {{"name", "dim"}}, open, ws).error.code == "piece.not_found");
    CHECK(with_library("piece.remove", {{"name", "glow"}, {"version", 1}}, open, ws).error.code == "piece.read_only");
    ok(*s, "piece.update", {{"piece", uv_field("glow")}});
    CHECK(with_library("piece.remove", {{"from", "library"}, {"name", "glow"}, {"version", 1}}, open, ws).error.code ==
          "piece.read_only");
    ok(*s, "piece.remove", {{"from", "workspace"}, {"name", "glow"}, {"version", 1}});
    r = with_library("piece.list", json::object(), open, ws);
    REQUIRE(r.error.ok());
    CHECK(r.result["pieces"].size() == 3);
    r = with_library("piece.list", {{"from", "library"}, {"match", "glo"}}, open, ws);
    CHECK(r.result["pieces"].size() == 2);
    CHECK(err(*s, "piece.remove", {{"name", "nothing"}, {"version", 1}}) == "piece.not_found");
}

TEST_CASE("pieces: program.create pins a workspace piece with its hash and checks its bindings") {
    std::string ws;
    auto s = piece_session("piece_pins", &ws);
    const std::string hash = ok(*s, "piece.update", {{"piece", uv_field()}})["hash"];
    ok(*s, "program.create",
       {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"},
        {"params", {{"gain", 2.0}}}});
    const blueprint::Blueprint created = s->open_blueprint()->blueprint;
    const blueprint::Program* p = created.find_program("field");
    REQUIRE(p);
    REQUIRE(p->piece);
    CHECK(p->piece->hash == hash);
    CHECK(p->piece->version == 1);
    json status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["kind"] == "piece");
    CHECK(status["programs"][0]["piece"]["hash"] == hash);

    CHECK(err(*s, "program.create", {{"id", "a"}, {"piece", {{"name", "gone"}, {"from", "workspace"}}}, {"panel", "world"}}) ==
          "piece.missing");
    CHECK(err(*s, "program.create",
              {{"id", "a"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}, {"hash", "sha256:" + std::string(64, 'a')}}},
               {"panel", "world"}}) == "piece.hash_mismatch");
    CHECK(err(*s, "program.create", {{"id", "a"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}}) ==
          "blueprint.missing_key");
    CHECK(err(*s, "program.create",
              {{"id", "a"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"},
               {"params", {{"brightness", 1.0}}}}) == "program.params_mismatch");
    CHECK(err(*s, "program.create",
              {{"id", "a"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"},
               {"bind", {{"extra", "live:x"}}}}) == "piece.bad_binding");
    CHECK(err(*s, "program.create",
              {{"id", "a"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"},
               {"wgsl", "fn f() {}"}}) == "program.form_mixed");

    // A tensor input bound once, and a buffer input bound to a published buffer with its layout.
    ok(*s, "piece.update", {{"piece", rows_piece()}});
    ok(*s, "piece.update", {{"piece", bars_piece()}});
    CHECK(err(*s, "program.create", {{"id", "rows"}, {"piece", {{"name", "rows"}, {"from", "workspace"}}}}) ==
          "piece.bad_binding");
    ok(*s, "program.create",
       {{"id", "rows"}, {"piece", {{"name", "rows"}, {"from", "workspace"}}}, {"bind", {{"w", "live:w"}}}});
    CHECK(err(*s, "program.create",
              {{"id", "bars"}, {"piece", {{"name", "bars"}, {"from", "workspace"}}}, {"panel", "world"},
               {"bind", {{"values", "program:rows/nothing"}}}}) == "piece.bad_binding");
    ok(*s, "program.create",
       {{"id", "bars"}, {"piece", {{"name", "bars"}, {"from", "workspace"}}}, {"panel", "world"},
        {"bind", {{"values", "program:rows/row"}}}});
    // An optional input may stay unbound; the hash covers the key, and a bound optional input
    // is still checked. (The draw runtime's tests cover an unbound buffer input.)
    json loose = rows_piece();
    loose["name"] = "loose_rows";
    loose["inputs"].push_back({{"name", "v"}, {"kind", "tensor"}, {"dtype", "i32"}, {"optional", true}});
    const std::string loose_hash = ok(*s, "piece.update", {{"piece", loose}})["hash"];
    json strict = loose;
    strict["name"] = "strict_rows";
    strict["inputs"][1].erase("optional");
    ok(*s, "piece.update", {{"piece", strict}});
    ok(*s, "program.create",
       {{"id", "loose"}, {"piece", {{"name", "loose_rows"}, {"from", "workspace"}}}, {"bind", {{"w", "live:w"}}}});
    CHECK(s->open_blueprint()->blueprint.find_program("loose")->piece->hash == loose_hash);
    CHECK(err(*s, "program.create",
              {{"id", "strict"}, {"piece", {{"name", "strict_rows"}, {"from", "workspace"}}}, {"bind", {{"w", "live:w"}}}}) ==
          "piece.bad_binding");
    CHECK(err(*s, "program.create",
              {{"id", "loose2"}, {"piece", {{"name", "loose_rows"}, {"from", "workspace"}}},
               {"bind", {{"w", "live:w"}, {"v", "program:rows/row"}}}}) == "piece.bad_binding");

    // program.patch pins the next version, with its hash.
    json next = uv_field();
    next["params"][0]["default"] = 3.0;
    const std::string hash2 = ok(*s, "piece.update", {{"piece", next}})["hash"];
    CHECK(s->open_blueprint()->blueprint.programs[0].piece->hash == hash);
    ok(*s, "program.patch", {{"id", "field"}, {"patch", {{"piece", {{"name", "uv_field"}, {"version", 2}, {"from", "workspace"}}}}}});
    CHECK(s->open_blueprint()->blueprint.programs[0].piece->hash == hash2);
    CHECK(err(*s, "piece.remove", {{"name", "uv_field"}, {"version", 2}}) == "piece.in_use");
    ok(*s, "instrument.save", {{"id", "field_view"}});
    ok(*s, "blueprint.new");
    const json listed = ok(*s, "piece.list", {{"from", "workspace"}, {"match", "uv_field"}});
    CHECK(listed["pieces"][0]["instruments"] == json::array());
    CHECK(listed["pieces"][1]["instruments"] == json::array({"field_view"}));
    CHECK(listed["pieces"][1]["pinned_by"].empty());
    CHECK(err(*s, "piece.remove", {{"name", "uv_field"}, {"version", 2}}) == "piece.in_use");
    const auto broken = fs::path(ws) / "instruments" / "broken";
    fs::create_directories(broken);
    write_text((broken / "broken.caliper.toml").string(), "[instrument");
    const json partial = ok(*s, "piece.list", {{"from", "workspace"}, {"match", "uv_field"}});
    CHECK(partial["pieces"] == listed["pieces"]);
    CHECK(partial.at("usage_warning").get<std::string>().find("broken") != std::string::npos);
    CHECK(err(*s, "piece.remove", {{"name", "uv_field"}, {"version", 1}}) == "instrument.not_blueprint");
    fs::remove_all(broken);
    ok(*s, "instrument.open", {{"id", "field_view"}});
    CHECK(err(*s, "piece.remove", {{"name", "uv_field"}, {"version", 1}}) == "piece.in_use");
    // Restored undo history still pins version 1 after the workspace reopens.
    s.reset();
    s = open_session(ws);
    CHECK(err(*s, "piece.remove", {{"name", "uv_field"}, {"version", 1}}) == "piece.in_use");
    const auto unused = ok(*s, "piece.update", {{"piece", next}}).at("version");
    ok(*s, "piece.remove", {{"name", "uv_field"}, {"version", unused}});
    CHECK(err(*s, "program.patch", {{"id", "field"}, {"patch", {{"piece", {{"name", "uv_field"}, {"version", unused}, {"from", "workspace"}}}}}}) ==
          "piece.missing");
}

TEST_CASE("pieces: a version reachable only by undo or redo keeps its source") {
    auto s = piece_session("piece_history_pins");
    const json v1 = {{"name", "uv_field"}, {"version", 1}};
    const json v2 = {{"name", "uv_field"}, {"version", 2}};
    const auto hash1 = ok(*s, "piece.update", {{"piece", uv_field()}})["hash"];
    ok(*s, "program.create", {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});
    auto next = uv_field();
    next["description"] = "Second version";
    const auto hash2 = ok(*s, "piece.update", {{"base_version", 1}, {"piece", next}})["hash"];
    CHECK(err(*s, "piece.remove", v1) == "piece.in_use");
    ok(*s, "history.undo");
    CHECK(ok(*s, "piece.show", v1)["piece"]["hash"] == hash1);
    CHECK(err(*s, "piece.remove", v2) == "piece.in_use");
    ok(*s, "history.redo");
    CHECK(ok(*s, "piece.show", v2)["piece"]["hash"] == hash2);
}

TEST_CASE("pieces: two cameras in one panel are refused by the editor and named by blueprint.validate") {
    std::string ws;
    auto s = piece_session("piece_cameras", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});   // camera none
    json orbit = uv_field("orbit_field");
    orbit["draw"]["camera"] = "orbit";
    ok(*s, "piece.update", {{"piece", orbit}});
    ok(*s, "panel.create", {{"id", "side"}, {"primitive", "scene"}, {"bind", {{"scene", "live:model"}}}});
    const json flat_pin = {{"name", "uv_field"}, {"from", "workspace"}};
    const json orbit_pin = {{"name", "orbit_field"}, {"from", "workspace"}};

    // One camera in a panel, and another camera in another panel, pass.
    ok(*s, "program.create", {{"id", "flat"}, {"piece", flat_pin}, {"panel", "world"}});
    ok(*s, "program.create", {{"id", "flat_too"}, {"piece", flat_pin}, {"panel", "world"}});
    ok(*s, "program.create", {{"id", "round"}, {"piece", orbit_pin}, {"panel", "side"}});
    CHECK(ok(*s, "blueprint.validate")["valid"] == true);

    // Another camera in the same panel is refused before it applies, by create and by patch.
    CHECK(err(*s, "program.create", {{"id", "round_too"}, {"piece", orbit_pin}, {"panel", "world"}}) ==
          "program.camera_conflict");
    CHECK(err(*s, "program.patch", {{"id", "round"}, {"patch", {{"panel", "world"}}}}) == "program.camera_conflict");
    CHECK(s->open_blueprint()->blueprint.programs.size() == 3);

    // blueprint.validate names the later program of a conflict in a text and in the open blueprint.
    std::string text = ok(*s, "blueprint.get")["text"];
    const std::string side = "panel = \"side\"";
    REQUIRE(text.find(side) != std::string::npos);
    REQUIRE(text.find(side) == text.rfind(side));
    text.replace(text.find(side), side.size(), "panel = \"world\"");
    auto conflict = [](const json& result) {
        CHECK(result["valid"] == false);
        REQUIRE(result["errors"].size() == 1);
        CHECK(result["errors"][0]["code"] == "program.camera_conflict");
        CHECK(result["errors"][0]["where"] == "program[2].piece");
    };
    conflict(ok(*s, "blueprint.validate", {{"text", text}}));
    ok(*s, "blueprint.set_text", {{"text", text}});
    conflict(ok(*s, "blueprint.validate"));
}

TEST_CASE("pieces: program.create with inline adds the piece, and piece.save extracts it in one undo step") {
    std::string ws;
    auto s = piece_session("piece_inline", &ws);
    ok(*s, "program.create", {{"id", "field"}, {"inline", uv_field("inline_field")}, {"panel", "world"}});
    blueprint::Blueprint open = s->open_blueprint()->blueprint;  // a copy
    REQUIRE(open.pieces.size() == 1);
    const blueprint::Program* p = open.find_program("field");
    REQUIRE(p);
    CHECK(p->piece->from == blueprint::PieceFrom::inline_piece);
    CHECK(!p->piece->hash.empty());
    json r = ok(*s, "piece.list", {{"from", "inline"}});
    REQUIRE(r["pieces"].size() == 1);
    CHECK(r["pieces"][0]["pinned_by"] == json::array({"field"}));
    r = ok(*s, "piece.show", {{"name", "inline_field"}, {"from", "inline"}});
    CHECK(r["path"].is_null());
    json other = uv_field("inline_field");
    other["description"] = "Another";
    CHECK(err(*s, "program.create", {{"id", "g"}, {"inline", other}, {"panel", "world"}}) == "piece.exists");

    r = ok(*s, "piece.save", {{"name", "inline_field"}, {"dry_run", true}});
    CHECK(r["applied"] == false);
    CHECK(!fs::exists(ws + "/pieces/inline_field/1"));
    r = ok(*s, "piece.save", {{"name", "inline_field"}});
    CHECK(r["programs"] == json::array({"field"}));
    CHECK(r["path"] == "pieces/inline_field/1");
    CHECK(fs::exists(ws + "/pieces/inline_field/1/draw.wgsl"));
    open = s->open_blueprint()->blueprint;
    CHECK(open.pieces.empty());
    CHECK(open.find_program("field")->piece->from == blueprint::PieceFrom::workspace);
    CHECK(open.find_program("field")->piece->hash == r["hash"]);
    ok(*s, "history.undo");
    open = s->open_blueprint()->blueprint;
    CHECK(open.pieces.size() == 1);
    CHECK(open.find_program("field")->piece->from == blueprint::PieceFrom::inline_piece);
    CHECK(err(*s, "piece.save", {{"name", "inline_field"}}) == "piece.exists");
    CHECK(err(*s, "piece.save", {{"name", "nothing"}}) == "piece.not_found");
}

TEST_CASE("pieces: a blueprint that pins a missing or changed piece opens, and its program is refused") {
    std::string ws;
    auto s = piece_session("piece_refused", &ws);
    const std::string hash = ok(*s, "piece.update", {{"piece", uv_field()}})["hash"];
    ok(*s, "program.create",
       {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});
    write_text(ws + "/pinned.blueprint.toml", blueprint::to_toml(s->open_blueprint()->blueprint));
    write_text(ws + "/pieces/uv_field/1/draw.wgsl", std::string(kFieldDraw) + "// changed\n");
    const std::uint64_t cursor = s->events().latest();
    ok(*s, "blueprint.open", {{"path", "pinned.blueprint.toml"}});
    REQUIRE(s->open_blueprint());
    const EventRead read = s->events().read(cursor, EventFilter{}, 64);
    bool refused = false;
    for (const Event& e : read.events)
        if (e.kind == EventKind::program && e.fields.value("change", "") == "refused" &&
            e.fields.value("program", "") == "field")
            refused = e.fields.value("code", "") == "piece.hash_mismatch";
    CHECK(refused);
    json status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["state"] == "refused");
    CHECK(status["programs"][0]["error"]["code"] == "piece.hash_mismatch");
    fs::remove_all(ws + "/pieces/uv_field");
    status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["error"]["code"] == "piece.missing");
    CHECK(hash.size() == 71);
}

// A pin needs its hash. The editor writes it only into the pins of
// program.create and program.patch, thus a hand-written pin without one opens
// and refuses its program with blueprint.missing_key, which is no hash mismatch;
// program.patch with the same pin writes the hash.
TEST_CASE("pieces: a blueprint file whose pin has no hash opens, and its program is refused as a missing key") {
    std::string ws;
    auto s = piece_session("piece_no_hash", &ws);
    ok(*s, "piece.update", {{"piece", uv_field()}});
    ok(*s, "program.create",
       {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});
    blueprint::Blueprint saved = s->open_blueprint()->blueprint;
    REQUIRE(saved.programs.size() == 1);
    REQUIRE(saved.programs[0].piece);
    CHECK(!saved.programs[0].piece->hash.empty());
    saved.programs[0].piece->hash.clear();
    const std::string text = blueprint::to_toml(saved);
    CHECK(text.find("sha256:") == std::string::npos);
    write_text(ws + "/unhashed.blueprint.toml", text);
    const std::uint64_t cursor = s->events().latest();
    ok(*s, "blueprint.open", {{"path", "unhashed.blueprint.toml"}});
    REQUIRE(s->open_blueprint());
    std::string code;
    for (const Event& e : s->events().read(cursor, EventFilter{}, 64).events)
        if (e.kind == EventKind::program && e.fields.value("change", "") == "refused" &&
            e.fields.value("program", "") == "field")
            code = e.fields.value("code", "");
    CHECK(code == "blueprint.missing_key");
    json status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["state"] == "refused");
    CHECK(status["programs"][0]["error"]["code"] == "blueprint.missing_key");
    ok(*s, "program.patch",
       {{"id", "field"}, {"patch", {{"piece", {{"name", "uv_field"}, {"version", 1}, {"from", "workspace"}}}}}});
    REQUIRE(s->open_blueprint()->blueprint.programs[0].piece);
    CHECK(s->open_blueprint()->blueprint.programs[0].piece->hash.size() == 71);
    status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["state"] != "refused");
}

TEST_CASE("page.snapshot checks the workspace pin when the deferred reply is written") {
    std::string ws;
    auto s = piece_session("snapshot_piece_pin", &ws);
    const std::string hash = ok(*s, "piece.update", {{"piece", uv_field()}})["hash"];
    ok(*s, "program.create",
       {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});

    const std::string folder = ws + "/pieces/uv_field/1/";
    const std::string manifest = read_text(folder + "piece.toml");
    write_text(folder + "piece.toml", manifest + "\n# A comment outside the piece hash\n");
    const PageSnapshot first = read_page_snapshot(ok(*s, "page.snapshot", json::object(), CommandOrigin::viewer));
    REQUIRE(first.pieces.size() == 1);
    const SnapshotPiece& piece = first.pieces.front();
    CHECK_FALSE(piece.error);
    CHECK(piece.files.at("draw.wgsl") == kFieldDraw);
    CHECK(piece.manifest.find("outside the piece hash") == std::string::npos);
    MemoryWorkspacePieces memory;
    memory.put(piece.name, piece.version, piece.manifest, piece.files);
    const FoundPiece decoded = memory.find(piece.name, piece.version);
    REQUIRE_FALSE(decoded.error);
    CHECK(decoded.piece.hash == hash);

    const json known = {{"known_blueprint", first.blueprint_version}, {"known_frame", first.frame_version}};
    const CommandResult deferred = invoke(*s, "page.snapshot", known, CommandOrigin::viewer);
    REQUIRE(deferred.ok);
    REQUIRE(deferred.deferred);
    // Replace the stored piece with another valid file set at the same name and version.
    blueprint::PieceParse replacement = blueprint::piece_from_toml(manifest);
    REQUIRE(replacement.ok());
    replacement.piece.hash.clear();
    write_text(folder + "piece.toml", blueprint::piece_to_toml(replacement.piece));
    write_text(folder + "draw.wgsl", std::string(kFieldDraw) + "// revised source\n");

    const PageSnapshot refused = read_page_snapshot(command_result_value(deferred));
    check_snapshot_refusal(refused, "piece.hash_mismatch");
    CHECK(refused.blueprint_version != first.blueprint_version);
    CHECK_FALSE(refused.frame);

    write_text(folder + "piece.toml", manifest);
    write_text(folder + "draw.wgsl", kFieldDraw);
    const PageSnapshot repaired = read_page_snapshot(ok(*s, "page.snapshot", {{"known_blueprint", refused.blueprint_version}},
                                                         CommandOrigin::viewer));
    CHECK(repaired.blueprint_version == first.blueprint_version);
    REQUIRE(repaired.pieces.size() == 1);
    CHECK_FALSE(repaired.pieces.front().error);
    const PageSnapshot same = read_page_snapshot(ok(*s, "page.snapshot", known, CommandOrigin::viewer));
    CHECK_FALSE(same.blueprint_text);
    CHECK_FALSE(same.frame);
}

TEST_CASE("page.snapshot refuses unreviewed or unpinned workspace files in both open and saved instruments") {
    std::string ws;
    auto s = piece_session("snapshot_piece_provenance", &ws);
    const std::string hash = ok(*s, "piece.update", {{"piece", uv_field()}})["hash"];
    ok(*s, "program.create",
       {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});
    const json saved = ok(*s, "instrument.save", {{"id", "field_view"}});
    const std::string file = ws + "/" + saved.at("blueprint").get<std::string>();
    blueprint::Blueprint bp = s->open_blueprint()->blueprint;
    bp.provenance.foreign = true;
    bp.provenance.from = "external";
    const json named = {{"instrument", "field_view"}};

    SUBCASE("Foreign workspace pin") {
        write_text(file, blueprint::to_toml(bp));
        ok(*s, "blueprint.new");
        const PageSnapshot closed = read_page_snapshot(ok(*s, "page.snapshot", named, CommandOrigin::viewer));
        CHECK_FALSE(closed.open_in_app);
        check_snapshot_refusal(closed, "program.needs_review");

        ok(*s, "instrument.open", {{"id", "field_view"}});
        const CommandResult unreviewed = invoke(*s, "page.snapshot", named, CommandOrigin::viewer);
        REQUIRE(unreviewed.ok);
        REQUIRE(unreviewed.deferred);
        REQUIRE(s->approve_foreign_piece("program:field", hash).ok());
        const PageSnapshot prior = read_page_snapshot(command_result_value(unreviewed));
        CHECK(prior.open_in_app);
        check_snapshot_refusal(prior, "program.needs_review");
        const PageSnapshot reviewed = read_page_snapshot(ok(*s, "page.snapshot", named, CommandOrigin::viewer));
        REQUIRE(reviewed.pieces.size() == 1);
        CHECK_FALSE(reviewed.pieces.front().error);
        CHECK(reviewed.pieces.front().files.at("draw.wgsl") == kFieldDraw);
    }

    SUBCASE("Workspace pin with no hash") {
        bp.provenance = {};
        REQUIRE(bp.programs.front().piece);
        bp.programs.front().piece->hash.clear();
        write_text(file, blueprint::to_toml(bp));
        ok(*s, "blueprint.new");
        check_snapshot_refusal(read_page_snapshot(ok(*s, "page.snapshot", named, CommandOrigin::viewer)), "blueprint.missing_key");
        ok(*s, "instrument.open", {{"id", "field_view"}});
        check_snapshot_refusal(read_page_snapshot(ok(*s, "page.snapshot", named, CommandOrigin::viewer)), "blueprint.missing_key");
    }
}

namespace {

struct ViewerHost : DrawStatusHost {
    std::vector<ProgramStatus> items;
    std::vector<ProgramStatus> status() const override { return items; }
};

struct Events : EventSink {
    std::vector<Event> got;
    std::uint64_t push(Event event) override {
        got.push_back(std::move(event));
        return got.size();
    }
};

}  // namespace

TEST_CASE("pieces: program.status takes an instance's draw object from the viewer's draw host, and events name the half") {
    auto s = piece_session("piece_draw_status");
    ok(*s, "piece.update", {{"piece", uv_field()}});
    ok(*s, "program.create", {{"id", "field"}, {"piece", {{"name", "uv_field"}, {"from", "workspace"}}}, {"panel", "world"}});
    // Without a host that draws it, the manifest gives the limits.
    json status = ok(*s, "program.status", {{"id", "field"}});
    CHECK(status["programs"][0]["draw"]["state"] == "waiting");
    CHECK(status["programs"][0]["draw"]["frame_ms"].is_null());
    CHECK(status["programs"][0]["draw"]["draws"] == 0);
    CHECK(status["programs"][0]["draw"]["instances"] == 0);
    CHECK(status["programs"][0]["draw"]["warning"].is_null());

    ViewerHost viewer;
    ProgramStatus item;
    item.id = "field";
    item.kind = "piece";
    item.host = "viewer";
    item.half = "draw";
    DrawStatus d;
    d.state = "running";
    d.frame_ms = 6.5;
    d.frame_limit_ms = 4;
    d.memory_bytes = 1024;
    d.memory_limit_bytes = 64u << 20;
    d.resource_step = 120;
    d.draws = 3;
    d.instances = 41;
    d.warning = ProgramError{"program.draw_over_time", "field: draw pass 0 (fs) took 6.5 ms a frame, above its 4 ms", 0, 0};
    d.warning_where = "draw.passes[0]";
    item.draw = d;
    viewer.items = {item};
    s->set_draw_host(&viewer);
    status = ok(*s, "program.status", {{"id", "field"}});
    const json& draw = status["programs"][0]["draw"];
    CHECK(draw["state"] == "running");
    CHECK(draw["frame_ms"] == 6.5);
    CHECK(draw["memory_bytes"] == 1024);
    CHECK(draw["resource_step"] == 120);
    CHECK(draw["draws"] == 3);
    CHECK(draw["instances"] == 41);
    CHECK(draw["error"].is_null());
    CHECK(draw["warning"]["code"] == "program.draw_over_time");
    CHECK(draw["warning"]["where"] == "draw.passes[0]");
    s->set_draw_host(nullptr);

    // The event of an instance's half names the half and its pass; another program's has neither.
    Events events;
    item.state = "running";
    item.pass = 0;
    push_program_event(events, item, "warned");
    ProgramStatus plain;
    plain.id = "rows";
    push_program_event(events, plain, "compiled");
    REQUIRE(events.got.size() == 2);
    CHECK(events.got[0].fields["half"] == "draw");
    CHECK(events.got[0].fields["pass"] == 0);
    CHECK(!events.got[1].fields.contains("half"));
    CHECK(!events.got[1].fields.contains("pass"));
    // Both keys leave through the events' JSON, which keeps only the keys of the kind.
    const json out = event_json(events.got[0]);
    CHECK(out["change"] == "warned");
    CHECK(out["half"] == "draw");
    CHECK(out["pass"] == 0);
    CHECK(out["code"] == "program.draw_over_time");
}

TEST_CASE("pieces: selection.set picks an item of a program that pins a workspace piece") {
    auto s = piece_session("piece_pick_workspace");
    const json piece = {
        {"name", "picked_rows"},
        {"imports", {"pick@1"}},
        {"inputs", {{{"name", "w"}, {"kind", "tensor"}, {"rank_min", 2}, {"rank_max", 2}}}},
        {"resources", {{{"id", "rows"}, {"kind", "buffer"}, {"struct", "Row"}, {"fields", {"row: u32", "norm: f32"}}, {"count", 4}}}},
        {"derive", {{"passes", {{{"entry", "run"}, {"writes", {"rows"}}}}}}},
        {"draw",
         {{"camera", "none"},
          {"passes", {{{"kind", "render"}, {"fragment", "fs"}, {"pick", true}}}},
          {"pick", {{"resource", "rows"}, {"fields", {"row", "norm"}}}}}},
        {"files",
         {{"derive", "@compute @workgroup_size(4)\nfn run(@builtin(global_invocation_id) id: vec3<u32>) {\n"
                     "    rows[id.x] = Row(id.x, w[id.x]);\n}\n"},
          {"draw", "@fragment\nfn fs(in: CaliperFullscreen) -> CaliperPicked {\n    var out: CaliperPicked;\n"
                   "    out.color = vec4<f32>(rows[0].norm, in.uv, 1.0);\n    out.id = pick::id(0u);\n    return out;\n}\n"}}}};
    ok(*s, "piece.update", {{"piece", piece}});
    ok(*s, "program.create",
       {{"id", "rows"}, {"piece", {{"name", "picked_rows"}, {"from", "workspace"}}}, {"panel", "world"},
        {"bind", {{"w", "live:w"}}}});
    struct Row {
        std::uint32_t row;
        float norm;
    };
    const std::vector<Row> rows = {{0, 0.5f}, {1, 0.75f}, {2, 1.0f}, {3, 1.25f}};
    ResourceVersion v;
    v.step = 10;
    v.count = 4;
    v.stride = sizeof(Row);
    const auto* b = reinterpret_cast<const std::uint8_t*>(rows.data());
    v.bytes = std::make_shared<const std::vector<std::uint8_t>>(b, b + rows.size() * sizeof(Row));
    s->history().append_resource("rows", "rows", 4, {}, v);
    const json r = ok(*s, "selection.set", {{"panel", "world"}, {"program", "rows"}, {"item", 1}});
    CHECK(r["fields"]["program"] == "rows");
    CHECK(r["fields"]["item"] == 1);
    CHECK(r["fields"]["row"] == 1);
    CHECK(r["fields"]["norm"] == 0.75);
    // The pick event keeps its program and item in the events' JSON.
    Event pick;
    pick.kind = EventKind::pick;
    pick.fields = r["fields"];
    const json out = event_json(pick);
    CHECK(out["program"] == "rows");
    CHECK(out["item"] == 1);
}

TEST_CASE("pieces: every piece of the built-in library passes piece.check, each pass composed and compiled") {
    const PieceLibrary& lib = PieceLibrary::builtin();
    REQUIRE(!lib.pieces().empty());
    for (const blueprint::Piece& p : lib.pieces()) {
        CAPTURE(p.name);
        json j = json::parse(programs::canonical_manifest(p));
        json files = json::object();
        for (const auto& [file, text] : p.files) files[file.substr(0, file.find('.'))] = text;
        j["files"] = files;
        const json r = check_piece_json(j, false, nullptr);
        CHECK_MESSAGE(r["ok"] == true, r["messages"].dump());
    }
}

TEST_CASE("pieces: program.create and program.patch target ui panels with at most one program per ui panel") {
    auto s = piece_session("piece_ui_target");
    ok(*s, "panel.create", {{"id", "controls"}, {"primitive", "ui"}, {"bind", json::object()}});
    ok(*s, "panel.create", {{"id", "inspector"}, {"primitive", "ui"}, {"bind", json::object()}});

    const json ui_piece = {
        {"name", "ui_demo"},
        {"description", "Minimal UI piece"},
        {"ui", {{"frame_ms", 4.0}}},
        {"files",
         {{"ui", "--!strict\nlocal function draw(_ctx: UiContext): ()\n    ui.text(\"ok\")\nend\nreturn { draw = draw }\n"}}},
    };
    ok(*s, "piece.update", {{"piece", ui_piece}});
    const json ui_pin = {{"name", "ui_demo"}, {"from", "workspace"}};

    // A UI piece targeting a scene panel is refused.
    CHECK(err(*s, "program.create", {{"id", "bad_scene"}, {"piece", ui_pin}, {"panel", "world"}}) ==
          programs::kProgramBadTarget);

    // Creating one UI program on a ui panel succeeds and writes its hash.
    ok(*s, "program.create", {{"id", "p1"}, {"piece", ui_pin}, {"panel", "controls"}});
    blueprint::Blueprint open = s->open_blueprint()->blueprint;
    const blueprint::Program* p1 = open.find_program("p1");
    REQUIRE(p1);
    CHECK(p1->panel == std::optional<std::string>("controls"));
    REQUIRE(p1->piece);
    CHECK(!p1->piece->hash.empty());

    // A second program targeting the same ui panel is refused.
    CHECK(err(*s, "program.create", {{"id", "p2"}, {"piece", ui_pin}, {"panel", "controls"}}) ==
          programs::kProgramBadTarget);

    // Patching the existing program on the same ui panel succeeds.
    ok(*s, "program.patch", {{"id", "p1"}, {"patch", {{"title", "Controls UI"}}}});
    open = s->open_blueprint()->blueprint;
    REQUIRE(open.find_program("p1"));
    CHECK(open.find_program("p1")->title == std::optional<std::string>("Controls UI"));

    // Creating a second program on a different ui panel succeeds, but moving it onto the occupied ui panel fails.
    ok(*s, "program.create", {{"id", "p2"}, {"piece", ui_pin}, {"panel", "inspector"}});
    CHECK(err(*s, "program.patch", {{"id", "p2"}, {"patch", {{"panel", "controls"}}}}) ==
          programs::kProgramBadTarget);

    // One or more [draw] programs may share a ui panel alongside its [ui] program.
    ok(*s, "piece.update", {{"piece", uv_field()}});
    const json draw_pin = {{"name", "uv_field"}, {"from", "workspace"}};
    ok(*s, "program.create", {{"id", "d1"}, {"piece", draw_pin}, {"panel", "controls"}});
    ok(*s, "program.create", {{"id", "d2"}, {"piece", draw_pin}, {"panel", "controls"}});
    open = s->open_blueprint()->blueprint;
    REQUIRE(open.find_program("d1"));
    REQUIRE(open.find_program("d2"));
    CHECK(open.find_program("d1")->panel == std::optional<std::string>("controls"));
    CHECK(open.find_program("d2")->panel == std::optional<std::string>("controls"));

    // A derive-only piece (neither ui nor draw) cannot target a ui panel.
    const json derive_only_piece = {
        {"name", "derive_only"},
        {"inputs", {{{"name", "w"}, {"kind", "tensor"}, {"rank_min", 2}, {"rank_max", 2}}}},
        {"resources", {{{"id", "out_buf"}, {"kind", "buffer"}, {"struct", "Out"}, {"fields", {"v: f32"}}, {"count", 4}}}},
        {"derive", {{"passes", {{{"entry", "run"}, {"writes", {"out_buf"}}}}}}},
        {"files", {{"derive", "@compute @workgroup_size(4)\nfn run(@builtin(global_invocation_id) id: vec3<u32>) {\n    out_buf[id.x] = Out(w[id.x]);\n}\n"}}},
    };
    ok(*s, "piece.update", {{"piece", derive_only_piece}});
    CHECK(err(*s, "program.create",
              {{"id", "bad_derive"},
               {"piece", {{"name", "derive_only"}, {"from", "workspace"}}},
               {"panel", "controls"},
               {"bind", {{"w", "live:w"}}}}) == programs::kProgramBadTarget);
}

TEST_CASE("pieces: piece.check and blueprint.validate pass the MNIST pieces and instruments and flag mnist_dashboard") {
    const fs::path repo_root = fs::path(CALIPER_BUILDER_SOURCE_DIR).parent_path().parent_path();
    const fs::path mnist_ws = repo_root / "examples" / "mnist";
    const fs::path dash_ws = repo_root / "tests" / "fixtures" / "mnist_dashboard";

    auto copy_pieces_into = [](const fs::path& src_pieces, const fs::path& dst_ws) {
        fs::create_directories(dst_ws / "pieces");
        fs::copy(src_pieces, dst_ws / "pieces", fs::copy_options::recursive | fs::copy_options::overwrite_existing);
    };
    auto warning_codes = [](const std::vector<blueprint::Diagnostic>& ds) -> std::set<std::string> {
        std::set<std::string> out;
        for (const blueprint::Diagnostic& d : ds) {
            CHECK_FALSE(d.is_error());
            out.insert(d.code);
        }
        return out;
    };
    auto lint_warning_codes_from_json = [](const json& warnings) -> std::set<std::string> {
        std::set<std::string> out;
        for (const json& w : warnings) {
            const std::string code = w.value("code", "");
            if (code.rfind("piece.ui_lint_", 0) == 0 || code.rfind("blueprint.lint_", 0) == 0) {
                out.insert(code);
            }
        }
        return out;
    };
    auto load_piece_json = [](const fs::path& piece_dir) -> json {
        const std::string manifest = read_text((piece_dir / "piece.toml").string());
        blueprint::PieceParse parsed = blueprint::piece_from_toml(manifest);
        REQUIRE_MESSAGE(parsed.ok(), piece_dir.string());
        json j = blueprint::to_json(parsed.piece);
        j.erase("hash");
        j["files"] = {{"ui", read_text((piece_dir / "ui.luau").string())}};
        return j;
    };

    // 1. The exemplar pieces pass piece.check with ok == true and zero warnings.
    struct GoodPiece {
        const char* name;
        int version;
    };
    const GoodPiece kGoodPieces[] = {
        {"mnist_class_axes", 1},
        {"mnist_class_axes", 4},
        {"mnist_class_axes", 5},
        {"mnist_class_axes", 7},
        {"mnist_class_axes", 8},
        {"mnist_digit_inspector", 1},
        {"mnist_digit_inspector", 4},
        {"mnist_digit_inspector", 5},
        {"digit_draw_pad", 1},
        {"conv_layer_maps", 1},
        {"pool_and_channel_detail", 1},
        {"dense_layer_response", 1},
        {"morph_boundary_stage", 3},
        {"morph_boundary_stage", 4},
        {"morph_boundary_stage", 5},
        {"morph_digit_selector", 2},
        {"morph_digit_selector", 3},
        {"digit_draw_pad", 4},
        {"conv_layer_maps", 2},
        {"pool_and_channel_detail", 2},
        {"dense_layer_response", 2},
        {"mnist_transform_probe", 4},
        {"mnist_transform_probe", 5},
        {"mnist_transform_probe", 6},
        {"mnist_transform_probe", 7},
        {"mnist_transform_probe", 8},
        {"mnist_probe_scores", 1},
        {"mnist_probe_scores", 2},
        {"mnist_probe_scores", 3},
        {"mnist_probe_scores", 4},
        {"spatial_robustness", 1},
        {"spatial_robustness", 2},
        {"robustness_chart", 1},
        {"stroke_evidence", 1},
    };
    for (const GoodPiece& piece : kGoodPieces) {
        CAPTURE(piece.name);
        CAPTURE(piece.version);
        const json r = check_piece_json(
            load_piece_json(mnist_ws / "pieces" / piece.name / std::to_string(piece.version)), false, nullptr);
        CHECK_MESSAGE(r["ok"] == true, r["messages"].dump());
        CHECK_MESSAGE(r["messages"].empty(), r["messages"].dump());
    }

    // 2. Old M9 dashboard pieces pass ok == true in piece.check while emitting expected UI lint warnings.
    {
        const json r = check_piece_json(load_piece_json(dash_ws / "pieces" / "mnist_training_control" / "1"), false, nullptr);
        CHECK(r["ok"] == true);
#if defined(CALIPER_HAVE_UI_VM)
        std::set<std::string> codes;
        for (const json& m : r["messages"]) {
            CHECK(m["severity"] == "warning");
            CHECK(m["file"] == "ui.luau");
            CHECK(m["line"].get<int>() >= 1);
            codes.insert(m["code"].get<std::string>());
        }
        CHECK(codes == std::set<std::string>{
                           caliper_codes::kPieceUiLintStockChartStack,
                           caliper_codes::kPieceUiLintButtonPanel,
                           caliper_codes::kPieceUiLintRawColor,
                           caliper_codes::kPieceUiLintRawSpacing,
                       });
#endif
    }
    {
        const json r = check_piece_json(load_piece_json(dash_ws / "pieces" / "mnist_probe_digits" / "1"), false, nullptr);
        CHECK(r["ok"] == true);
#if defined(CALIPER_HAVE_UI_VM)
        std::set<std::string> codes;
        for (const json& m : r["messages"]) {
            CHECK(m["severity"] == "warning");
            CHECK(m["file"] == "ui.luau");
            CHECK(m["line"].get<int>() >= 1);
            codes.insert(m["code"].get<std::string>());
        }
        CHECK(codes == std::set<std::string>{caliper_codes::kPieceUiLintDiscreteFilterTable,
                                              caliper_codes::kPieceUiLintRawSpacing});
#endif
    }

    // 3. All five exemplar blueprints pass lint and validation with zero UI lint warnings.
    const fs::path good_ws = fs::path(fresh_dir("ui_lint_good")) / "workspace";
    copy_pieces_into(mnist_ws / "pieces", good_ws);
    auto good_session = open_session(good_ws.string());

    const fs::path kGoodBlueprints[] = {
        mnist_ws / "instruments" / "class_separation" / "class_separation.blueprint.toml",
        mnist_ws / "instruments" / "stroke_evidence" / "stroke_evidence.blueprint.toml",
        mnist_ws / "instruments" / "decision_boundary" / "decision_boundary.blueprint.toml",
        mnist_ws / "instruments" / "digit_occlusion" / "digit_occlusion.blueprint.toml",
        mnist_ws / "instruments" / "spatial_robustness" / "spatial_robustness.blueprint.toml",
    };
    for (const fs::path& bp_path : kGoodBlueprints) {
        CAPTURE(bp_path.string());
        const std::string text = read_text(bp_path.string());
        const blueprint::ParseResult parsed = blueprint::parse_toml(text);
        REQUIRE_MESSAGE(parsed.ok(), bp_path.string());
        const auto direct = lint_blueprint_ui(PieceLibrary::builtin(), mnist_ws.string(), parsed.blueprint);
        const std::string first_msg =
            direct.empty() ? std::string() : (direct[0].code + ": " + direct[0].message);
        CHECK_MESSAGE(direct.empty(), first_msg);

        const json validated = ok(*good_session, "blueprint.validate", {{"text", text}});
        CHECK(validated["valid"] == true);
        CHECK_MESSAGE(lint_warning_codes_from_json(validated["warnings"]).empty(), validated["warnings"].dump());
    }

    // 4. Old M9 mnist_dashboard.blueprint.toml emits blueprint.lint_no_continuous_link + all 3 piece lint codes
    //    when the UI VM is built (and avoids false positives when CALIPER_HAVE_UI_VM is absent).
    {
        const fs::path bp_path = dash_ws / "mnist_dashboard.blueprint.toml";
        const std::string text = read_text(bp_path.string());
        const blueprint::ParseResult parsed = blueprint::parse_toml(text);
        REQUIRE_MESSAGE(parsed.ok(), bp_path.string());

        const fs::path bad_ws = fs::path(fresh_dir("ui_lint_dash")) / "workspace";
        copy_pieces_into(dash_ws / "pieces", bad_ws);
        auto dash_session = open_session(bad_ws.string());
        const auto direct = lint_blueprint_ui(PieceLibrary::builtin(), dash_ws.string(), parsed.blueprint);
        const json validated = ok(*dash_session, "blueprint.validate", {{"text", text}});
        CHECK(validated["valid"] == true);
#if defined(CALIPER_HAVE_UI_VM)
        const std::set<std::string> expected{
            caliper_codes::kBlueprintLintNoContinuousLink,
            caliper_codes::kPieceUiLintStockChartStack,
            caliper_codes::kPieceUiLintButtonPanel,
            caliper_codes::kPieceUiLintDiscreteFilterTable,
            caliper_codes::kPieceUiLintRawColor,
            caliper_codes::kPieceUiLintRawSpacing,
        };
        CHECK(warning_codes(direct) == expected);
        CHECK(lint_warning_codes_from_json(validated["warnings"]) == expected);
#else
        CHECK(warning_codes(direct).empty());
        CHECK(lint_warning_codes_from_json(validated["warnings"]).empty());
#endif
    }

    // 5. A synthetic blueprint without a continuous link triggers blueprint.lint_no_continuous_link,
    //    and the same blueprint with a linked slider clears it.
    {
        const std::string head =
            "caliper_blueprint = 4\n"
            "[instrument]\ntitle = \"Link\"\n"
            "[[source]]\nid = \"raw\"\ncatalog = \"live:acts\"\n"
            "[[source]]\nid = \"sliced\"\nfrom = \"raw\"\n"
            "  [[source.transform]]\n  op = \"slice\"\n  axis = 0\n  index = { state = \"layer\" }\n"
            "[[state]]\nid = \"layer\"\ntype = \"integer\"\ndefault = 0\nmin = 0\nmax = 8\n";
        const std::string panels = "[[panel]]\nid = \"p1\"\nprimitive = \"heatmap\"\nbind = { values = \"sliced\" }\n";
        const blueprint::ParseResult without = blueprint::parse_toml(head + panels);
        REQUIRE(without.ok());
        CHECK(warning_codes(lint_blueprint_ui(PieceLibrary::builtin(), "", without.blueprint)) ==
              std::set<std::string>{caliper_codes::kBlueprintLintNoContinuousLink});
        const blueprint::ParseResult with = blueprint::parse_toml(
            head + "[[control]]\nid = \"layer_slider\"\nkind = \"slider\"\nbind = \"state:layer\"\n"
                   "options = { min = 0, max = 8 }\n" + panels);
        REQUIRE(with.ok());
        CHECK(warning_codes(lint_blueprint_ui(PieceLibrary::builtin(), "", with.blueprint)).empty());
    }

    // 6. Piece embedding > 128 numeric constants triggers piece.ui_lint_baked_data in piece.check and blueprint.validate.
    {
        std::string arr;
        for (int i = 0; i < 200; ++i) {
            if (i > 0) arr += ", ";
            arr += (i % 2 == 0 ? "-" : "") + std::to_string(i) + ".5";
        }
        const std::string luau =
            "--!strict\n"
            "local BAKED: { number } = { " + arr + " }\n"
            "return {\n"
            "    draw = function(_ctx: UiContext): ()\n"
            "        local inp = canvas.begin(\"c\", 200, 120)\n"
            "        if inp.dragging then state.set(\"v\", inp.x) end\n"
            "        canvas.text(4, 4, tostring(#BAKED), theme.text)\n"
            "        canvas.finish()\n"
            "    end,\n"
            "}\n";
        const json piece_j = {
            {"name", "baked_snap"},
            {"version", 1},
            {"ui", {{"frame_ms", 16.0}}},
            {"files", {{"ui", luau}}},
        };
        const json r = check_piece_json(piece_j, false, nullptr);
        CHECK(r["ok"] == true);
#if defined(CALIPER_HAVE_UI_VM)
        std::set<std::string> codes;
        for (const json& m : r["messages"]) {
            CHECK(m["severity"] == "warning");
            CHECK(m["file"] == "ui.luau");
            codes.insert(m["code"].get<std::string>());
        }
        CHECK(codes == std::set<std::string>{caliper_codes::kPieceUiLintBakedData});
#endif

        blueprint::Piece piece;
        piece.name = "baked_snap";
        piece.version = 1;
        piece.ui = blueprint::Ui{16.0};
        piece.files["ui.luau"] = luau;
        piece.hash = programs::piece_hash(piece);

        blueprint::Blueprint bp;
        bp.version = blueprint::kFormatVersion;
        bp.instrument.title = "Baked";
        blueprint::StateVar sv;
        sv.id = "v";
        sv.type = blueprint::StateType::number;
        sv.default_value = 0.0;
        bp.states.push_back(sv);
        blueprint::Panel panel;
        panel.id = "main";
        panel.primitive = blueprint::Primitive::ui;
        bp.panels.push_back(panel);
        bp.pieces.push_back(piece);
        blueprint::Program prog;
        prog.id = "main_ui";
        prog.panel = "main";
        prog.piece = blueprint::PieceRef{piece.name, piece.version, piece.hash, blueprint::PieceFrom::inline_piece};
        bp.programs.push_back(prog);

        const json validated = ok(*good_session, "blueprint.validate", {{"text", blueprint::to_toml(bp)}});
        CHECK(validated["valid"] == true);
#if defined(CALIPER_HAVE_UI_VM)
        CHECK(lint_warning_codes_from_json(validated["warnings"]) ==
              std::set<std::string>{caliper_codes::kPieceUiLintBakedData});
#else
        CHECK(lint_warning_codes_from_json(validated["warnings"]).empty());
#endif
    }
}
