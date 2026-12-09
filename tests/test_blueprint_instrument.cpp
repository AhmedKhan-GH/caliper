// Blueprint-based instruments in the loader (docs/instruments/manifest.md):
// a folder with a manifest of kind "blueprint" and a blueprint, and no library. The
// loader finds them in the search folders, their subfolders and the open
// workspace's instruments/ folder, chooses one copy per id by the usual rules,
// checks what is cheap when it lists them, validates the blueprint in full with
// the blueprint library at launch and in check_blueprint(), and never opens or calls
// anything for them. A build without the builder lists them as refused; that
// path runs in caliper_loader_noblueprint_tests (test_blueprint_instrument_noblueprint.cpp).
#include <doctest/doctest.h>
#include "instrument_loader.h"
#include "blueprint_instrument_fixture.h"
#include "test_temp.h"
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
namespace fs = std::filesystem;
using namespace caliper_host;
using caliper_test::kInvalidBlueprint;
using caliper_test::kValidBlueprint;
using caliper_test::kWarningBlueprint;
using caliper_test::write_blueprint_instrument;

namespace {

std::string lib_name(const std::string& stem) {
#ifdef _WIN32
    return stem + ".dll";
#elif defined(__APPLE__)
    return "lib" + stem + ".dylib";
#else
    return "lib" + stem + ".so";
#endif
}

HostCaps caps() { return HostCaps{4, "0.6.0", {"caliper.ui.v1", "caliper.log.v1"}}; }

struct TempDir {
    fs::path path;
    explicit TempDir(const std::string& name)
        : path(caliper_test::unique_temp_path("caliper-blueprint-" + name)) {
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    std::string str(const std::string& sub) const { return (path / sub).string(); }
};

// A library instrument's manifest beside a stand-in library that is never opened.
void fake_library(const fs::path& dir, const std::string& stem, const std::string& id,
                  const std::string& version) {
    fs::create_directories(dir);
    std::ofstream(dir / (stem + ".caliper.toml")) <<
        "[instrument]\nid=\"" << id << "\"\nname=\"Example\"\nversion=\"" << version <<
        "\"\n[compat]\nabi_epoch=4\n";
    std::ofstream(dir / lib_name(stem)) << "never opened";
}

// The entry whose manifest is `manifest`, or -1.
int entry_at(const InstrumentLoader& L, const fs::path& manifest) {
    for (int i = 0; i < L.count(); i++)
        if (fs::path(L.at(i).manifest_path) == manifest) return i;
    return -1;
}

// The single entry of a loader that scanned one folder.
const InstrumentEntry& only(const InstrumentLoader& L) {
    REQUIRE(L.count() == 1);
    return L.at(0);
}

} // namespace

TEST_CASE("blueprint-based instruments: listed Ready with their kind, and nothing is opened or called") {
    if (!blueprint_runtime_available()) return;   // caliper_loader_noblueprint_tests covers this build
    TempDir t("ready");
    write_blueprint_instrument(t.path / "user" / "demo", "demo", "local.demo", "0.1.0");
    InstrumentLoader L(caps(), t.str("data"));
    CHECK(L.scan(t.str("user")) == 1);
    const InstrumentEntry& a = only(L);
    CHECK(a.manifest.kind == InstrumentKind::Blueprint);
    CHECK(a.manifest.id == "local.demo");
    CHECK(a.status == InstrumentStatus::Ready);
    CHECK(a.status_text.empty());
    CHECK(fs::path(a.folder) == t.path / "user" / "demo");
    CHECK(fs::path(a.blueprint_path) == t.path / "user" / "demo" / "demo.blueprint.toml");
    CHECK(a.dylib_path.empty());
    CHECK(a.data_dir.empty());
    CHECK(L.find("local.demo") == 0);
    CHECK(blueprint_format_version() == 4);

    std::vector<BlueprintDiagnostic> found;
    CHECK(L.check_blueprint(0, &found));
    CHECK(found.empty());
    CHECK(L.probe(0));
    CHECK(L.at(0).status == InstrumentStatus::Ready);

    // Launching does not load anything: it stays Ready and says why no page
    // opened, every time, and no data folder appears.
    CHECK_FALSE(L.launch(0, CaliperHost{}));
    CHECK(L.at(0).status == InstrumentStatus::Ready);
    CHECK(L.at(0).status_text == kBlueprintPageUnavailable);
    CHECK_FALSE(L.launch(0, CaliperHost{}));
    CHECK(L.at(0).status == InstrumentStatus::Ready);
    CHECK(L.at(0).handle == nullptr);
    CHECK(L.at(0).instance == nullptr);
    CHECK_FALSE(L.frame(0, CaliperFrameInfo{}));
    L.teardown(0);
    CHECK_FALSE(L.restartable(0));
    CHECK_FALSE(fs::exists(t.path / "data"));
}

TEST_CASE("blueprint-based instruments: the workspace's folder in the search order, and one copy per id") {
    if (!blueprint_runtime_available()) return;
    TempDir t("order");
    const fs::path dev = t.path / "dev", ws = t.path / "ws", user = t.path / "user";
    const fs::path ws_instruments = ws / "instruments";
    // Dev folders first, then the workspace's instruments/, then the user and
    // shipped folders; the workspace's folder is not resolved like a
    // development folder.
    CHECK(workspace_instruments_dir(ws.string()) == ws_instruments.string());
    CHECK(workspace_instruments_dir("").empty());
    const auto dirs = instrument_search_dirs({dev.string()}, nullptr, user.string(),
                                             t.str("shipped"), ws.string());
    CHECK(dirs == std::vector<std::string>{dev.string(), ws_instruments.string(), user.string(),
                                           t.str("shipped")});
    // Without a workspace the list is as before.
    CHECK(instrument_search_dirs({dev.string()}, nullptr, user.string(), t.str("shipped")) ==
          std::vector<std::string>{dev.string(), user.string(), t.str("shipped")});

    // One id in the workspace and the user folder at one version: the
    // workspace's copy is found first. A second id is newer in the user
    // folder, so that copy wins whatever the order. A library instrument and a
    // kind = "blueprint" instrument share the ids, and the copies are compared alike.
    write_blueprint_instrument(ws_instruments / "demo", "demo", "local.demo", "0.1.0");
    write_blueprint_instrument(user / "demo", "demo", "local.demo", "0.1.0");
    write_blueprint_instrument(ws_instruments / "chart", "chart", "local.chart", "0.1.0");
    fake_library(user, "chart", "local.chart", "0.2.0");
    // A library instrument in the workspace is refused: a workspace is data.
    fake_library(ws_instruments, "intruder", "local.intruder", "1.0.0");
    fake_library(ws_instruments / "nested", "nested", "local.nested", "1.0.0");

    InstrumentLoader L(caps(), t.str("data"));
    L.set_workspace(ws.string());
    CHECK(L.workspace_dir() == ws.string());
    L.scan(dirs);
    REQUIRE(L.count() == 6);

    const int ws_demo = entry_at(L, ws_instruments / "demo" / "demo.caliper.toml");
    const int user_demo = entry_at(L, user / "demo" / "demo.caliper.toml");
    REQUIRE(ws_demo >= 0);
    REQUIRE(user_demo >= 0);
    CHECK(L.at(ws_demo).status == InstrumentStatus::Ready);
    CHECK(L.at(user_demo).status == InstrumentStatus::Shadowed);
    CHECK(L.at(user_demo).status_text ==
          shadowed_reason("0.1.0", (ws_instruments / "demo").string()));
    CHECK(L.find("local.demo") == ws_demo);

    const int ws_chart = entry_at(L, ws_instruments / "chart" / "chart.caliper.toml");
    const int user_chart = entry_at(L, user / "chart.caliper.toml");
    REQUIRE(ws_chart >= 0);
    REQUIRE(user_chart >= 0);
    CHECK(L.at(user_chart).status == InstrumentStatus::Ready);
    CHECK(L.at(user_chart).manifest.kind == InstrumentKind::Library);
    CHECK(L.at(ws_chart).status == InstrumentStatus::Shadowed);

    for (const fs::path& m : {ws_instruments / "intruder.caliper.toml",
                              ws_instruments / "nested" / "nested.caliper.toml"}) {
        const int i = entry_at(L, m);
        REQUIRE(i >= 0);
        CHECK(L.at(i).status == InstrumentStatus::Refused);
        CHECK(L.at(i).status_text == workspace_library_reason());
        CHECK(L.at(i).dylib_path.empty());
        CHECK_FALSE(L.launch(i, CaliperHost{}));
        CHECK(L.at(i).handle == nullptr);
    }

    // The same folder scanned without the workspace set is a plain search
    // folder: its library instrument is listed as usual, and a subfolder holds
    // kind = "blueprint" instruments only.
    InstrumentLoader plain(caps(), t.str("data"));
    plain.scan(ws_instruments.string());
    const int intruder = entry_at(plain, ws_instruments / "intruder.caliper.toml");
    REQUIRE(intruder >= 0);
    CHECK(plain.at(intruder).status == InstrumentStatus::Ready);
    CHECK(entry_at(plain, ws_instruments / "nested" / "nested.caliper.toml") < 0);
}

TEST_CASE("blueprint-based instruments: what a subfolder adds, and what it does not") {
    if (!blueprint_runtime_available()) return;
    TempDir t("subfolders");
    const fs::path user = t.path / "user";
    write_blueprint_instrument(user / "good", "good", "local.good", "0.1.0");
    // A library instrument's manifest in a subfolder is not looked at, as before.
    fake_library(user / "library", "library", "local.library", "0.1.0");
    // A broken TOML file says no kind and is skipped; a broken kind = "blueprint" instrument
    // that says its kind is listed as failed.
    fs::create_directories(user / "noise");
    std::ofstream(user / "noise" / "noise.caliper.toml") << "not toml {{{";
    fs::create_directories(user / "half");
    std::ofstream(user / "half" / "half.caliper.toml")
        << "[instrument]\nid=\"local.half\"\nname=\"Half\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\n";
    // Hidden folders, such as an install's temporaries, are skipped.
    write_blueprint_instrument(user / ".staging", "hidden", "local.hidden", "0.1.0");
#ifndef _WIN32
    // A folder that is a link is not followed.
    write_blueprint_instrument(t.path / "elsewhere", "linked", "local.linked", "0.1.0");
    fs::create_directory_symlink(t.path / "elsewhere", user / "linked");
#endif
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(user.string());
    REQUIRE(L.count() == 2);
    const int good = entry_at(L, user / "good" / "good.caliper.toml");
    const int half = entry_at(L, user / "half" / "half.caliper.toml");
    REQUIRE(good >= 0);
    REQUIRE(half >= 0);
    CHECK(L.at(good).status == InstrumentStatus::Ready);
    CHECK(L.at(half).status == InstrumentStatus::Failed);
    CHECK(L.at(half).manifest.kind == InstrumentKind::Blueprint);
    CHECK(L.at(half).manifest.name == "half.caliper.toml");
    CHECK(L.at(half).status_text.find("manifest missing instrument.blueprint") == 0);

    // In the workspace every manifest is listed, a broken one as failed.
    TempDir w("workspace-noise");
    fs::create_directories(w.path / "instruments" / "noise");
    std::ofstream(w.path / "instruments" / "noise" / "noise.caliper.toml") << "not toml {{{";
    InstrumentLoader W(caps(), w.str("data"));
    W.set_workspace(w.path.string());
    W.scan(workspace_instruments_dir(w.path.string()));
    const InstrumentEntry& noise = only(W);
    CHECK(noise.status == InstrumentStatus::Failed);
    CHECK(noise.status_text.find("manifest parse error") == 0);
}

TEST_CASE("blueprint-based instruments: the blueprint never leaves its folder") {
    if (!blueprint_runtime_available()) return;
    TempDir t("paths");
    const fs::path dir = t.path / "instruments";
    std::ofstream(t.path / "outside.blueprint.toml") << kValidBlueprint;

    // A name with a folder part is refused by the manifest parser.
    for (const char* name : {"../outside.blueprint.toml", "sub/x.blueprint.toml", "/etc/hosts"}) {
        CAPTURE(name);
        TempDir one("name");
        fs::create_directories(one.path / "a");
        std::ofstream(one.path / "a" / "a.caliper.toml")
            << "[instrument]\nid=\"local.a\"\nname=\"A\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\n"
               "blueprint=\"" << name << "\"\n";
        InstrumentLoader L(caps(), one.str("data"));
        L.scan(one.path.string());
        const InstrumentEntry& a = only(L);
        CHECK(a.status == InstrumentStatus::Failed);
        CHECK(a.status_text.find("instrument.blueprint is not a plain file name") == 0);
        CHECK(a.blueprint_path.empty());
    }

    // Missing, a folder, or a link wherever it points: failed.
    write_blueprint_instrument(dir / "missing", "missing", "local.missing", "0.1.0", nullptr);
    write_blueprint_instrument(dir / "folder", "folder", "local.folder", "0.1.0", nullptr);
    fs::create_directories(dir / "folder" / "folder.blueprint.toml");
#ifndef _WIN32
    write_blueprint_instrument(dir / "out", "out", "local.out", "0.1.0", nullptr);
    fs::create_symlink(t.path / "outside.blueprint.toml", dir / "out" / "out.blueprint.toml");
    write_blueprint_instrument(dir / "in", "in", "local.in", "0.1.0", nullptr);
    std::ofstream(dir / "in" / "real.toml") << kValidBlueprint;
    fs::create_symlink("real.toml", dir / "in" / "in.blueprint.toml");
#endif
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(dir.string());
    auto text_of = [&](const std::string& stem) {
        const int i = entry_at(L, dir / stem / (stem + ".caliper.toml"));
        REQUIRE(i >= 0);
        CHECK(L.at(i).status == InstrumentStatus::Failed);
        CHECK(L.at(i).blueprint_path.empty());
        return L.at(i).status_text;
    };
    CHECK(text_of("missing") == "blueprint file missing.blueprint.toml not found next to missing.caliper.toml");
    CHECK(text_of("folder") == "blueprint file folder.blueprint.toml is not a regular file");
#ifndef _WIN32
    const std::string link_text =
        " is a symbolic link; an instrument's blueprint is a regular file in its folder";
    CHECK(text_of("out") == "blueprint file out.blueprint.toml" + link_text);
    CHECK(text_of("in") == "blueprint file in.blueprint.toml" + link_text);
#endif
}

TEST_CASE("blueprint-based instruments: an oversized blueprint fails when listed, a blueprint at the limit passes") {
    if (!blueprint_runtime_available()) return;
    TempDir t("size");
    std::string at_limit = kValidBlueprint;
    // Whole lines of 80 bytes while at least 2 bytes stay for the last line.
    while (at_limit.size() + 82 <= kMaxBlueprintFileBytes) at_limit += "# " + std::string(77, 'x') + "\n";
    at_limit += "#" + std::string(kMaxBlueprintFileBytes - at_limit.size() - 2, 'x') + "\n";
    REQUIRE(at_limit.size() == kMaxBlueprintFileBytes);
    write_blueprint_instrument(t.path / "a" / "limit", "limit", "local.limit", "0.1.0", at_limit.c_str());
    const std::string over = at_limit + "\n";
    write_blueprint_instrument(t.path / "a" / "over", "over", "local.over", "0.1.0", over.c_str());
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(t.str("a"));
    const int limit = entry_at(L, t.path / "a" / "limit" / "limit.caliper.toml");
    const int big = entry_at(L, t.path / "a" / "over" / "over.caliper.toml");
    REQUIRE(limit >= 0);
    REQUIRE(big >= 0);
    CHECK(L.at(limit).status == InstrumentStatus::Ready);
    CHECK(L.check_blueprint(limit));
    CHECK(L.at(big).status == InstrumentStatus::Failed);
    CHECK(L.at(big).status_text == "blueprint file over.blueprint.toml is larger than 512 KiB");
}

TEST_CASE("blueprint-based instruments: the format version line") {
    if (!blueprint_runtime_available()) return;
    TempDir t("version");
    const fs::path dir = t.path / "a";
    write_blueprint_instrument(dir / "later", "later", "local.later", "0.1.0",
                          "caliper_blueprint = 5\n[instrument]\ntitle = \"later\"\n");
    write_blueprint_instrument(dir / "older", "older", "local.older", "0.1.0",
                          "caliper_blueprint = 3\n[instrument]\nid = \"older\"\n");
    write_blueprint_instrument(dir / "text", "text", "local.text", "0.1.0",
                          "caliper_blueprint = \"2\"\n[instrument]\ntitle = \"text\"\n");
    write_blueprint_instrument(dir / "none", "none", "local.none", "0.1.0", "[instrument]\ntitle = \"none\"\n");
    write_blueprint_instrument(dir / "late", "late", "local.late", "0.1.0",
                          "[instrument]\ntitle = \"late\"\ncaliper_blueprint = 4\n");
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(dir.string());
    auto entry = [&](const std::string& stem) -> const InstrumentEntry& {
        const int i = entry_at(L, dir / stem / (stem + ".caliper.toml"));
        REQUIRE(i >= 0);
        return L.at(i);
    };
    CHECK(entry("later").status == InstrumentStatus::Refused);
    CHECK(entry("later").status_text ==
          "Written in blueprint format 5; this host reads blueprint format 4 — update Caliper to open it.");
    CHECK(entry("later").status_text == blueprint_version_reason(5, 4));
    CHECK(entry("older").status == InstrumentStatus::Refused);
    CHECK(entry("older").status_text == "Written in blueprint format 3; this host reads blueprint format 4.");
    CHECK(entry("text").status == InstrumentStatus::Failed);
    CHECK(entry("text").status_text ==
          "blueprint file text.blueprint.toml has a caliper_blueprint that is not a decimal integer");
    for (const char* stem : {"none", "late"}) {
        CAPTURE(stem);
        CHECK(entry(stem).status == InstrumentStatus::Failed);
        CHECK(entry(stem).status_text == std::string("blueprint file ") + stem +
                                             ".blueprint.toml has no line caliper_blueprint = <version> "
                                             "before its first table");
    }

    // The forms of the line that TOML allows.
    for (const char* text : {"caliper_blueprint = 4\n", "\xEF\xBB\xBF# c\n\ncaliper_blueprint=4 # v4\n",
                             "\"caliper_blueprint\" = +4\r\n", "'caliper_blueprint'\t=\t0_4\n",
                             "layout = \"p\"\ncaliper_blueprint = 4\n[instrument]\n"}) {
        CAPTURE(text);
        std::istringstream in(text);
        int64_t v = 7;
        std::string why;
        CHECK(read_blueprint_version_line(in, v, why));
        CHECK(v == 4);
    }
    for (const char* text : {"caliper_blueprint = 0x0\n", "caliper_blueprint = 1.0\n", "caliper_blueprint = 0 x\n",
                             "caliper_blueprint = 1__0\n", "caliper_blueprint = 9999999999999999999\n"}) {
        CAPTURE(text);
        std::istringstream in(text);
        int64_t v = 0;
        std::string why;
        CHECK_FALSE(read_blueprint_version_line(in, v, why));
        CHECK(why == "has a caliper_blueprint that is not a decimal integer");
    }
}

TEST_CASE("blueprint-based instruments: a blueprint that parses but fails validation, with the first error as reason") {
    if (!blueprint_runtime_available()) return;
    TempDir t("invalid");
    write_blueprint_instrument(t.path / "a" / "broken", "broken", "local.broken", "0.1.0", kInvalidBlueprint);
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(t.str("a"));
    // Listing is cheap: the blueprint is not parsed, so it is Ready.
    CHECK(only(L).status == InstrumentStatus::Ready);

    std::vector<BlueprintDiagnostic> found;
    CHECK_FALSE(L.check_blueprint(0, &found));
    REQUIRE_FALSE(found.empty());
    CHECK(found[0].error);
    CHECK(found[0].code == "blueprint.unknown_source");
    CHECK(found[0].line == 9);
    CHECK(found[0].column > 0);
    const std::string reason = format_blueprint_diagnostic("broken.blueprint.toml", found[0], false);
    CHECK(reason.rfind("broken.blueprint.toml:9:", 0) == 0);
    CHECK(reason.find(": blueprint.unknown_source: ") != std::string::npos);
    CHECK(L.at(0).status == InstrumentStatus::Failed);
    CHECK(L.at(0).status_text == reason);
    // Once failed, neither check_blueprint nor launch tries again until a rescan.
    CHECK_FALSE(L.check_blueprint(0, &found));
    CHECK(found.empty());

    // launch() validates too, and fails with the same reason.
    InstrumentLoader again(caps(), t.str("data"));
    again.scan(t.str("a"));
    CHECK_FALSE(again.launch(0, CaliperHost{}));
    CHECK(again.at(0).status == InstrumentStatus::Failed);
    CHECK(again.at(0).status_text == reason);

    // A blueprint that fails to parse fails with the parser's first error.
    write_blueprint_instrument(t.path / "b" / "garbled", "garbled", "local.garbled", "0.1.0",
                          "caliper_blueprint = 4\n[instrument]\ntitle = \"garbled\"\nwhat = 1\n");
    InstrumentLoader parse(caps(), t.str("data"));
    parse.scan(t.str("b"));
    CHECK_FALSE(parse.check_blueprint(0, &found));
    CHECK(parse.at(0).status_text.rfind("garbled.blueprint.toml:4:", 0) == 0);
    CHECK(parse.at(0).status_text.find("blueprint.unknown_key") != std::string::npos);

    // Format v4 refuses [instrument].id as an unknown key.
    write_blueprint_instrument(t.path / "d" / "oldid", "oldid", "local.oldid", "0.1.0",
                          "caliper_blueprint = 4\n[instrument]\nid = \"oldid\"\n");
    InstrumentLoader oldid(caps(), t.str("data"));
    oldid.scan(t.str("d"));
    CHECK_FALSE(oldid.check_blueprint(0, &found));
    CHECK(oldid.at(0).status_text.rfind("oldid.blueprint.toml:3:", 0) == 0);
    CHECK(oldid.at(0).status_text.find("blueprint.unknown_key") != std::string::npos);

    // Warnings do not fail a blueprint.
    write_blueprint_instrument(t.path / "c" / "warned", "warned", "local.warned", "0.1.0", kWarningBlueprint);
    InstrumentLoader warned(caps(), t.str("data"));
    warned.scan(t.str("c"));
    CHECK(warned.check_blueprint(0, &found));
    REQUIRE(found.size() == 1);
    CHECK_FALSE(found[0].error);
    CHECK(found[0].code == "blueprint.unused_source");
    CHECK(warned.at(0).status == InstrumentStatus::Ready);
}

TEST_CASE("blueprint-based instruments: min_host is checked, the keys of a library are not") {
    if (!blueprint_runtime_available()) return;
    TempDir t("min-host");
    write_blueprint_instrument(t.path / "a" / "future", "future", "local.future", "0.1.0", kValidBlueprint,
                          "[compat]\nmin_host = \"9.0.0\"\n");
    write_blueprint_instrument(t.path / "a" / "epoch", "epoch", "local.epoch", "0.1.0", kValidBlueprint,
                          "[compat]\nabi_epoch = 4\n");
    InstrumentLoader L(caps(), t.str("data"));
    L.scan(t.str("a"));
    const int future = entry_at(L, t.path / "a" / "future" / "future.caliper.toml");
    const int epoch = entry_at(L, t.path / "a" / "epoch" / "epoch.caliper.toml");
    REQUIRE(future >= 0);
    REQUIRE(epoch >= 0);
    CHECK(L.at(future).status == InstrumentStatus::Refused);
    CHECK(L.at(future).status_text == "Requires host compatibility version 9.0.0 or newer; this Caliper App has 0.6.0.");
    CHECK(L.at(epoch).status == InstrumentStatus::Failed);
    CHECK(L.at(epoch).manifest.kind == InstrumentKind::Blueprint);
    CHECK(L.at(epoch).status_text ==
          "compat.abi_epoch does not apply to a kind = \"blueprint\" instrument, which has no library");
}

TEST_CASE("blueprint-based instruments: a manifest that may be anyone's is read with bounds") {
    if (!blueprint_runtime_available()) return;
    TempDir t("bounds");
    const fs::path instruments = t.path / "instruments";
    fs::create_directories(instruments / "big");
    {
        std::ofstream big(instruments / "big" / "big.caliper.toml");
        big << "[instrument]\nid=\"local.big\"\nname=\"Big\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\n"
               "blueprint=\"big.blueprint.toml\"\n";
        big << "# " << std::string(kMaxBlueprintManifestBytes, 'x') << "\n";
    }
    fs::create_directories(instruments / "deep");
    {
        std::string key = "a";
        for (int i = 0; i < 40; i++) key += ".a";
        std::ofstream(instruments / "deep" / "deep.caliper.toml") << key << " = 1\n";
    }
    InstrumentLoader L(caps(), t.str("data"));
    L.set_workspace(t.path.string());
    L.scan(instruments.string());
    const int big = entry_at(L, instruments / "big" / "big.caliper.toml");
    const int deep = entry_at(L, instruments / "deep" / "deep.caliper.toml");
    REQUIRE(big >= 0);
    REQUIRE(deep >= 0);
    CHECK(L.at(big).status_text == "manifest is larger than 64 KiB");
    CHECK(L.at(deep).status_text == "manifest has a dotted key of more than 32 parts");

    // Thirty-two parts, and a float, are fine.
    std::string key = "x";
    for (int i = 0; i < 31; i++) key += ".x";
    TempDir ok("bounds-ok");
    write_blueprint_instrument(ok.path / "instruments" / "fine", "fine", "local.fine", "0.1.0", kValidBlueprint,
                          key + " = 1.5\n");
    InstrumentLoader F(caps(), ok.str("data"));
    F.set_workspace(ok.path.string());
    F.scan(workspace_instruments_dir(ok.path.string()));
    CHECK(only(F).status == InstrumentStatus::Ready);
}

TEST_CASE("blueprint-based instruments: diagnostics are written with their place") {
    BlueprintDiagnostic d;
    d.code = "blueprint.unknown_source";
    d.message = "A binding names a source the blueprint does not have.";
    d.path = "panel[0].bind.y";
    d.line = 9;
    d.column = 10;
    CHECK(format_blueprint_diagnostic("x.blueprint.toml", d, false) ==
          "x.blueprint.toml:9:10: blueprint.unknown_source: A binding names a source the blueprint does not have.");
    CHECK(format_blueprint_diagnostic("x.blueprint.toml", d, true) ==
          "x.blueprint.toml:9:10: error blueprint.unknown_source: A binding names a source the blueprint does not have.");
    d.error = false;
    d.line = 0;
    d.column = 0;
    CHECK(format_blueprint_diagnostic("x.blueprint.toml", d, true) ==
          "x.blueprint.toml: warning blueprint.unknown_source: A binding names a source the blueprint does not "
          "have. (at panel[0].bind.y)");
}
