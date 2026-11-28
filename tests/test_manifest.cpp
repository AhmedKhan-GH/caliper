#include <doctest/doctest.h>
#include "instrument_manifest.h"
using namespace caliper_host;

static const char* kGolden = R"([instrument]
id = "ai.caliperapp.test.circuitnet"
name = "CircuitNet 3.0"
version = "1.0.0"
summary = "Gate-level circuit explorer"
tag = "EDA"

[compat]
abi_epoch = 4
min_host = "0.6.0"

[services]
required = ["caliper.ui.v1"]
optional = ["caliper.log.v1"]
)";

TEST_CASE("manifest: golden parses fully") {
    auto r = parse_manifest_text(kGolden);
    REQUIRE(r.ok);
    CHECK(r.manifest.id == "ai.caliperapp.test.circuitnet");
    CHECK(r.manifest.name == "CircuitNet 3.0");
    CHECK(r.manifest.version == "1.0.0");
    CHECK(r.manifest.summary == "Gate-level circuit explorer");
    CHECK(r.manifest.tag == "EDA");
    CHECK(r.manifest.abi_epoch == 4);
    CHECK(r.manifest.min_host == "0.6.0");
    REQUIRE(r.manifest.required_services.size() == 1);
    CHECK(r.manifest.required_services[0] == "caliper.ui.v1");
    REQUIRE(r.manifest.optional_services.size() == 1);
    CHECK(r.manifest.optional_services[0] == "caliper.log.v1");
}

TEST_CASE("manifest: minimal — only id/name/version/epoch required") {
    auto r = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n"
        "[compat]\nabi_epoch=4\n");
    REQUIRE(r.ok);
    CHECK(r.manifest.min_host.empty());
    CHECK(r.manifest.required_services.empty());
    CHECK(r.manifest.summary.empty());
}

TEST_CASE("manifest: adversarial inputs refuse with a reason") {
    struct Case { const char* toml; const char* needle; };
    const Case cases[] = {
        {"", "missing"},                                              // empty
        {"not toml {{{", "parse"},                                    // syntax
        {"[instrument]\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n", "id"},
        {"[instrument]\nid=\"a.b\"\nname=\"A\"\n[compat]\nabi_epoch=4\n", "version"},
        {"[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"1.0\"\n[compat]\nabi_epoch=4\n", "semver"},
        {"[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n", "abi_epoch"},
        {"[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=\"two\"\n", "abi_epoch"},
        {"[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\nmin_host=\"soon\"\n", "semver"},
        // The id becomes a data-folder name: path escapes and non-[a-z0-9.-]
        // characters are refused at parse time, before any loader sees them.
        {"[instrument]\nid=\"../../escape\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n", "instrument id"},
        {"[instrument]\nid=\"a..b\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n", "instrument id"},
        {"[instrument]\nid=\"Dev.Caliper.X\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n", "instrument id"},
        {"[instrument]\nid=\"a/b\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n", "instrument id"},
    };
    for (auto& c : cases) {
        auto r = parse_manifest_text(c.toml);
        CAPTURE(c.toml);
        CHECK_FALSE(r.ok);
        CHECK(r.error.find(c.needle) != std::string::npos);
    }
}

TEST_CASE("manifest: unknown tables/keys are ignored (forward compat)") {
    auto r = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\nauthors=[\"x\"]\n"
        "[compat]\nabi_epoch=4\n[future]\nx=1\n");
    CHECK(r.ok);
}

TEST_CASE("semver validation") {
    CHECK(is_valid_semver("0.6.0"));
    CHECK(is_valid_semver("10.20.30"));
    CHECK_FALSE(is_valid_semver("1.0"));
    CHECK_FALSE(is_valid_semver("v1.0.0"));
    CHECK_FALSE(is_valid_semver(""));
}

TEST_CASE("instrument id validation") {
    CHECK(is_valid_instrument_id("ai.caliperapp.hello-world"));
    CHECK(is_valid_instrument_id("ai.caliperapp.mnist"));
    CHECK(is_valid_instrument_id("ai.caliperapp.circuit-trace"));
    CHECK(is_valid_instrument_id("ai.caliperapp.test.does-not-exist"));
    CHECK(is_valid_instrument_id("a.b"));
    CHECK(is_valid_instrument_id("x9"));
    CHECK_FALSE(is_valid_instrument_id(""));
    CHECK_FALSE(is_valid_instrument_id("."));
    CHECK_FALSE(is_valid_instrument_id(".."));
    CHECK_FALSE(is_valid_instrument_id("../escape"));
    CHECK_FALSE(is_valid_instrument_id("a..b"));
    CHECK_FALSE(is_valid_instrument_id(".lead"));
    CHECK_FALSE(is_valid_instrument_id("trail."));
    CHECK_FALSE(is_valid_instrument_id("Dev.Caliper"));     // uppercase
    CHECK_FALSE(is_valid_instrument_id("dev.under_score"));
    CHECK_FALSE(is_valid_instrument_id("a/b"));
    CHECK_FALSE(is_valid_instrument_id("a\\b"));
    CHECK_FALSE(is_valid_instrument_id("/abs"));
    CHECK_FALSE(is_valid_instrument_id("a b"));
    CHECK_FALSE(is_valid_instrument_id(std::string(129, 'a')));
    CHECK(is_valid_instrument_id(std::string(128, 'a')));
}

// The versioning keys (docs/development/compatibility-and-epochs.md): [compat].torch,
// [build].sdk, [build].ui_stack and [data].schema, all optional.
static const char* kMinimal =
    "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n[compat]\nabi_epoch=4\n";

TEST_CASE("manifest: versioning keys parse") {
    auto r = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n"
        "[compat]\nabi_epoch=4\ntorch=\"2.5.1\"\n"
        "[build]\nsdk=\"0.7.0\"\nui_stack=\"0123456789abcdef\"\n"
        "[data]\nschema=3\n");
    REQUIRE(r.ok);
    CHECK(r.manifest.torch == "2.5.1");
    CHECK(r.manifest.sdk == "0.7.0");
    CHECK(r.manifest.ui_stack == "0123456789abcdef");
    CHECK(r.manifest.data_schema == 3);
}

TEST_CASE("manifest: versioning keys are absent by default") {
    auto r = parse_manifest_text(kMinimal);
    REQUIRE(r.ok);
    CHECK(r.manifest.torch.empty());
    CHECK(r.manifest.sdk.empty());
    CHECK(r.manifest.ui_stack.empty());
    CHECK(r.manifest.data_schema == 0);
}

TEST_CASE("manifest: malformed versioning keys are manifest errors") {
    struct Case { const char* tail; const char* needle; };
    const Case cases[] = {
        {"[data]\nschema=0\n", "data.schema"},
        {"[data]\nschema=-2\n", "data.schema"},
        {"[data]\nschema=\"2\"\n", "data.schema"},
        {"[data]\nschema=1.5\n", "data.schema"},
        {"[build]\nui_stack=\"\"\n", "build.ui_stack"},
        {"[build]\nui_stack=7\n", "build.ui_stack"},
    };
    for (auto& c : cases) {
        const std::string text = std::string(kMinimal) + c.tail;
        CAPTURE(text);
        auto r = parse_manifest_text(text);
        CHECK_FALSE(r.ok);
        CHECK(r.error.find(c.needle) != std::string::npos);
    }
    // [compat].torch sits in the [compat] table the minimal text opens last.
    for (const char* torch : {"torch=\"\"\n", "torch=2\n"}) {
        auto r = parse_manifest_text(std::string(kMinimal) + torch);
        CAPTURE(torch);
        CHECK_FALSE(r.ok);
        CHECK(r.error.find("compat.torch") != std::string::npos);
    }
}

TEST_CASE("manifest: [build].sdk is a record, never an error") {
    auto r = parse_manifest_text(std::string(kMinimal) + "[build]\nsdk=7\n");
    REQUIRE(r.ok);
    CHECK(r.manifest.sdk.empty());
}

// ---- blueprint-based instruments (kind = "blueprint") ----------------------------------
// docs/instruments/manifest.md: a manifest and a blueprint, no library;
// the manifest needs no [compat] and refuses what only a library can honour.
static const char* kBlueprintManifest =
    "[instrument]\nid=\"local.demo\"\nname=\"Demo\"\nversion=\"0.1.0\"\n"
    "kind=\"blueprint\"\nblueprint=\"demo.blueprint.toml\"\n";

TEST_CASE("manifest: a kind = \"blueprint\" instrument needs no [compat] and names its blueprint") {
    auto r = parse_manifest_text(kBlueprintManifest);
    REQUIRE(r.ok);
    CHECK(r.manifest.kind == InstrumentKind::Blueprint);
    CHECK(r.manifest.blueprint == "demo.blueprint.toml");
    CHECK(r.manifest.abi_epoch == 0);
    CHECK(r.manifest.min_host.empty());

    // summary, tag and [compat].min_host keep their meaning.
    auto full = parse_manifest_text(std::string(kBlueprintManifest) +
                                    "summary=\"One line.\"\ntag=\"Run\"\n"
                                    "[compat]\nmin_host=\"0.6.0\"\n[future]\nx=1\n");
    REQUIRE(full.ok);
    CHECK(full.manifest.summary == "One line.");
    CHECK(full.manifest.tag == "Run");
    CHECK(full.manifest.min_host == "0.6.0");

    // What instrument.save writes (design/builder-session.md) parses as it is.
    auto saved = parse_manifest_text(
        "[instrument]\nid = \"local.my-view\"\nname = \"My view\"\nversion = \"0.1.0\"\n"
        "summary = \"Loss over steps.\"\nkind = \"blueprint\"\nblueprint = \"my_view.blueprint.toml\"\n");
    REQUIRE(saved.ok);
    CHECK(saved.manifest.blueprint == "my_view.blueprint.toml");
}

TEST_CASE("manifest: an absent or library kind is a library instrument as before") {
    auto absent = parse_manifest_text(kMinimal);
    REQUIRE(absent.ok);
    CHECK(absent.manifest.kind == InstrumentKind::Library);
    auto library = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\nkind=\"library\"\n"
        "[compat]\nabi_epoch=4\n");
    REQUIRE(library.ok);
    CHECK(library.manifest.kind == InstrumentKind::Library);
    // A library still needs its epoch; blueprint is an unknown key to it, ignored.
    auto no_epoch = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\nkind=\"library\"\n");
    CHECK_FALSE(no_epoch.ok);
    CHECK(no_epoch.error.find("abi_epoch") != std::string::npos);
    auto stray = parse_manifest_text(
        "[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\nblueprint=\"x.blueprint.toml\"\n"
        "[compat]\nabi_epoch=4\n");
    REQUIRE(stray.ok);
    CHECK(stray.manifest.kind == InstrumentKind::Library);
    CHECK(stray.manifest.blueprint.empty());
}

TEST_CASE("manifest: each refusal of a kind = \"blueprint\" instrument's manifest, keeping its kind") {
    const std::string head =
        "[instrument]\nid=\"local.demo\"\nname=\"Demo\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\n";
    const std::string with_blueprint = head + "blueprint=\"demo.blueprint.toml\"\n";
    struct Case { std::string toml; const char* needle; };
    const Case cases[] = {
        {head, "manifest missing instrument.blueprint"},
        {head + "blueprint=\"\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"../demo.blueprint.toml\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"sub/demo.blueprint.toml\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"sub\\\\demo.blueprint.toml\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"/etc/demo.blueprint.toml\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"C:demo.blueprint.toml\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"..\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=\"a\\u0001b\"\n", "instrument.blueprint is not a plain file name"},
        {head + "blueprint=7\n", "instrument.blueprint is not a plain file name"},
        {with_blueprint + "[compat]\nabi_epoch=4\n", "compat.abi_epoch does not apply to a kind = \"blueprint\" instrument"},
        {with_blueprint + "[compat]\ntorch=\"2.5.1\"\n", "compat.torch does not apply to a kind = \"blueprint\" instrument"},
        {with_blueprint + "[compat]\nmin_host=\"soon\"\n", "compat.min_host is not strict semver"},
        {"compat=3\n" + with_blueprint, "[compat] is not a table"},
        {with_blueprint + "[build]\nsdk=\"0.7.0\"\n", "[build] does not apply to a kind = \"blueprint\" instrument"},
        {with_blueprint + "[services]\nrequired=[\"caliper.ui.v1\"]\n", "[services] does not apply"},
        {with_blueprint + "[data]\nschema=1\n", "[data] does not apply to a kind = \"blueprint\" instrument"},
        // The identity is checked as for any instrument, before the kind's keys.
        {"[instrument]\nid=\"local.my_view\"\nname=\"A\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\n"
         "blueprint=\"a.blueprint.toml\"\n", "instrument id"},
        {"[instrument]\nid=\"local.a\"\nversion=\"0.1.0\"\nkind=\"blueprint\"\nblueprint=\"a.blueprint.toml\"\n",
         "instrument.name"},
    };
    for (const auto& c : cases) {
        CAPTURE(c.toml);
        auto r = parse_manifest_text(c.toml);
        CHECK_FALSE(r.ok);
        CHECK(r.error.find(c.needle) != std::string::npos);
        CHECK(r.manifest.kind == InstrumentKind::Blueprint);
    }
}

TEST_CASE("manifest: an unknown kind is a manifest error") {
    for (const char* kind : {"kind=\"wasm\"\n", "kind=\"Blueprint\"\n", "kind=1\n"}) {
        CAPTURE(kind);
        auto r = parse_manifest_text(
            std::string("[instrument]\nid=\"a.b\"\nname=\"A\"\nversion=\"0.1.0\"\n") + kind +
            "[compat]\nabi_epoch=4\n");
        CHECK_FALSE(r.ok);
        CHECK(r.error.find("instrument.kind") != std::string::npos);
        CHECK(r.manifest.kind == InstrumentKind::Library);
    }
}

TEST_CASE("plain file names") {
    CHECK(is_plain_file_name("demo.blueprint.toml"));
    CHECK(is_plain_file_name("my_view.blueprint.toml"));
    CHECK(is_plain_file_name(".hidden"));
    CHECK(is_plain_file_name("..x"));
    CHECK(is_plain_file_name(std::string(255, 'a')));
    CHECK_FALSE(is_plain_file_name(std::string(256, 'a')));
    for (const char* bad : {"", ".", "..", "a/b", "a\\b", "/abs", "c:x", "a\nb", "a\x7f"}) {
        CAPTURE(bad);
        CHECK_FALSE(is_plain_file_name(bad));
    }
    CHECK(std::string(instrument_kind_word(InstrumentKind::Blueprint)) == "blueprint");
    CHECK(std::string(instrument_kind_word(InstrumentKind::Library)) == "library");
}
