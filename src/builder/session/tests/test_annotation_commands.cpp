// The session tests of annotation.set and annotation.remove
// (design/instrument-interface.md, Commands).
#include <doctest/doctest.h>

#include <caliper_builder/session/interactive_commands.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

using caliper_builder::apply_blueprint_edit;
using caliper_builder::BlueprintEdit;
using nlohmann::json;
namespace blueprint = caliper_builder::blueprint;

namespace {

blueprint::Blueprint base(int version = 3) {
    const std::string text = "caliper_blueprint = " + std::to_string(version) +
                             "\n[instrument]\nid = \"a\"\n[[source]]\nid = \"w\"\ncatalog = \"tensor:w\"\n"
                             "[[panel]]\nid = \"loss\"\nprimitive = \"series\"\nbind = { y = \"w\" }\n"
                             "[[panel]]\nid = \"note\"\nprimitive = \"text\"\noptions = { text = \"Note\" }\n";
    blueprint::ParseResult r = blueprint::parse_toml(text);
    REQUIRE(r.ok());
    return r.blueprint;
}

json threshold(const std::string& id, double value) {
    return json{{"id", id}, {"kind", "threshold"}, {"axis", "y"}, {"value", value}, {"text", "Floor"}};
}

}  // namespace

TEST_CASE("annotation.set adds an annotation, then replaces it in place by id") {
    const blueprint::Blueprint s = base();
    BlueprintEdit a = apply_blueprint_edit(s, "annotation.set", {{"panel", "loss"}, {"annotation", threshold("floor", 0.1)}});
    REQUIRE_MESSAGE(!a.error, a.error.message);
    REQUIRE(a.blueprint.panels[0].annotations.size() == 1);
    CHECK(a.blueprint.panels[0].annotations[0].value == json(0.1));
    CHECK(a.result == json{{"panel", "loss"}});

    BlueprintEdit b = apply_blueprint_edit(a.blueprint, "annotation.set",
                                 {{"panel", "loss"},
                                  {"annotation", {{"id", "band"}, {"kind", "band"}, {"axis", "x"}, {"range", {1, 5}}}}});
    REQUIRE_MESSAGE(!b.error, b.error.message);
    BlueprintEdit c = apply_blueprint_edit(b.blueprint, "annotation.set", {{"panel", "loss"}, {"annotation", threshold("floor", 0.4)}});
    REQUIRE_MESSAGE(!c.error, c.error.message);
    const auto& list = c.blueprint.panels[0].annotations;
    REQUIRE(list.size() == 2);
    CHECK(list[0].id == "floor");   // kept its place
    CHECK(list[0].value == json(0.4));
    CHECK(list[1].id == "band");
}

TEST_CASE("annotation.set keeps the blueprint at format version 3") {
    const blueprint::Blueprint s = base();
    REQUIRE(s.version == blueprint::kFormatVersion);
    BlueprintEdit a = apply_blueprint_edit(s, "annotation.set", {{"panel", "loss"}, {"annotation", threshold("floor", 0.1)}});
    REQUIRE_MESSAGE(!a.error, a.error.message);
    CHECK(a.blueprint.version == blueprint::kFormatVersion);
}

TEST_CASE("annotation.set refuses an unknown panel, a malformed table and an invalid annotation") {
    const blueprint::Blueprint s = base();
    CHECK(apply_blueprint_edit(s, "annotation.set", {{"panel", "nope"}, {"annotation", threshold("f", 1)}}).error.code ==
          "panel.not_found");
    CHECK(apply_blueprint_edit(s, "annotation.set", {{"panel", "loss"}, {"annotation", "floor"}}).error.code ==
          "blueprint.wrong_type");
    CHECK(apply_blueprint_edit(s, "annotation.set",
                          {{"panel", "loss"}, {"annotation", {{"id", "f"}, {"kind", "arrow"}, {"axis", "y"}}}})
              .error.code == "blueprint.bad_value");
    // Valid as a table, refused by the validator: a band needs its range.
    CHECK(apply_blueprint_edit(s, "annotation.set",
                          {{"panel", "loss"}, {"annotation", {{"id", "b"}, {"kind", "band"}, {"axis", "x"}}}})
              .error.code == "blueprint.missing_key");
    // A text panel takes no annotations.
    CHECK(apply_blueprint_edit(s, "annotation.set", {{"panel", "note"}, {"annotation", threshold("f", 1)}}).error.code ==
          "blueprint.unknown_option");
}

TEST_CASE("annotation.remove takes the annotation out, or answers annotation.not_found") {
    const blueprint::Blueprint s = base();
    BlueprintEdit a = apply_blueprint_edit(s, "annotation.set", {{"panel", "loss"}, {"annotation", threshold("floor", 0.1)}});
    REQUIRE(!a.error);
    BlueprintEdit r = apply_blueprint_edit(a.blueprint, "annotation.remove", {{"panel", "loss"}, {"id", "floor"}});
    REQUIRE_MESSAGE(!r.error, r.error.message);
    CHECK(r.blueprint.panels[0].annotations.empty());
    CHECK(r.result == json{{"panel", "loss"}});
    CHECK(apply_blueprint_edit(a.blueprint, "annotation.remove", {{"panel", "loss"}, {"id", "gone"}}).error.code ==
          "annotation.not_found");
    CHECK(apply_blueprint_edit(a.blueprint, "annotation.remove", {{"panel", "nope"}, {"id", "floor"}}).error.code ==
          "panel.not_found");
}
