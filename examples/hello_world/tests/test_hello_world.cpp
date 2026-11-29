// Hello World on the SDK's fixture host: the descriptor agrees with the manifest,
// and the instrument initializes and cleans up without a window.
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>
#include <caliper/fixture_host.h>
#include <string>

// The instrument's source, compiled into the test so the test can drive its
// descriptor directly.
#include "../hello_world.cpp"

TEST_CASE("hello_world: descriptor and lifecycle") {
    const CaliperInstrumentDescriptor* d = caliper_instrument_descriptor();
    REQUIRE(d != nullptr);
    CHECK(std::string(d->id) == "ai.caliperapp.hello-world");
    CHECK(std::string(d->name) == "Hello World");
    CHECK(std::string(d->version) == "0.1.0");

    caliper::testing::FixtureHost fx;
    void* instrument = d->api.create();
    REQUIRE(instrument != nullptr);
    CHECK(d->api.initialize(instrument, fx.host()));
    CHECK(fx.log_contains("hello_world.on_init"));
    d->api.cleanup(instrument);
    d->api.destroy(instrument);
    CHECK(fx.log_contains("hello_world.on_cleanup"));
}
