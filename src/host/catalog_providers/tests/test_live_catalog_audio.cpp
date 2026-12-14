// test_live_catalog_audio.cpp: Condition 1 bounded StepHistory retention tests
// for CALIPER_LIVE_KIND_AUDIO through LiveCatalog, plus panel_data encode_ui
// compact audio_sources metadata checks.
#include <doctest/doctest.h>

#include "catalog_providers/live_catalog.h"
#include "live/live_source.h"

#include <caliper/live.h>
#include <caliper_builder/blueprint/format.h>
#include <caliper_builder/session/history.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/resolve.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace caliper_builder;
using namespace caliper_host;

namespace {

blueprint::Blueprint audio_blueprint(const std::string& extra = {}) {
    const std::string toml =
        "caliper_blueprint = 4\n"
        "[[source]]\n"
        "id = \"speech\"\n"
        "catalog = \"live:speech\"\n"
        "history = 64\n" +
        extra;
    auto r = blueprint::parse_toml(toml);
    REQUIRE_MESSAGE(r.ok(), r.error.message);
    return std::move(r.blueprint);
}

}  // namespace

TEST_SUITE("audio") {

TEST_CASE("audio retention: Condition 1 default StepHistory evicts at 128 MiB per-source budget over 40 steps") {
    StepHistory history;
    const blueprint::Blueprint bp = audio_blueprint();
    history.configure(bp);

    LiveCatalog::Options opt;
    opt.history = &history;
    auto catalog = std::make_shared<LiveCatalog>(opt);

    // 16 MiB stereo float32 frames at 48 kHz: 2,097,152 frames * 2 channels * 4 bytes = 16 MiB per step.
    // 40 steps ingest 640 MiB total while kHistorySourceBytes caps per-source retention at 128 MiB (8 steps).
    constexpr std::int64_t kFrames = 2097152;
    constexpr std::int64_t kChannels = 2;
    constexpr std::size_t kElems = static_cast<std::size_t>(kFrames * kChannels);
    constexpr std::size_t kClipBytes = kElems * sizeof(float);
    REQUIRE(kClipBytes == (16ull << 20));

    std::vector<float> pcm(kElems, 0.0f);

    for (std::int64_t step = 1; step <= 40; ++step) {
        pcm[0] = static_cast<float>(step) * 0.01f;
        pcm[kElems - 1] = -static_cast<float>(step) * 0.02f;

        caliper_live::Snapshot snap;
        snap.kind = CALIPER_LIVE_KIND_AUDIO;
        snap.dtype = CALIPER_DT_F32;
        snap.ndim = 2;
        snap.shape[0] = kFrames;
        snap.shape[1] = kChannels;
        snap.sample_rate = 48000;
        snap.seq = static_cast<std::uint64_t>(step);
        snap.data = pcm.data();
        snap.payload_bytes = kClipBytes;
        snap.has_stamp = true;
        snap.stamp_step = step;

        catalog->retain_snapshot("speech", snap);

        CHECK(history.retained_bytes() <= history.budget_bytes());
        CHECK(history.retained_bytes() <= kHistorySourceBytes);
    }

    // Oldest steps evicted; newest 8 steps (33..40) retained within 128 MiB.
    CHECK_FALSE(history.at("speech", 1).has_value());
    CHECK_FALSE(history.at("speech", 32).has_value());

    const auto kept = history.kept();
    REQUIRE(kept.size() == 1);
    CHECK(kept[0].source == "speech");
    CHECK(kept[0].steps == 8);
    CHECK(kept[0].first == 33);
    CHECK(kept[0].last == 40);
    CHECK(kept[0].bytes == kHistorySourceBytes);

    for (std::int64_t step = 33; step <= 40; ++step) {
        const auto got = history.at("speech", step);
        REQUIRE(got.has_value());
        CHECK(got->first == step);
        const TensorData& t = got->second;
        CHECK(t.dtype() == DType::f32);
        CHECK(t.shape() == std::vector<std::int64_t>{kFrames, kChannels});
        CHECK(t.sample_rate_hz() == 48000u);
        CHECK(t.nbytes() == kClipBytes);
        CHECK(t.element(0) == doctest::Approx(static_cast<double>(step) * 0.01));
        CHECK(t.element(kElems - 1) == doctest::Approx(-static_cast<double>(step) * 0.02));
    }
}

TEST_CASE("audio retention: Condition 1 smaller 64 MiB global StepHistory budget evicts cleanly over 40 steps") {
    constexpr std::size_t kBudget = 64ull << 20;
    StepHistory history(kBudget);
    const blueprint::Blueprint bp = audio_blueprint();
    history.configure(bp);

    LiveCatalog::Options opt;
    opt.history = &history;
    auto catalog = std::make_shared<LiveCatalog>(opt);

    // 8 MiB stereo float32 frames at 48 kHz: 40 steps ingest 320 MiB under a 64 MiB global budget (8 steps kept).
    constexpr std::int64_t kFrames = 1048576;
    constexpr std::int64_t kChannels = 2;
    constexpr std::size_t kElems = static_cast<std::size_t>(kFrames * kChannels);
    constexpr std::size_t kClipBytes = kElems * sizeof(float);
    REQUIRE(kClipBytes == (8ull << 20));

    std::vector<float> pcm(kElems, 0.0f);

    for (std::int64_t step = 1; step <= 40; ++step) {
        pcm[0] = static_cast<float>(step) * 0.005f;
        pcm[kElems - 1] = -static_cast<float>(step) * 0.015f;

        caliper_live::Snapshot snap;
        snap.kind = CALIPER_LIVE_KIND_AUDIO;
        snap.dtype = CALIPER_DT_F32;
        snap.ndim = 2;
        snap.shape[0] = kFrames;
        snap.shape[1] = kChannels;
        snap.sample_rate = 48000;
        snap.seq = static_cast<std::uint64_t>(step);
        snap.data = pcm.data();
        snap.payload_bytes = kClipBytes;
        snap.has_stamp = true;
        snap.stamp_step = step;

        catalog->retain_snapshot("speech", snap);

        CHECK(history.retained_bytes() <= kBudget);
        CHECK(history.retained_bytes() <= history.budget_bytes());
    }

    CHECK_FALSE(history.at("speech", 1).has_value());
    CHECK_FALSE(history.at("speech", 32).has_value());

    const auto got = history.at("speech", 40);
    REQUIRE(got.has_value());
    CHECK(got->first == 40);
    CHECK(got->second.sample_rate_hz() == 48000u);
    CHECK(got->second.shape() == std::vector<std::int64_t>{kFrames, kChannels});
    CHECK(got->second.element(0) == doctest::Approx(40.0 * 0.005));
    CHECK(got->second.element(kElems - 1) == doctest::Approx(-40.0 * 0.015));
}

TEST_CASE("audio retention: LiveCatalog apply fallback and panel_data encode_ui compact metadata") {
    StepHistory history;
    const blueprint::Blueprint bp = audio_blueprint(
        "[[source]]\n"
        "id = \"mel\"\n"
        "catalog = \"live:mel\"\n"
        "[[panel]]\n"
        "id = \"stage\"\n"
        "primitive = \"ui\"\n"
        "piece = \"demo\"\n"
        "speech_audio = \"speech\"\n"
        "mel = \"mel\"\n");
    history.configure(bp);

    LiveCatalog::Options opt;
    opt.history = &history;
    auto catalog = std::make_shared<LiveCatalog>(opt);

    std::vector<float> audio_pcm(1600 * 2, 0.125f);
    LiveCatalog::ViewFrame f;
    f.name = "speech";
    f.kind = CALIPER_LIVE_KIND_AUDIO;
    f.updates = 1;
    f.has_payload = true;
    f.dtype = DType::f32;
    f.shape = {1600, 2};
    f.data = reinterpret_cast<const std::uint8_t*>(audio_pcm.data());
    f.payload_bytes = audio_pcm.size() * sizeof(float);
    f.sample_rate_hz = 16000;
    f.step = 7;
    f.retained = false;

    catalog->apply(true, "sess-1", {f});

    const ServedData served = catalog->read("live:speech", {});
    REQUIRE(served.error.ok());
    CHECK(served.tensor.sample_rate_hz() == 16000u);
    CHECK(served.tensor.shape() == std::vector<std::int64_t>{1600, 2});

    const auto kept = history.at("speech", 7);
    REQUIRE(kept.has_value());
    CHECK(kept->first == 7);
    CHECK(kept->second.sample_rate_hz() == 16000u);

    // panel_data encode_ui puts audio metadata in data["audio_sources"] and skips tensors/series/raw_sources.
    PanelData pd;
    pd.panel = "stage";
    pd.primitive = blueprint::Primitive::ui;
    pd.generation = 3;

    SlotData audio_slot;
    audio_slot.slot = "speech_audio";
    audio_slot.source = "speech";
    audio_slot.tensor = served.tensor;
    audio_slot.step = 7;
    audio_slot.generation = 3;
    pd.slots.push_back(std::move(audio_slot));

    SlotData mel_slot;
    mel_slot.slot = "mel";
    mel_slot.source = "mel";
    auto mel_alloc = TensorData::allocate(DType::f32, {2, 2});
    REQUIRE(mel_alloc.error.ok());
    mel_slot.tensor = std::move(mel_alloc.tensor);
    mel_slot.step = 7;
    mel_slot.generation = 3;
    pd.slots.push_back(std::move(mel_slot));

    const nlohmann::json res = panel_data_result(bp, pd, 1);
    REQUIRE(res.contains("data"));
    const auto& data = res["data"];
    REQUIRE(data.contains("audio_sources"));
    REQUIRE(data["audio_sources"].contains("speech_audio"));
    const auto& am = data["audio_sources"]["speech_audio"];
    CHECK(am["source"] == "speech");
    CHECK(am["slot"] == "speech_audio");
    CHECK(am["sample_rate"] == 16000);
    CHECK(am["channels"] == 2);
    CHECK(am["frames"] == 1600);
    CHECK(am["duration_s"].get<double>() == doctest::Approx(0.1));
    CHECK(am["step"] == 7);
    CHECK(am["generation"] == 3);

    CHECK_FALSE(data["tensors"].contains("speech_audio"));
    CHECK_FALSE(data["series"].contains("speech_audio"));
    CHECK_FALSE(data["raw_sources"].contains("speech_audio"));
    CHECK(data["tensors"].contains("mel"));

    // A UI panel without audio slots omits "audio_sources".
    PanelData pd_plain;
    pd_plain.panel = "stage";
    pd_plain.primitive = blueprint::Primitive::ui;
    pd_plain.generation = 4;
    pd_plain.slots.push_back(pd.slots[1]);
    const nlohmann::json plain_res = panel_data_result(bp, pd_plain, 2);
    CHECK_FALSE(plain_res["data"].contains("audio_sources"));
}

}  // TEST_SUITE("audio")
