// test_cpp_audio.cpp: C++ SDK Session::audio tests covering off-by-default gate,
// Condition 3 zero device work when disabled, metadata validation, network
// capability gating, local shared memory, and optional LibTorch integration.
#ifdef CALIPER_TEST_WITH_TORCH
#  include <caliper/torch.hpp>
#  ifdef CHECK
#    undef CHECK
#  endif
#else
#  include <caliper/caliper.hpp>
#endif

#include <doctest/doctest.h>

#include "caliper/live_net.h"
#include "env_gen.h"
#include "net/json.h"
#include "net/wire.h"
#if !defined(_WIN32)
#  include "test_viewer_helper.h"
#endif
#if (defined(__APPLE__) || defined(__linux__)) && !defined(CALIPER_TEST_WITH_TORCH)
#  include "caliper/live.h"
#  include "live/live_shm.h"
#  include <fcntl.h>
#  include <sys/mman.h>
#  include <unistd.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace wire = caliper_net::wire;
using caliper_net::Json;

namespace {

struct AudioEnvGuard {
    bool had = false;
    std::string old_val;
    AudioEnvGuard() {
        if (const char* v = std::getenv(caliper_env::kAudio)) {
            had = true;
            old_val = v;
        }
    }
    void set(const char* v) {
#if defined(_WIN32)
        _putenv_s(caliper_env::kAudio, v ? v : "");
#else
        if (v) ::setenv(caliper_env::kAudio, v, 1);
        else ::unsetenv(caliper_env::kAudio);
#endif
    }
    void unset() { set(nullptr); }
    ~AudioEnvGuard() {
        if (had) set(old_val.c_str());
        else unset();
    }
};

#ifndef CALIPER_TEST_WITH_TORCH
int64_t json_i64(const Json* v) {
    int64_t out = -1;
    REQUIRE(v != nullptr);
    REQUIRE(v->get_i64(&out));
    return out;
}
#endif

}  // namespace

TEST_SUITE("audio") {

#ifndef CALIPER_TEST_WITH_TORCH

TEST_CASE("cpp audio: off by default, env toggle, and explicit ServeOptions/ConnectOptions overrides") {
    AudioEnvGuard env;
    env.unset();

    {
        caliper::Session s;
        CHECK_FALSE(s.audio_enabled());
        s.enable_audio(true);
        CHECK(s.audio_enabled());
        s.enable_audio(false);
        CHECK_FALSE(s.audio_enabled());
    }

    env.set("0");
    {
        caliper::Session s;
        CHECK_FALSE(s.audio_enabled());
    }

    env.set("1");
    {
        caliper::Session s;
        CHECK(s.audio_enabled());
#if !defined(_WIN32)
        caliper::ServeOptions so;
        so.port = 0;
        so.audio = false;
        s.serve(so);
        CHECK_FALSE(s.audio_enabled());
        s.close();
#endif
    }

    env.unset();
#if !defined(_WIN32)
    {
        caliper::Session s;
        caliper::ServeOptions so;
        so.port = 0;
        so.audio = true;
        s.serve(so);
        CHECK(s.audio_enabled());
        s.close();
    }
#endif
}

TEST_CASE("cpp audio: Condition 3 off-gate validates metadata and never calls GPU to_cpu") {
    AudioEnvGuard env;
    env.unset();

    caliper::Session sess;
    REQUIRE_FALSE(sess.audio_enabled());

    int to_cpu_calls = 0;
    auto make_gpu_tv = [&](caliper::Device dev, caliper::DType dt, std::vector<int64_t> shape) {
        caliper::TensorView tv;
        tv.native_handle = reinterpret_cast<void*>(uintptr_t(0x1000));
        tv.dtype = dt;
        tv.shape = std::move(shape);
        tv.device = dev;
        tv.to_cpu = [&to_cpu_calls]() -> caliper::TensorView {
            ++to_cpu_calls;
            FAIL("to_cpu must not be invoked when audio is off");
            return {};
        };
        return tv;
    };

    // Valid GPU TensorViews return false with zero host copies.
    CHECK_FALSE(sess.audio("clip_cuda_mono", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {4800}), 48000));
    CHECK_FALSE(sess.audio("clip_cuda_stereo", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F16, {4800, 2}), 48000));
    CHECK_FALSE(sess.audio("clip_metal_bf16", make_gpu_tv(caliper::Device::metal(0), caliper::DType::BF16, {1600, 1}), 16000));
    CHECK(to_cpu_calls == 0);

    // Raw float* valid call also returns false when off.
    std::vector<float> dummy(16, 0.0f);
    CHECK_FALSE(sess.audio("clip_raw", dummy.data(), 8, 2, 48000));

    // Invalid metadata MUST still throw std::invalid_argument even when audio is off, with zero to_cpu calls.
    CHECK_THROWS_AS(sess.audio("", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio(std::string(64, 'a'),
                               make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("bad##name", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("lo_sr", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}), 7999),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("hi_sr", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}), 192001),
                    std::invalid_argument);
    {
        caliper::AudioOptions bad_opt;
        bad_opt.rate_hz = -1.0;
        CHECK_THROWS_AS(sess.audio("bad_rate", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16}),
                                   48000, bad_opt),
                        std::invalid_argument);
    }
    for (caliper::DType bad_dt :
         {caliper::DType::I32, caliper::DType::I64, caliper::DType::U8, caliper::DType::U16, caliper::DType::U32}) {
        CAPTURE(static_cast<int>(bad_dt));
        CHECK_THROWS_AS(sess.audio("bad_dt", make_gpu_tv(caliper::Device::cuda(0), bad_dt, {16}), 48000),
                        std::invalid_argument);
    }
    CHECK_THROWS_AS(sess.audio("rank0", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("rank3", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {1, 16, 2}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("empty", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {0}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("three_ch", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {16, 3}), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("oversize",
                               make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32,
                                           {static_cast<int64_t>(CALIPER_NET_AUDIO_MAX_FRAMES + 1)}),
                               48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("null_ptr", static_cast<const float*>(nullptr), 16, 1, 48000), std::invalid_argument);

    // Channels-first [2, 1000] throws invalid_argument advising transpose.
    bool got_transpose_hint = false;
    try {
        sess.audio("ch_first", make_gpu_tv(caliper::Device::cuda(0), caliper::DType::F32, {2, 1000}), 48000);
    } catch (const std::invalid_argument& e) {
        const std::string msg = e.what();
        got_transpose_hint = msg.find("frames-first") != std::string::npos && msg.find("transpose") != std::string::npos;
    }
    CHECK(got_transpose_hint);
    CHECK(to_cpu_calls == 0);
}

#if !defined(_WIN32)

TEST_CASE("cpp audio: enabled validates finiteness and streams bit-exact PCM with capability gating") {
    AudioEnvGuard env;
    env.unset();

    caliper::Session sess;
    caliper::ServeOptions so;
    so.port = 0;
    so.audio = true;
    sess.serve(so);
    REQUIRE(sess.serving());
    REQUIRE(sess.audio_enabled());

    // NaN and Inf rejected when enabled.
    std::vector<float> bad_nan = {0.0f, std::numeric_limits<float>::quiet_NaN(), 0.5f, -0.5f};
    std::vector<float> bad_inf = {0.0f, std::numeric_limits<float>::infinity(), 0.5f, -0.5f};
    CHECK_THROWS_AS(sess.audio("speech", bad_nan.data(), 2, 2, 48000), std::invalid_argument);
    CHECK_THROWS_AS(sess.audio("speech", bad_inf.data(), 2, 2, 48000), std::invalid_argument);

    // Publish stereo PCM.
    std::vector<float> pcm(32);
    for (size_t i = 0; i < pcm.size(); ++i) {
        pcm[i] = std::sin(static_cast<float>(i) * 0.2f);
    }
    REQUIRE(sess.audio("speech", caliper::TensorView::from_vector(pcm, {16, 2}), 48000));

    // Also publish an f16 mono clip to verify dtype conversion on CPU.
    std::vector<uint16_t> f16_half = {0x3800, 0xBC00, 0x3C00, 0x0000};  // 0.5, -1.0, 1.0, 0.0
    REQUIRE(sess.audio("half_mono", caliper::TensorView::from_cpu(f16_half.data(), caliper::DType::F16, {4}), 16000));

    caliper_test::TestViewer audio_viewer({CALIPER_NET_CAP_AUDIO, CALIPER_NET_CAP_TIMELINES});
    caliper_test::TestViewer plain_viewer({CALIPER_NET_CAP_TIMELINES});

    wire::Welcome aw, pw;
    REQUIRE(audio_viewer.connect(sess.stream_url(), 5000, &aw));
    REQUIRE(plain_viewer.connect(sess.stream_url(), 5000, &pw));
    CHECK(std::find(aw.capabilities.begin(), aw.capabilities.end(), CALIPER_NET_CAP_AUDIO) != aw.capabilities.end());
    CHECK(std::find(pw.capabilities.begin(), pw.capabilities.end(), CALIPER_NET_CAP_AUDIO) != pw.capabilities.end());

    // Audio viewer sees both audio views; plain viewer sees zero audio views.
    wire::Views av, pv;
    REQUIRE(audio_viewer.wait_for<wire::Views>(&av, [](const wire::Views& v) { return v.views.size() == 2; }));
    REQUIRE(plain_viewer.wait_for<wire::Views>(&pv));
    CHECK(pv.views.size() == 0);

    bool saw_speech = false;
    bool saw_half = false;
    for (const auto& entry : av.views.items()) {
        const std::string n = entry.find("name")->as_string();
        CHECK(json_i64(entry.find("kind")) == CALIPER_NET_KIND_AUDIO);
        CHECK(entry.find("default")->is_object());
        CHECK(entry.find("default")->size() == 0);
        if (n == "speech") {
            saw_speech = true;
            CHECK(json_i64(entry.find("sample_rate")) == 48000);
        } else if (n == "half_mono") {
            saw_half = true;
            CHECK(json_i64(entry.find("sample_rate")) == 16000);
        }
    }
    CHECK(saw_speech);
    CHECK(saw_half);

    // Plain viewer SUBSCRIBE to audio returns unknown_view.
    {
        wire::Subscribe sub;
        sub.request_id = 1;
        sub.sub = 1;
        sub.view = "speech";
        sub.data_view = Json::object();
        REQUIRE(plain_viewer.send(sub));
        wire::ViewReply rep;
        REQUIRE(plain_viewer.wait_for<wire::ViewReply>(&rep, [](const wire::ViewReply& r) { return r.request_id == 1; }));
        REQUIRE(rep.error.is_object());
        CHECK(rep.error.find("code")->as_string() == CALIPER_NET_ERR_UNKNOWN_VIEW);
    }

    // Audio viewer SUBSCRIBE with non-empty data_view returns bad_data_view.
    {
        wire::Subscribe sub;
        sub.request_id = 2;
        sub.sub = 1;
        sub.view = "speech";
        Json dv = Json::object();
        dv.set("source", "samples");
        sub.data_view = std::move(dv);
        REQUIRE(audio_viewer.send(sub));
        wire::ViewReply rep;
        REQUIRE(audio_viewer.wait_for<wire::ViewReply>(&rep, [](const wire::ViewReply& r) { return r.request_id == 2; }));
        REQUIRE(rep.error.is_object());
        CHECK(rep.error.find("code")->as_string() == CALIPER_NET_ERR_BAD_DATA_VIEW);
    }

    // Audio viewer SUBSCRIBE with {} receives bit-exact stereo PCM + sample_rate.
    {
        wire::Subscribe sub;
        sub.request_id = 3;
        sub.sub = 2;
        sub.view = "speech";
        sub.data_view = Json::object();
        REQUIRE(audio_viewer.send(sub));
        wire::ViewReply rep;
        REQUIRE(audio_viewer.wait_for<wire::ViewReply>(&rep, [](const wire::ViewReply& r) { return r.request_id == 3; }));
        CHECK_FALSE(rep.error.is_object());

        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> keep;
        REQUIRE(audio_viewer.wait_for<wire::Snapshot>(
            &snap, [](const wire::Snapshot& s) { return s.view == "speech"; }, 5000, &keep));
        CHECK(snap.kind == CALIPER_NET_KIND_AUDIO);
        CHECK(snap.sample_rate == 48000);
        CHECK(snap.data.shape == std::vector<int64_t>{16, 2});
        REQUIRE(snap.data.size == pcm.size() * sizeof(float));
        CHECK(std::memcmp(snap.data.data, pcm.data(), snap.data.size) == 0);
        REQUIRE(snap.stats.size() == 3);
    }

    // Changing sample rate updates VIEWS and delivers a new snapshot with 16000 Hz.
    {
        std::vector<float> pcm2(8, 0.5f);
        REQUIRE(sess.audio("speech", pcm2.data(), 4, 2, 16000));
        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> keep;
        REQUIRE(audio_viewer.wait_for<wire::Snapshot>(
            &snap, [](const wire::Snapshot& s) { return s.view == "speech" && s.sample_rate == 16000; }, 5000, &keep));
        CHECK(snap.data.shape == std::vector<int64_t>{4, 2});
    }

    // Disabling audio mid-session removes kind 9 from VIEWS.
    sess.enable_audio(false);
    wire::Views after_disable;
    REQUIRE(audio_viewer.wait_for<wire::Views>(&after_disable, [](const wire::Views& v) { return v.views.size() == 0; }));

    sess.close();
}

#endif  // !defined(_WIN32)

#if defined(__APPLE__) || defined(__linux__)

TEST_CASE("cpp audio: local shared-memory writes CALIPER_LIVE_KIND_AUDIO and slot sample_rate") {
    AudioEnvGuard env;
    env.set("1");

    caliper::LocalOptions lo;
    lo.session = "cpp-aud-" + std::to_string(getpid());
    lo.script = "local_shm_audio_test";

    namespace fs = std::filesystem;
    struct ScratchDir {
        fs::path path;
        ~ScratchDir() {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };
    const ScratchDir scratch_dir{fs::path(CALIPER_CPP_TEST_SCRATCH_DIR) / lo.session};
    fs::remove_all(scratch_dir.path);
    fs::create_directories(scratch_dir.path);

    caliper::Session sess;
    lo.data_dir = scratch_dir.path.string();
    lo.write_session_file = true;
    sess.open_local(lo);
    REQUIRE(sess.local_open());

    std::vector<float> pcm = {0.25f, -0.25f, 0.5f, -0.5f, 0.75f, -0.75f, 1.0f, -1.0f};
    REQUIRE(sess.audio("local_speech", pcm.data(), 4, 2, 48000));

    // Inspect control segment and audio view segment directly.
    const std::string ctl_name = caliper_live::ctl_name(lo.session);
    int cfd = shm_open(ctl_name.c_str(), O_RDONLY, 0);
    REQUIRE(cfd >= 0);
    const uint64_t clen = caliper_live::ctl_bytes();
    void* cp = mmap(nullptr, static_cast<size_t>(clen), PROT_READ, MAP_SHARED, cfd, 0);
    ::close(cfd);
    REQUIRE(cp != MAP_FAILED);

    const auto* ctl = static_cast<const CaliperLiveControl*>(cp);
    int found = -1;
    for (int i = 0; i < CALIPER_LIVE_MAX_VIEWS; ++i) {
        if (ctl->views[i].state == CALIPER_LIVE_ENTRY_ACTIVE &&
            std::strcmp(ctl->views[i].name, "local_speech") == 0) {
            found = i;
            break;
        }
    }
    REQUIRE(found >= 0);
    const CaliperLiveViewEntry& e = ctl->views[found];
    CHECK(e.kind == CALIPER_LIVE_KIND_AUDIO);
    CHECK(e.dtype == CALIPER_DT_F32);
    CHECK(e.ndim == 2);
    CHECK(e.shape[0] == 4);
    CHECK(e.shape[1] == 2);
    CHECK(e.slot_count == CALIPER_LIVE_SLOTS);
    CHECK(e.aux_count == 0);

    int sfd = shm_open(e.segment, O_RDONLY, 0);
    REQUIRE(sfd >= 0);
    void* sp = mmap(nullptr, static_cast<size_t>(e.segment_bytes), PROT_READ, MAP_SHARED, sfd, 0);
    ::close(sfd);
    REQUIRE(sp != MAP_FAILED);
    const auto* hdr = static_cast<const CaliperLiveSegmentHeader*>(sp);
    const uint32_t slot = caliper_live::load_acquire(&hdr->published_slot);
    REQUIRE(slot < hdr->slot_count);
    CHECK(hdr->slot[slot].sample_rate == 48000u);
    CHECK(hdr->slot[slot].stats_count == 3);
    const auto* payload = reinterpret_cast<const float*>(static_cast<const uint8_t*>(sp) + hdr->slot_offset[slot]);
    CHECK(std::memcmp(payload, pcm.data(), pcm.size() * sizeof(float)) == 0);

    munmap(sp, static_cast<size_t>(e.segment_bytes));
    munmap(cp, static_cast<size_t>(clen));
    sess.close();
}

#endif  // defined(__APPLE__) || defined(__linux__)

#else  // CALIPER_TEST_WITH_TORCH

TEST_CASE("cpp torch audio: Condition 3 off-gate skips conversion on non-contiguous and MPS tensors") {
    AudioEnvGuard env;
    env.unset();

    caliper::Session sess;
    REQUIRE_FALSE(sess.audio_enabled());

    // Non-contiguous float64 CPU tensor with NaN must return false when off (proves no value scan or copy).
    torch::Tensor non_contig = torch::randn({2, 32}, torch::kFloat64).transpose(0, 1);
    REQUIRE_FALSE(non_contig.is_contiguous());
    CHECK_FALSE(caliper::audio(sess, "torch_audio", non_contig, 48000));

    torch::Tensor nan_non_contig = torch::full({2, 16}, std::numeric_limits<double>::quiet_NaN(), torch::kFloat64)
                                       .transpose(0, 1);
    REQUIRE_FALSE(nan_non_contig.is_contiguous());
    CHECK_FALSE(caliper::audio(sess, "torch_nan_off", nan_non_contig, 48000));

    // Invalid metadata still throws when off.
    CHECK_THROWS_AS(caliper::audio(sess, "int_audio", torch::zeros({32}, torch::kInt32), 48000),
                    std::invalid_argument);
    CHECK_THROWS_AS(caliper::audio(sess, "ch_first", torch::zeros({2, 32}, torch::kFloat32), 48000),
                    std::invalid_argument);

#if defined(__APPLE__)
    if (torch::mps::is_available()) {
        // Non-contiguous MPS tensor containing NaN returns false when off with zero GPU sync or host copy.
        torch::Tensor mps_nan =
            torch::full({2, 16}, std::numeric_limits<float>::quiet_NaN(),
                        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kMPS))
                .transpose(0, 1);
        REQUIRE_FALSE(mps_nan.is_contiguous());
        CHECK_FALSE(caliper::audio(sess, "mps_nan_off", mps_nan, 16000));
    }
#endif

    // Enabled accepts non-contiguous float64 CPU tensor, rejects NaN, and streams bit-exact PCM.
#if !defined(_WIN32)
    caliper::ServeOptions so;
    so.port = 0;
    so.audio = true;
    sess.serve(so);
    REQUIRE(sess.serving());
    REQUIRE(sess.audio_enabled());

    CHECK_THROWS_AS(caliper::audio(sess, "torch_nan_on", nan_non_contig, 48000), std::invalid_argument);
    REQUIRE(caliper::audio(sess, "torch_audio", non_contig, 48000));

    caliper_test::TestViewer viewer({CALIPER_NET_CAP_AUDIO, CALIPER_NET_CAP_TIMELINES});
    REQUIRE(viewer.connect(sess.stream_url()));
    wire::Views views;
    REQUIRE(viewer.wait_for<wire::Views>(&views, [](const wire::Views& v) { return v.views.size() >= 1; }));

    {
        wire::Subscribe sub;
        sub.request_id = 1;
        sub.sub = 1;
        sub.view = "torch_audio";
        sub.data_view = Json::object();
        REQUIRE(viewer.send(sub));
        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> keep;
        REQUIRE(viewer.wait_for<wire::Snapshot>(
            &snap, [](const wire::Snapshot& s) { return s.view == "torch_audio"; }, 5000, &keep));
        CHECK(snap.kind == CALIPER_NET_KIND_AUDIO);
        CHECK(snap.sample_rate == 48000);
        CHECK(snap.data.shape == std::vector<int64_t>{32, 2});
        torch::Tensor expected_cpu = non_contig.to(torch::kFloat32).contiguous();
        REQUIRE(snap.data.size == static_cast<size_t>(expected_cpu.numel()) * sizeof(float));
        CHECK(std::memcmp(snap.data.data, expected_cpu.data_ptr<float>(), snap.data.size) == 0);
    }

#  if defined(__APPLE__)
    if (torch::mps::is_available()) {
        torch::Tensor expected_mps_cpu = torch::linspace(-0.75f, 0.75f, 32, torch::kFloat32).reshape({16, 2});
        torch::Tensor mps_non_contig = expected_mps_cpu.transpose(0, 1).contiguous().to(torch::kMPS).transpose(0, 1);
        REQUIRE_FALSE(mps_non_contig.is_contiguous());
        REQUIRE(caliper::audio(sess, "mps_audio", mps_non_contig, 16000));

        wire::Views v2;
        REQUIRE(viewer.wait_for<wire::Views>(&v2, [](const wire::Views& v) { return v.views.size() == 2; }));

        wire::Subscribe sub;
        sub.request_id = 2;
        sub.sub = 2;
        sub.view = "mps_audio";
        sub.data_view = Json::object();
        REQUIRE(viewer.send(sub));
        wire::Snapshot snap;
        std::shared_ptr<const caliper_net::Bytes> keep;
        REQUIRE(viewer.wait_for<wire::Snapshot>(
            &snap, [](const wire::Snapshot& s) { return s.view == "mps_audio"; }, 5000, &keep));
        CHECK(snap.kind == CALIPER_NET_KIND_AUDIO);
        CHECK(snap.sample_rate == 16000);
        CHECK(snap.data.shape == std::vector<int64_t>{16, 2});
        REQUIRE(snap.data.size == static_cast<size_t>(expected_mps_cpu.numel()) * sizeof(float));
        CHECK(std::memcmp(snap.data.data, expected_mps_cpu.data_ptr<float>(), snap.data.size) == 0);
    }
#  endif

    viewer.close();
    sess.close();
#else
    sess.enable_audio(true);
    CHECK(caliper::audio(sess, "torch_audio", non_contig, 48000));
#endif
}

#endif  // CALIPER_TEST_WITH_TORCH

}  // TEST_SUITE("audio")
