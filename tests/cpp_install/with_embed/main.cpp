#include <caliper/embed.hpp>
#include <caliper/services/metrics_v1.h>

#include <chrono>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: with_embed <out_png> <data_dir>\n";
        return 1;
    }
    const std::string out_png = argv[1];
    const std::string data_dir = argv[2];

    if (caliper::embed::api_version() != static_cast<uint32_t>(CALIPER_EMBED_VERSION)) {
        std::cerr << "embed API version mismatch\n";
        return 1;
    }

    caliper::Session sess;
    caliper::ServeOptions sopt;
    sopt.port = 0;
    sopt.script = "cpp_install_with_embed";
    sess.serve(sopt);
    if (!sess.serving() || sess.port() == 0) {
        std::cerr << "session did not start serving\n";
        return 1;
    }

    const int hm_w = 16;
    const int hm_h = 16;
    std::vector<float> hm(static_cast<size_t>(hm_w * hm_h), 0.0f);
    for (int i = 0; i < hm_w * hm_h; ++i) {
        hm[static_cast<size_t>(i)] = static_cast<float>(i) / static_cast<float>(hm_w * hm_h - 1);
    }
    const auto hm_tv = caliper::TensorView::from_vector(hm, {hm_h, hm_w});

    caliper::ShowOptions show_opts;
    show_opts.cmap = "magma";
    show_opts.rate_hz = 0.0;
    if (!sess.show(hm_tv, "hm", show_opts)) {
        std::cerr << "sess.show failed\n";
        return 1;
    }
    if (!sess.series(2.0, "loss") || !sess.series(1.0, "loss") || !sess.series(0.5, "loss")) {
        std::cerr << "sess.series failed\n";
        return 1;
    }

    caliper::embed::CoreOptions core_opts;
    core_opts.data_dir = data_dir;
    auto maybe_core = caliper::embed::Core::try_create(core_opts);
    if (!maybe_core) {
        std::cerr << "caliper::embed::Core::try_create failed\n";
        sess.close();
        return 1;
    }
    caliper::embed::Core core = std::move(*maybe_core);

    if (!core.attach_offscreen(320, 240, 1.0f)) {
        std::cout << "attach_canvas failed: " << core.last_error() << "\n";
        sess.close();
        return 2;
    }

    if (core.get_service(CALIPER_METRICS_V1) == nullptr) {
        std::cerr << "metrics service missing\n";
        sess.close();
        return 1;
    }

#if defined(__APPLE__)
    if (!core.attach(sess)) {
        std::cerr << "core.attach failed: " << core.last_error() << "\n";
        sess.close();
        return 1;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool arrived = false;
    while (std::chrono::steady_clock::now() < deadline) {
        core.frame();
        const auto loss_vals = core.live_view_values("loss");
        const auto hm_info = core.live_view_info("hm");
        if (core.live_view_count() >= 2 && loss_vals.size() >= 3u && hm_info.has_value() &&
            hm_info->width == hm_w && hm_info->height == hm_h) {
            arrived = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!arrived) {
        std::cerr << "timed out waiting for streamed heatmap and series views\n";
        core.detach();
        sess.close();
        return 1;
    }
#else
    if (!core.show_heatmap("hm", hm_tv)) {
        std::cerr << "core.show_heatmap failed: " << core.last_error() << "\n";
        sess.close();
        return 1;
    }
    std::vector<float> loss_vec = {2.0f, 1.0f, 0.5f};
    if (!core.show_series("loss", caliper::TensorView::from_vector(loss_vec))) {
        std::cerr << "core.show_series failed: " << core.last_error() << "\n";
        sess.close();
        return 1;
    }
#endif

    if (!core.render_png(out_png, 3)) {
        std::cerr << "core.render_png failed: " << core.last_error() << "\n";
#if defined(__APPLE__)
        core.detach();
#endif
        sess.close();
        return 1;
    }

#if defined(__APPLE__)
    core.detach();
#endif
    sess.close();

    std::cout << "with_embed ok: png=" << out_png << "\n";
    return 0;
}
