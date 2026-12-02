#include <caliper/caliper.hpp>
#include <caliper/live_net.h>

#include <iostream>
#include <vector>

int main() {
    if (CALIPER_NET_PROTOCOL_MAJOR != 3u) {
        std::cerr << "unexpected wire protocol major\n";
        return 1;
    }

    caliper::Session sess;
    caliper::ServeOptions sopt;
    sopt.port = 0;
    sopt.script = "cpp_install_sending_only";
    sess.serve(sopt);

    if (!sess.serving() || sess.port() == 0 || sess.stream_url().empty()) {
        std::cerr << "session did not start serving\n";
        return 1;
    }

    const uint16_t port = sess.port();
    std::vector<float> tensor_data(16, 0.5f);
    for (size_t i = 0; i < tensor_data.size(); ++i) {
        tensor_data[i] = static_cast<float>(i) / 15.0f;
    }
    const auto tv = caliper::TensorView::from_vector(tensor_data, {4, 4});
    caliper::ShowOptions show_opts;
    show_opts.cmap = "viridis";
    show_opts.rate_hz = 0.0;
    if (!sess.show(tv, "weights", show_opts)) {
        std::cerr << "sess.show failed\n";
        return 1;
    }
    sess.publish("weights", tv);

    if (!sess.series(1.5, "loss") || !sess.series(0.75, "loss")) {
        std::cerr << "sess.series failed\n";
        return 1;
    }

    sess.close();
    if (sess.serving()) {
        std::cerr << "session still serving after close\n";
        return 1;
    }

    std::cout << "sending_only ok: port=" << port << "\n";
    return 0;
}
