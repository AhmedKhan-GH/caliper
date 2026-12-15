#include <caliper/caliper.hpp>
#include <caliper/live_net.h>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#include <iostream>
#include <vector>

int main() {
    if (CALIPER_NET_PROTOCOL_MAJOR != 3u) {
        std::cerr << "unexpected wire protocol major\n";
        return 1;
    }

    caliper::Session sess;
#if defined(__linux__)
    caliper::LocalOptions local;
    local.write_session_file = false;
    sess.open_local(local);
    if (!sess.local_open() || sess.local_session().empty() || !sess.local_session_file().empty()) return 1;
#endif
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

#if defined(__linux__)
    // Verify the first view exists in the POSIX namespace without SDK headers.
    const auto name = "/" + sess.local_session() + "-v1";
    const int fd = shm_open(name.c_str(), O_RDONLY, 0);
    if (fd < 0) return 1;
    ::close(fd);
    sess.close_local();
    if (sess.local_open() || !sess.serving()) return 1;
#endif
    sess.close();
    if (sess.serving()) {
        std::cerr << "session still serving after close\n";
        return 1;
    }

    std::cout << "sending_only ok: port=" << port << "\n";
    return 0;
}
