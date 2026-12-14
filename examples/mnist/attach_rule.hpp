#pragma once
// The rule that starts training in `mnist_train --mode attach`. It needs no
// LibTorch, so the C++ sender tests check it directly.
#include <caliper/caliper.hpp>

namespace mnist {

// On macOS, any attached viewer starts training: Caliper App, Caliper Viewer
// or a WebSocket viewer. On Linux, training waits for the heartbeat of a local
// reader, because the trainer also serves run controls over the network.
inline bool attach_ready(const caliper::Session& session) {
#if defined(__APPLE__)
    return session.attached() > 0;
#else
    return session.local_attached();
#endif
}

}  // namespace mnist
