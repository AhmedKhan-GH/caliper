#pragma once

#include <string>

namespace caliper_host {
struct DeviceInfo;
}  // namespace caliper_host

namespace caliper_alive {

enum class ConnectionRouteState {
    disconnected,
    local,
    live,
    reconnecting,
    ended,
};

struct ConnectionInput {
    std::string device_name;
    std::string backend_name;
    bool attached = false;
    bool is_network_stream = false;
    bool is_local_managed_run = false;
    bool producer_alive = false;
    bool pending = false;
    bool ended = false;
    std::string problem;
#ifdef __APPLE__
    bool on_apple_host = true;
#else
    bool on_apple_host = false;
#endif
};

struct ConnectionPillModel {
    ConnectionRouteState state = ConnectionRouteState::disconnected;
    std::string device_short;
    std::string backend_short;
    std::string route_short;
    std::string text;
    std::string tooltip;
};

ConnectionInput connection_from_host_device(const caliper_host::DeviceInfo& info,
                                            bool attached = false,
                                            bool is_network_stream = false,
                                            bool is_local_managed_run = false,
                                            bool producer_alive = false,
                                            bool pending = false,
                                            bool ended = false,
                                            std::string problem = {});

ConnectionPillModel evaluate_connection_pill(const ConnectionInput& in);

}  // namespace caliper_alive
