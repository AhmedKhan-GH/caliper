#pragma once
#include "service_channel.h"
#include <memory>

namespace caliper_surface::service {
class Server {
public:
    static std::unique_ptr<Server> start(int frame_fd);
    ~Server();
    bool finish();  // Disconnect and poll completion without waiting on a store call.
private:
    Server();
    struct State;
    struct QueryState;
    std::unique_ptr<QueryState> query_;
    std::unique_ptr<State> stores_, status_;
};

// Install before instrument initialization and stop after all instrument calls.
bool start_client(int frame_fd, std::string* error = nullptr);
void stop_client();
bool client_connected();
const void* proxy_table(const char* id);
Message call(Message request);
void enqueue_log(Message message);
}
