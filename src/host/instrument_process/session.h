#pragma once
#include <caliper/abi.h>
#include <memory>

namespace caliper_host {
struct InstrumentEntry;
class HostRenderer;
}

namespace caliper_surface {

class Session {
public:
    Session();
    ~Session();
    static bool requested(const caliper_host::InstrumentEntry& entry, bool hidden);
    void open(const caliper_host::InstrumentEntry& entry, caliper_host::HostRenderer& renderer);
    void draw(const CaliperFrameInfo& frame);
private:
    struct State;
    std::unique_ptr<State> state_;
};

} // namespace caliper_surface
