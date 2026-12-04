#pragma once

#include <caliper/abi.h>
#include <functional>
#include <memory>
#include <string>

namespace caliper_host {
struct InstrumentEntry;
class InstrumentLoader;
class HostRenderer;
}
class LandingScreen;

namespace caliper_surface {

// Only the windowed Mac host installs a factory. The loader owns the session
// and publishes its status through the same entry as an in-process library.
class Session {
public:
    virtual ~Session() = default;
    virtual void poll(caliper_host::InstrumentEntry& entry) = 0;
    virtual void draw(caliper_host::InstrumentEntry& entry, const CaliperFrameInfo& frame) = 0;
    virtual bool reaped() = 0;
    virtual void close_page() = 0;
    virtual void stop(caliper_host::InstrumentEntry& entry) = 0;
    virtual bool waiting() const = 0;
    virtual bool captures_escape() const = 0;
};
using Factory = std::function<std::unique_ptr<Session>(caliper_host::InstrumentEntry&)>;

using StopCommand = std::function<void(const std::string&)>;

#ifdef __APPLE__
void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&, LandingScreen&,
               std::function<bool()> overlay_open, StopCommand stop_command);
#else
inline void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&, LandingScreen&,
                      std::function<bool()>, StopCommand) {}
#endif

} // namespace caliper_surface
