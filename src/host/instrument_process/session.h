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

namespace caliper_surface {

// Only the windowed Mac host and the Linux Vulkan host install a factory. The
// loader owns the session and publishes its status through the same entry as an
// in-process library.
class Session {
public:
    virtual ~Session() = default;
    virtual void poll(caliper_host::InstrumentEntry& entry) = 0;
    virtual void draw(caliper_host::InstrumentEntry& entry, const CaliperFrameInfo& frame) = 0;
    virtual bool reaped() = 0;
    virtual void close_page() = 0;
    virtual bool stop(caliper_host::InstrumentEntry& entry) = 0;
    virtual bool waiting() const = 0;
    virtual bool captures_escape() const = 0;
};
using Factory = std::function<std::unique_ptr<Session>(caliper_host::InstrumentEntry&)>;

using StopCommand = std::function<void(const std::string&)>;

#if defined(__APPLE__) || (defined(__linux__) && defined(CALIPER_HAVE_VULKAN))
void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&,
               std::function<bool()> overlay_open, StopCommand stop_command);
#else
inline void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&,
                      std::function<bool()>, StopCommand) {}
#endif

} // namespace caliper_surface
