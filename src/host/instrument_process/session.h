#pragma once

#include <caliper/abi.h>
#include <functional>
#include <memory>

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
    virtual void close_page() = 0;
    virtual void stop(caliper_host::InstrumentEntry& entry) = 0;
    virtual bool waiting() const = 0;
    virtual bool captures_escape() const = 0;
};
using Factory = std::function<std::unique_ptr<Session>(caliper_host::InstrumentEntry&)>;

#ifdef CALIPER_INSTRUMENT_HOST
void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&, LandingScreen&,
               std::function<bool()> overlay_open);
#else
inline void configure(caliper_host::InstrumentLoader&, caliper_host::HostRenderer&, LandingScreen&,
                      std::function<bool()>) {}
#endif

} // namespace caliper_surface
