#pragma once

#include <functional>

namespace caliper_host {
class InstrumentLoader;
struct LaunchOutcome;

LaunchOutcome launch_library(const InstrumentLoader& loader, int index, bool on_page,
                             const std::function<bool()>& open_page);
}
