#pragma once

#include <functional>

namespace caliper_host {
struct InstrumentEntry;
struct LaunchOutcome;

LaunchOutcome launch_library(const InstrumentEntry& entry, bool on_page, const std::function<bool()>& open_page);
}
