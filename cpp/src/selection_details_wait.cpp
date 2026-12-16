// selection_details_wait.cpp: the library's wait for a selection details callback.
#include "controls_state.h"

#include <chrono>

namespace caliper::detail {

bool await_selection_details(std::future<SelectionDetailsOutcome>& outcome) {
    return outcome.wait_for(std::chrono::milliseconds(CALIPER_NET_DETAILS_TIMEOUT_MS)) == std::future_status::ready;
}

}  // namespace caliper::detail
