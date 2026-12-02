// Per-frame keyboard and cursor state synchronization for an instrument
// (blueprint_shortcuts.h).
//
// The runtime calls handle_instrument_keys() once a frame before it draws the
// controls so the session's values see the current cursor of the kept steps.
#include "blueprint_runtime/blueprint_shortcuts.h"

namespace caliper_host {

bool handle_instrument_keys(const caliper_builder::blueprint::Blueprint& blueprint, BlueprintLiveHost& host) {
    (void)blueprint;
    if (host.values && host.history) host.values->set_cursor(host.history->cursor());
    return false;
}

}  // namespace caliper_host
