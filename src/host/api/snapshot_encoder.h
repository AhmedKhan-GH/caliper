#pragma once
// ============================================================================
// snapshot_encoder.h: the writer of deferred command results (caliper_builder::DeferredResult), which
// page.snapshot gives so that the frame thread never writes the browser's instrument page snapshot as
// JSON. One long-lived thread writes them, off the frame thread and off the hub's thread, which carries
// the live streams.
//
// The writer keeps one slot for each browser session: at most one write running and one waiting. A
// newer result of the same session replaces the waiting one, and the request that waited for the
// replaced result is answered with the newer text, as a compositor takes only the newest frame; a slow
// reader thus never piles up writes. A request without a browser session (the read-only viewer link)
// gets a slot of its own. The number of slots is bounded by the API server's commands held at once
// (ApiServer::Options::max_commands), because each waiting write belongs to a held command, and a slot
// is released when its last write ends.
//
// THREADS. pending() and the PendingCommand's ready() and envelope() may run on any thread and never
// wait for a write. The writer's thread touches only the result objects it was handed, never the
// session. shutdown() stops the thread after the write that runs, joins it, and answers every request
// that still waits with command.shutdown; the destructor calls it. A PendingCommand stays valid after
// the writer is gone.
// ============================================================================
#include "api/command_gateway.h"

#include <caliper_builder/commands/command.h>

#include <cstddef>
#include <cstdint>
#include <future>
#include <memory>
#include <string>

namespace caliper_api {

class SnapshotEncoder {
public:
    SnapshotEncoder();
    ~SnapshotEncoder();
    SnapshotEncoder(const SnapshotEncoder&) = delete;
    SnapshotEncoder& operator=(const SnapshotEncoder&) = delete;

    // The PendingCommand of one command over the queue's future: ready once the command layer has
    // answered and, for a deferred result, once the writer has written its text in `slot`.
    std::unique_ptr<PendingCommand> pending(std::future<caliper_builder::CommandResult> result, std::string slot);
    void shutdown();

    // For tests: the slots held now, the writes done, and whether the thread runs.
    std::size_t slots() const;
    std::uint64_t writes() const;
    bool running() const;

    struct State;

private:
    std::shared_ptr<State> state_;
};

// The slot of an invocation: its browser session, else a slot of its own.
std::string snapshot_slot(const caliper_builder::CommandInvocation& invocation);

}  // namespace caliper_api
