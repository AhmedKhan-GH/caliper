#pragma once
// One event of the event ring and the sink that producers push it to (events.h has the
// ring, design/instruments.md, Events). The kinds and their fields are described at the top
// of events.h. A producer, such as the blueprint runtime, includes this header alone, so
// that it needs neither the ring nor the command queue. event.cpp defines the functions.
#include <nlohmann/json.hpp>

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace caliper_builder {

enum class EventKind { pick, select, control, run, blueprint, approval, program, state, cursor, chat };

// "pick", "select", "control", "run", "blueprint", "approval", "program",
// "state", "cursor", "chat".
const char* event_kind_name(EventKind kind);
std::optional<EventKind> event_kind_from_name(std::string_view name);

// One event. seq and time are set by the ring on push.
struct Event {
    std::uint64_t seq = 0;
    std::string time;                 // UTC ISO 8601 with milliseconds
    EventKind kind = EventKind::pick;
    std::string panel;                // the blueprint panel or control; empty: none
    std::string view;                 // pick and select: the live view; empty: none
    std::string origin = "ui";        // "ui", "builder", "agent", "mcp", "api" or "script"
    nlohmann::json fields = nlohmann::json::object();   // the kind's own fields (design/instruments.md)
};

// The event in the command table's form: seq, time, kind, panel, view and
// origin (null for an empty panel or view), then the kind's fields.
nlohmann::json event_json(const Event& event);

// Where producers push events: the session's ring, or a test's recorder.
class EventSink {
public:
    virtual ~EventSink() = default;
    // Records the event and returns its seq; 0 when the sink is closed.
    virtual std::uint64_t push(Event event) = 0;
};

}  // namespace caliper_builder
