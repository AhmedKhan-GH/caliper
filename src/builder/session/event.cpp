// The names of the event kinds and the event in the command table's form (event.h,
// design/instruments.md, Events). The ring itself is in event_ring.cpp.
#include <caliper_builder/session/event.h>

#include <vector>

namespace caliper_builder {

using json = nlohmann::json;

const char* event_kind_name(EventKind kind) {
    switch (kind) {
        case EventKind::pick: return "pick";
        case EventKind::select: return "select";
        case EventKind::control: return "control";
        case EventKind::run: return "run";
        case EventKind::blueprint: return "blueprint";
        case EventKind::approval: return "approval";
        case EventKind::program: return "program";
        case EventKind::state: return "state";
        case EventKind::cursor: return "cursor";
        case EventKind::chat: return "chat";
    }
    return "pick";
}

std::optional<EventKind> event_kind_from_name(std::string_view name) {
    for (EventKind k : {EventKind::pick, EventKind::select, EventKind::control, EventKind::run, EventKind::blueprint,
                        EventKind::approval, EventKind::program, EventKind::state, EventKind::cursor,
                        EventKind::chat})
        if (name == event_kind_name(k)) return k;
    return std::nullopt;
}

// The keys a kind adds to the six common ones (command_table.json, event).
// event_json() keeps only these, so that a producer's extra detail, such as
// the item space of a scene's selection, never leaves the schema.
const std::vector<const char*>& kind_keys(EventKind kind) {
    // A pick of a piece's item adds program and item (design/programmable-graphics.md, Picking).
    static const std::vector<const char*> pick = {"entity", "primitive", "index",   "row_id", "position",
                                                  "pixel",  "fields",    "program", "item",   "annotation"};
    static const std::vector<const char*> select = {"entities", "truncated"};
    static const std::vector<const char*> control = {"control", "bind", "value", "key"};
    // The runner's change (design/hosted-runs.md, Runner Events) adds run,
    // parent, exit_code and error.
    // An intervention applied at a step (design/gpu-programs.md) adds point and op.
    static const std::vector<const char*> run = {"change", "state",  "step",   "name",      "value", "status", "text",
                                                 "attached", "script", "run", "parent", "exit_code", "error",
                                                 "point", "op"};
    static const std::vector<const char*> blueprint = {"command", "event", "instrument"};
    static const std::vector<const char*> approval = {"approval", "command", "state", "target"};
    // design/gpu-programs.md, Program Events; an instance of a piece adds
    // half and pass (design/programmable-graphics.md, Status and Events).
    static const std::vector<const char*> program = {"program", "change", "host", "half", "pass",
                                                     "code",    "message", "line", "column"};
    // design/instrument-interface.md, Events.
    static const std::vector<const char*> state = {"state", "value", "previous", "writer"};
    static const std::vector<const char*> cursor = {"change", "step", "first", "latest", "playing", "speed"};
    // The side chat's conversation changed (docs/agents/side-chat.md): its
    // state and stamp only, never its text, because every origin that may
    // call events.wait reads the ring.
    static const std::vector<const char*> chat = {"state", "stamp"};
    switch (kind) {
        case EventKind::pick: return pick;
        case EventKind::select: return select;
        case EventKind::control: return control;
        case EventKind::run: return run;
        case EventKind::blueprint: return blueprint;
        case EventKind::approval: return approval;
        case EventKind::program: return program;
        case EventKind::state: return state;
        case EventKind::cursor: return cursor;
        case EventKind::chat: return chat;
    }
    return pick;
}

nlohmann::json event_json(const Event& event) {
    json out = json::object();
    if (event.fields.is_object())
        for (const char* key : kind_keys(event.kind)) {
            const auto it = event.fields.find(key);
            if (it != event.fields.end()) out[key] = *it;
        }
    // A cleared selection names no entity.
    if (event.kind == EventKind::select && !out.contains("entities")) out["entities"] = json::array();
    out["seq"] = event.seq;
    out["time"] = event.time;
    out["kind"] = event_kind_name(event.kind);
    out["panel"] = event.panel.empty() ? json(nullptr) : json(event.panel);
    out["view"] = event.view.empty() ? json(nullptr) : json(event.view);
    out["origin"] = event.origin;
    return out;
}

}  // namespace caliper_builder
