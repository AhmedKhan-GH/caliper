// blueprint_session_source.cpp: SessionPanelSource (blueprint_runtime.h), the panel source over a
// builder session, and the app's workspace pieces. They are the runtime's only uses of Session and
// of the workspace folder, kept apart so that a build without the session library (the browser
// module) can compile the runtime without them.
#include "blueprint_runtime/blueprint_runtime.h"

#include <caliper_builder/session/piece_commands.h>   // WorkspaceFolderPieces
#include <caliper_builder/session/session.h>

namespace caliper_host {

using caliper_builder::PanelData;
namespace blueprint = caliper_builder::blueprint;

SessionPanelSource::SessionPanelSource(caliper_builder::Session& session, caliper_builder::ResolveLimits limits)
    : session_(session), limits_(limits) {}

// What references and kept steps read now: the session's values, its kept
// steps and its cursor.
static caliper_builder::ChainContext session_chain(caliper_builder::Session& session) {
    const caliper_builder::CursorState c = session.history().cursor();
    return caliper_builder::ChainContext{&session.values(), &session.history(), c.step, c.live};
}

PanelData SessionPanelSource::resolve(const blueprint::Blueprint& s, std::string_view panel_id) {
    const auto displayed = session_.displayed_open_blueprint();
    if (displayed && displayed->blueprint == s && displayed->blueprint.evaluation_owner == s.evaluation_owner)
        return session_.resolve_displayed(panel_id);
    const auto open = session_.open_blueprint();
    if (open && open->blueprint == s && open->blueprint.evaluation_owner == s.evaluation_owner)
        return session_.resolve(panel_id);
    const caliper_builder::ChainContext chain = session_chain(session_);
    return caliper_builder::resolve_panel(s, panel_id, session_.store(), limits_, &session_.data_sources(), &chain);
}

caliper_builder::DataSources* SessionPanelSource::frame_sources() { return &session_.data_sources(); }

uint64_t SessionPanelSource::revision() const { return session_.catalog().revision(); }

uint64_t SessionPanelSource::generation(const blueprint::Blueprint& s, std::string_view panel_id) {
    const caliper_builder::ChainContext chain = session_chain(session_);
    return caliper_builder::panel_generation(s, panel_id, session_.data_sources(), &chain);
}

std::unique_ptr<caliper_builder::WorkspacePieces> workspace_pieces(const std::string& workspace) {
    return std::make_unique<caliper_builder::WorkspaceFolderPieces>(workspace);
}

}  // namespace caliper_host
