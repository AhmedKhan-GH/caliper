#include "session_internal.h"
#include "../workspace_files.h"

namespace caliper_builder {

using namespace session_detail;
using namespace session_internal;

std::string session_detail::instrument_digest(const SavedInstrument& files) {
    return command_sha256_hex(files.manifest + std::string(1, '\0') + files.blueprint);
}

namespace {

struct InstrumentChange {
    std::optional<SavedInstrument> before;
    std::optional<SavedInstrument> after;
    std::uint64_t detached_doc = 0;
    std::uint64_t detached_display = 0;
};

// A removal keeps the working text and its saved baseline in the session.
// Undo can then attach that same draft again, including its unsaved edits.
void update_home(std::optional<std::string>& id, std::optional<std::string>& path, std::uint64_t doc,
                 std::uint64_t& detached, const SavedInstrument* from, const SavedInstrument* to) {
    if (from) {
        if (id != from->id) return;
    } else if (!to || id || detached != doc) {
        return;
    }
    if (to) {
        id = to->id;
        path = "instruments/" + to->id + "/" + to->blueprint_name;
        detached = 0;
    } else {
        id.reset();
        path.reset();
        detached = doc;
    }
}

}  // namespace

CommandOutput Session::Impl::instrument_file_command(const CommandContext& ctx) {
    std::lock_guard<std::mutex> lock(doc_mutex);
    const auto& inv = ctx.invocation;
    const bool copy = inv.name == "instrument.copy";
    const bool remove = inv.name == "instrument.remove";
    const auto source = str_arg(inv.args, copy ? "from" : "id");
    const auto target = str_arg(inv.args, copy ? "id" : "to");
    std::error_code ec;
    caliper_workspace::WorkspaceLock workspace_lock(ws(), ec);
    if (ec) return fail(caliper_codes::kSessionIo, "The workspace could not be locked: " + ec.message());
    if (!copy)
        if (Error e = writable_instrument(ws(), source)) return CommandOutput::fail(e);
    SavedInstrument saved;
    if (Error e = read_instrument_files(ws(), source, saved)) return CommandOutput::fail(e);
    if (!user_origin(inv.origin) && (!ctx.approved_digest || *ctx.approved_digest != instrument_digest(saved)))
        return fail(caliper_codes::kHistoryConflict, "The saved instrument differs from the approved files.");
    auto change = std::make_shared<InstrumentChange>();
    if (!remove) {
        change->after = saved;
        if (Error e = retarget_instrument(*change->after, target, copy)) return CommandOutput::fail(e);
    }
    if (!copy) change->before = std::move(saved);
    auto apply = [this, change](bool reverse, bool history) -> Error {
        const auto& from = reverse ? change->after : change->before;
        const auto& to = reverse ? change->before : change->after;
        const auto* old_files = from ? &*from : nullptr;
        const auto* new_files = to ? &*to : nullptr;
        if (Error e = change_instrument_files(ws(), old_files, new_files, history)) return e;
        if (options.on_instruments_changed) options.on_instruments_changed();
        if (doc) {
            update_home(doc->instrument_id, doc->path, doc->id, change->detached_doc, old_files, new_files);
            update_home(doc->displayed_instrument_id, doc->displayed_path, doc->id,
                        change->detached_display, old_files, new_files);
        }
        return {};
    };
    if (Error e = apply(false, false)) return CommandOutput::fail(e);
    auto replay = [this, apply](bool reverse) {
        std::lock_guard<std::mutex> lock(doc_mutex);
        std::error_code ec;
        caliper_workspace::WorkspaceLock workspace_lock(ws(), ec);
        if (ec) return Error(caliper_codes::kSessionIo, "The workspace could not be locked: " + ec.message());
        return apply(reverse, true);
    };
    std::size_t bytes = sizeof(InstrumentChange);
    for (auto* files : {&change->before, &change->after}) {
        if (*files) bytes += (*files)->manifest.size() + (*files)->blueprint.size() + (*files)->id.size() +
                             (*files)->manifest_id.size() + (*files)->blueprint_name.size();
    }
    return CommandOutput::ok({{"id", remove ? source : target}}, UndoRecord::closures(
        [replay] { return replay(true); }, [replay] { return replay(false); }, bytes));
}

}  // namespace caliper_builder
