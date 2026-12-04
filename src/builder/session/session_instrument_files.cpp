#include "session_internal.h"
#include "../workspace_files.h"

#include <cstdio>
#include <stdexcept>

namespace caliper_builder {

using namespace session_detail;
using namespace session_internal;

std::string session_detail::instrument_digest(const SavedInstrument& files) {
    return command_sha256_hex(files.manifest + std::string(1, '\0') + files.blueprint);
}

namespace {

constexpr char kInstrumentFiles[] = "instrument_files";

json saved_fields(const std::optional<SavedInstrument>& files) {
    if (!files) return nullptr;
    return {{"id", files->id}, {"manifest", files->manifest}, {"blueprint", files->blueprint}};
}

std::optional<SavedInstrument> read_saved(const json& fields) {
    if (fields.is_null()) return std::nullopt;
    SavedInstrument files;
    files.id = fields.at("id").get<std::string>();
    const auto& manifest = fields.at("manifest").get_ref<const std::string&>();
    const auto& blueprint_text = fields.at("blueprint").get_ref<const std::string&>();
    if (fields.size() != 3 || !valid_id(files.id) || manifest.size() > kMaxManifestBytes ||
        blueprint_text.size() > blueprint::limits::kTextBytes)
        throw std::invalid_argument("Invalid saved instrument fields.");
    files.manifest = manifest;
    if (parse_saved_manifest(files, files.id)) throw std::invalid_argument("Invalid saved instrument manifest.");
    files.blueprint = blueprint_text;
    return files;
}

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

bool valid_instrument_files(const json& fields) {
    if (fields.size() != 4 || !fields.at("detached_doc").is_number_unsigned() ||
        !fields.at("detached_display").is_number_unsigned()) return false;
    const auto before = read_saved(fields.at("before"));
    const auto after = read_saved(fields.at("after"));
    return (before || after) && (!before || !after ||
        (before->id != after->id && before->manifest_id == after->manifest_id && before->blueprint == after->blueprint));
}

Error apply_change(const fs::path& workspace, std::shared_ptr<Document>& doc, InstrumentChange& change,
                   bool reverse, bool history, const SessionOptions& options) {
    const auto& from = reverse ? change.after : change.before;
    const auto& to = reverse ? change.before : change.after;
    const auto* old_files = from ? &*from : nullptr;
    const auto* new_files = to ? &*to : nullptr;
    bool published = false;
    Error e = change_instrument_files(workspace, old_files, new_files, history, published);
    if (e && !published) return e;
    if (e) {
        e.message = "Caliper published " + new_files->id + " and could not remove " + old_files->id + ". " + e.message;
        if (options.on_instrument_warning) options.on_instrument_warning(e.message);
        else std::fprintf(stderr, "%s\n", e.message.c_str());
    } else if (doc) {
        if (doc.use_count() != 1) doc = std::make_shared<Document>(*doc);
        update_home(doc->instrument_id, doc->path, doc->id, change.detached_doc, old_files, new_files);
        update_home(doc->displayed_instrument_id, doc->displayed_path, doc->id, change.detached_display, old_files, new_files);
    }
    if (options.on_instruments_changed) options.on_instruments_changed();
    return e;
}

}  // namespace

void Session::Impl::bind_instrument_undo() {
    registry->bind_undo(kInstrumentFiles, valid_instrument_files, [this](json& fields, bool undo) -> Error {
        std::lock_guard<std::mutex> lock(doc_mutex);
        std::error_code ec;
        caliper_workspace::WorkspaceLock workspace_lock(ws(), ec);
        if (ec) return Error(caliper_codes::kSessionIo, "The workspace could not be locked: " + ec.message());
        InstrumentChange change{read_saved(fields.at("before")), read_saved(fields.at("after")),
                                fields.at("detached_doc").get<std::uint64_t>(), fields.at("detached_display").get<std::uint64_t>()};
        if (Error e = apply_change(ws(), doc, change, undo, true, options)) return e;
        fields["detached_doc"] = change.detached_doc;
        fields["detached_display"] = change.detached_display;
        return {};
    });
}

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
    InstrumentChange change;
    if (!remove) {
        change.after = saved;
        if (Error e = retarget_instrument(*change.after, target, copy, str_arg(inv.args, "title")))
            return CommandOutput::fail(e);
    }
    if (!copy) change.before = std::move(saved);
    if (Error e = apply_change(ws(), doc, change, false, false, options)) return CommandOutput::fail(e);
    UndoRecord record{kInstrumentFiles, {{"before", saved_fields(change.before)}, {"after", saved_fields(change.after)},
                                        {"detached_doc", change.detached_doc}, {"detached_display", change.detached_display}}};
    return CommandOutput::ok({{"id", remove ? source : target}}, std::move(record));
}

}  // namespace caliper_builder
