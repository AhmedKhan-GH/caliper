#include "session_internal.h"

#include <stdexcept>

namespace caliper_builder {
namespace {

using nlohmann::json;

constexpr char kDocumentReplace[] = "document_replace";

json optional_text(const std::optional<std::string>& value) { return value ? json(*value) : json(nullptr); }

std::optional<std::string> read_optional_text(const json& value) {
    if (value.is_null()) return std::nullopt;
    return value.get<std::string>();
}

blueprint::Blueprint read_blueprint(const json& text) {
    auto parsed = blueprint::from_snapshot_text(text.get_ref<const std::string&>());
    if (!parsed.ok()) throw std::invalid_argument(parsed.diagnostics.front().message);
    return std::move(parsed.blueprint);
}

json stage_fields(const Document& d) {
    return {{"staged", d.staged},
            {"staged_origin", command_origin_name(d.staged_origin)},
            {"displayed_blueprint",
             d.displayed_blueprint ? json(blueprint::to_snapshot_text(*d.displayed_blueprint)) : json(nullptr)},
            {"displayed_instrument_id", optional_text(d.displayed_instrument_id)},
            {"displayed_path", optional_text(d.displayed_path)},
            {"displayed_saved_text", d.displayed_saved_text}};
}

void read_stage(Document& d, const json& stage) {
    if (stage.size() != 6) throw std::invalid_argument("Invalid undo stage fields.");
    d.staged = stage.at("staged").get<bool>();
    d.staged_origin = command_origin_from_name(stage.at("staged_origin").get<std::string>()).value();
    const json& displayed = stage.at("displayed_blueprint");
    if (displayed.is_null()) d.displayed_blueprint.reset();
    else d.displayed_blueprint = read_blueprint(displayed);
    d.displayed_instrument_id = read_optional_text(stage.at("displayed_instrument_id"));
    d.displayed_path = read_optional_text(stage.at("displayed_path"));
    d.displayed_saved_text = stage.at("displayed_saved_text").get<std::string>();
}

void display_working_document(Document& d) {
    d.displayed_blueprint = d.blueprint;
    d.displayed_instrument_id = d.instrument_id;
    d.displayed_path = d.path;
    d.displayed_saved_text = d.saved_text;
}

}  // namespace

json document_fields(const Document& d) {
    return {{"id", d.id}, {"blueprint", blueprint::to_snapshot_text(d.blueprint)},
            {"instrument_id", optional_text(d.instrument_id)}, {"path", optional_text(d.path)},
            {"saved_text", d.saved_text}, {"stage", stage_fields(d)}};
}

std::uint64_t read_document_id(const json& value) {
    if (value.is_number_unsigned() && value.get<std::uint64_t>() != 0) return value.get<std::uint64_t>();
    if (value.type() == json::value_t::number_integer && value.get<std::int64_t>() > 0)
        return value.get<std::uint64_t>();
    throw std::invalid_argument("Invalid undo document ID.");
}

std::shared_ptr<Document> read_document(const json& value) {
    if (value.is_null()) return nullptr;
    if (value.size() != 6) throw std::invalid_argument("Invalid undo document fields.");
    Document d;
    d.id = read_document_id(value.at("id"));
    d.blueprint = read_blueprint(value.at("blueprint"));
    d.instrument_id = read_optional_text(value.at("instrument_id"));
    d.path = read_optional_text(value.at("path"));
    d.saved_text = value.at("saved_text").get<std::string>();
    read_stage(d, value.at("stage"));
    return std::make_shared<Document>(std::move(d));
}

bool undo_names_document(const UndoRecord& record, std::uint64_t id) {
    auto same = [&](const json& value) { return value.is_number_integer() && value.get<std::uint64_t>() == id; };
    auto document = [&](const json& value) { return value.is_object() && value.contains("id") && same(value.at("id")); };
    for (const json* fields : {&record.fields, &record.merged_redo}) {
        if (!fields->is_object()) continue;
        if (record.kind == UndoRecord::kBlueprintChange && fields->contains("document_id") &&
            same(fields->at("document_id")))
            return true;
        if (record.kind == kDocumentReplace &&
            ((fields->contains("current_id") && same(fields->at("current_id"))) ||
             (fields->contains("previous") && document(fields->at("previous"))) ||
             (fields->contains("redo") && document(fields->at("redo")))))
            return true;
    }
    return false;
}

namespace {

bool valid_document_replace(const json& fields) {
    const auto id = read_document_id(fields.at("current_id"));
    const auto previous = read_document(fields.at("previous"));
    const auto redo = read_document(fields.at("redo"));
    // Earlier version 1 records captured redo only on their first undo.
    return fields.size() == 3 && (!previous || previous->id != id) && (!redo || redo->id == id);
}

bool valid_blueprint_change(const json& fields) {
    read_document_id(fields.at("document_id"));
    if (fields.size() != 6 || !fields.at("merging").is_boolean()) return false;
    read_blueprint(fields.at("before"));
    read_blueprint(fields.at("after"));
    Document stage;
    read_stage(stage, fields.at("before_stage"));
    read_stage(stage, fields.at("after_stage"));
    return true;
}

}  // namespace

bool Session::Impl::history_pins_piece(const std::string& name, std::uint32_t version) const {
    auto pins = [&](const blueprint::Blueprint& bp) {
        for (const auto& program : bp.programs) {
            const auto& pin = program.piece;
            if (pin && pin->from == blueprint::PieceFrom::workspace && pin->name == name && pin->version == version)
                return true;
        }
        return false;
    };
    auto snapshot_pins = [&](const json& text) { return !text.is_null() && pins(read_blueprint(text)); };
    auto endpoint_pins = [&](const std::string& kind, const json& fields, bool undo) {
        if (kind == UndoRecord::kBlueprintChange)
            return snapshot_pins(fields.at(undo ? "before" : "after")) ||
                   snapshot_pins(fields.at(undo ? "before_stage" : "after_stage").at("displayed_blueprint"));
        if (kind == kDocumentReplace) {
            const auto& document = fields.at(undo ? "previous" : "redo");
            return !document.is_null() && (snapshot_pins(document.at("blueprint")) ||
                                           snapshot_pins(document.at("stage").at("displayed_blueprint")));
        }
        if (kind == "instrument_files") {
            const auto& files = fields.at(undo ? "before" : "after");
            if (!files.is_null()) {
                auto parsed = blueprint::parse_toml(files.at("blueprint").get_ref<const std::string&>());
                return !parsed.ok() || pins(parsed.blueprint);
            }
        }
        return false;
    };
    const auto history = registry->history_snapshot();
    for (const auto* stack : {&history.undo_stack(), &history.redo_stack()})
        for (const auto& step : *stack)
            for (const auto& record : step.records) {
                const auto& r = record.undo;
                if (endpoint_pins(r.kind, r.fields, true) ||
                    endpoint_pins(r.kind, r.merged_redo.is_null() ? r.fields : r.merged_redo, false)) return true;
            }
    return false;
}

void Session::Impl::bind_document_undo() {
    registry->bind_undo(kDocumentReplace, valid_document_replace, [this](json& fields, bool undo) -> Error {
        std::lock_guard<std::mutex> lock(doc_mutex);
        const json& previous = fields.at("previous");
        if (undo) {
            if (!doc || doc->id != fields.at("current_id"))
                return session_internal::conflict("restoring the blueprint open before");
            auto restored = read_document(previous);
            // A save after the open changes the document that redo must restore.
            fields["redo"] = document_fields(*doc);
            doc = std::move(restored);
        } else {
            const bool same = previous.is_null() ? !doc : (doc && doc->id == previous.at("id"));
            if (!same || fields.at("redo").is_null()) return session_internal::conflict("opening the blueprint again");
            doc = read_document(fields.at("redo"));
        }
        if (doc) check_saved_file(*doc);
        return {};
    });

    registry->bind_undo(UndoRecord::kBlueprintChange, valid_blueprint_change, [this](json& fields, bool undo) -> Error {
        std::lock_guard<std::mutex> lock(doc_mutex);
        if (!doc || doc->id != fields.at("document_id") ||
            (!fields.at("merging").get<bool>() &&
             doc->blueprint != read_blueprint(fields.at(undo ? "after" : "before"))))
            return session_internal::conflict(undo ? "this undo" : "this redo");
        Document restored = *doc;
        restored.blueprint = read_blueprint(fields.at(undo ? "before" : "after"));
        if (restored.staged) read_stage(restored, fields.at(undo ? "before_stage" : "after_stage"));
        else display_working_document(restored);
        doc = std::make_shared<Document>(std::move(restored));
        return {};
    });
}

UndoRecord Session::Impl::replace_document(Document next) {
    UndoRecord record{kDocumentReplace, {{"previous", doc ? document_fields(*doc) : json(nullptr)},
                                        {"current_id", next.id}, {"redo", document_fields(next)}}};
    doc = std::make_shared<Document>(std::move(next));
    refuse_unresolved_pins(doc->blueprint);
    return record;
}

UndoRecord Session::Impl::change_blueprint(blueprint::Blueprint after, bool merging, std::size_t /*bytes*/,
                                           std::optional<bool> set_staged, CommandOrigin stage_origin) {
    json fields{{"document_id", doc->id}, {"merging", merging}, {"before", blueprint::to_snapshot_text(doc->blueprint)},
                {"before_stage", stage_fields(*doc)}, {"after", blueprint::to_snapshot_text(after)}};
    edit_document();
    if (set_staged.has_value()) {
        if (*set_staged && !doc->staged) {
            display_working_document(*doc);
            doc->staged = true;
            doc->staged_origin = stage_origin;
        } else if (!*set_staged) {
            doc->staged = false;
        }
    }
    doc->blueprint = std::move(after);
    if (!doc->staged) display_working_document(*doc);
    fields["after_stage"] = stage_fields(*doc);
    return {UndoRecord::kBlueprintChange, std::move(fields)};
}

}  // namespace caliper_builder
