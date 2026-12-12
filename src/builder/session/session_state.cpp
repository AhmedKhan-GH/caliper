#include "session_internal.h"
#include "session_state_files.h"
#include "caliper_versions.gen.h"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace caliper_builder {
namespace {

using nlohmann::json;
using namespace session_internal;

void require(bool value, const char* why) {
    if (!value) throw std::runtime_error(why);
}

std::uint64_t positive(const json& v) {
    require(v.is_number_unsigned(), "Invalid session counter.");
    auto n = v.get<std::uint64_t>();
    require(n && n < std::numeric_limits<std::uint64_t>::max(), "Invalid session counter.");
    return n;
}

json stack_json(const std::vector<HistoryStep>& steps) {
    json out = json::array();
    for (const auto& step : steps) {
        json records = json::array();
        for (const auto& r : step.records) {
            records.push_back({{"invocation", command_invocation_to_json(r.invocation)}, {"source_panel", r.invocation.source_panel},
                               {"undo", r.undo.to_json()}, {"seqs", r.seqs}, {"merged", r.merged},
                               {"destructive", r.destructive}, {"reserved_bytes", r.cost}});
        }
        out.push_back({{"id", step.id}, {"group", step.group}, {"origin", command_origin_name(step.origin)},
                       {"at", step.at}, {"records", std::move(records)}});
    }
    return out;
}

CommandInvocation read_invocation(const json& v) {
    auto parsed = command_invocation_from_json(v);
    if (parsed.error) throw std::runtime_error(parsed.error.message);
    return std::move(parsed.invocation);
}

HistoryStep read_step(const json& v, const CommandRegistry& registry, const HistoryLimits& limits) {
    HistoryStep step;
    step.id = positive(v.at("id"));
    step.at = v.at("at").get<std::string>();
    step.group = v.at("group").get<std::string>();
    step.origin = command_origin_from_name(v.at("origin").get<std::string>()).value();
    const auto& records = v.at("records");
    require(records.is_array() && !records.empty(), "Invalid history step.");
    std::size_t commands = 0;
    for (const auto& item : records) {
        HistoryRecord r;
        r.invocation = read_invocation(item.at("invocation"));
        r.invocation.source_panel = item.at("source_panel").get<std::string>();
        const auto d = registry.descriptor(r.invocation.name);
        require(d && d->mutates, "Unknown command in history.");
        r.destructive = item.at("destructive").get<bool>() || d->destructive;
        const auto merged = positive(item.at("merged"));
        require(merged <= std::numeric_limits<std::size_t>::max() - commands, "Invalid history command count.");
        r.merged = static_cast<std::size_t>(merged);
        commands += r.merged;
        // Undo can capture a later save for redo. Keep the reservation made at record time.
        const auto reserved = positive(item.at("reserved_bytes"));
        require(reserved <= session_detail::kSessionStateBytes, "Invalid history byte reservation.");
        r.cost = static_cast<std::size_t>(reserved);
        const auto& seqs = item.at("seqs");
        require(seqs.is_array() && seqs.size() <= r.merged, "Invalid merged history record.");
        for (const auto& seq : seqs) r.seqs.push_back(positive(seq));
        std::string why;
        auto decoded = registry.decode_undo_record(item.at("undo"), &why);
        if (!decoded) throw std::runtime_error(why);
        r.undo = std::move(*decoded);
        // A grouped blueprint keeps one snapshot pair across the whole group.
        const bool grouped_blueprint = !step.group.empty() && r.invocation.group == step.group && !r.destructive &&
                                       r.undo.kind == UndoRecord::kBlueprintChange && r.undo.merged_redo.is_null() &&
                                       !r.undo.fields.at("merging").get<bool>();
        require(grouped_blueprint || r.merged <= std::max<std::size_t>(limits.max_merged, 1), "Invalid merged history record.");
        step.records.push_back(std::move(r));
    }
    return step;
}

json preview_json(const Preview& p) {
    json edits = json::array();
    for (const auto& inv : p.stack) edits.push_back(command_invocation_to_json(inv));
    return {{"id", p.id}, {"doc", p.doc}, {"panel", p.panel}, {"source", p.source},
            {"base", blueprint::to_snapshot_text(p.base)}, {"shadow", blueprint::to_snapshot_text(p.shadow)},
            {"edits", std::move(edits)}};
}

blueprint::Blueprint preview_blueprint(const json& v) {
    auto parsed = blueprint::from_snapshot_text(v.get_ref<const std::string&>());
    require(parsed.ok(), "Invalid preview blueprint.");
    return std::move(parsed.blueprint);
}

bool history_edits_document(const std::vector<HistoryStep>& steps, std::uint64_t id) {
    for (const auto& step : steps)
        for (const auto& record : step.records)
            if (record.undo.kind == UndoRecord::kBlueprintChange && undo_names_document(record.undo, id)) return true;
    return false;
}

std::string_view renamed_bundled_instrument(const std::string& id) {
    if (id == "morph") return "decision_boundary";
    if (id == "grand_tour") return "class_separation";
    if (id == "draw") return "stroke_evidence";
    if (id == "spatial_invariance") return "spatial_robustness";
    return {};
}

bool has_preview_for(const json& items, std::uint64_t id) {
    for (const auto& item : items) {
        if (!item.is_object()) continue;
        const auto it = item.find("doc");
        if (it == item.end()) continue;
        if (it->is_number_unsigned() && it->get<std::uint64_t>() == id) return true;
        if (it->type() == json::value_t::number_integer && it->get<std::int64_t>() > 0 &&
            it->get<std::uint64_t>() == id)
            return true;
    }
    return false;
}

// Whether a blueprint has no edits of its own and its saved file is gone because a demo update deleted the
// instrument. The update names the instrument in the bundled file list. False for any other blueprint, so that
// a person's own deletion keeps the document to save again.
bool deleted_by_update(const std::filesystem::path& workspace, const Document& d,
                       const std::set<std::string>& removed) {
    namespace fs = std::filesystem;
    if (!d.path || !d.instrument_id || d.staged || blueprint::to_toml(d.blueprint) != d.saved_text) return false;
    const std::string& id = *d.instrument_id;
    const auto path = fs::u8path(*d.path);
    auto part = path.begin();
    if (part == path.end() || *part != "instruments" || ++part == path.end() || part->u8string() != id) return false;
    std::error_code ec;
    if (fs::symlink_status(workspace / path, ec).type() != fs::file_type::not_found) return false;
    return removed.count(id) != 0;
}

}  // namespace

SessionStateWriter::SessionStateWriter(std::function<void()> write, std::function<void(const std::string&)> report)
    : worker_([this, write = std::move(write), report = std::move(report)] {
          std::unique_lock<std::mutex> lock(mutex_);
          for (;;) {
              wake_.wait(lock, [this] { return pending_ || closed_; });
              const bool last = closed_;
              if (!pending_ && !failed_) return;
              pending_ = false;
              lock.unlock();
              try {
                  write();
                  lock.lock();
                  failed_ = false;
              } catch (const std::exception& e) {
                  lock.lock();
                  failed_ = true;
                  lock.unlock();
                  report(e.what());
                  lock.lock();
              }
              if (last) return;
          }
      }) {}

SessionStateWriter::~SessionStateWriter() { close(); }

void SessionStateWriter::schedule(bool changed) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || (!changed && !failed_)) return;
    pending_ = true;
    wake_.notify_one();
}

void SessionStateWriter::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        wake_.notify_one();
    }
    if (worker_.joinable()) worker_.join();
}

void Session::Impl::state_problem(const char* code, const std::string& message) const {
    if (options.on_state_problem) {
        try {
            options.on_state_problem(Error(code, message));
            return;
        } catch (...) {
            // Use the standard error stream if the log sink fails.
        }
    }
    std::fprintf(stderr, "%s: %s\n", code, message.c_str());
}

void Session::Impl::write_state() {
    std::shared_ptr<const Document> document;
    std::vector<std::shared_ptr<const Preview>> kept;
    std::uint64_t document_counter, preview_counter;
    auto stacks = registry->history_snapshot([&] {
        std::lock_guard<std::mutex> lock(doc_mutex);
        document = doc;
        for (const auto& item : previews) kept.push_back(item.second);
        document_counter = next_doc;
        preview_counter = next_preview;
    });
    json open_previews = json::array();
    for (const auto& preview : kept) open_previews.push_back(preview_json(*preview));
    session_detail::publish_state(ws() / "session",
        {{"version", caliper_versions::kSessionState}, {"document", document ? document_fields(*document) : json(nullptr)},
         {"next_document", document_counter}, {"next_preview", preview_counter}, {"previews", std::move(open_previews)},
         {"undo", stack_json(stacks.undo_stack())}, {"redo", stack_json(stacks.redo_stack())}}, options.before_checkpoint_publish);
}

bool Session::Impl::check_saved_file(Document& d, bool refresh_bundled) const {
    if (!d.path) return false;
    const bool can_refresh = refresh_bundled && d.instrument_id && !d.staged && !d.dirty();
    std::string disk_digest;
    auto disk = load_blueprint_file(*d.path, {}, can_refresh ? &disk_digest : nullptr);
    auto disk_text = disk.error ? std::string{} : blueprint::to_toml(disk.blueprint);
    d.saved_file_changed = disk.error || disk_text != d.saved_text;
    if (!can_refresh || !d.saved_file_changed || disk.error || disk.instrument_id != d.instrument_id ||
        disk.path != *d.path || !session_detail::bundled_blueprint_refreshed(ws(), *d.path, d.saved_text, disk_digest))
        return false;
    d.blueprint = std::move(disk.blueprint);
    d.saved_text = std::move(disk_text);
    d.saved_file_changed = false;
    d.display_working();
    return true;
}

void Session::Impl::restore_preview(const json& item) {
    Preview p;
    p.id = item.at("id").get<std::string>();
    p.doc = positive(item.at("doc"));
    p.panel = item.at("panel").get<std::string>();
    p.source = item.at("source").get<std::string>();
    p.base = preview_blueprint(item.at("base"));
    auto shadow = preview_blueprint(item.at("shadow"));
    p.shadow = p.base;
    require(doc && doc->id == p.doc && !p.id.empty() && !previews.count(p.id), "Invalid preview identity.");
    require((p.panel.empty() || (p.source.empty() && p.base.find_panel(p.panel))) &&
            (p.source.empty() || p.base.find_source(p.source)), "Invalid preview scope.");
    const auto& edits = item.at("edits");
    require(edits.is_array() && edits.size() <= options.preview.max_edits, "Invalid preview edit count.");
    for (const auto& edit : edits) {
        auto inv = read_invocation(edit);
        require(is_blueprint_edit_command(inv.name), "Unknown preview edit.");
        const auto d = registry->descriptor(inv.name);
        require(d && !validate_command_value(d->args, inv.args), "Invalid preview arguments.");
        if (auto e = check_scope(p, inv.name, inv.args)) throw std::runtime_error(e.message);
        p.bytes += inv.args.dump().size() + inv.name.size();
        require(p.bytes <= options.preview.max_bytes, "Preview edits exceed their size limit.");
        auto args = inv.args;
        auto applied = edit_blueprint(p.shadow, inv.name, args);
        if (applied.error) throw std::runtime_error(applied.error.message);
        p.shadow = std::move(applied.blueprint);
        p.stack.push_back(std::move(inv));
    }
    // A merged edit can replace only some of the fields its predecessor set.
    p.shadow = std::move(shadow);
    if (auto e = refresh_preview(p)) throw std::runtime_error(e.message);
    // Resolve the shadow through the current providers when a panel requests its data.
    p.used = preview_now();
    const auto id = p.id;
    previews.emplace(id, std::make_shared<Preview>(std::move(p)));
}

bool Session::Impl::restore_state() {
    const auto folder = ws() / "session";
    try {
        std::string cleanup_error;
        const auto state = session_detail::load_state(folder, cleanup_error);
        if (!cleanup_error.empty()) state_problem(caliper_codes::kSessionStateWrite, cleanup_error);
        if (state.is_null()) return false;
        auto restored = read_document(state.at("document"));
        const auto doc_counter = positive(state.at("next_document"));
        const auto preview_counter = positive(state.at("next_preview"));
        require(!restored || restored->id < doc_counter, "Invalid next document ID.");
        const auto& items = state.at("previews");
        require(items.is_array() && items.size() <= options.preview.max_previews, "Invalid preview list.");
        const auto& limits = options.registry.history;
        const auto& u = state.at("undo");
        const auto& r = state.at("redo");
        require(u.is_array() && r.is_array() && u.size() + r.size() <= std::max<std::size_t>(limits.max_steps, 1),
                "Invalid history stacks.");
        bool repaired = false;
        std::set<std::uint64_t> ids;
        auto stack = [&](const json& value) {
            std::vector<HistoryStep> steps;
            // The top is usable until the first broken dependency in this direction.
            for (auto it = value.rbegin(); it != value.rend(); ++it) {
                try {
                    auto step = read_step(*it, *registry, limits);
                    require(ids.insert(step.id).second, "Duplicate history step ID.");
                    steps.push_back(std::move(step));
                } catch (const std::exception& e) {
                    state_problem(caliper_codes::kSessionStateHistory, e.what());
                    repaired = true;
                    break;
                }
            }
            std::reverse(steps.begin(), steps.end());
            return steps;
        };
        auto undo = stack(u);
        auto redo = stack(r);
        std::set<std::string> bundled, removed;
        if (session_detail::bundled_instruments(ws(), bundled, &removed)) {
            bundled.clear();
            removed.clear();
        }
        auto migrate_renamed_doc = [&](Document& d) {
            if (!deleted_by_update(ws(), d, removed)) return false;
            const std::string successor(renamed_bundled_instrument(*d.instrument_id));
            if (successor.empty() || bundled.count(successor) == 0 || has_preview_for(items, d.id) ||
                history_edits_document(undo, d.id) || history_edits_document(redo, d.id))
                return false;
            LoadedBlueprint disk = load_instrument(successor, {});
            if (disk.error || disk.path.empty() || disk.instrument_id != successor) return false;
            d.instrument_id = successor;
            d.path = disk.path;
            d.blueprint = std::move(disk.blueprint);
            d.saved_text = blueprint::to_toml(d.blueprint);
            d.saved_file_changed = false;
            d.display_working();
            repaired = true;
            return true;
        };
        // A clean bundled instrument renamed by a demo update reopens on its successor; one that left the
        // bundle with no successor has nothing left to show, so the session opens without it.
        std::optional<std::uint64_t> dropped;
        std::string dropped_note;
        if (restored && !migrate_renamed_doc(*restored) && deleted_by_update(ws(), *restored, removed)) {
            dropped_note = "The open blueprint of " + *restored->instrument_id +
                           " was not restored, because a demo update deleted the instrument.";
            dropped = restored->id;
            restored.reset();
        }
        if (restored) {
            // An edit in either stack expects the old blueprint. Keep it usable even if the current text is clean.
            const bool refresh_bundled = items.empty() && !history_edits_document(undo, restored->id) &&
                                         !history_edits_document(redo, restored->id);
            if (check_saved_file(*restored, refresh_bundled)) repaired = true;
        }
        if (dropped) {
            auto prune = [&](std::vector<HistoryStep>& steps) {
                std::vector<HistoryStep> kept;
                for (auto& step : steps) {
                    auto& records = step.records.edit();
                    records.erase(std::remove_if(records.begin(), records.end(), [&](const HistoryRecord& record) {
                        return undo_names_document(record.undo, *dropped);
                    }), records.end());
                    if (!records.empty()) kept.push_back(std::move(step));
                }
                steps = std::move(kept);
            };
            prune(undo);
            prune(redo);
        }
        if (!removed.empty()) {
            auto migrate_history = [&](std::vector<HistoryStep>& steps) {
                for (auto& step : steps) {
                    for (auto& record : step.records.edit()) {
                        if (record.undo.kind != "document_replace") continue;
                        for (json* fields : {&record.undo.fields, &record.undo.merged_redo}) {
                            if (!fields->is_object()) continue;
                            for (const char* key : {"previous", "redo"}) {
                                const auto it = fields->find(key);
                                if (it == fields->end() || !it->is_object()) continue;
                                auto snapshot = read_document(*it);
                                if (snapshot && migrate_renamed_doc(*snapshot)) *it = document_fields(*snapshot);
                            }
                        }
                    }
                }
            };
            migrate_history(undo);
            migrate_history(redo);
        }
        doc = std::move(restored);
        for (const auto& item : items) {
            if (dropped) break;
            try {
                restore_preview(item);
            } catch (const std::exception& e) {
                const auto id = item.find("id");
                const auto label = id != item.end() && id->is_string() ? id->get<std::string>() : std::string("?");
                state_problem(caliper_codes::kSessionStatePreview, label + ": " + e.what());
                repaired = true;
            }
        }
        registry->restore_history(std::move(undo), std::move(redo));
        next_doc = doc_counter;
        next_preview = preview_counter;
        if (doc) {
            reset_instruments();
            refuse_unresolved_pins(doc->blueprint);
        }
        if (!dropped_note.empty()) {
            if (options.on_instrument_warning) options.on_instrument_warning(dropped_note);
            else std::fprintf(stderr, "%s\n", dropped_note.c_str());
        }
        return repaired;
    } catch (const std::exception& e) {
        doc.reset();
        previews.clear();
        registry->restore_history({}, {});
        state_problem(caliper_codes::kSessionStateInvalid, e.what());
        try {
            session_detail::quarantine_state(folder);
        } catch (const std::exception& why) {
            state_problem(caliper_codes::kSessionStateInvalid, why.what());
        }
        return false;
    }
}

}  // namespace caliper_builder
