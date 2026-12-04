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
    for (const auto& item : records) {
        HistoryRecord r;
        r.invocation = read_invocation(item.at("invocation"));
        r.invocation.source_panel = item.at("source_panel").get<std::string>();
        const auto d = registry.descriptor(r.invocation.name);
        require(d && d->mutates, "Unknown command in history.");
        r.destructive = item.at("destructive").get<bool>() || d->destructive;
        r.merged = positive(item.at("merged"));
        // Undo can capture a later save for redo. Keep the reservation made at record time.
        const auto reserved = positive(item.at("reserved_bytes"));
        require(reserved <= session_detail::kSessionStateBytes, "Invalid history byte reservation.");
        r.cost = static_cast<std::size_t>(reserved);
        const auto& seqs = item.at("seqs");
        require(r.merged <= std::max<std::size_t>(limits.max_merged, 1) && seqs.is_array() && seqs.size() <= r.merged,
                "Invalid merged history record.");
        for (const auto& seq : seqs) r.seqs.push_back(positive(seq));
        std::string why;
        auto decoded = registry.decode_undo_record(item.at("undo"), &why);
        if (!decoded) throw std::runtime_error(why);
        r.undo = std::move(*decoded);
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

}  // namespace

SessionStateWriter::SessionStateWriter() : worker_([this] {
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
        wake_.wait(lock, [this] { return !jobs_.empty() || closed_; });
        if (jobs_.empty()) return;
        auto job = std::move(jobs_.front());
        jobs_.pop_front();
        lock.unlock();
        job();
        lock.lock();
    }
}) {}

SessionStateWriter::~SessionStateWriter() { close(); }

SessionStateWriter::Completion SessionStateWriter::ordered(std::function<Error()> publish, std::function<void(Error)> reply, bool defer) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto done = std::make_shared<std::promise<void>>();
    auto run = [previous = tail_, done, publish = std::move(publish), reply = std::move(reply)] {
        if (previous.valid()) previous.wait();
        auto error = publish();
        done->set_value();
        reply(std::move(error));
    };
    tail_ = done->get_future().share();
    if (!defer) return run;
    jobs_.emplace_back(std::move(run));
    wake_.notify_one();
    return {};
}

std::shared_future<void> SessionStateWriter::pending() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (tail_.valid() && tail_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return tail_;
    return {};
}

void SessionStateWriter::close() {
    std::shared_future<void> last;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        closed_ = true;
        last = tail_;
        wake_.notify_one();
    }
    if (last.valid()) last.wait();
    if (worker_.joinable()) worker_.join();
}

void Session::Impl::state_problem(const char* code, const std::string& message) const {
    if (options.on_state_problem) {
        try {
            options.on_state_problem(Error(code, message));
            return;
        } catch (...) {
            // A failure in the log sink must still release the command's caller.
        }
    }
    std::fprintf(stderr, "%s: %s\n", code, message.c_str());
}

CommandRegistry::Completion Session::Impl::checkpoint(CommandResult result, CommandRegistry::Reply reply, bool defer) {
    if (!state_dirty.exchange(false))
        return [result = std::move(result), reply = std::move(reply)]() mutable { reply(std::move(result)); };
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
    auto publish = [this, stacks = std::move(stacks), document = std::move(document),
                    kept = std::move(kept), document_counter, preview_counter]() -> Error {
        try {
            json open_previews = json::array();
            for (const auto& preview : kept) open_previews.push_back(preview_json(*preview));
            session_detail::publish_state(ws() / "session",
                {{"version", caliper_versions::kSessionState}, {"document", document ? document_fields(*document) : json(nullptr)},
                 {"next_document", document_counter}, {"next_preview", preview_counter}, {"previews", std::move(open_previews)},
                 {"undo", stack_json(stacks.undo_stack())}, {"redo", stack_json(stacks.redo_stack())}}, options.before_checkpoint_publish);
            retry_state.store(false);
            return {};
        } catch (const std::exception& e) {
            retry_state.store(true);
            return Error(caliper_codes::kSessionStateWrite, e.what());
        }
    };
    auto finish = [this, result = std::move(result), reply = std::move(reply)](Error error) mutable {
        if (error) {
            state_problem(caliper_codes::kSessionStateWrite, error.message);
            if (result.ok) result = CommandResult::failure(result.id, std::move(error));
        }
        reply(std::move(result));
    };
    return state_writer->ordered(std::move(publish), std::move(finish), defer);
}

void Session::Impl::check_saved_file(Document& d) const {
    if (!d.path) return;
    const auto disk = load_blueprint_file(*d.path, {});
    d.saved_file_changed = disk.error || blueprint::to_toml(disk.blueprint) != d.saved_text;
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
    for (const auto& d : blueprint::validate(p.shadow, resolver()).diagnostics)
        if (d.severity == blueprint::Severity::error || d.code == caliper_codes::kBlueprintUnresolvedSource)
            throw std::runtime_error(d.message);
    if (auto error = resolve_preview_sources(p.shadow, *store, options.resolve, sources, chain_context()))
        throw std::runtime_error(error.message);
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
        if (restored) check_saved_file(*restored);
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
        const auto& items = state.at("previews");
        require(items.is_array() && items.size() <= options.preview.max_previews, "Invalid preview list.");
        doc = std::move(restored);
        for (const auto& item : items) {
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
