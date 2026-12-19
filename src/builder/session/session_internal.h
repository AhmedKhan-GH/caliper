// session_internal.h: private types, helpers, and Session::Impl declaration
// shared across session.cpp, session_catalog.cpp, session_blueprint.cpp,
// session_preview.cpp, and session_permissions.cpp.
#pragma once

#include <caliper_builder/session/session.h>

#include <caliper_builder/catalog/catalog_entry.h>
#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/schema.h>
#include <caliper_builder/commands/sha256.h>
#include <caliper_builder/loaders/inference.h>
#include <caliper_builder/loaders/loader.h>
#include <caliper_builder/loaders/paths.h>
#include <caliper_builder/session/interactive_commands.h>
#include <caliper_builder/session/intervene_commands.h>
#include <caliper_builder/session/line_diff.h>
#include <caliper_builder/session/panel_data.h>
#include <caliper_builder/session/piece_commands.h>
#include <caliper_builder/session/program_commands.h>
#include <caliper_builder/session/resource_commands.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "caliper_codes.gen.h"
#include "instrument_files.h"
#include "util.h"
#include "session_state.h"
#include "../workspace_files.h"

namespace caliper_builder {

namespace session_internal {

namespace fs = std::filesystem;
using nlohmann::json;

inline constexpr std::size_t kMaxQueryJson = std::size_t(8) << 20;  // data.query rows, as the table says

inline CommandOutput fail(std::string code, std::string message, std::string where = {}) {
    return CommandOutput::fail(Error(std::move(code), std::move(message), std::move(where)));
}

inline bool user_origin(CommandOrigin o) { return o == CommandOrigin::ui || o == CommandOrigin::builder; }

inline std::string str_arg(const json& args, const char* key, const std::string& fallback = {}) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : fallback;
}

inline std::int64_t int_arg(const json& args, const char* key, std::int64_t fallback) {
    const auto it = args.find(key);
    if (it == args.end() || !it->is_number()) return fallback;
    return static_cast<std::int64_t>(it->get<double>());
}

inline bool bool_arg(const json& args, const char* key, bool fallback) {
    const auto it = args.find(key);
    return it != args.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

inline std::vector<std::int64_t> int_list_arg(const json& args, const char* key) {
    std::vector<std::int64_t> out;
    const auto it = args.find(key);
    if (it == args.end() || !it->is_array()) return out;
    for (const auto& v : *it)
        if (v.is_number()) out.push_back(static_cast<std::int64_t>(v.get<double>()));
    return out;
}

inline Error conflict(const std::string& what) {
    return Error(caliper_codes::kHistoryConflict,
                 "The open blueprint changed since this step, so " + what + " would overwrite a change it never saw.");
}

inline const char* loader_status(const std::string& s) {
    if (s == "ok") return "ok";
    if (s == "error") return "failed";
    return "never_run";
}

// The text of a loader's reader, from its recipe or its path's extension.
inline std::string reader_text(const Loader& l) {
    const auto r = declared_reader(l);
    return r ? reader_name(*r) : "";
}

// The fixed part of a path or glob: the segments before the first with a
// wildcard, and whether there was one.
inline std::pair<fs::path, bool> fixed_part(const fs::path& pattern) {
    fs::path fixed;
    for (const auto& part : pattern) {
        const std::string s = part.u8string();
        if (s.find_first_of("*?") != std::string::npos) return {fixed, true};
        fixed /= part;
    }
    return {fixed, false};
}

}  // namespace session_internal

// The open blueprint and where it came from. `id` names the document, so that an
// undo can tell it apart from another blueprint opened since.
struct Document {
    std::uint64_t id = 0;
    blueprint::Blueprint blueprint;
    std::optional<std::string> instrument_id;  // workspace folder id under instruments/<id>/, when associated
    std::optional<std::string> path;  // relative to the workspace
    std::string saved_text;           // the canonical text when last opened or saved
    bool staged = false;              // held offscreen until blueprint.check passes
    CommandOrigin staged_origin = CommandOrigin::ui;
    std::optional<blueprint::Blueprint> displayed_blueprint;
    std::optional<std::string> displayed_instrument_id;
    std::optional<std::string> displayed_path;
    std::string displayed_saved_text;

    bool saved_file_changed = false;
    bool dirty() const { return saved_file_changed || !path || blueprint::to_toml(blueprint) != saved_text; }
    void display_working() {
        displayed_blueprint = blueprint;
        displayed_instrument_id = instrument_id;
        displayed_path = path;
        displayed_saved_text = saved_text;
    }
};

nlohmann::json document_fields(const Document& d);
std::shared_ptr<Document> read_document(const nlohmann::json& value);
// Whether an undo record opens, replaces or edits the document with this id.
bool undo_names_document(const UndoRecord& record, std::uint64_t id);

struct LoadedBlueprint {
    Error error;
    blueprint::Blueprint blueprint;
    std::optional<std::string> instrument_id;
    std::string manifest_name;
    std::string path;  // relative to the workspace
    std::vector<blueprint::Diagnostic> diagnostics;
};

// A stacked preview: the open blueprint with the edits of `stack` applied, kept in
// `shadow`, which was last computed from `base`.
struct Preview {
    std::string id;
    std::uint64_t doc = 0;  // the document it was begun on
    blueprint::Blueprint base;
    blueprint::Blueprint shadow;
    std::vector<CommandInvocation> stack;  // the edits that changed the shadow, in order, without dry_run
    std::size_t bytes = 0;                 // their arguments as JSON text
    std::string panel;                     // the scope: a panel or a source, or neither
    std::string source;
    std::chrono::steady_clock::time_point used;
};

struct PageSnapshotCache;   // session_page_snapshot.cpp

struct Session::Impl {
    // Declared first, so that it outlives the journal that feeds it.
    std::shared_ptr<EventRing> events = std::make_shared<EventRing>();
    std::atomic<RunControl*> run_control{nullptr};
    std::atomic<ModelRunner*> model_runner{nullptr};
    std::atomic<ChatControl*> chat_control{nullptr};
    std::atomic<ProgramHost*> program_host{nullptr};
    std::atomic<DrawStatusHost*> draw_host{nullptr};
    // What the program host was last given (reconcile_hosts()).
    std::mutex reconcile_mutex;
    std::optional<blueprint::Blueprint> reconciled;
    ProgramHost* reconciled_program_host = nullptr;
    std::atomic<bool> hosts_dirty{false};
    std::string workspace;
    std::string workspace_generation;
    std::atomic<Session::PageRunTransition> page_run_transition{Session::PageRunTransition::none};
    SessionOptions options;
    std::unique_ptr<caliper_workspace::WorkspaceLock> checkpoint_owner;
    std::unique_ptr<LoaderStore> store;
    std::shared_ptr<LoaderCatalogProvider> provider;
    std::unique_ptr<Catalog> catalog;
    DataSources sources;  // of the kinds the app serves
    std::unique_ptr<CommandJournal> journal;
    mutable std::mutex host_mutex;
    std::shared_ptr<SessionHost> host;
    std::unique_ptr<CommandRegistry> registry;
    std::unique_ptr<CommandQueue> queue;
    // The session state of instruments (design/instrument-interface.md):
    // the values that references read, the readers of each input and the
    // kept steps. reconcile_hosts() resets them when the open blueprint changes.
    ValueStore values;
    StepHistory history;
    DependencyIndex deps;
    std::mutex instrument_mutex;
    std::optional<blueprint::Blueprint> instrumented;  // the blueprint they were last reset for, under instrument_mutex
    std::uint64_t instrumented_doc_id = 0;

    mutable std::mutex doc_mutex;
    std::shared_ptr<Document> doc;
    void edit_document() {
        if (doc.use_count() != 1) doc = std::make_shared<Document>(*doc);
    }
    bool history_pins_piece(const std::string& name, std::uint32_t version) const;
    std::uint64_t next_doc = 1;
    // The stacked previews, under doc_mutex, and the ids of the last ones that
    // expired, so that a late call learns why its preview is gone.
    std::map<std::string, std::shared_ptr<Preview>> previews;
    std::deque<std::string> expired;
    std::uint64_t next_preview = 1;
    std::unique_ptr<SessionStateWriter> state_writer;
    void state_changed() { if (state_writer) state_writer->schedule(); }
    void write_state();
    bool restore_state();
    void restore_preview(const nlohmann::json& item);
    bool check_saved_file(Document& document, bool refresh_bundled = false) const;
    void state_problem(const char* code, const std::string& message) const;
    std::map<std::string, double> last_elapsed;  // by loader id; touched only by handlers
    // Invocations from agent, mcp and api that the policy asked about because
    // they run a Python loader, keyed by their id, name and arguments; a
    // handler that finds its invocation here runs it with the approval the
    // person gave. Bounded, oldest first out.
    std::mutex python_mutex;
    std::deque<std::string> python_asked;
    // Review of blueprint edits: whether it is on for each origin, the edits parked
    // for review (by invocation key, with the document and the lines the
    // shown change removes and adds), oldest first out, and the review the
    // policy computed last, which the registry keeps with the parked call.
    struct Reviewed {
        std::string key;
        std::uint64_t doc = 0;
        std::string change;
    };
    std::array<std::atomic<bool>, 6> review_on{};  // by CommandOrigin
    std::mutex review_mutex;
    std::deque<Reviewed> reviewed;
    std::pair<std::string, ApprovalContent> last_review;
    // Agent permissions (permissions.h), under perm_mutex: the saved modes
    // and rules, the chat's agent id, the rules of this session by principal,
    // and the note of the invocation the policy decided last, which the
    // registry asks for next.
    mutable std::mutex perm_mutex;
    AgentPermissionsFile perms;
    AgentPermissionsFile saved;  // what the file holds, as last read or written
    std::string save_error;      // why the last save failed; "" after a successful one
    bool save_refused = false;   // the last save failed because the file had errors
    // What the person chose in this app and no save has written yet: always
    // written by the next save, whatever the file holds.
    bool pending_chat = false, pending_mcp = false;
    std::vector<AgentRule> pending_added, pending_revoked;
    // The permissions file's size, modification time and identity at the
    // last read or write, so that a changed file is noticed without a read.
    using FileStamp = AgentPermissionsStamp;
    FileStamp stamp;
    // A reload changed the modes, the rules or the problems since the last
    // refresh_permissions() said so.
    bool perm_reloaded = false;
    // The changes that other writers made (Session::permission_change()):
    // `seen` is the file as last read with no errors, or as this app wrote
    // it; `outside` collects each change from one such read to the next, and
    // a line leaves it only when the person saves that item in this app or
    // dismisses the notice. `outside_serial` takes a new value of the
    // process at open and at each move of either.
    AgentPermissionsFile seen;
    AgentPermissionsChange outside;
    std::uint64_t outside_serial = 0;
    std::string chat_agent;
    std::set<std::string> chat_session_rules;
    std::set<std::string> mcp_session_rules;
    std::vector<std::string> perm_problems;  // the error sentences that the reader kept
    std::size_t perm_errors = 0;             // every error of the file
    std::pair<std::string, ApprovalNote> last_note;
    std::mutex close_mutex;
    bool closed = false;

    struct MadeLoader {
        std::string id;
        std::string recipe;
        bool ran = false;
    };

    struct Content {
        bool applies = false;
        std::uint64_t doc = 0;
        std::string digest;
        nlohmann::json review;
    };

    // ---- shared helpers and app commands (session.cpp) ----
    std::shared_ptr<SessionHost> current_host() const;
    blueprint::SourceResolver resolver() const;
    std::string rel(const std::filesystem::path& p) const;
    std::filesystem::path ws() const;
    std::string blueprint_label() const;
    LoadedBlueprint load_blueprint_file(const std::string& rel_path, const blueprint::SourceResolver& res,
                                        std::string* raw_digest = nullptr) const;
    LoadedBlueprint load_instrument(const std::string& id, const blueprint::SourceResolver& res) const;
    void refuse_unresolved_pins(const blueprint::Blueprint& s);
    void bind_document_undo();
    void bind_loader_undo();
    void bind_instrument_undo();
    UndoRecord replace_document(Document next);
    UndoRecord change_blueprint(blueprint::Blueprint after, bool merging, std::size_t bytes = 0,
                                std::optional<bool> set_staged = std::nullopt,
                                CommandOrigin stage_origin = CommandOrigin::ui);
    bool instrument_saved(const std::string& id) const;
    std::string default_save_id(const Document& d) const;
    CommandOutput panel_render(const CommandContext& ctx);
    // page.snapshot (session_page_snapshot.cpp), with what it keeps between snapshots and the app's
    // panel notices (Session::set_page_notices).
    CommandOutput page_snapshot(const CommandContext& ctx);
    CommandOutput saved_page_snapshot(const CommandContext& ctx);
    std::shared_ptr<PageSnapshotCache> page_snapshots;
    std::mutex page_notices_mutex;
    std::function<std::map<std::string, SnapshotNotice>()> page_notices;
    CommandOutput run_cmd(const CommandContext& ctx);
    CommandOutput runner_cmd(const CommandContext& ctx);
    CommandOutput events_wait(const CommandContext& ctx);
    CommandOutput chat_cmd(const CommandContext& ctx);
    blueprint::Blueprint open_copy() const;
    CommandOutput piece_cmd(const CommandContext& ctx);
    CommandOutput piece_save(const CommandContext& ctx);
    CommandOutput resource_cmd(const CommandContext& ctx);
    CommandOutput program_cmd(const CommandContext& ctx);
    CommandOutput interactive_cmd(const CommandContext& ctx);
    ChainContext chain_context() const;
    void reset_instruments();
    // Rule G3: the raw rings keep the largest depth that a saved instrument of
    // the workspace requests. At open and after each change of the saved instruments.
    void retain_saved_depths();
    blueprint::Blueprint evaluation_blueprint(blueprint::Blueprint bp, const std::optional<std::string>& instrument,
                                              std::uint64_t document_id) const;
    CommandOutput interpretation_cmd(const CommandContext& ctx);
    CommandOutput intervene_cmd(const CommandContext& ctx);
    void approval_event(const PendingApproval& p, std::string_view state);
    std::string open_instrument_id() const;
    void reconcile_hosts();
    void reconcile_hosts_on_frame();
    void bind_all();

    // ---- catalog, data and loaders (session_catalog.cpp) ----
    Error check_loader_input(const Loader& l, CommandOrigin origin);
    static Error loader_save_error(Error e);
    nlohmann::json run_outputs(const RunResult& r) const;
    std::map<std::string, std::vector<std::string>> outputs_by_loader();
    RunResult run_loader(const std::string& id, bool allow_python, double* elapsed_ms = nullptr);
    CommandOutput catalog_list(const CommandContext& ctx);
    CommandOutput catalog_describe(const CommandContext& ctx);
    CommandOutput catalog_sample(const CommandContext& ctx);
    CommandOutput data_query(const CommandContext& ctx);
    UndoRecord made_loaders_undo(std::vector<MadeLoader> made);
    CommandOutput data_import(const CommandContext& ctx);
    nlohmann::json loader_summary(const LoaderRecord& r,
                                  const std::map<std::string, std::vector<std::string>>& outputs);
    CommandOutput loader_list(const CommandContext& ctx);
    CommandOutput loader_describe(const CommandContext& ctx);
    CommandOutput loader_create(const CommandContext& ctx);
    CommandOutput loader_update(const CommandContext& ctx);
    CommandOutput loader_run(const CommandContext& ctx);
    CommandOutput loader_delete(const CommandContext& ctx);

    // ---- open blueprint, instruments and panel data (session_blueprint.cpp) ----
    CommandOutput no_open_blueprint();
    CommandOutput blueprint_new(const CommandContext& ctx);
    CommandOutput open_loaded(LoadedBlueprint loaded, nlohmann::json result);
    CommandOutput blueprint_open(const CommandContext& ctx);
    CommandOutput instrument_open(const CommandContext& ctx);
    Error view_blueprint(const std::string& instrument, const std::string& preview, blueprint::Blueprint* out);
    CommandOutput blueprint_get(const CommandContext& ctx);
    CommandOutput blueprint_validate(const CommandContext& ctx);
    CommandOutput blueprint_check(const CommandContext& ctx);
    BlueprintEdit edit_blueprint(const blueprint::Blueprint& s, const std::string& name, nlohmann::json& args);
    CommandOutput blueprint_edit(const CommandContext& ctx);
    CommandOutput provenance_approve(const CommandContext& ctx);
    CommandOutput instrument_save(const CommandContext& ctx);
    CommandOutput instrument_file_command(const CommandContext& ctx);
    CommandOutput instrument_list(const CommandContext& ctx);
    CommandOutput panel_data(const CommandContext& ctx);

    // ---- review of blueprint edits and stacked previews (session_preview.cpp) ----
    bool review_for(CommandOrigin o) const;
    static std::string change_lines(const std::string& before, const std::string& after);
    nlohmann::json review_of(const CommandInvocation& inv);
    ApprovalContent parked_review(const CommandInvocation& inv);
    std::optional<Reviewed> take_reviewed(const CommandInvocation& inv);
    CommandOutput review_status(const CommandContext& ctx);
    CommandOutput approval_decide(const CommandContext& ctx);
    std::chrono::steady_clock::time_point preview_now() const;
    // Take references to the document and preview and publish any expiry or rebase.
    Error read_preview(std::string_view id, std::shared_ptr<const Preview>& view,
                       std::shared_ptr<const Document>& document);
    void sweep_previews();
    Error find_preview(const std::string& id, const std::string& where, Preview** out);
    Error refresh_preview(Preview& p);
    Error use_preview(const std::string& id, const std::string& where, Preview** out);
    Error check_scope(const Preview& p, const std::string& name, const nlohmann::json& args) const;
    CommandOutput preview_edit(const CommandContext& ctx, bool dry);
    static nlohmann::json scope_json(const std::string& id);
    CommandOutput preview_begin(const CommandContext& ctx);
    CommandOutput preview_diff(const CommandContext& ctx);
    CommandOutput preview_commit(const CommandContext& ctx);
    CommandOutput preview_discard(const CommandContext& ctx);

    // ---- content-bound approvals and agent permissions (session_permissions.cpp) ----
    static bool replaces_document(const std::string& name);
    static bool manages_instrument(const std::string& name);
    Content content_of(const CommandInvocation& inv);
    nlohmann::json bind_content(const CommandInvocation& inv);
    static std::string invocation_key(const CommandInvocation& inv);
    static bool is_python(const Loader& l);
    static bool starts_run(const std::string& name);
    bool runs_python(const CommandInvocation& inv);
    bool python_approved(const CommandInvocation& inv);
    bool is_bound(const std::string& key);
    bool python_pending(const std::string& key);
    std::string rule_agent(AgentPrincipal who) const;
    AgentMode mode_of(AgentPrincipal who) const;
    FileStamp file_stamp() const;
    void load_perms();
    bool reload_if_changed();
    void see_file(const AgentPermissionsFile& file);
    void know_own_save(const AgentPermissionsFile& written);
    Error failed_save(Error e);
    Error save_perms();
    ApprovalDecision policy(const CommandDescriptor& d, const CommandInvocation& inv);
    ApprovalNote note_of(const CommandInvocation& inv);
    ApprovalDecision base_policy(const CommandDescriptor& d, const CommandInvocation& inv);
};

}  // namespace caliper_builder
