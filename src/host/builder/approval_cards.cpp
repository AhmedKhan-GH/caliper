// approval_cards.cpp: the approval cards (approval_cards.h): the cards'
// logic over the session's pending approvals, their layout as plain
// rectangles, and the strip and the panel mark drawn with ImGui.
#include "builder/approval_cards.h"

#include <iostream>

#if CALIPER_WITH_BUILDER
#include "../../caliper_codes.gen.h"
#include "blueprint_runtime/blueprint_runtime.h"
#include "names_gen.h"
#include "ui/sternbild_fonts.h"
#include "ui/sternbild_theme.h"
#include "ui/work_area.h"   // JobsTrayPresence

#include <caliper_builder/commands/permissions.h>
#include <caliper_builder/commands/queue.h>
#include <caliper_builder/commands/registry.h>
#include <caliper_builder/session/run_control.h>
#include <caliper_builder/session/session.h>
#include <caliper_builder/session/blueprint_edit.h>
#include <caliper_builder/blueprint/format.h>

#include <nlohmann/json.hpp>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#if !defined(__EMSCRIPTEN__)
#include <filesystem>
#include <fstream>
#endif
#include <set>
#include <string>
#include "stderr_line.h"
#include <sstream>
#endif

namespace caliper_host {

#if CALIPER_WITH_BUILDER

namespace cb = caliper_builder;
namespace blueprint = caliper_builder::blueprint;
using nlohmann::json;

namespace {
// A log line goes to the test's stream when there is one, and otherwise to standard error as one whole line.
void approval_line(std::ostream* err, const std::string& text) {
    if (err) *err << text << std::endl;
    else write_stderr_line(text);
}


std::string str_arg(const json& args, const char* key) {
    const auto it = args.find(key);
    return it != args.end() && it->is_string() ? it->get<std::string>() : std::string();
}

bool bool_arg(const json& args, const char* key, bool fallback) {
    const auto it = args.find(key);
    return it != args.end() && it->is_boolean() ? it->get<bool>() : fallback;
}

int steps_arg(const json& args) {
    const auto it = args.find("steps");
    return it != args.end() && it->is_number_integer() ? std::max(1, it->get<int>()) : 1;
}

std::string steps_text(int n) { return std::to_string(n) + (n == 1 ? " step" : " steps"); }

// The last part of a path, as a file's name.
std::string file_name(const std::string& path) {
    const size_t cut = path.find_last_of("/\\");
    return cut == std::string::npos ? path : path.substr(cut + 1);
}

std::string panel_title(const blueprint::Blueprint* open, const std::string& id) {
    if (open)
        if (const blueprint::Panel* p = open->find_panel(id); p && p->title && !p->title->empty()) return *p->title;
    return id;
}

std::string upper(std::string s) {
    for (char& c : s) c = (char)std::toupper((unsigned char)c);
    return s;
}

void populate_run_start_details(ApprovalCard& c, const cb::CommandInvocation& inv,
                                const cb::RunInterpreter& interpreter) {
    c.body_lines.push_back(interpreter.path.empty() ? cb::kNoRunInterpreterText
                                                  : "Python: " + cb::run_card_field_text(interpreter.path));
    c.detail = c.body_lines.front();
    if (!interpreter.path.empty() && !interpreter.source.empty()) {
        const std::string source = "Source: " + cb::run_card_field_text(interpreter.source);
        const std::string who_chose = cb::run_interpreter_source_text(interpreter.source);
        c.body_lines.push_back(who_chose.empty() ? source : who_chose);
        c.detail += "\n" + source;
        if (!who_chose.empty()) c.detail += " (" + who_chose + ")";
    }
    c.body_lines.push_back(cb::run_card_text(inv, ""));
    c.detail += "\n" + c.body_lines.back();
}

}  // namespace

// ---- one card -----------------------------------------------------------------------------

std::string approval_who(const cb::CommandInvocation& inv) {
    switch (inv.origin) {
        case cb::CommandOrigin::mcp: return std::string(caliper_names::kProductMcpTitle);
        case cb::CommandOrigin::agent:
            if (inv.client == "piece") return "UI piece";
            return inv.preview.empty() ? std::string("Side chat") : std::string(caliper_names::kProductAgentTitle);
        case cb::CommandOrigin::api: return std::string(caliper_names::kProductHttpApiTitle);
        case cb::CommandOrigin::builder: return "Builder";
        case cb::CommandOrigin::ui:
            // The browser page of the browser session (Caliper API's session token).
            return inv.client == "browser" ? std::string(caliper_names::kProductWebTitle) : std::string("App");
        case cb::CommandOrigin::viewer: return "Viewer";
    }
    return "Agent";
}

std::string approval_what(const cb::CommandInvocation& inv, const cb::OpenBlueprint* open) {
    const std::string& n = inv.name;
    const json& a = inv.args;
    const blueprint::Blueprint* bp = open ? &open->blueprint : nullptr;
    std::string target;
    if (n == "panel.patch" || n == "panel.remove") {
        target = panel_title(bp, str_arg(a, "id"));
    } else if (n == "panel.create") {
        target = str_arg(a, "title");
        if (target.empty()) target = str_arg(a, "id");
    } else if (n.rfind("source.", 0) == 0 || n.rfind("loader.", 0) == 0) {
        target = str_arg(a, "id");
    } else if (n == "layout.place") {
        target = panel_title(bp, str_arg(a, "panel"));
    } else if (n == "layout.set") {
        target = "layout";
    } else if (n == "blueprint.set_text") {
        if (open)
            target = open->blueprint.instrument.title && !open->blueprint.instrument.title->empty()
                         ? *open->blueprint.instrument.title
                         : open->id.value_or("Untitled");
    } else if (n == "instrument.save") {
        target = str_arg(a, "id");
        if (target.empty() && open) target = open->id.value_or("");
    } else if (n == "data.import") {
        const auto it = a.find("paths");
        if (it != a.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
            target = file_name((*it)[0].get<std::string>());
            if (it->size() > 1) target += " +" + std::to_string(it->size() - 1);
        }
    } else if (n == "history.undo" || n == "history.redo") {
        target = steps_text(steps_arg(a));
    } else if (n == "run.set_param" || n == "run.action") {
        target = str_arg(a, "name");
    } else if (n == "intervene.set" || n == "intervene.clear") {
        const auto all = a.find("all");
        target = all != a.end() && all->is_boolean() && all->get<bool>() ? std::string("all") : str_arg(a, "point");
    } else if (n == "run.pause") {
        target = str_arg(a, "op");
    } else if (n == "run.start") {
        const std::string script = str_arg(a, "script");
        if (!script.empty()) target = cb::run_card_field_text(script);
    } else if (n == "run.fork" || n == "run.stop") {
        target = str_arg(a, "run");
    }
    return target.empty() ? n : n + " \xC2\xB7 " + target;   // ·
}

std::string approval_run_text(const cb::CommandInvocation& inv, const std::string& script,
                              const cb::RunInterpreter* interpreter) {
    const std::string& n = inv.name;
    const json& a = inv.args;
    // The model runner's commands (design/hosted-runs.md, Review Card).
    if (n == "run.start" || n == "run.fork" || n == "run.stop") return cb::run_card_text(inv, script, interpreter);
    const std::string in = script.empty() ? std::string("the attached script") : script;
    if (n == "run.set_param") {
        const auto v = a.find("value");
        const std::string value = v == a.end() ? std::string("?") : v->is_string() ? v->get<std::string>() : v->dump();
        return "Set parameter " + str_arg(a, "name") + " to " + value + " in " + in +
               ". The change applies at the next step.";
    }
    if (n == "run.action") return "Run action " + str_arg(a, "name") + " in " + in + " at the next step.";
    // The interventions (design/gpu-programs.md, Intervention Effect).
    if (n == "intervene.set") {
        const std::string op = str_arg(a, "op");
        const std::string verb = op == "ablate" || op.empty() ? std::string("Ablate") : "Apply " + op + " to";
        return verb + " " + str_arg(a, "point") + " in " + in + " from the next step.";
    }
    if (n == "intervene.clear") {
        const auto all = a.find("all");
        if (all != a.end() && all->is_boolean() && all->get<bool>())
            return "Clear every intervention in " + in + " at the next step.";
        return "Clear the interventions on " + str_arg(a, "point") + " in " + in + " at the next step.";
    }
    if (n == "run.pause") {
        const std::string op = str_arg(a, "op");
        if (op == "resume") return "Resume " + in + ".";
        if (op == "step") {
            const auto c = a.find("count");
            const long long count = c != a.end() && c->is_number_integer() ? c->get<long long>() : 1;
            return "Run " + std::to_string(count) + (count == 1 ? " step" : " steps") + " of " + in + ", then pause.";
        }
        return "Pause " + in + " at the next step.";
    }
    return "";
}

std::string approval_loss(const cb::CommandInvocation& inv, const cb::OpenBlueprint* open) {
    const std::string& n = inv.name;
    const json& a = inv.args;
    std::string id = str_arg(a, "id");
    if (n == "instrument.save" && id.empty() && open) id = open->id.value_or("");
    if (n == "loader.update")
        return "Loader " + id + (bool_arg(a, "run", false) ? " overwritten and run" : " overwritten");
    if (n == "loader.run") return "Tables of loader " + id + " replaced";
    if (n == "loader.delete")
        return "Loader " + id + (bool_arg(a, "keep_outputs", false) ? " deleted" : " and its tables deleted");
    if (n == "loader.create") return "Python script run";   // it asks only for a Python loader with run set
    if (n == "instrument.save") return "Instrument " + (id.empty() ? std::string("of the open blueprint") : id) + " overwritten";
    if (n == "history.undo") return steps_text(steps_arg(a)) + " undone";
    if (n == "history.redo") return steps_text(steps_arg(a)) + " redone";
    return {};
}

const char* approval_state_tag(ApprovalState s) {
    switch (s) {
        case ApprovalState::waiting: return "";
        case ApprovalState::deciding: return "DECIDING";
        case ApprovalState::approved: return "APPROVED";
        case ApprovalState::denied: return "DENIED";
        case ApprovalState::timed_out: return "TIMED OUT";
        case ApprovalState::conflict: return "CONFLICT";
        case ApprovalState::failed: return "FAILED";
        case ApprovalState::withdrawn: return "WITHDRAWN";
    }
    return "";
}

std::vector<WidgetDiffLine> approval_diff_from_unified(const std::string& diff, size_t max_value) {
    // "key = value" lines of TOML; a header or a line of an array is kept whole.
    auto split = [&](const std::string& body, std::string* key, std::string* value) {
        const size_t eq = body.find(" = ");
        if (eq == std::string::npos || body.empty() || body[0] == '[') {
            *key = body;
            value->clear();
            return;
        }
        *key = body.substr(0, eq);
        *value = body.substr(eq + 3);
        if (value->size() > max_value && max_value > 3) *value = value->substr(0, max_value - 1) + "\xE2\x80\xA6";
    };
    std::vector<WidgetDiffLine> out;
    std::map<std::string, size_t> removed;   // key to its line in `out`, waiting for its added line
    size_t start = 0;
    int line_no = 0;
    while (start < diff.size()) {
        size_t end = diff.find('\n', start);
        if (end == std::string::npos) end = diff.size();
        const std::string l = diff.substr(start, end - start);
        start = end + 1;
        if (++line_no <= 2 || l.empty() || l.rfind("@@", 0) == 0) continue;
        if (l[0] != '-' && l[0] != '+') continue;
        std::string key, value;
        split(l.substr(1), &key, &value);
        if (key.empty()) continue;
        if (l[0] == '-') {
            removed[key] = out.size();
            out.push_back({WidgetDiffLine::Kind::removed, key, value.empty() ? key : value, ""});
            continue;
        }
        const auto it = removed.find(key);
        if (it != removed.end()) {
            WidgetDiffLine& r = out[it->second];
            r.kind = WidgetDiffLine::Kind::changed;
            r.after = value;
            removed.erase(it);
        } else {
            out.push_back({WidgetDiffLine::Kind::added, key, "", value.empty() ? key : value});
        }
    }
    return out;
}

std::vector<std::string> wrap_card_text(const std::string& text, float max_width,
                                        const std::function<float(const std::string&)>& measure_width) {
    if (text.empty()) return {};
    if (!(max_width > 0.0f) || !measure_width) return {text};
    std::vector<std::string> out;
    auto utf8_next = [](const std::string& s, size_t i) -> size_t {
        if (i >= s.size()) return s.size();
        size_t j = i + 1;
        while (j < s.size() && ((unsigned char)s[j] & 0xC0) == 0x80) ++j;
        return j;
    };
    auto push_long_token = [&](const std::string& tok, std::string& cur) {
        size_t pos = 0;
        while (pos < tok.size()) {
            size_t end = utf8_next(tok, pos);
            while (end < tok.size()) {
                const size_t next = utf8_next(tok, end);
                if (measure_width(tok.substr(pos, next - pos)) > max_width) break;
                end = next;
            }
            std::string chunk = tok.substr(pos, end - pos);
            pos = end;
            if (pos < tok.size()) {
                out.push_back(std::move(chunk));
            } else {
                cur = std::move(chunk);
            }
        }
    };
    size_t p_start = 0;
    while (p_start <= text.size()) {
        const size_t nl = text.find('\n', p_start);
        const std::string para =
            text.substr(p_start, nl == std::string::npos ? std::string::npos : nl - p_start);
        std::string cur;
        size_t i = 0;
        while (i < para.size()) {
            while (i < para.size() && para[i] == ' ') ++i;
            if (i >= para.size()) break;
            size_t j = i;
            while (j < para.size() && para[j] != ' ') ++j;
            const std::string word = para.substr(i, j - i);
            i = j;
            if (cur.empty()) {
                if (measure_width(word) <= max_width) cur = word;
                else push_long_token(word, cur);
            } else {
                const std::string cand = cur + " " + word;
                if (measure_width(cand) <= max_width) {
                    cur = cand;
                } else {
                    out.push_back(std::move(cur));
                    cur.clear();
                    if (measure_width(word) <= max_width) cur = word;
                    else push_long_token(word, cur);
                }
            }
        }
        if (!cur.empty() || para.empty()) out.push_back(std::move(cur));
        if (nl == std::string::npos) break;
        p_start = nl + 1;
    }
    return out;
}

// ---- the logic ----------------------------------------------------------------------------

ApprovalCards::ApprovalCards() = default;

ApprovalCards::ApprovalCards(Hooks hooks) : hooks_(std::move(hooks)) {}

void ApprovalCards::set_decisions(const std::string& path) {
    decisions_path_ = path;
    decisions_read_ = 0;
    decisions_waiting_.clear();
}

const ApprovalCard* ApprovalCards::find(const std::string& id) const {
    for (const ApprovalCard& c : cards_)
        if (c.id == id) return &c;
    return nullptr;
}

size_t ApprovalCards::waiting() const {
    size_t n = 0;
    for (const ApprovalCard& c : cards_) n += c.state == ApprovalState::waiting || c.state == ApprovalState::deciding;
    return n;
}

const ApprovalCard* ApprovalCards::card_for_panel(const std::string& panel_id) const {
    for (const ApprovalCard& c : cards_) {
        if (c.state != ApprovalState::waiting && c.state != ApprovalState::deciding) continue;
        if (std::find(c.panels.begin(), c.panels.end(), panel_id) != c.panels.end()) return &c;
    }
    return nullptr;
}

void ApprovalCards::clear() {
    cards_.clear();
    decisions_made_.clear();
    session_ = nullptr;
    owned_.reset();
    source_ = nullptr;
    read_now_ = true;
}

void ApprovalCards::line(const ApprovalCard& c, const std::string& detail) {
    if (hooks_.log) hooks_.log(c.origin + " approval", c.what, detail);
    std::ostringstream o;
    o << "[approval] " << c.id << " " << c.name << " (" << c.origin << ") " << detail;
    approval_line(hooks_.err, o.str());
}

void ApprovalCards::sync(cb::Session* s, bool busy, double now) {
    if (s != session_) {
        session_ = s;
        owned_ = s ? std::make_unique<SessionApprovals>(*s) : nullptr;
    }
    sync_source(owned_.get(), busy, now);
}

void ApprovalCards::sync_source(ApprovalSource* s, bool busy, double now) {
    now_ = now;
    if (s != source_) {
        cards_.clear();
        decisions_made_.clear();
        source_ = s;
        read_now_ = true;
    }
    if (!s) return;
    if (!busy && (read_now_ || last_read_ < 0.0 || now - last_read_ >= kReadInterval)) read_pending(*s, now);
    apply_decisions();
    for (ApprovalCard& c : cards_)
        if (c.state == ApprovalState::waiting || c.state == ApprovalState::deciding)
            c.time_left = s->time_left(c.id);
    cards_.erase(std::remove_if(cards_.begin(), cards_.end(),
                                [&](const ApprovalCard& c) {
                                    return c.state != ApprovalState::waiting && c.state != ApprovalState::deciding &&
                                           now - c.decided_at >= kKeepDecided;
                                }),
                 cards_.end());
}

void ApprovalCards::read_pending(ApprovalSource& s, double now) {
    const std::vector<cb::PendingApproval> pending = s.pending();
    last_read_ = now;
    read_now_ = false;
    std::set<std::string> ids;
    bool changed = false;
    for (const cb::PendingApproval& p : pending) {
        ids.insert(p.approval);
        if (find(p.approval)) continue;
        cards_.push_back(s.card(p));
        line(cards_.back(), "waiting");
        changed = true;
    }
    for (ApprovalCard& c : cards_) {
        if ((c.state == ApprovalState::waiting || c.state == ApprovalState::deciding) && !ids.count(c.id)) {
            settle(s, c, now);
            changed = true;
        }
    }
    // The waiting cards first, oldest first, then the decided ones.
    if (changed)
        std::stable_partition(cards_.begin(), cards_.end(), [](const ApprovalCard& c) {
            return c.state == ApprovalState::waiting || c.state == ApprovalState::deciding;
        });
}

ApprovalCard SessionApprovals::card(const cb::PendingApproval& p) {
    cb::Session& s = session_;
    const cb::CommandInvocation& inv = p.invocation;
    ApprovalCard c;
    c.id = p.approval;
    c.name = inv.name;
    c.origin = cb::command_origin_name(inv.origin);
    c.who = approval_who(inv);
    const std::optional<cb::OpenBlueprint> open = s.open_blueprint();
    const blueprint::Blueprint* before = open ? &open->blueprint : nullptr;
    c.what = approval_what(inv, open ? &*open : nullptr);
    c.loss = approval_loss(inv, open ? &*open : nullptr);
    if (inv.name == "run.start") {
        populate_run_start_details(c, inv, cb::run_review_interpreter(p.review).value_or(cb::RunInterpreter{}));
    } else if (inv.name.rfind("run.", 0) == 0 || inv.name == "intervene.set" || inv.name == "intervene.clear") {
        // The script of the run that the command names (a managed run), else
        // of the attached script.
        std::string script;
        const std::string target = str_arg(inv.args, "run");
        cb::ModelRunner* runner = s.model_runner();
        if (!target.empty() && target != cb::kUserRunId && runner) {
            for (const cb::RunEntry& e : runner->list())
                if (e.id == target) script = e.script;
        } else if (cb::RunControl* run = s.run_control()) {
            script = run->state().script;
        }
        c.loss = approval_run_text(inv, script);
    }
    c.invocation = inv;
    c.rule = cb::permission_rule_key(inv);
    c.rules = s.approval_offers_rules(inv);
    const bool diff_review =
        p.review.is_object() && (p.review.contains("diff") || p.review.contains("warnings"));
    if (!diff_review) return c;
    c.review = true;
    c.loss.clear();
    if (const auto d = p.review.find("diff"); d != p.review.end() && d->is_string()) c.full_diff = d->get<std::string>();
    if (const auto w = p.review.find("warnings"); w != p.review.end() && w->is_array())
        for (const json& x : *w) {
            if (!x.is_object()) continue;
            const std::string code = str_arg(x, "code"), message = str_arg(x, "message");
            c.warnings.push_back(message.empty() ? code : code + ": " + message);
        }
    // The compact diff of the edit made on the open blueprint as it is now; the
    // review's unified diff when it no longer applies.
    if (before && cb::is_blueprint_edit_command(inv.name)) {
        const cb::BlueprintEdit e = cb::apply_blueprint_edit(*before, inv.name, inv.args, s.source_resolver());
        if (!e.error) {
            std::string target;
            if (inv.name == "panel.patch" || inv.name == "panel.remove") target = str_arg(inv.args, "id");
            if (inv.name == "panel.create") {
                // The new panel's keys, then whatever else changed.
                for (const blueprint::Panel& q : e.blueprint.panels)
                    if (!before->find_panel(q.id)) target = q.id;
                if (const blueprint::Panel* q = e.blueprint.find_panel(target)) c.diff = widget_item_lines(blueprint::to_json(*q));
                for (WidgetDiffLine& l : widget_compact_diff(*before, e.blueprint, std::string()))
                    if (l.key != "panel " + target) c.diff.push_back(std::move(l));
            } else {
                c.diff = widget_compact_diff(*before, e.blueprint, target);
            }
            for (const blueprint::Panel& q : before->panels) {
                const blueprint::Panel* after = e.blueprint.find_panel(q.id);
                if (!after || blueprint::to_json(*after) != blueprint::to_json(q)) c.panels.push_back(q.id);
            }
        }
    }
    if (c.diff.empty()) c.diff = approval_diff_from_unified(c.full_diff);
    return c;
}

std::vector<cb::PendingApproval> SessionApprovals::pending() { return session_.registry().pending_approvals(); }

std::optional<std::chrono::milliseconds> SessionApprovals::time_left(const std::string& id) {
    return session_.queue().approval_time_left(id);
}

std::optional<cb::CommandResult> SessionApprovals::outcome(const std::string& id) {
    return session_.queue().approval_outcome(id);
}

std::future<cb::CommandResult> SessionApprovals::decide(const std::string& id, bool approve) {
    cb::CommandQueue& q = session_.queue();
    return approve ? q.approve(id) : q.deny(id);
}

cb::Error SessionApprovals::allow_always(const cb::CommandInvocation& parked, bool saved) {
    return session_.allow_always(parked, saved ? cb::RuleScope::saved : cb::RuleScope::session);
}

void ApprovalCards::settle(ApprovalSource& s, ApprovalCard& c, double now) {
    std::optional<cb::CommandResult> r;
    if (const auto it = decisions_made_.find(c.id); it != decisions_made_.end()) {
        if (it->second.valid() && it->second.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            r = it->second.get();
            if (r->error.code == caliper_codes::kCommandUnknownApproval) r.reset();
        }
        decisions_made_.erase(it);
    }
    if (!r) r = s.outcome(c.id);
    std::string detail;
    if (r && r->error.code == caliper_codes::kCommandNeedsApproval && !r->approval.empty() && r->approval != c.id) {
        // What the card showed changed while it waited, so the approval is
        // void and the command waits again on a new card, for the new
        // content, which the pending approvals already list: this card goes
        // at once, as no outcome.
        c.state = ApprovalState::withdrawn;
        c.time_left.reset();
        c.decided_at = now - kKeepDecided;
        line(c, "reissued as " + r->approval);
        return;
    }
    if (!r) {
        c.state = ApprovalState::withdrawn;
        detail = "withdrawn";
    } else if (r->ok) {
        c.state = ApprovalState::approved;
        detail = "approved";
    } else if (r->error.code == caliper_codes::kCommandDenied) {
        c.state = ApprovalState::denied;
        detail = "denied";
    } else if (r->error.code == caliper_codes::kCommandApprovalTimeout) {
        c.state = ApprovalState::timed_out;
        detail = "timed out";
    } else if (r->error.code == caliper_codes::kCommandShutdown) {
        c.state = ApprovalState::withdrawn;
        detail = "withdrawn";
    } else {
        // Approved, and then the command failed, such as an edit whose change
        // is no longer the one shown.
        c.state = r->error.code == caliper_codes::kHistoryConflict ? ApprovalState::conflict : ApprovalState::failed;
        c.error = r->error.code;
        detail = r->error.code;
    }
    c.time_left.reset();
    c.decided_at = now;
    line(c, detail);
}

bool ApprovalCards::decide(const std::string& id, bool approve) {
    if (!source_) return false;
    for (ApprovalCard& c : cards_) {
        if (c.id != id || c.state != ApprovalState::waiting) continue;
        decisions_made_[id] = source_->decide(id, approve);
        c.state = ApprovalState::deciding;
        read_now_ = true;
        return true;
    }
    return false;
}

bool ApprovalCards::decide_rule(const std::string& id, bool saved) {
    if (!source_) return false;
    for (ApprovalCard& c : cards_) {
        if (c.id != id || c.state != ApprovalState::waiting || !c.rules) continue;
        const cb::Error e = source_->allow_always(c.invocation, saved);
        if (e) {
            std::ostringstream o;
            o << "[approval] " << c.name << ": no rule added: " << e.code;
            approval_line(hooks_.err, o.str());
            return false;
        }
        if (hooks_.log)
            hooks_.log(saved ? "rule saved" : "rule for this session", c.name, c.origin == "mcp" ? "mcp" : "side chat");
        std::ostringstream o;
        o << "[approval] " << c.id << " " << c.name << " (" << c.origin << ") "
          << (saved ? "rule saved" : "rule for this session");
        approval_line(hooks_.err, o.str());
        return decide(id, true);
    }
    return false;
}

bool ApprovalCards::allow_always(const std::string& id, bool saved) { return decide_rule(id, saved); }

bool ApprovalCards::approve(const std::string& id) { return decide(id, true); }

bool ApprovalCards::deny(const std::string& id) { return decide(id, false); }

void ApprovalCards::apply_decisions() {
    if (decisions_path_.empty()) return;
#if !defined(__EMSCRIPTEN__)   // the test-only decisions file; a browser has no files
    if (decisions_checked_ < 0.0 || now_ - decisions_checked_ >= kReadInterval) {
        decisions_checked_ = now_;
        std::error_code ec;
        const std::uintmax_t size = std::filesystem::file_size(decisions_path_, ec);
        if (!ec && size > decisions_read_) {
            std::ifstream in(decisions_path_, std::ios::binary);
            in.seekg((std::streamoff)decisions_read_);
            std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
            // Whole lines only; a line still being written waits.
            const size_t last = text.rfind('\n');
            if (last != std::string::npos) {
                decisions_read_ += last + 1;
                size_t start = 0;
                while (start <= last) {
                    const size_t end = text.find('\n', start);
                    std::string l = text.substr(start, end - start);
                    start = end + 1;
                    while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
                    if (!l.empty() && l[0] != '#') decisions_waiting_.push_back(l);
                }
            }
        }
    }
#endif
    // Each decision goes to the oldest waiting card that matches; one that
    // finds none waits for a card.
    for (auto it = decisions_waiting_.begin(); it != decisions_waiting_.end();) {
        char verb[16] = "", name[72] = "", origin[16] = "";
        const int got = std::sscanf(it->c_str(), "%15s %71s %15s", verb, name, origin);
        const std::string v = verb;
        if (got < 2 || (v != "approve" && v != "deny" && v != "session" && v != "always")) {
            std::ostringstream o;
            o << "[approval] decision line ignored: " << *it;
            approval_line(hooks_.err, o.str());
            it = decisions_waiting_.erase(it);
            continue;
        }
        std::string id;
        bool rules = false;
        for (const ApprovalCard& c : cards_)
            if (c.state == ApprovalState::waiting && c.name == name && (got < 3 || c.origin == origin)) {
                id = c.id;
                rules = c.rules;
                break;
            }
        if (id.empty()) {
            ++it;
            continue;
        }
        it = decisions_waiting_.erase(it);
        if (v == "session" || v == "always") {
            if (!rules) {
                std::ostringstream o;
                o << "[approval] decision line ignored, the card offers no rule: " << v << " " << name;
                approval_line(hooks_.err, o.str());
                continue;
            }
            decide_rule(id, v == "always");
        } else {
            decide(id, v == "approve");
        }
    }
}

// ---- the layout ---------------------------------------------------------------------------

ApprovalLayoutMetrics ApprovalLayoutMetrics::for_text_scale(float s) {
    if (!(s > 0.0f)) s = 1.0f;
    ApprovalLayoutMetrics m;
    auto r = [s](float v) { return std::round(v * s); };
    m.line = r(20);
    m.pad = r(8);
    m.gap = r(6);
    m.button = r(22);
    m.button_pad = r(10);
    m.min_card = r(340);
    m.max_card = r(620);
    return m;
}

namespace {

constexpr const char* kApprove = "Approve";
constexpr const char* kAllowOnce = "Allow once";
constexpr const char* kAllowSession = "Allow always for this session";
constexpr const char* kDeny = "Deny";
constexpr const char* kDiff = "Diff";
constexpr const char* kDetails = "Details";
constexpr const char* kLabel = "APPROVALS";
constexpr const char* kTimeSample = "0:00";

}  // namespace

ApprovalStripLayout layout_approval_strip(const ApprovalLayoutInput& in, const ApprovalLayoutMetrics& m,
                                          const WidgetMeasure& measure) {
    ApprovalStripLayout L;
    const int n = (int)in.cards.size();
    if (n == 0 || in.width <= 0.0f) return L;

    // Across: the label, the cards at their minimum width, "+N".
    const float label_w = std::ceil(std::max(measure(kLabel, WidgetFont::tag), measure("99", WidgetFont::mono)));
    const float more_w = std::ceil(measure("+" + std::to_string(n), WidgetFont::mono) + 2.0f * m.button_pad);
    const float right = in.width - m.pad;
    auto fit_count = [&](float area) {
        return area < m.min_card ? 0 : (int)std::floor((area + m.gap) / (m.min_card + m.gap));
    };
    bool label = true;
    float x0 = m.pad + label_w + 2.0f * m.pad;
    float area = right - x0;
    if (fit_count(area) < 1) {
        // The label goes before the card does.
        label = false;
        x0 = m.pad;
        area = right - x0;
    }
    int shown = std::min(n, std::max(1, fit_count(area)));
    if (shown < n) shown = std::min(n, std::max(1, fit_count(area - more_w - m.gap)));
    L.hidden = n - shown;
    const float cards_area = std::max(0.0f, area - (L.hidden > 0 ? more_w + m.gap : 0.0f));
    const float card_w =
        std::floor(std::max(0.0f, std::min(m.max_card, (cards_area - m.gap * (float)(shown - 1)) / (float)shown)));
    const float card_iw = std::max(0.0f, card_w - 2.0f * m.pad);

    // Down: each card shares the strip height, but its warnings follow its own body.
    const auto body_rows = [](const ApprovalCardShape& c) {
        return c.decided ? 1 : std::max(1, c.review ? c.diff_lines : c.body_lines);
    };
    int lines = 1;
    std::vector<int> warning_rows(static_cast<size_t>(shown), 0);
    bool rules = false;   // a shown card has the row of rule answers
    const auto measure_warn = [&](const std::string& t) { return measure(t, WidgetFont::label); };
    for (int i = 0; i < shown; ++i) {
        const ApprovalCardShape& c = in.cards[(size_t)i];
        rules = rules || c.rules;
        lines = std::max(lines, std::min(body_rows(c), m.max_diff_lines));
        if (c.decided || !c.review) continue;
        int& rows = warning_rows[(size_t)i];
        if (!c.warning_texts.empty()) {
            const std::string tag = c.warning_texts.size() == 1
                                        ? "WARNING"
                                        : std::to_string(c.warning_texts.size()) + " WARNINGS";
            const float tag_w = std::ceil(measure(tag, WidgetFont::tag)) + std::round(1.5f * m.pad);
            if (c.warning_texts.size() == 1 && tag_w + measure_warn(c.warning_texts.front()) <= card_iw) {
                rows = 1;
            } else {
                rows = 1;
                for (const std::string& w : c.warning_texts) {
                    rows += std::max(1, (int)wrap_card_text(w, card_iw, measure_warn).size());
                }
            }
        } else if (c.warnings) {
            rows = 1;
        }
    }
    const auto content_rows = [&](int body_limit) {
        int rows = 1;
        for (int i = 0; i < shown; ++i) {
            const int body = std::min(body_rows(in.cards[(size_t)i]), body_limit);
            rows = std::max(rows, body + warning_rows[(size_t)i]);
        }
        return rows;
    };
    const float footer_h = m.gap + m.button + m.gap + (rules ? m.button + m.gap : 0.0f);
    const auto strip_h = [&](int rows) { return 2.0f * m.pad + m.gap + m.line + m.line * (float)rows + footer_h; };
    float cap = in.window_h > 0.0f ? std::floor(in.window_h * m.max_share) : 1e9f;
    if (in.max_height > 0.0f) cap = std::min(cap, in.max_height);
    const int min_lines = lines > 1 ? 2 : 1;   // a first line and "+N"
    int rows = content_rows(lines);
    while (lines > min_lines && strip_h(rows) > cap) rows = content_rows(--lines);
    while (rows > lines && strip_h(rows) > cap) --rows;
    L.height = std::max(strip_h(rows), in.fill_height);
    const float ch = L.height - 2.0f * m.pad;

    if (label) {
        L.label = {m.pad, m.pad + m.gap, label_w, m.line};
        if (in.waiting > 1) L.count = {m.pad, L.label.bottom(), label_w, m.line};
    }
    if (L.hidden > 0) L.more = {right - more_w, m.pad + m.gap, more_w, m.button};

    const float time_w = std::ceil(measure(kTimeSample, WidgetFont::mono));
    auto button_w = [&](const char* label) { return std::ceil(measure(label, WidgetFont::label) + 2.0f * m.button_pad); };
    float x = x0;
    for (int i = 0; i < shown; ++i) {
        const ApprovalCardShape& c = in.cards[(size_t)i];
        ApprovalCardLayout cl;
        cl.card = {x, m.pad, card_w, ch};
        const float ix = x + m.pad, iw = std::max(0.0f, card_w - 2.0f * m.pad);
        float y = cl.card.y + m.gap;
        // The header: who, what, the time left at the right end.
        const float who_w = std::min(iw, std::ceil(measure(upper(c.who), WidgetFont::tag)));
        cl.who = {ix, y, who_w, m.line};
        const float what_x = cl.who.right() + m.pad * 1.5f;
        float what_r = ix + iw;
        if (what_r - time_w - m.pad - what_x >= 4.0f * time_w) {
            cl.time = {what_r - time_w, y, time_w, m.line};
            what_r = cl.time.x - m.pad;
        }
        cl.what = {what_x, y, std::max(0.0f, what_r - what_x), m.line};
        y += m.line;
        // The body: the compact diff, folding past `lines`, explicit body lines, or one line.
        if (c.review && !c.decided) {
            if (c.diff_lines <= lines) {
                cl.diff_shown = c.diff_lines;
            } else {
                cl.diff_shown = std::max(1, lines - 1);
                cl.diff_folded = true;
            }
            const int rows = std::max(1, cl.diff_shown + (cl.diff_folded ? 1 : 0));
            cl.body = {ix, y, iw, m.line * (float)rows};
        } else if (!c.decided && c.body_lines > 1) {
            const int rows = std::max(1, std::min(c.body_lines, lines));
            cl.body = {ix, y, iw, m.line * (float)rows};
        } else {
            cl.body = {ix, y, iw, m.line};
        }
        if (warning_rows[(size_t)i] > 0) {
            const float warning_y = cl.body.bottom();
            const float warning_h =
                std::min(m.line * (float)warning_rows[(size_t)i], cl.card.bottom() - footer_h - warning_y);
            if (warning_h >= m.line) cl.warnings = {ix, warning_y, iw, warning_h};
        }
        // Approve and Deny share the last row with Diff or Details.
        if (!c.decided) {
            const float by = cl.card.bottom() - m.gap - m.button;
            const bool has_detail = c.review || c.details;
            const char* detail_label = approval_detail_label(c.review, c.details);
            float aw = button_w(c.rules ? kAllowOnce : kApprove), dw = button_w(kDeny),
                  fw = has_detail ? button_w(detail_label) : 0.0f;
            const float need = aw + m.gap + dw + (has_detail ? m.gap + fw : 0.0f);
            if (need > iw) {
                const int k = has_detail ? 3 : 2;
                const float each = std::floor((iw - m.gap * (float)(k - 1)) / (float)k);
                aw = dw = each;
                fw = has_detail ? each : 0.0f;
            }
            cl.approve = {ix, by, aw, m.button};
            cl.deny = {cl.approve.right() + m.gap, by, dw, m.button};
            if (has_detail) cl.diff = {std::max(cl.deny.right() + m.gap, ix + iw - fw), by, fw, m.button};
            // The rule answers in a row of their own above: for this session,
            // then always; they share the row when both do not fit.
            if (c.rules) {
                const float ry = by - m.gap - m.button;
                float sw = button_w(approval_session_label(c.what_command).c_str()),
                      lw = button_w(approval_always_label(c.what_command).c_str());
                if (sw + m.gap + lw > iw) sw = lw = std::floor((iw - m.gap) * 0.5f);
                cl.session = {ix, ry, sw, m.button};
                cl.always = {cl.session.right() + m.gap, ry, lw, m.button};
            }
        }
        L.cards.push_back(cl);
        x += card_w + m.gap;
    }
    return L;
}

const char* approval_approve_label(bool rules) { return rules ? kAllowOnce : kApprove; }
const char* approval_session_label() { return kAllowSession; }
const char* approval_detail_label(bool review, bool details) { return review ? kDiff : details ? kDetails : ""; }

namespace {

// The target of a rule key, as a noun phrase: "changes of lr", "action save";
// "" for a key without one.
std::string rule_target_words(const std::string& rule) {
    const std::size_t colon = rule.find(':');
    if (colon == std::string::npos) return "";
    const std::string command = rule.substr(0, colon), target = rule.substr(colon + 1);
    if (command == "run.set_param") return "changes of " + target;
    if (command == "run.action") return "action " + target;
    if (command == "intervene.set") return "interventions on " + target;
    if (command == "intervene.clear") return "clearing the interventions on " + target;
    return "";
}

}  // namespace

std::string approval_session_label(const std::string& rule) {
    const std::string words = rule_target_words(rule);
    return words.empty() ? std::string(kAllowSession) : "Allow " + words + " for this session";
}

std::string approval_always_label(const std::string& rule) {
    const std::string words = rule_target_words(rule);
    return "Always allow " + (words.empty() ? rule : words);
}

ApprovalLayoutInput approval_layout_input(const ApprovalCards& cards, float width, float window_h) {
    ApprovalLayoutInput in;
    in.width = width;
    in.window_h = window_h;
    in.waiting = (int)cards.waiting();
    for (const ApprovalCard& c : cards.cards()) {
        ApprovalCardShape s;
        s.who = c.who;
        s.review = c.review;
        s.diff_lines = (int)c.diff.size();
        s.warnings = !c.warnings.empty();
        s.warning_texts = c.warnings;
        s.decided = c.state != ApprovalState::waiting && c.state != ApprovalState::deciding;
        s.rules = c.rules && !s.decided;
        s.what_command = c.rule.empty() ? c.name : c.rule;
        s.details = !c.review && !c.detail.empty();
        s.body_lines = c.body_lines.empty() ? 1 : (int)c.body_lines.size();
        in.cards.push_back(std::move(s));
    }
    return in;
}

float ApprovalStripHeight::update(double now, bool open, float need) {
    if (!open) {
        height_ = 0.0f;
        asked_since_ = -1.0;
        return height_;
    }
    if (height_ <= 0.0f || need == height_) {
        // On opening, the strip takes what it needs at once.
        if (height_ <= 0.0f) height_ = need;
        asked_since_ = -1.0;
        return height_;
    }
    if (asked_since_ < 0.0 || need != asked_) {
        asked_ = need;
        asked_since_ = now;
    }
    const double delay = need > height_ ? JobsTrayPresence::kOpenDelay : JobsTrayPresence::kCloseDelay;
    if (now - asked_since_ >= delay) {
        height_ = need;
        asked_since_ = -1.0;
    }
    return height_;
}

// ---- the ImGui side -----------------------------------------------------------------------

namespace {

ImRect rr(const WidgetRect& r, ImVec2 o) { return ImRect(ImVec2(o.x + r.x, o.y + r.y), ImVec2(o.x + r.right(), o.y + r.bottom())); }

float tracking(const BlueprintLook& L) { return std::round(L.small_size * 0.08f); }

WidgetMeasure measure_for(const BlueprintLook& L) {
    return [&L](const std::string& t, WidgetFont font) {
        switch (font) {
            case WidgetFont::label: return card_text_extent(L.ui, L.ui_size, t).x;
            case WidgetFont::key:
            case WidgetFont::mono: return card_text_extent(L.mono, L.mono_size, t).x;
            case WidgetFont::tag: return sternbild::text_tracked_width(L.ui, L.small_size, t.c_str(), tracking(L));
        }
        return 0.0f;
    };
}

std::string time_text(const std::optional<std::chrono::milliseconds>& left) {
    if (!left) return {};
    const long long s = (left->count() + 999) / 1000;
    char buf[16];
    std::snprintf(buf, sizeof buf, "%lld:%02lld", s / 60, s % 60);
    return buf;
}

// A button in the house's look: every button on a square plate in a
// 1 px outline, the primary in the text colour; faint while `enabled` is false.
bool card_button(const BlueprintLook& L, ImDrawList* dl, const ImRect& b, const char* label, bool primary, bool enabled,
                 bool lit = false) {
    if (b.GetWidth() < 1.0f) return false;
    ImGui::SetCursorScreenPos(b.Min);
    const bool clicked = ImGui::InvisibleButton(label, b.GetSize()) && enabled;
    const bool hovered = enabled && ImGui::IsItemHovered(), held = enabled && ImGui::IsItemActive();
    ImU32 outline = !enabled ? L.rule_faint : primary ? L.text : L.rule, fill = 0, ink = enabled ? L.text : L.faint;
    if (held && hovered) {
        fill = L.text;
        outline = fill;
        ink = L.deep;
    } else if (hovered) {
        fill = L.plate_hover;
    }
    if (lit) outline = L.accent;
    const float s = L.text_scale;
    if (fill) dl->AddRectFilled(b.Min, b.Max, fill);
    dl->AddRect(b.Min, b.Max, outline, 0.0f, 0, 1.0f);
    const float ui_h = card_text_extent(L.ui, L.ui_size, "Ag").y;
    const std::string t = card_fit_text(L.ui, L.ui_size, label, b.GetWidth() - std::round(8.0f * s));
    const float tw = card_text_extent(L.ui, L.ui_size, t).x;
    card_draw_text(dl, L.ui, L.ui_size, ImVec2(b.GetCenter().x - tw * 0.5f, b.Min.y + (b.GetHeight() - ui_h) * 0.5f), ink,
                   t);
    return clicked;
}

void draw_detail_lines(const BlueprintLook& L, const std::string& text, float lh) {
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float mono_h = card_text_extent(L.mono, L.mono_size, "Ag").y;
    const float x = ImGui::GetCursorScreenPos().x;
    size_t start = 0;
    while (start < text.size()) {
        const size_t end = text.find('\n', start);
        const std::string line = text.substr(start, end == std::string::npos ? std::string::npos : end - start);
        start = end == std::string::npos ? text.size() : end + 1;
        const std::string shown = sternbild::escape_missing_glyphs(L.mono, line);
        const ImVec2 p = ImGui::GetCursorScreenPos();
        card_draw_text(dl, L.mono, L.mono_size, ImVec2(x, p.y + (lh - mono_h) * 0.5f), L.text, shown);
        const float lw = std::max(1.0f, std::ceil(card_text_extent(L.mono, L.mono_size, shown).x));
        ImGui::Dummy(ImVec2(lw, lh));
    }
}

float approval_detail_height(const BlueprintLook& L, const ApprovalCard& c, float lh, float width) {
    const std::string& text = c.review ? c.full_diff : c.detail;
    const int lines = 1 + static_cast<int>(std::count(text.begin(), text.end(), '\n'));
    if (c.warnings.empty()) return (float)lines * lh;

    const auto measure_small = [&](const std::string& t) { return card_text_extent(L.ui, L.small_size, t).x; };
    int warning_rows = 1;
    for (const std::string& warning : c.warnings)
        warning_rows += std::max(1, (int)wrap_card_text(warning, width, measure_small).size());
    return (float)(lines + warning_rows) * lh + std::round(6.0f * L.text_scale) +
           (float)(c.warnings.size() - 1) * std::round(4.0f * L.text_scale);
}

void draw_approval_detail(const BlueprintLook& L, const ApprovalCard& c, float lh) {
    if (c.review) draw_unified_diff(L, c.full_diff, lh);
    else draw_detail_lines(L, c.detail, lh);
    if (c.warnings.empty()) return;

    ImDrawList* dl = ImGui::GetWindowDrawList();
    const float small_h = card_text_extent(L.ui, L.small_size, "Ag").y;
    const float wrap_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    const auto measure_small = [&](const std::string& t) { return card_text_extent(L.ui, L.small_size, t).x; };
    const std::string tag = c.warnings.size() == 1 ? "WARNING" : std::to_string(c.warnings.size()) + " WARNINGS";
    const float tag_w = sternbild::text_tracked_width(L.ui, L.small_size, tag.c_str(), tracking(L));
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
    ImGui::Dummy(ImVec2(1.0f, std::round(6.0f * L.text_scale)));
    const ImVec2 p = ImGui::GetCursorScreenPos();
    sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(p.x, std::round(p.y + (lh - small_h) * 0.5f)),
                           L.faint, tag.c_str(), tracking(L));
    ImGui::Dummy(ImVec2(std::max(1.0f, std::ceil(tag_w)), lh));
    for (size_t i = 0; i < c.warnings.size(); ++i) {
        if (i > 0) ImGui::Dummy(ImVec2(1.0f, std::round(4.0f * L.text_scale)));
        for (const std::string& line : wrap_card_text(c.warnings[i], wrap_w, measure_small)) {
            const ImVec2 q = ImGui::GetCursorScreenPos();
            card_draw_text(dl, L.ui, L.small_size, ImVec2(q.x, q.y + (lh - small_h) * 0.5f), L.secondary, line);
            ImGui::Dummy(ImVec2(std::max(1.0f, std::ceil(measure_small(line))), lh));
        }
    }
    ImGui::PopStyleVar();
}

void draw_summary(ImDrawList* dl, ImFont* font, float size, ImVec2 pos, ImU32 color, const std::string& text,
                  float width) {
    if (width <= 0.0f) return;
    const std::string shown = sternbild::escape_missing_glyphs(font, text);
    ImGui::PushFont(font, size);
    ImGui::PushStyleColor(ImGuiCol_Text, color);
    const ImVec2 end(pos.x + width, pos.y + ImGui::GetTextLineHeight());
    ImGui::RenderTextEllipsis(dl, pos, end, end.x, shown.data(), shown.data() + shown.size(), nullptr);
    ImGui::PopStyleColor();
    ImGui::PopFont();
}

}  // namespace

#endif  // CALIPER_WITH_BUILDER

// ---- the app's part -----------------------------------------------------------------------

#if CALIPER_WITH_BUILDER

struct ApprovalTray::Impl {
    Hooks hooks;
    ApprovalCards cards;
    JobsTrayPresence presence;
    ApprovalStripHeight height;
    double now = 0.0;
    bool started = false;
    bool closed = false;
    std::string diff_open;        // the card whose full diff or details popup is open
    std::string more_detail_open; // the card whose full diff or details are expanded in "+N"
    std::string pointed;          // the card the side chat points at, until pointed_until
    double pointed_until = 0.0;
    int drawn_waiting = 0;   // the waiting cards of the last frame's strip at its full height (shown_waiting())

    void draw_card(const BlueprintLook& L, ImDrawList* dl, ImVec2 o, const ApprovalCard& c, const ApprovalCardLayout& cl);
    void draw_diff_popup(const BlueprintLook& L, const ImRect& card, float strip_top);
    void draw_more_popup(const BlueprintLook& L, float strip_top);
};

ApprovalTray::ApprovalTray() : impl_(std::make_unique<Impl>()) {}

ApprovalTray::~ApprovalTray() = default;

void ApprovalTray::start(Hooks hooks) {
    Impl& im = *impl_;
    im.hooks = std::move(hooks);
    ApprovalCards::Hooks ch;
    ch.log = im.hooks.log;
    ch.err = im.hooks.err;
    im.cards = ApprovalCards(ch);
    im.cards.set_decisions(im.hooks.decisions);
    im.started = true;
}

void ApprovalTray::frame(caliper_builder::Session* session, bool busy, double now) {
    Impl& im = *impl_;
    if (!im.started || im.closed) return;
    im.now = now;
    im.cards.sync(session, busy, now);
    im.presence.update(now, im.cards.waiting() > 0);
}

void ApprovalTray::close() {
    impl_->closed = true;
    impl_->cards.clear();
}

void ApprovalTray::Impl::draw_card(const BlueprintLook& L, ImDrawList* dl, ImVec2 o, const ApprovalCard& c,
                                   const ApprovalCardLayout& cl) {
    const float s = L.text_scale;
    const ImRect card = rr(cl.card, o);
    dl->AddRectFilled(card.Min, card.Max, L.deep);
    if (c.id == pointed && now < pointed_until) dl->AddRect(card.Min, card.Max, L.accent, 0.0f, 0, 1.0f);
    const float ui_h = card_text_extent(L.ui, L.ui_size, "Ag").y;
    const float small_h = card_text_extent(L.ui, L.small_size, "Ag").y;
    const float mono_h = card_text_extent(L.mono, L.mono_size, "Ag").y;
    const bool waiting = c.state == ApprovalState::waiting || c.state == ApprovalState::deciding;
    auto mid = [](const ImRect& r, float h) { return std::round(r.Min.y + (r.GetHeight() - h) * 0.5f); };

    // The header: who asks, what, and the time left.
    const ImRect who = rr(cl.who, o);
    const std::string who_tag = upper(c.who);
    sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(who.Min.x, mid(who, small_h)), L.secondary,
                            who_tag.c_str(), tracking(L));
    const ImRect what = rr(cl.what, o);
    card_draw_text(dl, L.ui, L.ui_size, ImVec2(what.Min.x, mid(what, ui_h)), L.text,
                   card_fit_text(L.ui, L.ui_size, sternbild::escape_missing_glyphs(L.ui, c.what), what.GetWidth()));
    if (!cl.time.empty() && waiting && c.time_left) {
        const ImRect t = rr(cl.time, o);
        const std::string tt = time_text(c.time_left);
        const float tw = card_text_extent(L.mono, L.mono_size, tt).x;
        const bool soon = c.time_left->count() <= 30000;
        card_draw_text(dl, L.mono, L.mono_size, ImVec2(t.Max.x - tw, mid(t, mono_h)), soon ? L.text : L.faint, tt);
    }

    // The body: the compact diff, what is lost, or the outcome.
    const ImRect body = rr(cl.body, o);
    if (!waiting) {
        const std::string tag = approval_state_tag(c.state);
        sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(body.Min.x, mid(body, small_h)), L.secondary,
                                tag.c_str(), tracking(L));
        if (!c.error.empty()) {
            const float dx =
                body.Min.x + sternbild::text_tracked_width(L.ui, L.small_size, tag.c_str(), tracking(L)) + std::round(12.0f * s);
            card_draw_text(dl, L.mono, L.mono_size, ImVec2(dx, mid(body, mono_h)), L.faint,
                           card_fit_text(L.mono, L.mono_size, c.error, body.Max.x - dx));
        }
    } else if (c.review) {
        draw_compact_diff(dl, L, body, c.diff, cl.diff_shown, cl.diff_folded);
    } else if (!c.body_lines.empty()) {
        const float row_h = std::round(20.0f * s);
        const int max_rows = std::max(1, (int)std::floor((body.GetHeight() + 0.5f) / std::max(1.0f, row_h)));
        const int count = std::min((int)c.body_lines.size(), max_rows);
        for (int i = 0; i < count; ++i) {
            const float ry = body.Min.y + (float)i * row_h;
            const ImRect row(ImVec2(body.Min.x, ry), ImVec2(body.Max.x, ry + row_h));
            draw_summary(dl, L.ui, L.ui_size, ImVec2(row.Min.x, mid(row, ui_h)), i == 0 ? L.text : L.secondary,
                         c.body_lines[(size_t)i], row.GetWidth());
        }
    } else if (!c.loss.empty()) {
        card_draw_text(dl, L.ui, L.ui_size, ImVec2(body.Min.x, mid(body, ui_h)), L.text,
                       card_fit_text(L.ui, L.ui_size, sternbild::escape_missing_glyphs(L.ui, c.loss), body.GetWidth()));
    }
    if (!cl.warnings.empty() && waiting && !c.warnings.empty()) {
        const ImRect w = rr(cl.warnings, o);
        const std::string tag = c.warnings.size() == 1 ? "WARNING" : std::to_string(c.warnings.size()) + " WARNINGS";
        const float tag_w = sternbild::text_tracked_width(L.ui, L.small_size, tag.c_str(), tracking(L));
        const float inline_gap = std::round(12.0f * s);
        const auto measure_small = [&](const std::string& t) {
            return card_text_extent(L.ui, L.small_size, t).x;
        };
        const float single_w = c.warnings.size() == 1 ? measure_small(c.warnings.front()) : 0.0f;
        const float row_h = std::round(20.0f * s);
        if (c.warnings.size() == 1 && tag_w + inline_gap + single_w <= w.GetWidth()) {
            sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(w.Min.x, mid(w, small_h)), L.faint, tag.c_str(),
                                    tracking(L));
            card_draw_text(dl, L.ui, L.small_size, ImVec2(w.Min.x + tag_w + inline_gap, mid(w, small_h)), L.secondary,
                           c.warnings.front());
        } else if (w.GetHeight() >= row_h + 1.0f) {
            sternbild::text_tracked(dl, L.ui, L.small_size,
                                    ImVec2(w.Min.x, std::round(w.Min.y + (row_h - small_h) * 0.5f)), L.faint,
                                    tag.c_str(), tracking(L));
            const float list_top = w.Min.y + row_h;
            const float list_h = std::max(1.0f, w.Max.y - list_top);
            ImGui::PushID(c.id.c_str());
            ImGui::SetCursorScreenPos(ImVec2(w.Min.x, list_top));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
            if (ImGui::BeginChild("##approval.card.warnings", ImVec2(std::max(1.0f, w.GetWidth()), list_h),
                                  ImGuiChildFlags_None,
                                  ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_HorizontalScrollbar)) {
                const float wrap_w = std::max(1.0f, ImGui::GetContentRegionAvail().x);
                ImDrawList* cdl = ImGui::GetWindowDrawList();
                for (const std::string& warning : c.warnings) {
                    const std::vector<std::string> wrapped = wrap_card_text(warning, wrap_w, measure_small);
                    for (const std::string& line : wrapped) {
                        const ImVec2 q = ImGui::GetCursorScreenPos();
                        const float lw = measure_small(line);
                        card_draw_text(cdl, L.ui, L.small_size, ImVec2(q.x, q.y + (row_h - small_h) * 0.5f),
                                       L.secondary, line);
                        ImGui::Dummy(ImVec2(std::max(1.0f, std::ceil(lw)), row_h));
                    }
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(2);
            ImGui::PopID();
        } else {
            sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(w.Min.x, mid(w, small_h)), L.faint, tag.c_str(),
                                    tracking(L));
            const float dx = w.Min.x + tag_w + inline_gap;
            const float avail_w = std::max(1.0f, w.Max.x - dx);
            ImGui::PushID(c.id.c_str());
            ImGui::SetCursorScreenPos(ImVec2(dx, w.Min.y));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(0.0f, 0.0f));
            if (ImGui::BeginChild("##approval.card.warnings", ImVec2(avail_w, std::max(1.0f, w.GetHeight())),
                                  ImGuiChildFlags_None,
                                  ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_HorizontalScrollbar)) {
                ImDrawList* cdl = ImGui::GetWindowDrawList();
                for (const std::string& warning : c.warnings) {
                    const ImVec2 q = ImGui::GetCursorScreenPos();
                    const float lw = measure_small(warning);
                    card_draw_text(cdl, L.ui, L.small_size, ImVec2(q.x, q.y + (w.GetHeight() - small_h) * 0.5f),
                                   L.secondary, warning);
                    ImGui::Dummy(ImVec2(std::max(1.0f, std::ceil(lw)), w.GetHeight()));
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(2);
            ImGui::PopID();
        }
    }

    // The buttons.
    if (waiting) {
        const bool enabled = c.state == ApprovalState::waiting;
        ImGui::PushID(c.id.c_str());
        if (card_button(L, dl, rr(cl.approve, o), c.rules ? kAllowOnce : kApprove, true, enabled)) cards.approve(c.id);
        if (card_button(L, dl, rr(cl.deny, o), kDeny, false, enabled)) cards.deny(c.id);
        const std::string rule = c.rule.empty() ? c.name : c.rule;
        if (!cl.session.empty() &&
            card_button(L, dl, rr(cl.session, o), approval_session_label(rule).c_str(), false, enabled))
            cards.allow_always(c.id, false);
        if (!cl.always.empty() &&
            card_button(L, dl, rr(cl.always, o), approval_always_label(rule).c_str(), false, enabled))
            cards.allow_always(c.id, true);
        const char* detail_label = approval_detail_label(c.review, !c.detail.empty());
        if (!cl.diff.empty() && card_button(L, dl, rr(cl.diff, o), detail_label, false, true, diff_open == c.id)) {
            diff_open = diff_open == c.id ? std::string() : c.id;
            if (!diff_open.empty()) ImGui::OpenPopup("##approval.diff");
        }
        ImGui::PopID();
    }
}

void ApprovalTray::Impl::draw_diff_popup(const BlueprintLook& L, const ImRect& card, float strip_top) {
    const ApprovalCard* c = cards.find(diff_open);
    ImGui::PushID(diff_open.c_str());
    if (!c || !(c->state == ApprovalState::waiting || c->state == ApprovalState::deciding)) {
        diff_open.clear();
        ImGui::PopID();
        return;
    }
    const float s = L.text_scale;
    const float lh = std::round(20.0f * s);
    const ImVec2 display = ImGui::GetMainViewport()->Size;
    const float w = std::min(display.x - 2.0f * std::round(8.0f * s), std::max(card.GetWidth(), std::round(560.0f * s)));
    const float est_w = std::max(1.0f, w - 2.0f * ImGui::GetStyle().WindowPadding.x);
    const float h = std::min(std::floor(approval_detail_height(L, *c, lh, est_w) + 3.0f * lh),
                             std::floor(display.y * 0.6f));
    ImGui::SetNextWindowPos(ImVec2(std::min(card.Min.x, display.x - w - std::round(8.0f * s)), strip_top - 4.0f),
                            ImGuiCond_Always, ImVec2(0.0f, 1.0f));
    ImGui::SetNextWindowSize(ImVec2(w, h));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, L.deep);
    ImGui::PushStyleColor(ImGuiCol_Border, L.rule);
    if (ImGui::BeginPopup("##approval.diff", ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize)) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 p = ImGui::GetCursorScreenPos();
        const std::string who = upper(c->who);
        sternbild::text_tracked(dl, L.ui, L.small_size, p, L.secondary, who.c_str(), tracking(L));
        const float wx = p.x + sternbild::text_tracked_width(L.ui, L.small_size, who.c_str(), tracking(L)) + std::round(12.0f * s);
        card_draw_text(dl, L.ui, L.ui_size, ImVec2(wx, p.y - 1.0f), L.text,
                       card_fit_text(L.ui, L.ui_size, sternbild::escape_missing_glyphs(L.ui, c->what),
                                     p.x + ImGui::GetContentRegionAvail().x - wx));
        ImGui::Dummy(ImVec2(1.0f, lh));
        if (ImGui::BeginChild("##approval.diff.text", ImVec2(0.0f, 0.0f), ImGuiChildFlags_None,
                              ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_HorizontalScrollbar)) {
            draw_approval_detail(L, *c, lh);
        }
        ImGui::EndChild();
        ImGui::EndPopup();
    } else {
        diff_open.clear();
    }
    ImGui::PopStyleColor(2);
    ImGui::PopID();
}

void ApprovalTray::Impl::draw_more_popup(const BlueprintLook& L, float strip_top) {
    const float s = L.text_scale;
    const ImVec2 display = ImGui::GetMainViewport()->Size;
    const float margin = std::round(8.0f * s);
    const float popup_w = std::max(1.0f, std::min(std::round(620.0f * s), display.x - 2.0f * margin));
    ImGui::SetNextWindowSize(ImVec2(popup_w, 0.0f));
    ImGui::SetNextWindowSizeConstraints(ImVec2(0.0f, 0.0f),
                                       ImVec2(popup_w, std::max(1.0f, strip_top - margin)));
    ImGui::PushStyleColor(ImGuiCol_PopupBg, L.deep);
    ImGui::PushStyleColor(ImGuiCol_Border, L.rule);
    if (ImGui::BeginPopup("##approval.more")) {
        const float lh = std::round(24.0f * s);
        const float sub_h = std::round(18.0f * s);
        const float gap = std::round(6.0f * s);
        const float bh = std::round(22.0f * s);
        const float small_h = card_text_extent(L.ui, L.small_size, "Ag").y;
        const float ui_h = card_text_extent(L.ui, L.ui_size, "Ag").y;
        bool waiting = false;
        for (const ApprovalCard& c : cards.cards()) {
            if (c.state != ApprovalState::waiting && c.state != ApprovalState::deciding) continue;
            waiting = true;
            ImGui::PushID(c.id.c_str());
            ImDrawList* dl = ImGui::GetWindowDrawList();
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float row_w = ImGui::GetContentRegionAvail().x;
            const float right = p.x + row_w;
            if (ImGui::IsRectVisible(p, ImVec2(right, p.y + lh))) {
                const std::string who = upper(c.who);
                const float who_w = std::min(row_w / 3.0f,
                                             sternbild::text_tracked_width(L.ui, L.small_size, who.c_str(), tracking(L)));
                dl->PushClipRect(p, ImVec2(p.x + who_w, p.y + lh), true);
                sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(p.x, std::round(p.y + (lh - small_h) * 0.5f)),
                                        L.secondary, who.c_str(), tracking(L));
                dl->PopClipRect();
                const std::string time = time_text(c.time_left);
                const float tx = right - card_text_extent(L.mono, L.mono_size, time).x;
                const float wx = p.x + who_w + gap;
                card_draw_text(dl, L.ui, L.ui_size, ImVec2(wx, p.y + (lh - ui_h) * 0.5f), L.text,
                               card_fit_text(L.ui, L.ui_size, sternbild::escape_missing_glyphs(L.ui, c.what),
                                             tx - wx - gap));
                card_draw_text(dl, L.mono, L.mono_size, ImVec2(tx, p.y + (lh - ui_h) * 0.5f), L.faint, time);
            }

            float y = p.y + lh;
            const auto summary_pos = [&] { return ImVec2(p.x, std::round(y + (sub_h - small_h) * 0.5f)); };
            const auto summary_visible = [&] { return ImGui::IsRectVisible(ImVec2(p.x, y), ImVec2(right, y + sub_h)); };
            if (c.review) {
                if (!c.diff.empty() && summary_visible()) {
                    const WidgetDiffLine& first = c.diff.front();
                    std::string line = first.key;
                    if (first.kind == WidgetDiffLine::Kind::removed) line += ": " + first.before + " -> unset";
                    else if (first.kind == WidgetDiffLine::Kind::added) line += ": " + first.after;
                    else if (!first.before.empty() || !first.after.empty())
                        line += ": " + first.before + " -> " + first.after;
                    if (c.diff.size() > 1) line += " (+" + std::to_string(c.diff.size() - 1) + ")";
                    draw_summary(dl, L.ui, L.small_size, summary_pos(), L.text, line, row_w);
                }
                if (!c.diff.empty()) y += sub_h;
            } else if (!c.body_lines.empty()) {
                for (size_t i = 0; i < c.body_lines.size(); ++i) {
                    if (summary_visible())
                        draw_summary(dl, L.ui, L.small_size, summary_pos(), i == 0 ? L.text : L.secondary,
                                     c.body_lines[i], row_w);
                    y += sub_h;
                }
            } else if (!c.loss.empty()) {
                if (summary_visible())
                    draw_summary(dl, L.ui, L.small_size, summary_pos(), L.text, c.loss, row_w);
                y += sub_h;
            }
            if (ImGui::IsRectVisible(ImVec2(p.x, y), ImVec2(right, y + bh))) {
                const float bw = std::min(std::round(84.0f * s), std::floor((row_w - 2.0f * gap) / 3.0f));
                float x = right - 3.0f * bw - 2.0f * gap;
                const bool expanded = more_detail_open == c.id;
                const char* detail_label = approval_detail_label(c.review, !c.detail.empty());
                const bool enabled = c.state == ApprovalState::waiting;
                if (*detail_label &&
                    card_button(L, dl, ImRect(ImVec2(x, y), ImVec2(x + bw, y + bh)), detail_label, false, true, expanded))
                    more_detail_open = expanded ? std::string() : c.id;
                x += bw + gap;
                if (card_button(L, dl, ImRect(ImVec2(x, y), ImVec2(x + bw, y + bh)), kApprove, true, enabled))
                    cards.approve(c.id);
                x += bw + gap;
                if (card_button(L, dl, ImRect(ImVec2(x, y), ImVec2(x + bw, y + bh)), kDeny, false, enabled))
                    cards.deny(c.id);
            }
            ImGui::SetCursorScreenPos(p);
            ImGui::Dummy(ImVec2(row_w, y + bh - p.y));
            const std::string& detail = c.review ? c.full_diff : c.detail;
            if (more_detail_open == c.id && (!detail.empty() || !c.warnings.empty())) {
                const float dlh = std::round(20.0f * s);
                const float est_w = std::max(1.0f, row_w - 2.0f * ImGui::GetStyle().WindowPadding.x);
                const float detail_h = std::min(
                    std::floor(approval_detail_height(L, c, dlh, est_w) + std::round(16.0f * s)),
                    std::floor(display.y * 0.35f));
                if (ImGui::BeginChild("##approval.more.detail", ImVec2(0.0f, detail_h), ImGuiChildFlags_Borders,
                                      ImGuiWindowFlags_HorizontalScrollbar)) {
                    draw_approval_detail(L, c, dlh);
                }
                ImGui::EndChild();
            }
            ImGui::PopID();
        }
        if (!waiting) ImGui::CloseCurrentPopup();
        ImGui::EndPopup();
    } else {
        more_detail_open.clear();
    }
    ImGui::PopStyleColor(2);
}

void ApprovalTray::draw_strip() {
    Impl& im = *impl_;
    im.drawn_waiting = 0;
    if (!im.started || im.closed || !im.presence.open() || im.cards.cards().empty()) {
        im.height.update(im.now, false, 0.0f);
        return;
    }
    const BlueprintLook L = house_blueprint_look();
    const ApprovalLayoutMetrics m = ApprovalLayoutMetrics::for_text_scale(L.text_scale);
    const WidgetMeasure measure = measure_for(L);
    const ImGuiViewport* vp = ImGui::GetMainViewport();
    ApprovalLayoutInput in = approval_layout_input(im.cards, vp->Size.x, vp->Size.y);
    const float need = layout_approval_strip(in, m, measure).height;
    const float h = im.height.update(im.now, true, need);
    in.max_height = h;
    in.fill_height = h;
    const ApprovalStripLayout lay = layout_approval_strip(in, m, measure);
    if (h < 1.0f) return;
    if (h >= need) im.drawn_waiting = (int)im.cards.waiting();

    // A viewport side bar at the bottom, after the status bar and the jobs
    // tray, so it lands above them and the work area ends above it.
    ImGui::PushStyleColor(ImGuiCol_WindowBg, L.ground);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));
    ImGui::PushStyleVar(ImGuiStyleVar_WindowMinSize, ImVec2(0.0f, 0.0f));
    const ImGuiWindowFlags flags = ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize |
                                   ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoDocking |
                                   ImGuiWindowFlags_NoBringToFrontOnFocus | ImGuiWindowFlags_NoScrollbar |
                                   ImGuiWindowFlags_NoScrollWithMouse;
    const bool open = ImGui::BeginViewportSideBar("##caliper_approvals", ImGui::GetMainViewport(), ImGuiDir_Down, h, flags);
    ImGui::PopStyleVar(3);
    ImGui::PopStyleColor();
    if (open) {
        ImDrawList* dl = ImGui::GetWindowDrawList();
        const ImVec2 o = ImGui::GetWindowPos();
        const ImVec2 size = ImGui::GetWindowSize();
        dl->PushClipRect(o, ImVec2(o.x + size.x, o.y + size.y), false);
        sternbild::rule_h(dl, o.x, o.x + size.x, o.y);   // the rule above, as the tray's

        // The label, and the count when several wait.
        if (!lay.label.empty()) {
            const ImRect l = rr(lay.label, o);
            const float small_h = card_text_extent(L.ui, L.small_size, "Ag").y;
            sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(l.Min.x, std::round(l.Min.y + (l.GetHeight() - small_h) * 0.5f)),
                                    L.secondary, kLabel, tracking(L));
            if (!lay.count.empty()) {
                const ImRect c = rr(lay.count, o);
                const float mono_h = card_text_extent(L.mono, L.mono_size, "Ag").y;
                card_draw_text(dl, L.mono, L.mono_size, ImVec2(c.Min.x, c.Min.y + (c.GetHeight() - mono_h) * 0.5f), L.text,
                               std::to_string(im.cards.waiting()));
            }
        }
        const std::vector<ApprovalCard>& cards = im.cards.cards();
        ImRect diff_card;
        for (size_t i = 0; i < lay.cards.size() && i < cards.size(); ++i) {
            im.draw_card(L, dl, o, cards[i], lay.cards[i]);
            if (cards[i].id == im.diff_open) diff_card = rr(lay.cards[i].card, o);
        }
        if (!lay.more.empty()) {
            const std::string more = "+" + std::to_string(lay.hidden);
            if (card_button(L, dl, rr(lay.more, o), more.c_str(), false, true)) ImGui::OpenPopup("##approval.more");
            const ImRect b = rr(lay.more, o);
            ImGui::SetNextWindowPos(ImVec2(b.Max.x, o.y - 4.0f), ImGuiCond_Always, ImVec2(1.0f, 1.0f));
            im.draw_more_popup(L, o.y - 4.0f);
        }
        if (!im.diff_open.empty()) {
            if (diff_card.GetWidth() <= 0.0f) diff_card = ImRect(o, ImVec2(o.x + m.max_card, o.y));
            im.draw_diff_popup(L, diff_card, o.y);
        }
        dl->PopClipRect();
    }
    ImGui::End();
}

int ApprovalTray::shown_waiting() const { return impl_->drawn_waiting; }

void ApprovalTray::point_to(const std::string& approval_id) {
    impl_->pointed = approval_id;
    impl_->pointed_until = impl_->now + 2.0;
}

void ApprovalTray::mark_panel(const std::string& panel_id, const std::string& title, float x, float y, float w,
                              float h, float strip) {
    Impl& im = *impl_;
    if (!im.started || im.closed) return;
    const ApprovalCard* c = im.cards.card_for_panel(panel_id);
    if (!c || w < 1.0f || h < 1.0f) return;
    const BlueprintLook L = house_blueprint_look();
    const float s = L.text_scale;
    // A REVIEW tag in bronze after the panel's title, where a preview's tag
    // goes, with the time left, on the strip's plate over the info string,
    // and a bronze rule under the strip, as a preview's; a tab, whose tab
    // carries its title, has the tag framed in its top right corner. Drawn
    // in the panel's own window, which the page's overlay is called in.
    const bool tab = strip < 1.0f;
    const float band = tab ? std::min(h, std::round(L.ui_size + 9.0f * s)) : strip;
    ImDrawList* dl = ImGui::GetWindowDrawList();
    const std::string tag = "REVIEW";
    const std::string left = time_text(c->time_left);
    const float tw = sternbild::text_tracked_width(L.ui, L.small_size, tag.c_str(), tracking(L));
    const float lw = left.empty() ? 0.0f : card_text_extent(L.mono, L.mono_size, left).x + std::round(8.0f * s);
    const float pad = std::round(8.0f * s);
    const float mark_w = tw + lw + 2.0f * pad;
    float x0 = x + w - std::min(w, mark_w);
    if (!tab) {
        // Right after the title as the runtime fits it, unless the title
        // leaves no room.
        const float title_w = std::min(card_text_extent(L.ui, L.ui_size, title).x, std::max(0.0f, w - 2.0f * pad));
        x0 = std::min(x0, std::max(x, x + pad + title_w + std::round(4.0f * s)));
    }
    const ImVec2 b0(std::round(x0), y), b1(x + w, y + band - (tab ? 0.0f : 1.0f));
    dl->AddRectFilled(b0, b1, L.plate);
    const float small_h = card_text_extent(L.ui, L.small_size, "Ag").y;
    const float mono_h = card_text_extent(L.mono, L.mono_size, "Ag").y;
    sternbild::text_tracked(dl, L.ui, L.small_size, ImVec2(b0.x + pad, std::round(y + (band - small_h) * 0.5f)), L.accent,
                            tag.c_str(), tracking(L));
    if (!left.empty())
        card_draw_text(dl, L.mono, L.mono_size, ImVec2(b0.x + pad + tw + std::round(8.0f * s), y + (band - mono_h) * 0.5f),
                       L.faint, left);
    if (!tab) dl->AddRectFilled(ImVec2(x, y + band - 1.0f), ImVec2(x + w, y + band), L.accent);
    else dl->AddRect(b0, b1, L.accent, 0.0f, 0, 1.0f);
}

#else  // !CALIPER_WITH_BUILDER

// Without the builder there are no approvals to show.
struct ApprovalTray::Impl {};

ApprovalTray::ApprovalTray() : impl_(std::make_unique<Impl>()) {}
ApprovalTray::~ApprovalTray() = default;
void ApprovalTray::start(Hooks) {}
void ApprovalTray::frame(caliper_builder::Session*, bool, double) {}
void ApprovalTray::draw_strip() {}
void ApprovalTray::mark_panel(const std::string&, const std::string&, float, float, float, float, float) {}
void ApprovalTray::point_to(const std::string&) {}
void ApprovalTray::close() {}
int ApprovalTray::shown_waiting() const { return 0; }

#endif

}  // namespace caliper_host
