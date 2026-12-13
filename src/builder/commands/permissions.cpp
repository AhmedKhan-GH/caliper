#include <caliper_builder/commands/command_table.h>
#include <caliper_builder/commands/permissions.h>

#include "../../caliper_codes.gen.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <system_error>
#include <unordered_set>

#ifdef _WIN32
#include <process.h>
#endif
#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace caliper_builder {

namespace {

using nlohmann::json;
namespace fs = std::filesystem;

#ifndef _WIN32
void stamp_of(const struct stat& st, AgentPermissionsStamp& out) {
    out.exists = true;
    out.size = static_cast<long long>(st.st_size);
    out.dev = static_cast<unsigned long long>(st.st_dev);
    out.ino = static_cast<unsigned long long>(st.st_ino);
    out.mode = static_cast<unsigned long>(st.st_mode & 07777);
    out.uid = static_cast<long long>(st.st_uid);
#ifdef __APPLE__
    out.mtime_ns = static_cast<long long>(st.st_mtimespec.tv_sec) * 1000000000LL + st.st_mtimespec.tv_nsec;
#else
    out.mtime_ns = static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
#endif
}
#endif

constexpr std::size_t kMaxFileBytes = std::size_t(1) << 20;  // far more than any person's rules
constexpr std::size_t kMaxRules = 4096;

// The commands whose rule names one target: the parameter or the action of
// the argument `name` (design/instruments.md, Run Effect Class), or the
// intervention point of the argument `point` (design/gpu-programs.md,
// Intervention Effect).
bool rule_takes_target(std::string_view command) {
    return command == "run.set_param" || command == "run.action" || command == "intervene.set" ||
           command == "intervene.clear";
}

// The argument that names the target of such a command.
const char* target_arg(std::string_view command) {
    return command.rfind("intervene.", 0) == 0 ? "point" : "name";
}

// A parameter's or an action's name, as caliper.param and caliper.action
// allow: 1 to 63 bytes of UTF-8 without control characters; an intervention
// point: 1 to 255 bytes (CALIPER_NET_POINT_MAX) without control characters.
bool valid_target_name(std::string_view command, std::string_view name) {
    const std::size_t max = command.rfind("intervene.", 0) == 0 ? 255 : 63;
    if (name.empty() || name.size() > max) return false;
    for (const char ch : name) {
        const auto b = static_cast<unsigned char>(ch);
        if (b < 0x20 || b == 0x7f) return false;
    }
    return true;
}

// The commands whose card is bound to the content it shows: no card of
// theirs offers a rule (Session::approval_offers_rules()), and a rule for one
// is an error of the file.
bool never_a_rule(std::string_view command) {
    static constexpr std::string_view kNever[] = {"instrument.copy", "instrument.rename", "instrument.remove",
                                                  "instrument.save", "blueprint.new",     "blueprint.open",
                                                  "instrument.open"};
    return std::find(std::begin(kNever), std::end(kNever), command) != std::end(kNever);
}

}  // namespace

bool rule_runs_code(std::string_view command) {
    static constexpr std::string_view kCode[] = {"loader.run", "loader.create", "loader.update", "run.start",
                                                 "run.fork"};
    return std::find(std::begin(kCode), std::end(kCode), command) != std::end(kCode);
}

const char* agent_mode_name(AgentMode mode) {
    switch (mode) {
        case AgentMode::ask: return "ask";
        case AgentMode::accept_edits: return "accept_edits";
        case AgentMode::read_only: return "read_only";
        case AgentMode::allow_all: return "allow_all";
    }
    return "ask";
}

std::optional<AgentMode> agent_mode_from_name(std::string_view name) {
    for (AgentMode m : {AgentMode::ask, AgentMode::accept_edits, AgentMode::read_only, AgentMode::allow_all})
        if (name == agent_mode_name(m)) return m;
    return std::nullopt;
}

const char* agent_mode_label(AgentMode mode) {
    switch (mode) {
        case AgentMode::ask: return "Ask";
        case AgentMode::accept_edits: return "Accept edits";
        case AgentMode::read_only: return "Read only";
        case AgentMode::allow_all: return "Allow all";
    }
    return "Ask";
}

AgentMode next_agent_mode(AgentMode mode) {
    switch (mode) {
        case AgentMode::ask: return AgentMode::accept_edits;
        case AgentMode::accept_edits: return AgentMode::read_only;
        case AgentMode::read_only:
        case AgentMode::allow_all: return AgentMode::ask;
    }
    return AgentMode::ask;
}

AgentPrincipal agent_principal(const CommandInvocation& inv) {
    if (inv.origin == CommandOrigin::mcp) return AgentPrincipal::mcp;
    if (inv.origin == CommandOrigin::agent && inv.client == "chat") return AgentPrincipal::chat;
    return AgentPrincipal::none;
}

bool invocation_changes(const CommandDescriptor& d, const CommandInvocation& inv) {
    switch (d.effect) {
        case CommandEffect::read: return false;
        case CommandEffect::edit: {
            const auto dry = inv.args.is_object() ? inv.args.find("dry_run") : inv.args.end();
            const bool dry_run = inv.args.is_object() && dry != inv.args.end() && dry->is_boolean() && dry->get<bool>();
            return !dry_run && inv.preview.empty();
        }
        case CommandEffect::change:
        case CommandEffect::run:
        case CommandEffect::unset: return true;
    }
    return true;
}

PermissionVerdict decide_agent_permission(const CommandDescriptor& d, const CommandInvocation& inv,
                                          ApprovalDecision base, const PermissionContext& c) {
    PermissionVerdict v;
    v.decision = base;
    if (agent_principal(inv) == AgentPrincipal::none) return v;
    // Read only beats every rule and Allow all.
    if (c.mode == AgentMode::read_only && invocation_changes(d, inv)) {
        v.decision = ApprovalDecision::deny;
        v.message = "Caliper is in Read only mode for this agent, so " + inv.name +
                    " was not run. Reads, dry runs and edits of a preview still work; the person can change the "
                    "mode in Caliper.";
        return v;
    }
    // Only what would ask can run without a card, and never what is bound
    // to the content its card shows.
    if (base != ApprovalDecision::ask || c.bound) return v;
    if (c.mode == AgentMode::allow_all) {
        v.decision = ApprovalDecision::allow;
        v.allowed_by = "allow_all";
        return v;
    }
    if (c.mode == AgentMode::accept_edits && d.effect == CommandEffect::edit) {
        v.decision = ApprovalDecision::allow;
        v.allowed_by = "accept_edits";
        return v;
    }
    if (!c.python && (c.session_rule || c.saved_rule)) {
        v.decision = ApprovalDecision::allow;
        v.allowed_by = c.session_rule ? "session_rule" : "saved_rule";
    }
    return v;
}

bool valid_rule_agent(std::string_view agent) {
    if (agent.empty() || agent.size() > 64) return false;
    for (const char ch : agent)
        if (!((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_' || ch == '-')) return false;
    return true;
}

std::string permission_rule_key(const CommandInvocation& invocation) {
    if (!rule_takes_target(invocation.name)) return invocation.name;
    // A request without a valid target gets a key that no rule can hold,
    // since a rule's target is never empty: intervene.clear with all true
    // always asks.
    const auto it =
        invocation.args.is_object() ? invocation.args.find(target_arg(invocation.name)) : invocation.args.end();
    if (it == invocation.args.end() || !it->is_string() ||
        !valid_target_name(invocation.name, it->get_ref<const std::string&>()))
        return invocation.name + ":";
    return invocation.name + ":" + it->get<std::string>();
}

bool rule_command_allowed(std::string_view command) {
    const std::size_t colon = command.find(':');
    const std::string_view name = command.substr(0, colon);
    if (colon != std::string_view::npos && (!rule_takes_target(name) || !valid_target_name(name, command.substr(colon + 1))))
        return false;
    if (never_a_rule(name) || rule_runs_code(name)) return false;
    const CommandDescriptor* d = find_command_descriptor(name);
    return d && d->agents && d->effect != CommandEffect::read;
}

AgentPermissionsRead read_agent_permissions(const std::string& path) {
#ifndef _WIN32
    return read_agent_permissions(path, static_cast<long>(::geteuid()));
#else
    return read_agent_permissions(path, -1);
#endif
}

AgentPermissionsRead read_agent_permissions(const std::string& path, long owner) {
    (void)owner;
    AgentPermissionsRead out;
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    auto give_up = [&](std::string why) {
        out.file = {};
        out.problems.push_back(std::move(why));
        out.errors = out.listed = 1;
        return out;
    };
    // An error: counted always, and its sentence kept for the first
    // kMaxRules, so that a file of many bad entries keeps the list short.
    auto fault = [&](std::string why) {
        ++out.errors;
        if (out.problems.size() < kMaxRules) out.problems.push_back(std::move(why));
    };
    // A key of the file in a sentence: only one that is a valid agent id,
    // which bounds its length and its characters.
    auto shown = [](const std::string& key) {
        return valid_rule_agent(key) ? key : std::string("a field with an unusual name");
    };
    auto unreadable = [&]() {
        out.readable = false;
        return give_up("The agent permissions file cannot be read, so it grants nothing.");
    };
    const bool exists = fs::exists(p, ec);
    if (ec) return unreadable();
    if (!exists) return out;
#ifndef _WIN32
    struct stat st {};
    if (::stat(p.c_str(), &st) != 0) return unreadable();
    if (st.st_mode & (S_IWGRP | S_IWOTH))
        return give_up("The agent permissions file may be written by others, so it grants nothing.");
    if (static_cast<long>(st.st_uid) != owner)
        return give_up("The agent permissions file belongs to another user, so it grants nothing.");
#endif
    const auto size = fs::file_size(p, ec);
    if (ec) return unreadable();
    if (size > kMaxFileBytes) return give_up("The agent permissions file is too large, so it grants nothing.");
    std::ifstream f(p, std::ios::binary);
    if (!f) return unreadable();
    std::stringstream ss;
    ss << f.rdbuf();
    // A plain parse, with no callback and no ordered_json: it stays linear in
    // the size of the file, which matters because the session reads the file
    // under its permission lock, also from the frame thread. Object keys thus
    // come sorted, and the errors of object keys in that order.
    const json j = json::parse(ss.str(), nullptr, false);
    if (j.is_discarded() || !j.is_object()) return give_up("The agent permissions file is not a JSON object, so it grants nothing.");
    const auto version = j.find("version");
    if (version == j.end() || !version->is_number_integer() || version->get<long long>() != 1)
        return give_up("The agent permissions file is not version 1, so it grants nothing.");
    auto read_modes = [&](const json& modes) {
        if (!modes.is_object()) {
            fault("Ignored modes, which is not an object.");
            return;
        }
        for (const auto& item : modes.items()) {
            const std::string& key = item.key();
            const bool known = key == "chat" || key == "mcp";
            const auto mode =
                item.value().is_string() ? agent_mode_from_name(item.value().get<std::string>()) : std::nullopt;
            if (!known) {
                fault("Ignored the mode of " + shown(key) + ", which is neither chat nor mcp.");
            } else if (!mode) {
                fault("Ignored the mode of " + key + ", which is not ask, accept_edits, read_only or allow_all.");
            } else {
                (key == "chat" ? out.file.chat : out.file.mcp) = *mode;
            }
        }
    };
    auto read_rules = [&](const json& rules) {
        if (!rules.is_array()) {
            fault("Ignored rules, which is not a list.");
        } else {
            std::size_t index = 0;
            for (const auto& r : rules) {
                const std::string where = "rules[" + std::to_string(index++) + "]";
                if (out.file.rules.size() >= kMaxRules) {
                    fault("Ignored the rules after " + std::to_string(kMaxRules) + ".");
                    break;
                }
                if (!r.is_object() || r.size() != 2 || !r.contains("agent") || !r.contains("command") ||
                    !r["agent"].is_string() || !r["command"].is_string()) {
                    fault("Ignored " + where + ", which is not {\"agent\", \"command\"}.");
                    continue;
                }
                AgentRule rule{r["agent"].get<std::string>(), r["command"].get<std::string>()};
                if (!valid_rule_agent(rule.agent)) {
                    fault("Ignored " + where + ", whose agent is not an agent id.");
                    continue;
                }
                // A rule for a command that can run Python code stays in the
                // file, so that a save keeps it, and never applies.
                if (rule_runs_code(rule.command)) {
                    if (std::find(out.file.rules.begin(), out.file.rules.end(), rule) == out.file.rules.end())
                        out.file.rules.push_back(std::move(rule));
                    continue;
                }
                if (!rule_command_allowed(rule.command)) {
                    fault("Ignored " + where + ", whose command is not one an agent may be allowed.");
                    continue;
                }
                if (rule_takes_target(rule.command)) {
                    fault("Ignored " + where + ", which names no target: a rule of " + rule.command +
                                           " allows one parameter, one action or one point, as in " + rule.command +
                                           ":<name>.");
                    continue;
                }
                if (std::find(out.file.rules.begin(), out.file.rules.end(), rule) == out.file.rules.end())
                    out.file.rules.push_back(std::move(rule));
            }
        }
    };
    for (const auto& item : j.items()) {
        const std::string& key = item.key();
        if (key == "version") continue;
        if (key == "modes") {
            read_modes(item.value());
        } else if (key == "rules") {
            read_rules(item.value());
        } else {
            fault(valid_rule_agent(key) ? "Ignored the unknown field " + key + "."
                                        : std::string("Ignored a field with an unusual name."));
        }
    }
    // A file with an error grants nothing: a mode looser than Ask reads as
    // Ask, and no rule of it applies. Read only stays, because it only
    // restricts. The sentences for what the errors stopped come last.
    out.listed = out.problems.size();
    if (out.errors > 0) {
        for (AgentMode* m : {&out.file.chat, &out.file.mcp}) {
            if (*m != AgentMode::allow_all && *m != AgentMode::accept_edits) continue;
            out.problems.push_back(std::string("Ignored ") + agent_mode_label(*m) + " of " +
                                   (m == &out.file.chat ? "chat" : "mcp") +
                                   ", which applies only from a file without errors.");
            *m = AgentMode::ask;
        }
        if (const std::size_t n = out.file.rules.size(); n > 0) {
            out.problems.push_back("Ignored the other " + std::to_string(n) +
                                   (n == 1 ? " rule, which applies" : " rules, which apply") +
                                   " only from a file without errors.");
            out.file.rules.clear();
        }
    }
    return out;
}

AgentPermissionsStamp agent_permissions_stamp(const std::string& path) {
    AgentPermissionsStamp out;
#ifndef _WIN32
    struct stat st {};
    if (::stat(fs::u8path(path).c_str(), &st) != 0) return out;
    stamp_of(st, out);
#else
    std::error_code ec;
    const fs::path p = fs::u8path(path);
    out.exists = fs::exists(p, ec);
    if (out.exists) {
        out.size = static_cast<long long>(fs::file_size(p, ec));
        out.mtime_ns = static_cast<long long>(fs::last_write_time(p, ec).time_since_epoch().count());
    }
#endif
    return out;
}

std::string agent_permissions_text(const AgentPermissionsFile& file) {
    json rules = json::array();
    for (const auto& r : file.rules) rules.push_back({{"agent", r.agent}, {"command", r.command}});
    const json j = {{"version", 1},
                    {"modes", {{"chat", agent_mode_name(file.chat)}, {"mcp", agent_mode_name(file.mcp)}}},
                    {"rules", rules}};
    return j.dump(2, ' ', false, json::error_handler_t::replace) + "\n";
}

AgentPermissionsChange agent_permissions_change(const AgentPermissionsFile& before, const AgentPermissionsFile& after) {
    AgentPermissionsChange out;
    if (before.chat != after.chat) out.modes.push_back({AgentPrincipal::chat, before.chat, after.chat});
    if (before.mcp != after.mcp) out.modes.push_back({AgentPrincipal::mcp, before.mcp, after.mcp});
    // An agent id holds no newline (valid_rule_agent()), so the pair is one key.
    auto missing = [](const std::vector<AgentRule>& from, const std::vector<AgentRule>& in) {
        std::unordered_set<std::string> held;
        for (const AgentRule& r : in) held.insert(r.agent + '\n' + r.command);
        std::vector<AgentRule> out;
        for (const AgentRule& r : from)
            if (!held.count(r.agent + '\n' + r.command)) out.push_back(r);
        return out;
    };
    out.added = missing(after.rules, before.rules);
    out.removed = missing(before.rules, after.rules);
    return out;
}

Error write_agent_permissions(const std::string& path, const AgentPermissionsFile& file,
                              AgentPermissionsStamp* written) {
    const std::string text = agent_permissions_text(file);
    const fs::path p = fs::u8path(path);
    std::error_code ec;
    if (!p.parent_path().empty()) fs::create_directories(p.parent_path(), ec);
    // A temporary name of this process, so that two apps never share one.
    static std::atomic<unsigned> counter{0};
#ifndef _WIN32
    const long pid = static_cast<long>(::getpid());
#else
    const long pid = static_cast<long>(_getpid());
#endif
    fs::path tmp = p;
    tmp += ".tmp-" + std::to_string(pid) + "-" + std::to_string(counter++);
    auto failed = [&](const std::string& why) {
        fs::remove(tmp, ec);
        return Error(caliper_codes::kPermissionsWriteFailed, "The agent permissions could not be saved: " + why, path);
    };
#ifndef _WIN32
    const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_TRUNC, 0600);
    if (fd < 0) return failed("the temporary file cannot be made");
    std::size_t done = 0;
    while (done < text.size()) {
        const ssize_t n = ::write(fd, text.data() + done, text.size() - done);
        if (n <= 0) {
            ::close(fd);
            return failed("the temporary file cannot be written");
        }
        done += static_cast<std::size_t>(n);
    }
    ::fchmod(fd, 0600);
    // The rename keeps the file's identity, size and modification time.
    AgentPermissionsStamp stamp;
    if (struct stat st {}; ::fstat(fd, &st) == 0) stamp_of(st, stamp);
    if (::close(fd) != 0) return failed("the temporary file cannot be closed");
#else
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f << text;
        if (!f) return failed("the temporary file cannot be written");
    }
#endif
    fs::rename(tmp, p, ec);
    if (ec) return failed(ec.message());
#ifndef _WIN32
    if (written) *written = stamp;
#else
    if (written) *written = agent_permissions_stamp(path);
#endif
    return {};
}

AgentPermissionsLock::AgentPermissionsLock(const std::string& path) {
#ifndef _WIN32
    const std::string lock = path + ".lock";
    std::error_code ec;
    const fs::path parent = fs::u8path(path).parent_path();
    if (!parent.empty()) fs::create_directories(parent, ec);
    fd_ = ::open(lock.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) {
        error_ = Error(caliper_codes::kPermissionsLockFailed, "The agent permissions could not be saved: their lock file cannot be opened.",
                       lock);
        return;
    }
    if (::flock(fd_, LOCK_EX) != 0) {
        ::close(fd_);
        fd_ = -1;
        error_ = Error(caliper_codes::kPermissionsLockFailed, "The agent permissions could not be saved: their lock cannot be taken.",
                       lock);
    }
#else
    (void)path;
#endif
}

AgentPermissionsLock::~AgentPermissionsLock() {
#ifndef _WIN32
    if (fd_ >= 0) {
        ::flock(fd_, LOCK_UN);
        ::close(fd_);
    }
#endif
}

}  // namespace caliper_builder
