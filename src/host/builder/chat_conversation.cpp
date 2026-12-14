// chat_conversation.cpp: the side chat's conversation as data
// (chat_conversation.h): the JSON forms of chat.get and its pages.
#include "builder/chat_conversation.h"

#include <algorithm>
#include <utility>

namespace caliper_host {

using nlohmann::json;
namespace acp = caliper_builder::acp;

namespace {

constexpr ChatItem::Kind kKinds[] = {ChatItem::Kind::person,     ChatItem::Kind::agent,    ChatItem::Kind::thought,
                                     ChatItem::Kind::tool,       ChatItem::Kind::plan,     ChatItem::Kind::permission,
                                     ChatItem::Kind::approval,   ChatItem::Kind::stop,     ChatItem::Kind::notice,
                                     ChatItem::Kind::applied};

const char* diff_kind_name(WidgetDiffLine::Kind kind) {
    switch (kind) {
        case WidgetDiffLine::Kind::changed: return "changed";
        case WidgetDiffLine::Kind::added: return "added";
        case WidgetDiffLine::Kind::removed: return "removed";
    }
    return "changed";
}

bool fail(std::string* why, std::string reason) {
    if (why) *why = std::move(reason);
    return false;
}

// Readers of one optional field: absent leaves the value as it is; a value of
// another type is refused.
bool read_string(const json& j, const char* key, std::string* out, std::string* why) {
    const auto it = j.find(key);
    if (it == j.end()) return true;
    if (!it->is_string()) return fail(why, std::string(key) + " is not a string");
    *out = it->get<std::string>();
    return true;
}

bool read_strings(const json& j, const char* key, std::vector<std::string>* out, std::string* why) {
    const auto it = j.find(key);
    if (it == j.end()) return true;
    if (!it->is_array()) return fail(why, std::string(key) + " is not a list");
    out->clear();
    for (const json& v : *it) {
        if (!v.is_string()) return fail(why, std::string(key) + " holds a value that is not a string");
        out->push_back(v.get<std::string>());
    }
    return true;
}

bool read_count(const json& j, const char* key, std::uint64_t* out, std::string* why) {
    const auto it = j.find(key);
    if (it == j.end()) return fail(why, std::string(key) + " is missing");
    if (!it->is_number_unsigned() && !(it->is_number_integer() && it->get<std::int64_t>() >= 0))
        return fail(why, std::string(key) + " is not a count");
    *out = it->get<std::uint64_t>();
    return true;
}

// Each object of a list field, with the reader of one object.
template <typename T, typename Read>
bool read_objects(const json& j, const char* key, std::vector<T>* out, std::string* why, Read read) {
    const auto it = j.find(key);
    if (it == j.end()) return true;
    if (!it->is_array()) return fail(why, std::string(key) + " is not a list");
    out->clear();
    for (const json& v : *it) {
        if (!v.is_object()) return fail(why, std::string(key) + " holds a value that is not an object");
        T one;
        if (!read(v, &one)) return fail(why, std::string(key) + " holds an object of the wrong form");
        out->push_back(std::move(one));
    }
    return true;
}

void put_string(json& j, const char* key, const std::string& value) {
    if (!value.empty()) j[key] = value;
}

void put_strings(json& j, const char* key, const std::vector<std::string>& value) {
    if (!value.empty()) j[key] = value;
}

}  // namespace

const char* chat_state_name(ChatState state) {
    switch (state) {
        case ChatState::no_agent: return "no_agent";
        case ChatState::idle: return "idle";
        case ChatState::starting: return "starting";
        case ChatState::ready: return "ready";
        case ChatState::running: return "running";
        case ChatState::cancelling: return "cancelling";
        case ChatState::needs_login: return "needs_login";
        case ChatState::exited: return "exited";
        case ChatState::failed: return "failed";
    }
    return "?";
}

bool chat_state_from_name(const std::string& name, ChatState* out) {
    if (name == "none") {
        *out = ChatState::idle;
        return true;
    }
    for (ChatState s : {ChatState::no_agent, ChatState::idle, ChatState::starting, ChatState::ready, ChatState::running,
                        ChatState::cancelling, ChatState::needs_login, ChatState::exited, ChatState::failed})
        if (name == chat_state_name(s)) {
            *out = s;
            return true;
        }
    return false;
}

const char* chat_item_kind_name(ChatItem::Kind kind) {
    switch (kind) {
        case ChatItem::Kind::person: return "person";
        case ChatItem::Kind::agent: return "agent";
        case ChatItem::Kind::thought: return "thought";
        case ChatItem::Kind::tool: return "tool";
        case ChatItem::Kind::plan: return "plan";
        case ChatItem::Kind::permission: return "permission";
        case ChatItem::Kind::approval: return "approval";
        case ChatItem::Kind::stop: return "stop";
        case ChatItem::Kind::notice: return "notice";
        case ChatItem::Kind::applied: return "applied";
    }
    return "agent";
}

bool chat_item_kind_from_name(const std::string& name, ChatItem::Kind* out) {
    for (ChatItem::Kind k : kKinds)
        if (name == chat_item_kind_name(k)) {
            *out = k;
            return true;
        }
    return false;
}

json chat_item_to_json(const ChatItem& item) {
    json j = {{"serial", item.serial}, {"stamp", item.stamp}, {"turn", item.turn}, {"kind", chat_item_kind_name(item.kind)}};
    put_string(j, "text", item.text);
    put_string(j, "status", item.kind == ChatItem::Kind::tool ? item.tool.status : item.answer);
    put_strings(j, "chips", item.chips);
    put_string(j, "detail", item.detail);
    put_strings(j, "lines", item.lines);
    put_string(j, "command", item.command);
    put_string(j, "title", item.tool.title);
    put_string(j, "call", item.tool.id);
    put_string(j, "diff", item.diff);
    put_string(j, "diff_path", item.diff_path);
    if (!item.compact.empty()) {
        json lines = json::array();
        for (const WidgetDiffLine& l : item.compact)
            lines.push_back({{"kind", diff_kind_name(l.kind)}, {"key", l.key}, {"before", l.before}, {"after", l.after}});
        j["compact"] = std::move(lines);
    }
    if (!item.plan.empty()) {
        json entries = json::array();
        for (const acp::PlanEntry& e : item.plan)
            entries.push_back({{"content", e.content}, {"priority", e.priority}, {"status", e.status}});
        j["plan"] = std::move(entries);
    }
    if (!item.options.empty()) {
        json options = json::array();
        for (const acp::PermissionOption& o : item.options)
            options.push_back({{"id", o.id}, {"name", o.name}, {"kind", o.kind}});
        j["options"] = std::move(options);
    }
    put_string(j, "approval", item.approval);
    return j;
}

bool chat_item_from_json(const json& j, ChatItem* out, std::string* why) {
    if (!j.is_object()) return fail(why, "an item is not an object");
    ChatItem it;
    std::uint64_t turn = 0;
    if (!read_count(j, "serial", &it.serial, why) || !read_count(j, "stamp", &it.stamp, why) ||
        !read_count(j, "turn", &turn, why))
        return false;
    it.turn = static_cast<int>(turn);
    std::string kind;
    if (!read_string(j, "kind", &kind, why)) return false;
    if (!chat_item_kind_from_name(kind, &it.kind)) return fail(why, "an item has no known kind");
    std::string status;
    if (!read_string(j, "text", &it.text, why) || !read_string(j, "status", &status, why) ||
        !read_strings(j, "chips", &it.chips, why) || !read_string(j, "detail", &it.detail, why) ||
        !read_strings(j, "lines", &it.lines, why) || !read_string(j, "command", &it.command, why) ||
        !read_string(j, "title", &it.tool.title, why) || !read_string(j, "call", &it.tool.id, why) ||
        !read_string(j, "diff", &it.diff, why) || !read_string(j, "diff_path", &it.diff_path, why) ||
        !read_string(j, "approval", &it.approval, why))
        return false;
    if (it.kind == ChatItem::Kind::tool) it.tool.status = status;
    else it.answer = status;
    const bool parts =
        read_objects<WidgetDiffLine>(j, "compact", &it.compact, why,
                                     [](const json& v, WidgetDiffLine* l) {
                                         const std::string k = v.value("kind", std::string());
                                         if (k == "changed") l->kind = WidgetDiffLine::Kind::changed;
                                         else if (k == "added") l->kind = WidgetDiffLine::Kind::added;
                                         else if (k == "removed") l->kind = WidgetDiffLine::Kind::removed;
                                         else return false;
                                         return read_string(v, "key", &l->key, nullptr) &&
                                                read_string(v, "before", &l->before, nullptr) &&
                                                read_string(v, "after", &l->after, nullptr);
                                     }) &&
        read_objects<acp::PlanEntry>(j, "plan", &it.plan, why,
                                     [](const json& v, acp::PlanEntry* e) {
                                         return read_string(v, "content", &e->content, nullptr) &&
                                                read_string(v, "priority", &e->priority, nullptr) &&
                                                read_string(v, "status", &e->status, nullptr);
                                     }) &&
        read_objects<acp::PermissionOption>(j, "options", &it.options, why,
                                            [](const json& v, acp::PermissionOption* o) {
                                                return read_string(v, "id", &o->id, nullptr) &&
                                                       read_string(v, "name", &o->name, nullptr) &&
                                                       read_string(v, "kind", &o->kind, nullptr);
                                            });
    if (!parts) return false;
    *out = std::move(it);
    return true;
}

json chat_header_to_json(const ChatHeader& h) {
    return {{"state", h.state}, {"agent", h.agent}, {"version", h.version}, {"agent_mode", h.agent_mode},
            {"tag", h.tag},     {"stalled", h.stalled}, {"note", h.note}, {"caliper_mode", h.caliper_mode}};
}

bool chat_header_from_json(const json& j, ChatHeader* out, std::string* why) {
    if (!j.is_object()) return fail(why, "the header is not an object");
    ChatHeader h;
    if (!read_string(j, "state", &h.state, why) || !read_string(j, "agent", &h.agent, why) ||
        !read_string(j, "version", &h.version, why) || !read_string(j, "agent_mode", &h.agent_mode, why) ||
        !read_string(j, "tag", &h.tag, why) || !read_string(j, "note", &h.note, why) ||
        !read_string(j, "caliper_mode", &h.caliper_mode, why))
        return false;
    if (const auto it = j.find("stalled"); it != j.end()) {
        if (!it->is_boolean()) return fail(why, "stalled is not a boolean");
        h.stalled = it->get<bool>();
    }
    *out = std::move(h);
    return true;
}

json chat_snapshot_to_json(const ChatSnapshot& s) {
    json items = json::array();
    for (const ChatItem& it : s.items) items.push_back(chat_item_to_json(it));
    return {{"header", chat_header_to_json(s.header)},
            {"stamp", s.stamp},
            {"trim_stamp", s.trim_stamp},
            {"items", std::move(items)}};
}

bool chat_snapshot_from_json(const json& j, ChatSnapshot* out, std::string* why) {
    if (!j.is_object()) return fail(why, "the conversation is not an object");
    ChatSnapshot s;
    const auto header = j.find("header");
    if (header == j.end()) return fail(why, "header is missing");
    if (!chat_header_from_json(*header, &s.header, why) || !read_count(j, "stamp", &s.stamp, why) ||
        !read_count(j, "trim_stamp", &s.trim_stamp, why))
        return false;
    const auto items = j.find("items");
    if (items == j.end() || !items->is_array()) return fail(why, "items is not a list");
    for (const json& v : *items) {
        ChatItem it;
        if (!chat_item_from_json(v, &it, why)) return false;
        s.items.push_back(std::move(it));
    }
    *out = std::move(s);
    return true;
}

json chat_page(const ChatHeader& header, const std::vector<ChatItem>& items, std::uint64_t stamp,
               std::uint64_t trimmed, std::uint64_t since, std::size_t max_bytes) {
    // A since newer than the conversation comes from another conversation,
    // such as one before a new chat counted from 0 again.
    const bool reset = since < trimmed || since > stamp;
    if (reset) since = 0;
    std::vector<const ChatItem*> changed;
    for (const ChatItem& it : items)
        if (it.stamp > since) changed.push_back(&it);
    std::sort(changed.begin(), changed.end(), [](const ChatItem* a, const ChatItem* b) { return a->stamp < b->stamp; });
    json out = json::array();
    bool more = false;
    std::size_t bytes = 0;
    for (const ChatItem* it : changed) {
        json one = chat_item_to_json(*it);
        bytes += one.dump(-1, ' ', false, json::error_handler_t::replace).size() + 1;
        if (!out.empty() && bytes > max_bytes) {
            more = true;
            break;
        }
        out.push_back(std::move(one));
    }
    return {{"header", chat_header_to_json(header)},
            {"stamp", stamp},
            {"trim_stamp", trimmed},
            {"items", std::move(out)},
            {"more", more},
            {"reset", reset}};
}

}  // namespace caliper_host
