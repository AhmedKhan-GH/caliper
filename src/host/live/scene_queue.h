// scene_queue.h: the scene messages a source holds for the frame thread (live_source.h,
// Source::take_scene), shared by the app's NetSource and the browser's.
//
// A scene message is applied in order, so a source queues them, but it keeps only what still
// matters while the frame thread has not taken them, as SceneView::apply would leave it: a reset
// drops every message before it; a clear drops the queued updates it removes and the queued
// clears it covers; an update of an entity part replaces an older update of the same part and
// layer (static or not); entity transforms replace a queued message of the same layer whose every
// path they set again; a class table replaces a queued one of the same layer. The queue therefore
// holds at most one update per entity part and layer, one clear per target and one class table per
// layer, and it never drops a reset or a clear. Past kSceneQueueMax messages
// (a sender that clears ever new paths while the display is paused) it empties and waits for the
// scene's next state: the source asks for it again, and everything before its reset is dropped.
#pragma once

#include "live/live_source.h"

#include <algorithm>
#include <list>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace caliper_live {

inline constexpr size_t kSceneQueueMax = 8192;

// ---- what the scene view draws (docs/reference/wire-protocol-3-2.md, "Versioning") ----------
// The codec decodes every part of the 3.2 draft, and the scene view draws every part but encoded
// (JPEG or PNG) images. For those this is why a source does not queue the update: it answers ERROR
// unsupported and notes it in the view. "" when the view draws it.
inline std::string scene_not_drawn(const caliper_net::wire::SceneUpdate& u) {
    if (u.part == CALIPER_NET_PART_IMAGE) {
        const caliper_net::Json* form = u.params.find("form");
        if (form && form->is_string() && form->as_string() == CALIPER_NET_FORM_ENCODED)
            return "encoded images (JPEG or PNG) are not drawn yet";
    }
    return {};
}

// The sections of an update that the view does not use (a stamp, or a section no part has), named
// for a note; "" when none. Every section of a part is drawn, labels included. `sections` are the
// frame's, or for an update put together from pieces its arrays, whose stamp is the update's own.
inline std::string scene_ignored(const caliper_net::wire::SceneUpdate& u,
                                 const std::vector<caliper_net::wire::Section>& sections) {
    std::string out;
    bool stamp = false;
    for (const caliper_net::wire::Section& s : sections) {
        if (!u.array(s.name)) out += (out.empty() ? "" : ", ") + s.name;
        stamp = stamp || s.name == "stamp";
    }
    if (u.stamp && !stamp) out += std::string(out.empty() ? "" : ", ") + "stamp";
    if (out.empty()) return out;
    return "ignored in " + (u.path.empty() ? std::string("the root") : u.path) + " " + u.part + ": " + out;
}

// Whether a clear of `c.path` reaches the entity at `path`.
inline bool scene_clear_reaches(const caliper_net::wire::SceneClear& c, const std::string& path) {
    if (c.reset || c.path == path) return true;
    if (!c.recursive) return false;
    return c.path.empty() || (path.size() > c.path.size() && path.compare(0, c.path.size(), c.path) == 0 &&
                              path[c.path.size()] == '/');
}

// Whether clear `c` removes the part that update `u` holds: a reset removes everything;
// otherwise the clear reaches the entity, names the part (or every part), and removes a static
// item only if it is static itself.
inline bool scene_clear_removes(const caliper_net::wire::SceneClear& c, const caliper_net::wire::SceneUpdate& u) {
    if (c.reset) return true;
    if (!scene_clear_reaches(c, u.path) || (u.is_static && !c.is_static)) return false;
    return !c.parts || std::find(c.parts->begin(), c.parts->end(), u.part) != c.parts->end();
}

// Whether clear `a` removes everything that clear `b` removes.
inline bool scene_clear_covers(const caliper_net::wire::SceneClear& a, const caliper_net::wire::SceneClear& b) {
    if (a.reset) return true;
    if (b.reset || (b.is_static && !a.is_static)) return false;
    const bool path = a.path == b.path ? a.recursive || !b.recursive : a.recursive && scene_clear_reaches(a, b.path);
    if (!path || !a.parts) return path;
    if (!b.parts) return false;
    for (const std::string& p : *b.parts)
        if (std::find(a.parts->begin(), a.parts->end(), p) == a.parts->end()) return false;
    return true;
}

// The list keeps arrival order and stable positions. Detach the indexes with
// the list so that the frame thread releases them outside the receiver lock.
struct SceneQueue {
    using Items = std::list<SceneItem>;
    using Position = Items::iterator;
    using Paths = std::vector<std::string_view>;

    struct Batch {
        Items items;
        std::multimap<std::string, Position> paths;  // updates and non-reset clears
        std::map<Paths, Position> transforms[2];  // sorted paths into items, by layer
        std::map<bool, Position> classes;

        Batch() = default;
        Batch(Batch&&) = default;
        Batch& operator=(Batch&&) = default;
    };

    bool resync = false;
    bool stopped = false;

    const Items& items() const { return batch_.items; }
    Batch take_items() { return std::exchange(batch_, Batch{}); }
    void clear_items() { take_items(); }

private:
    Batch batch_;

    void remove_targets(const caliper_net::wire::SceneClear& clear) {
        namespace wire = caliper_net::wire;
        auto remove = [&](auto first, auto end) {
            while (first != end) {
                const auto pos = first->second;
                const auto* update = std::get_if<wire::SceneUpdate>(&pos->msg);
                if (update ? scene_clear_removes(clear, *update)
                           : scene_clear_covers(clear, std::get<wire::SceneClear>(pos->msg))) {
                    batch_.items.erase(pos);
                    first = batch_.paths.erase(first);
                } else {
                    ++first;
                }
            }
        };
        const auto exact = batch_.paths.equal_range(clear.path);
        remove(exact.first, exact.second);
        if (!clear.recursive) return;
        // Descendants form a separate range. A sibling such as "arm-2" can
        // sort between the exact path "arm" and its first child "arm/joint".
        const std::string prefix = clear.path.empty() ? "" : clear.path + '/';
        auto first = batch_.paths.lower_bound(prefix);
        auto end = first;
        while (end != batch_.paths.end() && end->first.compare(0, prefix.size(), prefix) == 0) ++end;
        remove(first, end);
    }

    void replace_update(const caliper_net::wire::SceneUpdate& update, Position pos) {
        const auto range = batch_.paths.equal_range(update.path);
        for (auto it = range.first; it != range.second; ++it) {
            const auto* old = std::get_if<caliper_net::wire::SceneUpdate>(&it->second->msg);
            if (old && old->part == update.part && old->is_static == update.is_static) {
                batch_.items.erase(it->second);
                it->second = pos;
                return;
            }
        }
        batch_.paths.emplace_hint(range.second, update.path, pos);
    }

    void replace_transforms(const caliper_net::wire::SceneTransforms& msg, Position pos) {
        Paths paths(msg.paths.begin(), msg.paths.end());
        std::sort(paths.begin(), paths.end());
        paths.erase(std::unique(paths.begin(), paths.end()), paths.end());
        auto& layer = batch_.transforms[msg.is_static];
        // All keys with the same sorted prefix are adjacent. Visit only
        // prefixes that can be subsets of this batch (a set-trie query).
        Paths next;
        for (auto it = layer.begin(); it != layer.end();) {
            const auto& prior = it->first;
            auto part = prior.begin();
            auto path = paths.begin();
            for (; part != prior.end(); ++part) {
                path = std::lower_bound(path, paths.end(), *part);
                if (path == paths.end() || *path != *part) break;
                ++path;
            }
            if (part == prior.end()) {
                const auto old = it->second;
                it = layer.erase(it);
                batch_.items.erase(old);
                continue;
            }
            // Skip every key with the missing path. If no path can replace
            // it, advance the last matched path that has a successor.
            while (path == paths.end() && part != prior.begin())
                path = std::upper_bound(paths.begin(), paths.end(), *--part);
            if (path == paths.end()) break;
            next.assign(prior.begin(), part);
            next.push_back(*path);
            it = layer.lower_bound(next);
        }
        layer.emplace(std::move(paths), pos);
    }

    friend bool scene_queue_push(SceneQueue& sq, SceneItem item);
};

// True on overflow. The source asks for the state on the same subscription,
// and the queue ignores everything until that state's reset.
inline bool scene_queue_push(SceneQueue& sq, SceneItem item) {
    namespace wire = caliper_net::wire;
    if (sq.stopped) return false;
    if (const auto* clear = std::get_if<wire::SceneClear>(&item.msg); clear && clear->reset) {
        sq.clear_items();
        sq.resync = false;
    }
    if (sq.resync) return false;
    auto& q = sq.batch_.items;
    if (const auto* note = std::get_if<std::string>(&item.msg); note && !q.empty()) {
        const auto* last = std::get_if<std::string>(&q.back().msg);
        if (last && *last == *note) return false;
    }

    const auto pos = q.insert(q.end(), std::move(item));
    if (const auto* c = std::get_if<wire::SceneClear>(&pos->msg)) {
        if (!c->reset) {
            sq.remove_targets(*c);
            sq.batch_.paths.emplace(c->path, pos);
        }
    } else if (const auto* u = std::get_if<wire::SceneUpdate>(&pos->msg)) {
        sq.replace_update(*u, pos);
    } else if (const auto* t = std::get_if<wire::SceneTransforms>(&pos->msg)) {
        sq.replace_transforms(*t, pos);
    } else if (const auto* c = std::get_if<wire::SceneClasses>(&pos->msg)) {
        const auto previous = sq.batch_.classes.find(c->is_static);
        if (previous != sq.batch_.classes.end()) q.erase(previous->second);
        sq.batch_.classes[c->is_static] = pos;
    }

    if (q.size() <= kSceneQueueMax) return false;
    sq.clear_items();
    sq.resync = true;
    return true;
}

}  // namespace caliper_live
