#include "recording/index.h"

#include "net/json.h"
#include "recording/zstd_codec.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <type_traits>

namespace caliper_rec {

using caliper_net::Json;

namespace {

constexpr char kRawMagic[8] = {'C', 'A', 'L', 'I', 'D', 'X', '0', '1'};
constexpr char kZMagic[8] = {'C', 'A', 'L', 'I', 'D', 'X', 'Z', '1'};
constexpr int kIndexZstdLevel = 3;

bool fail(std::string* err, const std::string& why) {
    if (err) *err = "index: " + why;
    return false;
}

size_t pad8(size_t n) { return (n + 7) & ~(size_t)7; }

size_t type_size(const std::string& t) {
    if (t == "u8") return 1;
    if (t == "u16") return 2;
    if (t == "u32" || t == "i32") return 4;
    if (t == "u64" || t == "i64") return 8;
    return 0;
}

template <typename T> const char* type_of();
template <> const char* type_of<uint8_t>() { return "u8"; }
template <> const char* type_of<uint16_t>() { return "u16"; }
template <> const char* type_of<uint32_t>() { return "u32"; }
template <> const char* type_of<uint64_t>() { return "u64"; }
template <> const char* type_of<int32_t>() { return "i32"; }
template <> const char* type_of<int64_t>() { return "i64"; }

// Delta coding over the unsigned representation, wrapping.
template <typename U>
void delta_encode(std::vector<U>& v) {
    for (size_t i = v.size(); i-- > 1;) v[i] = (U)(v[i] - v[i - 1]);
}
template <typename U>
void delta_decode(std::vector<U>& v) {
    for (size_t i = 1; i < v.size(); ++i) v[i] = (U)(v[i] + v[i - 1]);
}

void shuffle(const uint8_t* in, size_t count, size_t size, uint8_t* out) {
    for (size_t i = 0; i < count; ++i)
        for (size_t b = 0; b < size; ++b) out[b * count + i] = in[i * size + b];
}
void unshuffle(const uint8_t* in, size_t count, size_t size, uint8_t* out) {
    for (size_t i = 0; i < count; ++i)
        for (size_t b = 0; b < size; ++b) out[i * size + b] = in[b * count + i];
}

template <typename T> struct Unsigned { using type = typename std::make_unsigned<T>::type; };

struct ColumnWriter {
    Json specs = Json::array();
    std::vector<uint8_t> body;

    template <typename T>
    void add(const std::string& name, const std::vector<T>& values, bool delta) {
        using U = typename Unsigned<T>::type;
        std::vector<U> u(values.size());
        if (!values.empty()) std::memcpy(u.data(), values.data(), values.size() * sizeof(T));
        if (delta) delta_encode(u);
        const size_t at = body.size();
        body.resize(at + pad8(u.size() * sizeof(T)), 0);
        shuffle(reinterpret_cast<const uint8_t*>(u.data()), u.size(), sizeof(T), body.data() + at);
        Json s = Json::object();
        s.set("name", name);
        s.set("type", type_of<T>());
        s.set("count", (uint64_t)values.size());
        s.set("delta", delta);
        specs.push(std::move(s));
    }
};

struct ColumnReader {
    struct Col {
        std::string type;
        uint64_t count = 0;
        std::vector<uint8_t> bytes;   // unshuffled, delta decoded
    };
    std::map<std::string, Col> cols;

    template <typename T>
    bool get(const std::string& name, uint64_t count, std::vector<T>* out, std::string* err) {
        auto it = cols.find(name);
        if (it == cols.end()) return fail(err, "column '" + name + "' is missing");
        if (it->second.type != type_of<T>()) return fail(err, "column '" + name + "' is of type " + it->second.type);
        if (it->second.count != count)
            return fail(err, "column '" + name + "' holds " + std::to_string(it->second.count) + " values, not " +
                                 std::to_string(count));
        out->resize((size_t)count);
        if (count) std::memcpy(out->data(), it->second.bytes.data(), (size_t)count * sizeof(T));
        return true;
    }
};

template <typename U>
void decode_delta_bytes(std::vector<uint8_t>& bytes, uint64_t count) {
    std::vector<U> v((size_t)count);
    if (count) std::memcpy(v.data(), bytes.data(), (size_t)count * sizeof(U));
    delta_decode(v);
    if (count) std::memcpy(bytes.data(), v.data(), (size_t)count * sizeof(U));
}

Json timelines_json(const std::vector<TimelineDecl>& tls) {
    Json a = Json::array();
    for (const auto& t : tls) {
        Json o = Json::object();
        o.set("name", t.name);
        o.set("kind", t.kind);
        o.set("epoch", t.epoch);
        a.push(std::move(o));
    }
    return a;
}

bool get_u64(const Json& m, const char* key, uint64_t* out, std::string* err) {
    const Json* v = m.find(key);
    if (!v || !v->get_u64(out)) return fail(err, std::string("header key '") + key + "' is not an unsigned integer");
    return true;
}

bool get_str(const Json& m, const char* key, std::string* out, std::string* err) {
    const Json* v = m.find(key);
    if (!v || !v->is_string()) return fail(err, std::string("'") + key + "' is not a string");
    *out = v->as_string();
    return true;
}

}  // namespace

// ---- channels and schemas -----------------------------------------------------------

mcap::Channel ChannelDef::to_mcap(uint16_t schema_id) const {
    mcap::Channel c;
    c.id = id;
    c.schema_id = schema_id;
    c.topic = topic;
    c.message_encoding = kMessageEncoding;
    c.metadata.emplace_back("caliper.role", role);
    c.metadata.emplace_back("caliper.kind", kind);
    if (!view.empty() || role != "session") c.metadata.emplace_back("caliper.view", view);
    if (role == "scene_part") {
        c.metadata.emplace_back("caliper.path", path);
        c.metadata.emplace_back("caliper.part", part);
        c.metadata.emplace_back("caliper.scene_channel", std::to_string(scene_channel));
    }
    return c;
}

bool ChannelDef::from_mcap(const mcap::Channel& c, const std::string& schema_name, ChannelDef* out,
                           std::string* err) {
    auto bad = [&](const std::string& why) {
        if (err) *err = "channel " + std::to_string(c.id) + " ('" + c.topic + "'): " + why;
        return false;
    };
    if (c.message_encoding != kMessageEncoding) return bad("its message encoding is '" + c.message_encoding + "'");
    ChannelDef d;
    d.id = c.id;
    d.topic = c.topic;
    const std::string* role = c.meta("caliper.role");
    const std::string* kind = c.meta("caliper.kind");
    if (!role || !kind) return bad("no caliper.role or caliper.kind");
    d.role = *role;
    d.kind = *kind;
    if (schema_name != d.schema_name()) return bad("its schema '" + schema_name + "' does not match its kind");
    if (d.role == "session") {
        if (d.kind != "session") return bad("a session channel of kind " + d.kind);
    } else {
        const std::string* view = c.meta("caliper.view");
        if (!view || view->empty()) return bad("no caliper.view");
        d.view = *view;
        if (d.role == "view") {
            if (d.kind == "scene" || d.kind == "session" || d.kind.empty()) return bad("a view channel of kind " + d.kind);
        } else if (d.role == "scene_control" || d.role == "scene_part") {
            if (d.kind != "scene") return bad("a scene channel of kind " + d.kind);
            if (d.role == "scene_part") {
                const std::string* path = c.meta("caliper.path");
                const std::string* part = c.meta("caliper.part");
                const std::string* sc = c.meta("caliper.scene_channel");
                if (!path || !part || !sc) return bad("a scene part without its path, part or scene channel");
                d.path = *path;
                d.part = *part;
                if (part_bit(d.part) == 0 || d.part == "transform") return bad("unknown part '" + d.part + "'");
                char* end = nullptr;
                const unsigned long v = std::strtoul(sc->c_str(), &end, 10);
                if (sc->empty() || *end || v == 0 || v > 65535) return bad("a bad caliper.scene_channel");
                d.scene_channel = (uint16_t)v;
            }
        } else {
            return bad("unknown role '" + d.role + "'");
        }
    }
    *out = std::move(d);
    return true;
}

mcap::Schema schema_for_kind(const std::string& kind, uint16_t id) {
    mcap::Schema s;
    s.id = id;
    s.name = "caliper.wire3." + kind;
    s.encoding = kMessageEncoding;
    Json j = Json::object();
    j.set("protocol", "caliper wire protocol 3.2");
    j.set("kind", kind);
    j.set("frame",
          "one frame: the magic CALW, u16 major 3 and minor, u16 type, u16 flags, u32 frame_len, u32 meta_len, "
          "u16 section_count, u16 reserved, u32 section_len per section, JSON metadata, then each section at the "
          "next multiple of 8 from the frame's start, all little-endian");
    s.data = j.dump();
    return s;
}

bool Entry::operator==(const Entry& o) const {
    if (!(item == o.item && chunk == o.chunk && offset == o.offset && len == o.len && channel == o.channel &&
          type == o.type && flags == o.flags && ordinal == o.ordinal && entity == o.entity &&
          clear_mask == o.clear_mask))
        return false;
    for (unsigned t = 0; t < kMaxTimelines; ++t)
        if (stamp[t] != o.stamp[t]) return false;
    return true;
}

bool Keyframe::operator==(const Keyframe& o) const {
    if (!(scene_channel == o.scene_channel && after_item == o.after_item && keys == o.keys)) return false;
    for (unsigned t = 0; t < kMaxTimelines; ++t)
        if (stamp[t] != o.stamp[t]) return false;
    return true;
}

// ---- encoding -----------------------------------------------------------------------

bool encode_index(const SegmentIndex& idx, std::vector<uint8_t>* out, std::string* err) {
    const size_t T = idx.timelines.size();
    if (T > kMaxTimelines) return fail(err, "more than 8 timelines");
    const size_t n = idx.entries.size();
    ColumnWriter w;
    w.add("chunk_offset", idx.chunk_offsets, true);
    {
        std::vector<uint64_t> item(n);
        std::vector<uint32_t> chunk(n), offset(n), len(n), ordinal(n), clear(n);
        std::vector<uint16_t> channel(n), type(n), flags(n);
        std::vector<int32_t> entity(n);
        for (size_t i = 0; i < n; ++i) {
            const Entry& e = idx.entries[i];
            item[i] = e.item;
            chunk[i] = e.chunk;
            offset[i] = e.offset;
            len[i] = e.len;
            channel[i] = e.channel;
            type[i] = e.type;
            flags[i] = e.flags;
            ordinal[i] = e.ordinal;
            entity[i] = e.entity;
            clear[i] = e.clear_mask;
        }
        w.add("item", item, true);
        w.add("chunk", chunk, true);
        w.add("offset", offset, false);
        w.add("len", len, false);
        w.add("channel", channel, false);
        w.add("type", type, false);
        w.add("flags", flags, false);
        w.add("ordinal", ordinal, false);
        w.add("entity", entity, false);
        w.add("clear_mask", clear, false);
        for (size_t t = 0; t < T; ++t) {
            std::vector<int64_t> st(n);
            for (size_t i = 0; i < n; ++i) st[i] = idx.entries[i].stamp[t];
            w.add("stamp." + std::to_string(t), st, true);
        }
    }
    {
        std::vector<uint64_t> xi(idx.transforms.size());
        std::vector<uint32_t> xe(idx.transforms.size());
        for (size_t i = 0; i < idx.transforms.size(); ++i) {
            xi[i] = idx.transforms[i].item;
            xe[i] = idx.transforms[i].entity;
        }
        w.add("xf_item", xi, true);
        w.add("xf_entity", xe, false);
    }
    size_t nkeys = 0;
    {
        const size_t nk = idx.keyframes.size();
        std::vector<uint16_t> scene(nk);
        std::vector<uint64_t> after(nk);
        std::vector<uint32_t> starts(nk + 1);
        std::vector<uint8_t> kkind;
        std::vector<uint32_t> kid, kord;
        for (size_t i = 0; i < nk; ++i) {
            const Keyframe& k = idx.keyframes[i];
            scene[i] = k.scene_channel;
            after[i] = k.after_item;
            starts[i] = (uint32_t)kkind.size();
            for (const auto& key : k.keys) {
                kkind.push_back((uint8_t)key.kind);
                kid.push_back(key.id);
                kord.push_back(key.ordinal);
            }
        }
        starts[nk] = (uint32_t)kkind.size();
        nkeys = kkind.size();
        w.add("kf_scene", scene, false);
        w.add("kf_after", after, true);
        for (size_t t = 0; t < T; ++t) {
            std::vector<int64_t> st(nk);
            for (size_t i = 0; i < nk; ++i) st[i] = idx.keyframes[i].stamp[t];
            w.add("kf_stamp." + std::to_string(t), st, true);
        }
        w.add("kf_keys", starts, true);
        w.add("key_kind", kkind, false);
        w.add("key_id", kid, false);
        w.add("key_ordinal", kord, false);
    }

    Json h = Json::object();
    h.set("version", 1);
    h.set("kind", idx.final ? "final" : "delta");
    h.set("segment", (uint64_t)idx.segment);
    h.set("uid", idx.uid);
    h.set("timelines", timelines_json(idx.timelines));
    h.set("first_entry", idx.first_entry);
    h.set("first_chunk", (uint64_t)idx.first_chunk);
    h.set("chunks", (uint64_t)idx.chunk_offsets.size());
    h.set("entries", (uint64_t)n);
    Json chans = Json::array();
    for (const auto& c : idx.channels) {
        Json o = Json::object();
        o.set("id", (uint64_t)c.id);
        o.set("topic", c.topic);
        o.set("kind", c.kind);
        o.set("role", c.role);
        o.set("view", c.view);
        o.set("path", c.path);
        o.set("part", c.part);
        o.set("scene_channel", (uint64_t)c.scene_channel);
        chans.push(std::move(o));
    }
    h.set("channels", std::move(chans));
    Json ents = Json::array();
    for (const auto& e : idx.entities) {
        Json o = Json::array();
        o.push((uint64_t)e.id);
        o.push((uint64_t)e.scene_channel);
        o.push(e.path);
        ents.push(std::move(o));
    }
    h.set("entities", std::move(ents));
    h.set("transforms", (uint64_t)idx.transforms.size());
    h.set("keyframes", (uint64_t)idx.keyframes.size());
    h.set("keys", (uint64_t)nkeys);
    h.set("columns", std::move(w.specs));
    const std::string header = h.dump();

    std::vector<uint8_t> raw;
    raw.reserve(16 + pad8(header.size()) + w.body.size());
    raw.insert(raw.end(), kRawMagic, kRawMagic + 8);
    const uint32_t hl = (uint32_t)header.size(), zero = 0;
    raw.insert(raw.end(), (const uint8_t*)&hl, (const uint8_t*)&hl + 4);
    raw.insert(raw.end(), (const uint8_t*)&zero, (const uint8_t*)&zero + 4);
    raw.insert(raw.end(), header.begin(), header.end());
    raw.resize(16 + pad8(header.size()), 0);
    raw.insert(raw.end(), w.body.begin(), w.body.end());

    out->clear();
    out->insert(out->end(), kZMagic, kZMagic + 8);
    const uint64_t rl = raw.size();
    out->insert(out->end(), (const uint8_t*)&rl, (const uint8_t*)&rl + 8);
    return zstd_compress(raw.data(), raw.size(), kIndexZstdLevel, out, err);
}

// ---- decoding -----------------------------------------------------------------------

bool decode_index(const uint8_t* data, size_t n, const IndexLimits& limits, SegmentIndex* out, std::string* err) {
    if (n < 16 || std::memcmp(data, kZMagic, 8) != 0) return fail(err, "no CALIDXZ1 magic");
    uint64_t raw_len = 0;
    std::memcpy(&raw_len, data + 8, 8);
    const uint64_t zlen = n - 16;
    if (raw_len < 16) return fail(err, "a raw length of " + std::to_string(raw_len));
    if (zlen == 0 || raw_len / 64 > zlen) return fail(err, "a raw length more than 64 times the compressed one");
    if (raw_len > limits.memory_budget) return fail(err, "a raw length beyond the reader's memory budget");
    std::vector<uint8_t> raw((size_t)raw_len);
    if (!zstd_decompress_exact(data + 16, (size_t)zlen, raw.data(), raw.size(), err)) {
        if (err) *err = "index: " + *err;
        return false;
    }
    if (std::memcmp(raw.data(), kRawMagic, 8) != 0) return fail(err, "no CALIDX01 magic");
    uint32_t hl = 0;
    std::memcpy(&hl, raw.data() + 8, 4);
    if (hl > raw_len - 16) return fail(err, "the header runs past the end");
    Json h;
    std::string why;
    if (!Json::parse((const char*)raw.data() + 16, hl, &h, &why) || !h.is_object())
        return fail(err, "the header is not a JSON object: " + why);
    uint64_t version = 0;
    if (!get_u64(h, "version", &version, err)) return false;
    if (version != 1) return fail(err, "version " + std::to_string(version));
    SegmentIndex idx;
    std::string kind;
    if (!get_str(h, "kind", &kind, err) || !get_str(h, "uid", &idx.uid, err)) return false;
    if (kind != "final" && kind != "delta") return fail(err, "kind '" + kind + "'");
    idx.final = kind == "final";
    uint64_t segment = 0, first_chunk = 0, chunks = 0, entries = 0, transforms = 0, keyframes = 0, keys = 0;
    if (!get_u64(h, "segment", &segment, err) || !get_u64(h, "first_entry", &idx.first_entry, err) ||
        !get_u64(h, "first_chunk", &first_chunk, err) || !get_u64(h, "chunks", &chunks, err) ||
        !get_u64(h, "entries", &entries, err) || !get_u64(h, "transforms", &transforms, err) ||
        !get_u64(h, "keyframes", &keyframes, err) || !get_u64(h, "keys", &keys, err))
        return false;
    if (segment > 65535 || first_chunk > UINT32_MAX || chunks > UINT32_MAX - first_chunk)
        return fail(err, "segment or chunk numbers out of range");
    idx.segment = (uint32_t)segment;
    idx.first_chunk = (uint32_t)first_chunk;
    // Every count is bounded by the raw length, since each value takes a byte at least.
    if (chunks > raw_len || entries > raw_len || transforms > raw_len || keyframes > raw_len || keys > raw_len)
        return fail(err, "a count larger than the index");

    const Json* tls = h.find("timelines");
    if (!tls || !tls->is_array() || tls->size() > kMaxTimelines) return fail(err, "'timelines' is not a list of at most 8");
    for (const Json& t : tls->items()) {
        TimelineDecl d;
        const Json* ep = t.find("epoch");
        if (!t.is_object() || !get_str(t, "name", &d.name, err) || !get_str(t, "kind", &d.kind, err) || !ep ||
            !ep->is_bool())
            return fail(err, "a timeline without its name, kind and epoch");
        d.epoch = ep->as_bool();
        idx.timelines.push_back(std::move(d));
    }
    const size_t T = idx.timelines.size();

    const Json* chans = h.find("channels");
    if (!chans || !chans->is_array()) return fail(err, "'channels' is not a list");
    for (const Json& c : chans->items()) {
        ChannelDef d;
        uint64_t id = 0, sc = 0;
        if (!c.is_object() || !get_u64(c, "id", &id, err) || !get_u64(c, "scene_channel", &sc, err) ||
            !get_str(c, "topic", &d.topic, err) || !get_str(c, "kind", &d.kind, err) || !get_str(c, "role", &d.role, err) ||
            !get_str(c, "view", &d.view, err) || !get_str(c, "path", &d.path, err) || !get_str(c, "part", &d.part, err))
            return fail(err, "a channel definition is malformed");
        if (id == 0 || id > 65535 || sc > 65535) return fail(err, "a channel id out of range");
        d.id = (uint16_t)id;
        d.scene_channel = (uint16_t)sc;
        idx.channels.push_back(std::move(d));
    }
    const Json* ents = h.find("entities");
    if (!ents || !ents->is_array()) return fail(err, "'entities' is not a list");
    for (const Json& e : ents->items()) {
        uint64_t id = 0, sc = 0;
        if (!e.is_array() || e.size() != 3 || !e.at(0).get_u64(&id) || !e.at(1).get_u64(&sc) || !e.at(2).is_string() ||
            id > UINT32_MAX || sc == 0 || sc > 65535)
            return fail(err, "an entity definition is malformed");
        idx.entities.push_back(EntityDef{(uint32_t)id, (uint16_t)sc, e.at(2).as_string()});
    }

    // The columns, in the header's order.
    const Json* specs = h.find("columns");
    if (!specs || !specs->is_array()) return fail(err, "'columns' is not a list");
    ColumnReader cr;
    uint64_t pos = 16 + pad8(hl);
    if (pos > raw_len) return fail(err, "the header's padding runs past the end");
    for (const Json& s : specs->items()) {
        std::string name, type;
        uint64_t count = 0;
        const Json* delta = s.find("delta");
        if (!s.is_object() || !get_str(s, "name", &name, err) || !get_str(s, "type", &type, err) ||
            !get_u64(s, "count", &count, err) || !delta || !delta->is_bool())
            return fail(err, "a column description is malformed");
        const size_t size = type_size(type);
        if (!size) return fail(err, "column '" + name + "' has the unknown type '" + type + "'");
        if (count > raw_len / size) return fail(err, "column '" + name + "' is longer than the index");
        const uint64_t bytes = count * size;
        if (pad8(bytes) > raw_len - pos) return fail(err, "column '" + name + "' runs past the end");
        ColumnReader::Col col;
        col.type = type;
        col.count = count;
        col.bytes.resize((size_t)bytes);
        unshuffle(raw.data() + pos, (size_t)count, size, col.bytes.data());
        if (delta->as_bool()) {
            switch (size) {
                case 1: decode_delta_bytes<uint8_t>(col.bytes, count); break;
                case 2: decode_delta_bytes<uint16_t>(col.bytes, count); break;
                case 4: decode_delta_bytes<uint32_t>(col.bytes, count); break;
                default: decode_delta_bytes<uint64_t>(col.bytes, count); break;
            }
        }
        if (!cr.cols.emplace(name, std::move(col)).second) return fail(err, "column '" + name + "' repeated");
        pos += pad8(bytes);
    }
    if (pos != raw_len) return fail(err, "bytes after the last column");

    if (!cr.get("chunk_offset", chunks, &idx.chunk_offsets, err)) return false;
    {
        std::vector<uint64_t> item;
        std::vector<uint32_t> chunk, offset, len, ordinal, clear;
        std::vector<uint16_t> channel, type, flags;
        std::vector<int32_t> entity;
        if (!cr.get("item", entries, &item, err) || !cr.get("chunk", entries, &chunk, err) ||
            !cr.get("offset", entries, &offset, err) || !cr.get("len", entries, &len, err) ||
            !cr.get("channel", entries, &channel, err) || !cr.get("type", entries, &type, err) ||
            !cr.get("flags", entries, &flags, err) || !cr.get("ordinal", entries, &ordinal, err) ||
            !cr.get("entity", entries, &entity, err) || !cr.get("clear_mask", entries, &clear, err))
            return false;
        std::vector<std::vector<int64_t>> st(T);
        for (size_t t = 0; t < T; ++t)
            if (!cr.get("stamp." + std::to_string(t), entries, &st[t], err)) return false;
        idx.entries.resize((size_t)entries);
        for (size_t i = 0; i < entries; ++i) {
            Entry& e = idx.entries[i];
            e.item = item[i];
            e.chunk = chunk[i];
            e.offset = offset[i];
            e.len = len[i];
            e.channel = channel[i];
            e.type = type[i];
            e.flags = flags[i];
            e.ordinal = ordinal[i];
            e.entity = entity[i];
            e.clear_mask = clear[i];
            for (size_t t = 0; t < T; ++t) e.stamp[t] = st[t][i];
            if (e.chunk < idx.first_chunk || e.chunk - idx.first_chunk >= chunks)
                return fail(err, "entry " + std::to_string(e.item) + " names chunk " + std::to_string(e.chunk) +
                                     " outside the index");
            if (e.channel == 0) return fail(err, "entry " + std::to_string(e.item) + " names channel 0");
            if (e.entity < -1) return fail(err, "entry " + std::to_string(e.item) + " names a negative entity");
            if (i && e.item <= idx.entries[i - 1].item) return fail(err, "entries are not in arrival order");
            if (i == 0 && e.item < idx.first_entry) return fail(err, "an entry before first_entry");
        }
    }
    {
        std::vector<uint64_t> xi;
        std::vector<uint32_t> xe;
        if (!cr.get("xf_item", transforms, &xi, err) || !cr.get("xf_entity", transforms, &xe, err)) return false;
        idx.transforms.resize((size_t)transforms);
        for (size_t i = 0; i < transforms; ++i) idx.transforms[i] = TransformRef{xi[i], xe[i]};
    }
    {
        std::vector<uint16_t> scene;
        std::vector<uint64_t> after;
        std::vector<uint32_t> starts, kid, kord;
        std::vector<uint8_t> kkind;
        if (!cr.get("kf_scene", keyframes, &scene, err) || !cr.get("kf_after", keyframes, &after, err) ||
            !cr.get("kf_keys", keyframes + 1, &starts, err) || !cr.get("key_kind", keys, &kkind, err) ||
            !cr.get("key_id", keys, &kid, err) || !cr.get("key_ordinal", keys, &kord, err))
            return false;
        std::vector<std::vector<int64_t>> st(T);
        for (size_t t = 0; t < T; ++t)
            if (!cr.get("kf_stamp." + std::to_string(t), keyframes, &st[t], err)) return false;
        if (starts[0] != 0 || starts[(size_t)keyframes] != keys) return fail(err, "keyframe key offsets are inconsistent");
        idx.keyframes.resize((size_t)keyframes);
        for (size_t i = 0; i < keyframes; ++i) {
            if (starts[i + 1] < starts[i]) return fail(err, "keyframe key offsets decrease");
            Keyframe& k = idx.keyframes[i];
            k.scene_channel = scene[i];
            k.after_item = after[i];
            for (size_t t = 0; t < T; ++t) k.stamp[t] = st[t][i];
            if (k.scene_channel == 0) return fail(err, "a keyframe of channel 0");
            for (uint32_t j = starts[i]; j < starts[i + 1]; ++j) {
                if (kkind[j] > (uint8_t)KeyKind::kClasses) return fail(err, "a keyframe key of unknown kind");
                k.keys.push_back(KeyframeKey{(KeyKind)kkind[j], kid[j], kord[j]});
            }
        }
    }
    *out = std::move(idx);
    return true;
}

}  // namespace caliper_rec
