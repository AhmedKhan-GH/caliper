// program_frames.h: the draw half of a piece's instance from its wire messages
// (design/programmable-graphics.md, Resource Message and Browser Checks).
//
// A viewer gets each draw half as the instance form of PROGRAM set and each
// version of a published resource as RESOURCE. These helpers turn the decoded
// messages (src/host/net/wire.h) into what the draw runtime takes
// (src/host/draw/draw_runtime.h): the declaration that DrawRuntime::decode()
// reads, with the hash of the pin checked there, the packed bytes of the
// struct Params from the instance's values, and a ResourceVersion over a
// RESOURCE's section. The browser module and the pixel comparison's app side
// (tests/draw_parity/) include this one header, so that both decode the same
// frames the same way. Header only, and without WebGPU.
#pragma once

#include "draw/draw_runtime.h"
#include "net/wire.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace caliper_web {

// The declaration of an instance for DrawRuntime::decode(): its id, panel,
// pin, manifest and bindings, from the metadata of PROGRAM set. The pin goes
// whole, thus its origin `from` reaches Instance::from (workspace when absent).
inline std::string program_declaration(const caliper_net::wire::Program& m) {
    caliper_net::Json d = caliper_net::Json::object();
    d.set("id", m.id);
    d.set("panel", m.panel.value_or(""));
    if (m.piece.is_object()) d.set("piece", m.piece);
    if (m.manifest.is_object()) d.set("manifest", m.manifest);
    if (m.bind.is_object()) d.set("bind", m.bind);
    return d.dump();
}

// Decodes the piece and the instance of PROGRAM set with the checks of the
// draw runtime: piece.bad_manifest for a broken declaration, and
// piece.hash_mismatch when the files that the sections bring do not have the
// pin's hash. A message without the section draw is no draw half
// (piece.bad_manifest).
inline caliper_draw::Verdict decode_program(const caliper_net::wire::Program& m, caliper_builder::blueprint::Piece* piece,
                                            caliper_draw::Instance* instance,
                                            const caliper_draw::DrawChecks& checks = caliper_draw::DrawChecks::pieces()) {
    if (!m.draw || m.draw->empty()) {
        caliper_draw::Verdict v;
        v.code = caliper_builder::programs::kPieceBadManifest;
        v.message = "The program " + m.id + " came without its draw half.";
        return v;
    }
    return caliper_draw::DrawRuntime::decode(program_declaration(m), m.common.value_or(""), *m.draw, piece, instance,
                                             checks, m.derive.value_or(""));
}

// The bytes of the struct Params in the manifest's order, from the values by
// name (a number, or a boolean as 0 or 1), each clamped to its range, and the
// default for a value that is absent, as the app's draw host packs them.
inline std::vector<std::uint8_t> pack_params(const caliper_builder::blueprint::Piece& piece, const caliper_net::Json& values) {
    namespace cs = caliper_builder::blueprint;
    std::vector<std::uint8_t> out(piece.params.size() * 4, 0);
    for (std::size_t i = 0; i < piece.params.size(); ++i) {
        const cs::PieceParam& p = piece.params[i];
        double value = p.default_value;
        if (const caliper_net::Json* v = values.is_object() ? values.find(p.name) : nullptr) {
            if (v->is_number()) value = v->as_double();
            else if (v->is_bool()) value = v->as_bool() ? 1.0 : 0.0;
        }
        if (p.min && value < *p.min) value = *p.min;
        if (p.max && value > *p.max) value = *p.max;
        std::uint32_t bits = 0;
        if (p.type == cs::ParamType::f32) {
            const float f = float(value);
            std::memcpy(&bits, &f, 4);
        } else if (p.type == cs::ParamType::i32) {
            const double c = std::min(2147483647.0, std::max(-2147483648.0, value));
            bits = std::uint32_t(std::int32_t(c));
        } else {
            bits = std::uint32_t(std::min(4294967295.0, std::max(0.0, value)));
        }
        std::memcpy(out.data() + 4 * i, &bits, 4);
    }
    return out;
}

// The declared size of a resource that a viewer keeps versions of: its
// elements and its bytes.
struct PublishedSize {
    std::uint32_t count = 0;
    std::uint64_t bytes = 0;
};

// The resources of a program that a viewer keeps versions of: each resource
// that its piece publishes, with its declared count and bytes. None when the
// manifest fails check 2, whose limits bound the published bytes of a piece.
// Thus a producer cannot make a page keep more than the published resources
// of the programs it declared, at their declared sizes.
inline std::map<std::string, PublishedSize> published_sizes(
    const caliper_builder::blueprint::Piece& piece,
    const caliper_draw::DrawChecks& checks = caliper_draw::DrawChecks::pieces()) {
    namespace cs = caliper_builder::blueprint;
    std::map<std::string, PublishedSize> out;
    if (!checks.manifest || !checks.layout || !checks.manifest(piece).ok()) return out;
    for (const cs::Resource& r : piece.resources) {
        if (!r.publish) continue;
        PublishedSize s;
        // A texture's and a narrow buffer's count on the wire is in 32-bit words.
        if (r.kind == cs::ResourceKind::texture) {
            s.bytes = cs::texture_bytes(r);   // at most 128 MiB, checked by the manifest
            s.count = std::uint32_t(s.bytes / 4);
        } else {
            caliper_builder::programs::ElementLayout l;
            if (!checks.layout(r.layout, &l).ok()) return {};
            s.bytes = caliper_builder::programs::layout_bytes(l, r.count);
            s.count = l.per_word > 1 ? std::uint32_t(s.bytes / 4) : r.count;
        }
        out[r.id] = s;
    }
    return out;
}

// Whether a viewer keeps the version `r` of a program whose published
// resources are `published`: a resource of that name, with at most its
// declared count and bytes.
inline bool keeps_version(const std::map<std::string, PublishedSize>& published,
                          const caliper_net::wire::Resource& r) {
    const auto it = published.find(r.resource);
    return it != published.end() && r.count <= it->second.count && r.data.size <= it->second.bytes;
}

// Whether a viewer that keeps `programs` takes a PROGRAM set of `id`: a
// program it has, or a new one while it keeps fewer than
// CALIPER_NET_MAX_PROGRAMS, the most programs of one producer.
template <typename Programs>
bool takes_program(const Programs& programs, const std::string& id) {
    return programs.count(id) > 0 || programs.size() < CALIPER_NET_MAX_PROGRAMS;
}

// A version of a resource over the section of a RESOURCE message; the bytes
// stay the message's.
inline caliper_draw::ResourceVersion resource_version(const caliper_net::wire::Resource& r) {
    caliper_draw::ResourceVersion v;
    v.resource = r.resource;
    v.step = std::int64_t(std::min<std::uint64_t>(r.step, std::uint64_t(INT64_MAX)));
    v.count = r.count;
    v.width = r.width.value_or(0);
    v.height = r.height.value_or(0);
    v.format = r.format.value_or(std::string());
    v.elements = r.elements;
    v.bytes = static_cast<const std::uint8_t*>(r.data.data);
    v.size = r.data.size;
    return v;
}

// The refusal of a program whose module or pipeline WebGPU refused, from an
// entry of the graphics layer's error list: "program <label>: ...", "render
// pipeline <label>: ..." or "compute pipeline <label>: ...", where the draw
// runtime's label of a pass is "<program> draw.passes[k]". An ok verdict when
// the entry names another program.
inline caliper_draw::Verdict refusal_of_error(const std::string& program, const std::string& error) {
    static const char* const kinds[] = {"program", "render pipeline", "compute pipeline"};
    for (const char* kind : kinds) {
        const std::string head = std::string(kind) + " " + program + " ";
        if (error.compare(0, head.size(), head) != 0) continue;
        const std::string pass = "draw.passes[";
        if (error.compare(head.size(), pass.size(), pass) != 0) continue;
        const std::size_t close = error.find(']', head.size());
        if (close == std::string::npos) continue;
        const std::size_t colon = error.find(": ", close);
        caliper_draw::Verdict v;
        v.code = caliper_builder::programs::kProgramBrowserRefused;
        v.where = error.substr(head.size(), close + 1 - head.size());
        v.message = "WebGPU refused the " + std::string(kind) + " of " + v.where + ": " +
                    (colon == std::string::npos ? error : error.substr(colon + 2));
        return v;
    }
    return {};
}

}  // namespace caliper_web
