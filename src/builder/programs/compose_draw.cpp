// The composer of a piece's draw half: the prelude and the generated header
// of each pass (programs/pieces.h, design/programmable-graphics.md, Generated
// Header). This file needs only the standard library and blueprint/piece.h,
// because the browser module compiles it too.
//
// A composed pass is, in this order: the draw prelude, the generated header,
// the imported lib modules, common.wgsl and draw.wgsl. The header declares,
// in a fixed order that the app and the browser module bind without
// reflection:
//  - group 0, binding 5: `params: Params`, when the piece has params;
//  - group 1, binding 0: `counts: CaliperCounts`, then from binding 1 each
//    published resource in the manifest's order and after them each buffer
//    input in the manifest's order, read-only (a texture resource as
//    texture_2d<f32>);
//  - group 2: each draw buffer at its index, read_write only in a compute
//    pass that names it in `writes`, and each offscreen target at 4 + its
//    index, as texture_2d<f32>; the host binds a target only in a pass that
//    reads it.
// The structs of the layouts come before the bindings, each once.
//
// WGSL checks every function of a module, not only those that an entry point
// calls. Two rules keep each pass's module valid, although draw.wgsl holds the
// functions of every pass: the header declares every target in every pass,
// so that a function that samples a target compiles in the passes that write
// it, and each pass keeps only its own entry points of common.wgsl and
// draw.wgsl, the others blanked to spaces with their lines kept, so that a
// compute entry that writes a draw buffer is not in a render pass whose
// vertex stage reads that buffer read-only. A function that is no entry point
// and writes a draw buffer thus compiles only in the passes that write it.
#include <caliper_builder/programs/pieces.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace caliper_builder::programs {

namespace {

Verdict refuse(const char* code, std::string message, std::string where) {
    Verdict v;
    v.code = code;
    v.message = std::move(message);
    v.where = std::move(where);
    return v;
}

std::uint32_t count_lines(const std::string& text) {
    std::uint32_t n = 0;
    for (char c : text)
        if (c == '\n') ++n;
    return n;
}

// Appends one part with a closing newline and records its segment.
void append_part(Composed* c, std::string part, const std::string& text, std::uint32_t* line) {
    if (text.empty()) return;
    std::string body = text;
    if (body.back() != '\n') body += '\n';
    Segment s;
    s.part = std::move(part);
    s.first_line = *line;
    s.lines = count_lines(body);
    c->segments.push_back(s);
    c->text += body;
    *line += s.lines;
}

// The WGSL type of one element of a layout: its plain type or its struct's name.
std::string element_type(const blueprint::Layout& layout) {
    if (layout.type_name) return *layout.type_name;
    if (layout.element) return blueprint::narrow_per_word(*layout.element) > 1 ? "u32" : *layout.element;
    return {};
}

// The checked accessor <id>_at() of a buffer of narrow elements: element i from the words, and zero at
// or past the valid count of the frame's version.
std::string narrow_accessor(const std::string& id, const blueprint::Layout& layout) {
    if (!layout.element || blueprint::narrow_per_word(*layout.element) == 1) return {};
    const std::string v = *layout.element == "u8" ? "(" + id + "[i >> 2u] >> ((i & 3u) * 8u)) & 0xffu"
                                                  : "(" + id + "[i >> 1u] >> ((i & 1u) * 16u)) & 0xffffu";
    return "fn " + id + "_at(i: u32) -> u32 {\n    if (i >= counts." + id + ") {\n        return 0u;\n    }\n    return " +
           v + ";\n}\n";
}

// Declares the struct of a layout once; false with *why when a struct of the
// same name with other fields was declared already.
bool declare_struct(const blueprint::Layout& layout, std::vector<std::pair<std::string, blueprint::Layout>>* declared,
                    std::string* out, std::string* why) {
    if (!layout.type_name) return true;
    for (const auto& d : *declared) {
        if (d.first != *layout.type_name) continue;
        if (d.second.fields == layout.fields) return true;
        *why = "the struct " + *layout.type_name + " is declared twice with other fields";
        return false;
    }
    declared->emplace_back(*layout.type_name, layout);
    *out += "struct " + *layout.type_name + " { ";
    for (std::size_t i = 0; i < layout.fields.size(); ++i) {
        if (i) *out += ", ";
        *out += layout.fields[i].name + ": " + layout.fields[i].type;
    }
    *out += " }\n";
    return true;
}

// Whether text[i, i + word) is the identifier `word`, not a part of a longer one.
bool word_at(const std::string& text, std::size_t i, const char* word) {
    const std::size_t n = std::char_traits<char>::length(word);
    if (text.compare(i, n, word) != 0) return false;
    auto ident = [](char c) { return std::isalnum(static_cast<unsigned char>(c)) || c == '_'; };
    if (i > 0 && ident(text[i - 1])) return false;
    return i + n >= text.size() || !ident(text[i + n]);
}

// Blanks each entry point of a WGSL text whose name is not in `keep`: from its first attribute
// to the closing brace of its body, every character but a newline becomes a space, thus every
// line and column of the rest stays. Comments (nested block comments too) are skipped.
std::string blank_other_entries(const std::string& text, const std::set<std::string>& keep) {
    const std::size_t n = text.size();
    std::vector<bool> code(n, true);
    for (std::size_t i = 0; i < n;) {
        if (text.compare(i, 2, "//") == 0) {
            while (i < n && text[i] != '\n') code[i++] = false;
        } else if (text.compare(i, 2, "/*") == 0) {
            int depth = 0;
            do {
                if (text.compare(i, 2, "/*") == 0) {
                    ++depth;
                    code[i] = code[i + 1] = false;
                    i += 2;
                } else if (text.compare(i, 2, "*/") == 0) {
                    --depth;
                    code[i] = code[i + 1] = false;
                    i += 2;
                } else {
                    code[i++] = false;
                }
            } while (i < n && depth > 0);
        } else {
            ++i;
        }
    }
    std::string out = text;
    int depth = 0;
    std::size_t item = 0;   // where the current item of the top level starts
    for (std::size_t i = 0; i < n; ++i) {
        if (!code[i]) continue;
        const char c = text[i];
        if (c == '{') {
            ++depth;
        } else if (c == '}') {
            if (--depth == 0) item = i + 1;
        } else if (depth == 0 && c == ';') {
            item = i + 1;
        } else if (depth == 0 && word_at(text, i, "fn")) {
            std::size_t j = i + 2;
            while (j < n && std::isspace(static_cast<unsigned char>(text[j]))) ++j;
            std::size_t e = j;
            while (e < n && (std::isalnum(static_cast<unsigned char>(text[e])) || text[e] == '_')) ++e;
            const std::string name = text.substr(j, e - j);
            bool entry = false;
            std::size_t first = i;
            for (std::size_t a = item; a < i; ++a) {
                if (!code[a] || text[a] != '@') continue;
                first = std::min(first, a);
                if (word_at(text, a + 1, "vertex") || word_at(text, a + 1, "fragment") || word_at(text, a + 1, "compute"))
                    entry = true;
            }
            // The body: the first brace after the name, to its match.
            std::size_t b = e;
            while (b < n && !(code[b] && text[b] == '{')) ++b;
            int d = 0;
            std::size_t end = b;
            for (; end < n; ++end) {
                if (!code[end]) continue;
                if (text[end] == '{') ++d;
                if (text[end] == '}' && --d == 0) break;
            }
            if (end >= n) return out;   // no closing brace: the compiler reports the text as it is
            if (entry && keep.count(name) == 0)
                for (std::size_t k = first; k <= end; ++k)
                    if (out[k] != '\n') out[k] = ' ';
            i = end;
            item = end + 1;
        }
    }
    return out;
}

}  // namespace

Composed compose_draw(const blueprint::Piece& piece, const Resolved& resolved, std::size_t pass, bool pick_region) {
    Composed c;
    const std::string where = "draw.passes[" + std::to_string(pass) + "]";
    if (!resolved.verdict.ok()) {
        c.verdict = resolved.verdict;
        return c;
    }
    if (!piece.draw) {
        c.verdict = refuse(kProgramBadPass, "The piece " + piece.name + " has no draw half.", "draw");
        return c;
    }
    const blueprint::Draw& draw = *piece.draw;
    if (pass >= draw.passes.size()) {
        c.verdict = refuse(kProgramBadPass,
                           "The draw half of " + piece.name + " has " + std::to_string(draw.passes.size()) +
                               " passes, thus no pass " + std::to_string(pass) + ".",
                           where);
        return c;
    }
    const blueprint::DrawPass& p = draw.passes[pass];
    const auto draw_file = resolved.files.find("draw.wgsl");
    if (draw_file == resolved.files.end() || draw_file->second.empty()) {
        c.verdict = refuse(kProgramEntryStage, "The piece " + piece.name + " has a draw half but no draw.wgsl.", where);
        return c;
    }

    // The generated header: params, the counts, the layouts' structs, then
    // the bindings of groups 1 and 2.
    std::string params, counts, structs, bindings, why;
    std::vector<std::pair<std::string, blueprint::Layout>> declared;
    if (!piece.params.empty()) {
        params += "struct Params { ";
        for (std::size_t i = 0; i < piece.params.size(); ++i) {
            if (i) params += ", ";
            params += piece.params[i].name + ": " + blueprint::param_type_name(piece.params[i].type);
        }
        params += " }\n";
        params += "@group(0) @binding(" + std::to_string(kBindingParams) + ") var<uniform> params: Params;\n";
    }

    // Group 1: the counts, the published resources, then the buffer inputs.
    std::vector<std::string> counted;
    std::string group1, accessors;
    std::uint32_t binding = 1;
    for (const blueprint::Resource& r : piece.resources) {
        if (!r.publish) continue;
        counted.push_back(r.id);
        if (r.kind == blueprint::ResourceKind::texture) {
            const bool uint = blueprint::texture_format(r) == "r32uint";   // not filterable: textureLoad only
            group1 += "@group(1) @binding(" + std::to_string(binding++) + ") var " + r.id +
                      (uint ? ": texture_2d<u32>;\n" : ": texture_2d<f32>;\n");
            continue;
        }
        if (!declare_struct(r.layout, &declared, &structs, &why)) {
            c.verdict = refuse(kProgramBadLayout, "The resource " + r.id + ": " + why + ".", "resources");
            return c;
        }
        group1 += "@group(1) @binding(" + std::to_string(binding++) + ") var<storage, read> " + r.id + ": array<" +
                  element_type(r.layout) + ">;\n";
        accessors += narrow_accessor(r.id, r.layout);
    }
    for (const blueprint::PieceInput& in : piece.inputs) {
        if (in.kind != blueprint::InputKind::buffer) continue;
        counted.push_back(in.name);
        if (!declare_struct(in.layout, &declared, &structs, &why)) {
            c.verdict = refuse(kProgramBadLayout, "The input " + in.name + ": " + why + ".", "inputs");
            return c;
        }
        group1 += "@group(1) @binding(" + std::to_string(binding++) + ") var<storage, read> " + in.name + ": array<" +
                  element_type(in.layout) + ">;\n";
        accessors += narrow_accessor(in.name, in.layout);
    }
    if (!counted.empty()) {
        counts += "struct CaliperCounts { ";
        for (std::size_t i = 0; i < counted.size(); ++i) {
            if (i) counts += ", ";
            counts += counted[i] + ": u32";
        }
        counts += " }\n";
        bindings += "@group(1) @binding(0) var<uniform> counts: CaliperCounts;\n";
    }
    bindings += group1;

    // Group 2: the draw buffers, then the targets that this pass reads.
    const std::set<std::string> writes(p.writes.begin(), p.writes.end());
    for (std::size_t i = 0; i < draw.buffers.size(); ++i) {
        const blueprint::DrawBuffer& b = draw.buffers[i];
        if (!declare_struct(b.layout, &declared, &structs, &why)) {
            c.verdict = refuse(kProgramBadLayout, "The draw buffer " + b.id + ": " + why + ".",
                               "draw.buffers[" + std::to_string(i) + "]");
            return c;
        }
        const bool rw = p.kind == blueprint::PassKind::compute && writes.count(b.id) != 0;
        bindings += "@group(2) @binding(" + std::to_string(i) + ") var<storage, " + (rw ? "read_write" : "read") +
                    "> " + b.id + ": array<" + element_type(b.layout) + ">;\n";
    }
    for (const std::string& read : p.reads) {
        bool known = false;
        for (const blueprint::DrawTarget& t : draw.targets) known = known || t.id == read;
        if (!known) {
            c.verdict = refuse(kProgramUnknownResource, "The pass reads " + read + ", which is no target of the piece.",
                               where);
            return c;
        }
    }
    for (std::size_t t = 0; t < draw.targets.size(); ++t)
        bindings += "@group(2) @binding(" + std::to_string(4 + t) + ") var " + draw.targets[t].id + ": texture_2d<f32>;\n";

    std::uint32_t line = 1;
    append_part(&c, "prelude", std::string(draw_prelude()), &line);
    if (std::find(resolved.modules.begin(), resolved.modules.end(), "pick@2") != resolved.modules.end())
        bindings += "@group(0) @binding(" + std::to_string(kBindingKeyMask) +
                    ") var<storage, read> caliper_key_mask: array<u32>;\n";
    if (std::find(resolved.modules.begin(), resolved.modules.end(), "pick@2") != resolved.modules.end()) {
        bindings += R"(
struct CaliperPick {
    hover: vec4<f32>,
    selection: vec4<f32>,
    bounds: vec4<f32>,
    region: vec4<u32>,
}
@group(3) @binding(0) var<uniform> caliper_pick: CaliperPick;
@group(3) @binding(1) var<storage, read> caliper_pick_polygon: array<vec2<f32>>;
@group(3) @binding(2) var<storage, read> caliper_pick_keys: array<u32>;
)";
    }
    append_part(&c, "header", params + counts + structs + bindings + accessors, &line);
    // The lib modules, with their segments moved to their place in the module.
    if (!resolved.lib_text.empty()) {
        const std::uint32_t first = line;
        std::string lib = resolved.lib_text;
        if (lib.back() != '\n') lib += '\n';
        for (Segment s : resolved.lib_segments) {
            s.first_line += first - 1;
            c.segments.push_back(s);
        }
        if (resolved.lib_segments.empty()) {
            Segment s;
            s.part = "lib";
            s.first_line = first;
            s.lines = count_lines(lib);
            c.segments.push_back(s);
        }
        c.text += lib;
        line += count_lines(lib);
    }
    // This pass's own entry points; the prelude's caliper_fullscreen stays in every pass.
    std::set<std::string> keep;
    if (p.kind == blueprint::PassKind::compute) {
        keep.insert(p.entry);
    } else {
        if (p.vertex) keep.insert(*p.vertex);
        keep.insert(p.fragment);
    }
    const auto common = resolved.files.find("common.wgsl");
    if (common != resolved.files.end()) append_part(&c, "common.wgsl", blank_other_entries(common->second, keep), &line);
    append_part(&c, "draw.wgsl", blank_other_entries(draw_file->second, keep), &line);
    if (pick_region && draw.pick && draw.pick->position) {
        auto replace = [&](const std::string& from, const std::string& to) {
            if (const auto at = c.text.find(from); at != std::string::npos) c.text.replace(at, from.size(), to);
        };
        std::string kernel(pick_region_source());
        const std::string marker = "caliper_item_position_impl";
        kernel.replace(kernel.find(marker), marker.size(), *draw.pick->position);
        if (p.entry == "caliper_pick_region_keys") {
            // Vulkan: Naga 30 cannot emit a checked indexed atomic in SPIR-V. This pass
            // reads the piece's inputs with checked access and writes one key per item.
            // The built-in region_mask program sets the bits in the next dispatch.
            kernel += R"(
@group(3) @binding(3) var<storage, read_write> caliper_region_keys: array<u32>;
@compute @workgroup_size(64)
fn caliper_pick_region_keys(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * caliper_pick.region.w;
    if (item < caliper_pick.region.z) { caliper_region_keys[item] = caliper_region_key(item); }
}
)";
        } else {
            replace("var<storage, read> caliper_key_mask: array<u32>",
                    "var<storage, read_write> caliper_key_mask: array<atomic<u32>>");
            replace("return caliper_key_mask[i];", "return atomicLoad(&caliper_key_mask[i]);");
            kernel += R"(
@compute @workgroup_size(64)
fn caliper_pick_region(@builtin(global_invocation_id) gid: vec3<u32>) {
    let item = gid.x + gid.y * caliper_pick.region.w;
    if (item >= caliper_pick.region.z) { return; }
    let key = caliper_region_key(item);
    if (key == 0xffffffffu) { return; }
    let bit = 1u << (key & 31u);
    let previous = atomicOr(&caliper_key_mask[4u + (key >> 5u)], bit);
    if ((previous & bit) == 0u) { atomicAdd(&caliper_key_mask[1], 1u); }
}
)";
        }
        append_part(&c, "pick region", kernel, &line);
    }
    return c;
}

}  // namespace caliper_builder::programs
