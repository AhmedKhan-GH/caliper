// ============================================================================
// Font loading for the Sternbild chrome. The faces, their licences and where
// each one lives are listed in sternbild_fonts.h.
// ============================================================================

#include "ui/sternbild_fonts.h"
#include "app_paths.h"
#include "../env_gen.h"

#include <imgui.h>
#include <imgui_internal.h>   // ImFileLoadToMemory: IM_ALLOC'd bytes the atlas can own

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace fs = std::filesystem;

namespace sternbild {

namespace {

constexpr const char* k_ui_file      = "IBMPlexSansCondensed-Regular.ttf";
constexpr const char* k_mono_file    = "SourceCodePro-Regular.ttf";
constexpr const char* k_display_file = "CaliperDisplay-Regular.otf";

thread_local Fonts g_fonts;

struct DisplayKerning {
    std::unordered_map<uint32_t, uint16_t> cp_to_gid;
    std::unordered_map<uint32_t, float> gid_pair_kern;

    void clear() {
        cp_to_gid.clear();
        gid_pair_kern.clear();
    }

    float lookup(unsigned int left_cp, unsigned int right_cp) const {
        if (gid_pair_kern.empty()) return 0.0f;
        const auto lit = cp_to_gid.find(static_cast<uint32_t>(left_cp));
        if (lit == cp_to_gid.end()) return 0.0f;
        const auto rit = cp_to_gid.find(static_cast<uint32_t>(right_cp));
        if (rit == cp_to_gid.end()) return 0.0f;
        const uint32_t key = (static_cast<uint32_t>(lit->second) << 16) | rit->second;
        const auto kit = gid_pair_kern.find(key);
        return kit != gid_pair_kern.end() ? kit->second : 0.0f;
    }
};

thread_local DisplayKerning g_display_kern;

struct SfntReader {
    const unsigned char* p = nullptr;
    size_t n = 0;

    bool has(size_t at, size_t len) const { return at <= n && len <= n - at; }
    uint16_t u16(size_t at) const {
        return has(at, 2) ? static_cast<uint16_t>((uint32_t(p[at]) << 8) | p[at + 1]) : 0;
    }
    int16_t s16(size_t at) const { return static_cast<int16_t>(u16(at)); }
    uint32_t u32(size_t at) const {
        return has(at, 4) ? ((uint32_t(u16(at)) << 16) | u16(at + 2)) : 0;
    }
};

size_t popcount8(uint16_t bits) {
    size_t count = 0;
    for (unsigned i = 0; i < 8; ++i)
        count += (bits >> i) & 1u;
    return count;
}

size_t value_record_size(uint16_t vf) {
    return 2 * popcount8(vf & 0x00FFu);
}

int16_t read_x_advance(const SfntReader& r, size_t off, size_t end, uint16_t vf) {
    if ((vf & 0x0004u) == 0) return 0;
    const size_t x_adv_off = off + 2 * popcount8(vf & 0x0003u);
    if (x_adv_off + 2 > end) return 0;
    return r.s16(x_adv_off);
}

void parse_cmap(const SfntReader& r, size_t cmap_off, size_t cmap_end,
                std::unordered_map<uint32_t, uint16_t>& cp_to_gid) {
    if (cmap_off + 4 > cmap_end) return;
    const uint16_t num_tables = r.u16(cmap_off + 2);
    size_t best_sub = 0;
    uint16_t best_fmt = 0;
    int best_score = 0;
    for (uint16_t i = 0; i < num_tables; ++i) {
        const size_t rec = cmap_off + 4 + 8 * size_t(i);
        if (rec + 8 > cmap_end) break;
        const uint16_t pid = r.u16(rec);
        const uint16_t eid = r.u16(rec + 2);
        const uint32_t rel = r.u32(rec + 4);
        if (rel > cmap_end - cmap_off) continue;
        const size_t sub = cmap_off + rel;
        if (sub + 2 > cmap_end) continue;
        const uint16_t fmt = r.u16(sub);
        int score = 0;
        if (fmt == 12) {
            if ((pid == 0 && eid == 4) || (pid == 3 && eid == 10))
                score = 4;
            else if (pid == 0 || pid == 3)
                score = 3;
        } else if (fmt == 4) {
            if ((pid == 3 && eid == 1) || (pid == 0 && eid == 3))
                score = 2;
            else if (pid == 0)
                score = 1;
        }
        if (score > best_score) {
            best_score = score;
            best_sub = sub;
            best_fmt = fmt;
        }
    }
    if (best_score == 0) return;

    if (best_fmt == 4) {
        if (best_sub + 14 > cmap_end) return;
        const uint16_t seg_x2 = r.u16(best_sub + 6);
        if (seg_x2 < 2 || (seg_x2 & 1u) != 0) return;
        const size_t seg_cnt = seg_x2 / 2;
        const size_t end_off = best_sub + 14;
        if (end_off + size_t(seg_x2) * 4 + 2 > cmap_end) return;
        const size_t start_off = end_off + seg_x2 + 2;
        const size_t delta_off = start_off + seg_x2;
        const size_t range_off = delta_off + seg_x2;
        for (size_t s = 0; s < seg_cnt; ++s) {
            const uint16_t end_cp = r.u16(end_off + 2 * s);
            const uint16_t start_cp = r.u16(start_off + 2 * s);
            if (start_cp == 0xFFFFu && end_cp == 0xFFFFu) break;
            if (start_cp > end_cp) continue;
            const int16_t delta = r.s16(delta_off + 2 * s);
            const uint16_t ro = r.u16(range_off + 2 * s);
            for (uint32_t cp = start_cp; cp <= end_cp; ++cp) {
                uint16_t gid = 0;
                if (ro == 0) {
                    gid = static_cast<uint16_t>((cp + static_cast<uint32_t>(delta)) & 0xFFFFu);
                } else {
                    const size_t entry = range_off + 2 * s + ro + 2 * size_t(cp - start_cp);
                    if (entry + 2 <= cmap_end) {
                        const uint16_t raw = r.u16(entry);
                        if (raw != 0)
                            gid = static_cast<uint16_t>((raw + static_cast<uint32_t>(delta)) & 0xFFFFu);
                    }
                }
                if (gid != 0)
                    cp_to_gid[cp] = gid;
            }
        }
    } else if (best_fmt == 12) {
        if (best_sub + 16 > cmap_end) return;
        const uint32_t num_groups = r.u32(best_sub + 12);
        const size_t max_groups = (cmap_end - (best_sub + 16)) / 12;
        const size_t count = std::min<size_t>(num_groups, max_groups);
        for (size_t g = 0; g < count; ++g) {
            const size_t grp = best_sub + 16 + 12 * g;
            const uint32_t start_cp = r.u32(grp);
            const uint32_t end_cp = r.u32(grp + 4);
            const uint32_t start_gid = r.u32(grp + 8);
            if (start_cp > end_cp || end_cp > 0x10FFFFu) continue;
            for (uint32_t cp = start_cp; cp <= end_cp; ++cp) {
                const uint32_t gid = start_gid + (cp - start_cp);
                if (gid == 0 || gid > 0xFFFFu) continue;
                cp_to_gid[cp] = static_cast<uint16_t>(gid);
            }
        }
    }
}

std::vector<uint16_t> parse_coverage(const SfntReader& r, size_t cov, size_t gpos_end) {
    std::vector<uint16_t> out;
    if (cov + 4 > gpos_end) return out;
    const uint16_t fmt = r.u16(cov);
    if (fmt == 1) {
        const uint16_t count = r.u16(cov + 2);
        if (cov + 4 + 2 * size_t(count) > gpos_end) return out;
        out.resize(count);
        for (uint16_t i = 0; i < count; ++i)
            out[i] = r.u16(cov + 4 + 2 * size_t(i));
    } else if (fmt == 2) {
        const uint16_t range_cnt = r.u16(cov + 2);
        if (cov + 4 + 6 * size_t(range_cnt) > gpos_end) return out;
        for (uint16_t i = 0; i < range_cnt; ++i) {
            const size_t rec = cov + 4 + 6 * size_t(i);
            const uint16_t start_g = r.u16(rec);
            const uint16_t end_g = r.u16(rec + 2);
            const uint16_t start_idx = r.u16(rec + 4);
            if (start_g > end_g) continue;
            const size_t last_idx = size_t(start_idx) + size_t(end_g - start_g);
            if (last_idx >= 65536u) continue;
            if (out.size() <= last_idx)
                out.resize(last_idx + 1, 0);
            for (uint32_t g = start_g; g <= end_g; ++g)
                out[size_t(start_idx) + size_t(g - start_g)] = static_cast<uint16_t>(g);
        }
    }
    return out;
}

std::unordered_map<uint16_t, uint16_t> parse_class_def(const SfntReader& r, size_t cd,
                                                       size_t gpos_end) {
    std::unordered_map<uint16_t, uint16_t> out;
    if (cd + 4 > gpos_end) return out;
    const uint16_t fmt = r.u16(cd);
    if (fmt == 1) {
        if (cd + 6 > gpos_end) return out;
        const uint16_t start_g = r.u16(cd + 2);
        const uint16_t count = r.u16(cd + 4);
        if (cd + 6 + 2 * size_t(count) > gpos_end) return out;
        for (uint16_t i = 0; i < count; ++i) {
            const uint16_t cls = r.u16(cd + 6 + 2 * size_t(i));
            if (cls != 0 && uint32_t(start_g) + i <= 0xFFFFu)
                out[static_cast<uint16_t>(start_g + i)] = cls;
        }
    } else if (fmt == 2) {
        const uint16_t range_cnt = r.u16(cd + 2);
        if (cd + 4 + 6 * size_t(range_cnt) > gpos_end) return out;
        for (uint16_t i = 0; i < range_cnt; ++i) {
            const size_t rec = cd + 4 + 6 * size_t(i);
            const uint16_t start_g = r.u16(rec);
            const uint16_t end_g = r.u16(rec + 2);
            const uint16_t cls = r.u16(rec + 4);
            if (cls == 0 || start_g > end_g) continue;
            for (uint32_t g = start_g; g <= end_g; ++g)
                out[static_cast<uint16_t>(g)] = cls;
        }
    }
    return out;
}

void parse_pair_pos_subtable(const SfntReader& r, size_t sub, size_t gpos_end,
                             const std::vector<uint16_t>& mapped_gids,
                             std::unordered_set<uint32_t>& lookup_matched,
                             std::unordered_map<uint32_t, int32_t>& gid_pair_units) {
    if (sub + 10 > gpos_end) return;
    const uint16_t pos_fmt = r.u16(sub);
    const uint16_t cov_rel = r.u16(sub + 2);
    const uint16_t vf1 = r.u16(sub + 4);
    const uint16_t vf2 = r.u16(sub + 6);
    if (cov_rel > gpos_end - sub) return;

    const size_t size1 = value_record_size(vf1);
    const size_t size2 = value_record_size(vf2);
    const std::vector<uint16_t> cov_glyphs = parse_coverage(r, sub + cov_rel, gpos_end);
    if (cov_glyphs.empty()) return;

    if (pos_fmt == 1) {
        const uint16_t pair_set_count = r.u16(sub + 8);
        if (sub + 10 + 2 * size_t(pair_set_count) > gpos_end) return;
        const size_t rec_size = 2 + size1 + size2;
        const size_t limit = std::min<size_t>(pair_set_count, cov_glyphs.size());
        for (size_t i = 0; i < limit; ++i) {
            const uint16_t left_gid = cov_glyphs[i];
            if (left_gid == 0) continue;
            const uint16_t ps_rel = r.u16(sub + 10 + 2 * i);
            if (ps_rel > gpos_end - sub) continue;
            const size_t ps_off = sub + ps_rel;
            if (ps_off + 2 > gpos_end) continue;
            const uint16_t pv_count = r.u16(ps_off);
            if (size_t(pv_count) > (gpos_end - (ps_off + 2)) / rec_size) continue;
            for (uint16_t j = 0; j < pv_count; ++j) {
                const size_t rec = ps_off + 2 + size_t(j) * rec_size;
                const uint16_t right_gid = r.u16(rec);
                if (right_gid == 0) continue;
                const uint32_t key = (uint32_t(left_gid) << 16) | right_gid;
                if (!lookup_matched.insert(key).second) continue;
                const int16_t xa = read_x_advance(r, rec + 2, gpos_end, vf1);
                if (xa != 0)
                    gid_pair_units[key] += xa;
            }
        }
    } else if (pos_fmt == 2) {
        if (sub + 16 > gpos_end) return;
        const uint16_t cd1_rel = r.u16(sub + 8);
        const uint16_t cd2_rel = r.u16(sub + 10);
        const uint16_t c1_cnt = r.u16(sub + 12);
        const uint16_t c2_cnt = r.u16(sub + 14);
        if (cd1_rel > gpos_end - sub || cd2_rel > gpos_end - sub) return;
        if (c1_cnt == 0 || c2_cnt == 0) return;
        const size_t c2_rec_size = size1 + size2;
        if (c2_rec_size == 0) return;
        const size_t matrix_off = sub + 16;
        const size_t avail = gpos_end - matrix_off;
        if (size_t(c1_cnt) > avail / c2_rec_size) return;
        if (size_t(c2_cnt) > (avail / c2_rec_size) / size_t(c1_cnt)) return;

        const auto cd1 = parse_class_def(r, sub + cd1_rel, gpos_end);
        const auto cd2 = parse_class_def(r, sub + cd2_rel, gpos_end);
        for (uint16_t left_gid : cov_glyphs) {
            if (left_gid == 0) continue;
            const auto it1 = cd1.find(left_gid);
            const uint16_t c1 = it1 != cd1.end() ? it1->second : 0;
            if (c1 >= c1_cnt) continue;
            for (uint16_t right_gid : mapped_gids) {
                if (right_gid == 0) continue;
                const auto it2 = cd2.find(right_gid);
                const uint16_t c2 = it2 != cd2.end() ? it2->second : 0;
                if (c2 >= c2_cnt) continue;
                const uint32_t key = (uint32_t(left_gid) << 16) | right_gid;
                if (!lookup_matched.insert(key).second) continue;
                const size_t rec = matrix_off + (size_t(c1) * c2_cnt + c2) * c2_rec_size;
                const int16_t xa = read_x_advance(r, rec, gpos_end, vf1);
                if (xa != 0)
                    gid_pair_units[key] += xa;
            }
        }
    }
}

DisplayKerning parse_display_kerning(const unsigned char* p, size_t n) {
    DisplayKerning out;
    if (!p || n < 12) return out;
    const SfntReader r{p, n};

    const size_t dir = r.u32(0) == 0x74746366u /* ttcf */ ? r.u32(12) : 0;
    if (!r.has(dir, 12)) return out;
    const uint16_t table_count = r.u16(dir + 4);
    if (!r.has(dir + 12, 16 * size_t(table_count))) return out;

    size_t hhea_off = 0, cmap_off = 0, cmap_len = 0, gpos_off = 0, gpos_len = 0;
    for (uint16_t i = 0; i < table_count; ++i) {
        const size_t rec = dir + 12 + 16 * size_t(i);
        const uint32_t tag = r.u32(rec);
        const uint32_t off = r.u32(rec + 8);
        const uint32_t len = r.u32(rec + 12);
        if (off > n) continue;
        if (tag == 0x68686561u /* hhea */) {
            hhea_off = off;
        } else if (tag == 0x636D6170u /* cmap */) {
            cmap_off = off;
            cmap_len = len;
        } else if (tag == 0x47504F53u /* GPOS */) {
            gpos_off = off;
            gpos_len = len;
        }
    }
    if (!hhea_off || !cmap_off || !gpos_off || !r.has(hhea_off, 8)) return out;
    const int hhea_height = int(r.s16(hhea_off + 4)) - int(r.s16(hhea_off + 6));
    if (hhea_height <= 0) return out;

    const size_t cmap_end = cmap_len <= n - cmap_off ? cmap_off + cmap_len : n;
    const size_t gpos_end = gpos_len <= n - gpos_off ? gpos_off + gpos_len : n;
    parse_cmap(r, cmap_off, cmap_end, out.cp_to_gid);
    if (out.cp_to_gid.empty()) return out;

    if (gpos_off + 10 > gpos_end || r.u16(gpos_off) != 1) return out;
    const uint16_t fl_rel = r.u16(gpos_off + 6);
    const uint16_t ll_rel = r.u16(gpos_off + 8);
    if (fl_rel > gpos_end - gpos_off || ll_rel > gpos_end - gpos_off) return out;
    const size_t fl_off = gpos_off + fl_rel;
    const size_t ll_off = gpos_off + ll_rel;
    if (fl_off + 2 > gpos_end || ll_off + 2 > gpos_end) return out;

    const uint16_t lookup_count = r.u16(ll_off);
    if (ll_off + 2 + 2 * size_t(lookup_count) > gpos_end) return out;

    std::vector<uint16_t> kern_lookups;
    const uint16_t feature_count = r.u16(fl_off);
    if (fl_off + 2 + 6 * size_t(feature_count) <= gpos_end) {
        for (uint16_t i = 0; i < feature_count; ++i) {
            const size_t rec = fl_off + 2 + 6 * size_t(i);
            if (r.u32(rec) != 0x6B65726Eu /* kern */) continue;
            const uint16_t f_rel = r.u16(rec + 4);
            if (f_rel > gpos_end - fl_off) continue;
            const size_t f_off = fl_off + f_rel;
            if (f_off + 4 > gpos_end) continue;
            const uint16_t f_lcnt = r.u16(f_off + 2);
            if (f_off + 4 + 2 * size_t(f_lcnt) > gpos_end) continue;
            for (uint16_t k = 0; k < f_lcnt; ++k) {
                const uint16_t idx = r.u16(f_off + 4 + 2 * size_t(k));
                if (idx < lookup_count)
                    kern_lookups.push_back(idx);
            }
        }
    }
    if (kern_lookups.empty()) return out;
    std::sort(kern_lookups.begin(), kern_lookups.end());
    kern_lookups.erase(std::unique(kern_lookups.begin(), kern_lookups.end()), kern_lookups.end());

    std::vector<uint16_t> mapped_gids;
    mapped_gids.reserve(out.cp_to_gid.size());
    for (const auto& kv : out.cp_to_gid)
        mapped_gids.push_back(kv.second);
    std::sort(mapped_gids.begin(), mapped_gids.end());
    mapped_gids.erase(std::unique(mapped_gids.begin(), mapped_gids.end()), mapped_gids.end());

    std::unordered_map<uint32_t, int32_t> gid_pair_units;
    for (uint16_t lookup_idx : kern_lookups) {
        const uint16_t l_rel = r.u16(ll_off + 2 + 2 * size_t(lookup_idx));
        if (l_rel > gpos_end - ll_off) continue;
        const size_t l_off = ll_off + l_rel;
        if (l_off + 6 > gpos_end) continue;
        const uint16_t l_type = r.u16(l_off);
        const uint16_t sub_cnt = r.u16(l_off + 4);
        if (l_type != 2 && l_type != 9) continue;
        if (l_off + 6 + 2 * size_t(sub_cnt) > gpos_end) continue;

        std::unordered_set<uint32_t> lookup_matched;
        for (uint16_t j = 0; j < sub_cnt; ++j) {
            const uint16_t s_rel = r.u16(l_off + 6 + 2 * size_t(j));
            if (s_rel > gpos_end - l_off) continue;
            const size_t s_off = l_off + s_rel;
            if (l_type == 9) {
                if (s_off + 8 > gpos_end) continue;
                if (r.u16(s_off) != 1 || r.u16(s_off + 2) != 2) continue;
                const uint32_t ext_rel = r.u32(s_off + 4);
                if (ext_rel > gpos_end - s_off) continue;
                parse_pair_pos_subtable(r, s_off + ext_rel, gpos_end, mapped_gids,
                                        lookup_matched, gid_pair_units);
            } else {
                parse_pair_pos_subtable(r, s_off, gpos_end, mapped_gids,
                                        lookup_matched, gid_pair_units);
            }
        }
    }

    const float inv_height = 1.0f / static_cast<float>(hhea_height);
    for (const auto& kv : gid_pair_units) {
        if (kv.second != 0)
            out.gid_pair_kern[kv.first] = static_cast<float>(kv.second) * inv_height;
    }
    return out;
}

// Every directory default_font_paths() tried when none held the UI face, so the
// not-found message can name the whole search rather than an empty path.
thread_local std::string g_searched;

bool is_file(const fs::path& path) {
    std::error_code ec;
    return fs::is_regular_file(path, ec);
}

// Vertical metrics as fractions of the ImGui size. stb_truetype, and so ImGui,
// scales a face so its hhea ascender-to-descender height equals the requested
// size, where a browser scales the em. Zero when a table cannot be read.
struct FaceMetrics {
    float em  = 0.0f;   // head unitsPerEm
    float cap = 0.0f;   // OS/2 sCapHeight (OS/2 version 2 and later)
};

FaceMetrics face_metrics(const unsigned char* p, size_t n) {
    auto u16 = [&](size_t at) -> uint32_t {
        return at + 2 <= n ? uint32_t(p[at]) << 8 | p[at + 1] : 0;
    };
    auto u32 = [&](size_t at) -> uint32_t { return u16(at) << 16 | u16(at + 2); };

    // A collection (Menlo.ttc) starts with its own header; read the first face,
    // which is the one ImGui loads with the default FontNo of 0.
    const size_t dir = u32(0) == 0x74746366 /* ttcf */ ? u32(12) : 0;
    size_t head = 0, hhea = 0, os2 = 0;
    for (uint32_t i = 0, count = u16(dir + 4); i < count; i++) {
        const size_t rec = dir + 12 + 16 * size_t(i);
        if (u32(rec) == 0x68656164 /* head */) head = u32(rec + 8);
        if (u32(rec) == 0x68686561 /* hhea */) hhea = u32(rec + 8);
        if (u32(rec) == 0x4F532F32 /* OS/2 */) os2 = u32(rec + 8);
    }
    FaceMetrics m;
    const int height = hhea ? int16_t(u16(hhea + 4)) - int16_t(u16(hhea + 6)) : 0;
    if (height <= 0) return m;
    if (head) m.em = float(u16(head + 18)) / float(height);
    if (os2 && u16(os2) >= 2) m.cap = float(int16_t(u16(os2 + 88))) / float(height);
    if (m.cap < 0.0f) m.cap = 0.0f;
    return m;
}

// A face's bytes, allocated by ImGui because the atlas takes ownership: 1.92
// keeps source data for the atlas lifetime and frees it with IM_FREE.
struct FaceFile {
    void* data = nullptr;
    int   size = 0;
    FaceMetrics metrics;
};

FaceFile read_face(const std::string& path) {
    FaceFile face;
    if (path.empty()) return face;
    size_t size = 0;
    void* data = ImFileLoadToMemory(path.c_str(), "rb", &size);
    // AddFontFromMemoryTTF asserts on anything this small; treat it as absent.
    if (!data || size <= 100) {
        ImGui::MemFree(data);
        return face;
    }
    face.data = data;
    face.size = int(size);
    face.metrics = face_metrics(static_cast<const unsigned char*>(data), size);
    return face;
}

ImFontConfig face_config() {
    ImFontConfig cfg;
    // Fractional advances keep PushFont(font, size) exact at every size, and
    // snapping would also switch off horizontal oversampling. OversampleH stays
    // at the 1.92 auto value, already 2x below a 36 px raster: every size we
    // draw, at 1x and on Retina. Hinting and glyph ranges stay at defaults;
    // 1.92 loads glyphs on demand.
    cfg.PixelSnapH = false;
    return cfg;
}

// Hands the bytes to the atlas, which owns them from here on (also on failure:
// AddFont's rollback frees them).
ImFont* add_face(ImFontAtlas* atlas, const FaceFile& face, const std::string& path,
                 float size, ImFontConfig cfg) {
    std::snprintf(cfg.Name, sizeof(cfg.Name), "%s",
                  fs::path(path).filename().string().c_str());
    return atlas->AddFontFromMemoryTTF(face.data, face.size, size, &cfg);
}

// Plex Sans Condensed and Source Code Pro lack the macOS key glyphs the landing
// puts in key hints: U+2318 (command), U+23CE (return), U+21E7 (shift). A
// system face merged behind each supplies them. Only macOS is covered; other
// platforms get no fallback and should spell those keys out.
std::string find_symbol_face() {
#ifdef __APPLE__
    for (const char* path : {"/System/Library/Fonts/Apple Symbols.ttf",
                             "/System/Library/Fonts/Supplemental/Apple Symbols.ttf",
                             "/System/Library/Fonts/Menlo.ttc"}) {
        if (is_file(path)) return path;
    }
    std::cerr << "[fonts] neither Apple Symbols nor Menlo found; U+2318, U+23CE"
                 " and U+21E7 will not render" << std::endl;
#endif
    return {};
}

// Merges the symbol face into the font added last, so it must directly follow
// its primary. ImGui searches a font's sources in order, so the primary still
// draws every glyph it has and the fallback only fills the gaps.
void merge_symbols(ImFontAtlas* atlas, float base_size, const FaceMetrics& base,
                   const std::string& path) {
    FaceFile face = read_face(path);
    if (!face.data) return;
    const FaceMetrics& sym = face.metrics;
    ImFontConfig cfg = face_config();
    cfg.MergeMode = true;
    // Size the fallback so its capitals match the primary's. Apple Symbols draws
    // its key glyphs at about its cap height, and matching the em instead left
    // U+23CE some 5 px tall beside 8 px capitals at size 15. The em is the
    // fallback when a face has no cap height; 0 keeps the primary's scale.
    float size = 0.0f;
    if (base.cap > 0.0f && sym.cap > 0.0f)
        size = base_size * base.cap / sym.cap;
    else if (base.em > 0.0f && sym.em > 0.0f)
        size = base_size * base.em / sym.em;
    // No GlyphOffset: ImGui sets every merged glyph on the primary's baseline
    // (the primary's ascent plus the glyph's own baseline-relative box), so the
    // baselines already agree. At size 15 U+2318 ends 0.5 px below it and
    // U+23CE 0.5 px above, by design; an offset (rounded to whole pixels)
    // would move both the same way.
    add_face(atlas, face, path, size, cfg);
}

ImFont* load_face(ImFontAtlas* atlas, const std::string& path, float size,
                  const std::string& symbols = {}) {
    FaceFile face = read_face(path);
    if (!face.data) return nullptr;
    ImFont* font = add_face(atlas, face, path, size, face_config());
    if (font && !symbols.empty()) merge_symbols(atlas, size, face.metrics, symbols);
    return font;
}

}  // namespace

FontPaths default_font_paths() {
    FontPaths paths;

    std::vector<std::string> candidates;
    if (const char* env = std::getenv(caliper_env::kFontsDir); env && *env)
        candidates.emplace_back(env);
    if (const std::string dir = caliper::executable_dir(); !dir.empty()) {
        const fs::path exe(dir);
        candidates.push_back((exe.parent_path() / "Resources" / "fonts").lexically_normal().string());
        candidates.push_back((exe / "assets" / "fonts").string());
    }
#ifdef CALIPER_TOKEN_FONTS_DIR
    const char* token_fonts = CALIPER_TOKEN_FONTS_DIR;
    if (token_fonts[0] != '\0')
        candidates.emplace_back(token_fonts);
#endif

    // First directory that really holds the UI face: a stale or half-copied
    // directory earlier in the order must not shadow a good one after it.
    for (const std::string& dir : candidates) {
        if (is_file(fs::path(dir) / k_ui_file)) {
            paths.assets_dir = dir;
            break;
        }
    }
    g_searched.clear();
    if (paths.assets_dir.empty()) {
        for (const std::string& dir : candidates)
            g_searched += (g_searched.empty() ? "" : ", ") + dir;
    }

    if (const char* env = std::getenv(caliper_env::kDisplayFont); env && *env) {
        paths.display_font = env;
    } else {
        if (!paths.assets_dir.empty()) {
            const fs::path in_assets = fs::path(paths.assets_dir) / k_display_file;
            if (is_file(in_assets))
                paths.display_font = in_assets.string();
        }
        if (paths.display_font.empty()) {
            for (const std::string& dir : candidates) {
                if (dir == paths.assets_dir)
                    continue;
                const fs::path candidate = fs::path(dir) / k_display_file;
                if (is_file(candidate)) {
                    paths.display_font = candidate.string();
                    break;
                }
            }
        }
        if (paths.display_font.empty() && !paths.assets_dir.empty())
            paths.display_font = (fs::path(paths.assets_dir) / k_display_file).string();
    }
    return paths;
}

bool load_fonts(const FontPaths& paths) {
    ImGuiIO& io = ImGui::GetIO();
    ImFontAtlas* atlas = io.Fonts;
    g_fonts = Fonts{};
    g_display_kern.clear();

    auto in_assets = [&](const char* file) {
        // An empty directory means none was found; never fall back to the cwd.
        return paths.assets_dir.empty() ? std::string()
                                        : (fs::path(paths.assets_dir) / file).string();
    };
    const std::string symbols = find_symbol_face();

    // UI first: if it is missing, the built-in font must be the atlas's first
    // font, which ImGui uses as the default while io.FontDefault is null.
    g_fonts.ui = load_face(atlas, in_assets(k_ui_file), font_size::ui, symbols);
    if (!g_fonts.ui && atlas->Fonts.empty())
        atlas->AddFontDefault();
    g_fonts.mono = load_face(atlas, in_assets(k_mono_file), font_size::mono, symbols);
    if (!paths.display_font.empty()) {
        FaceFile display_face = read_face(paths.display_font);
        if (display_face.data) {
            DisplayKerning kern = parse_display_kerning(
                static_cast<const unsigned char*>(display_face.data),
                static_cast<size_t>(display_face.size));
            g_fonts.display = add_face(atlas, display_face, paths.display_font,
                                       font_size::display, face_config());
            if (g_fonts.display)
                g_display_kern = std::move(kern);
        }
    }

    if (g_fonts.ui) io.FontDefault = g_fonts.ui;

    if (!g_fonts.ok()) {
        std::string missing = g_fonts.ui ? "" : k_ui_file;
        if (!g_fonts.mono)
            missing += (missing.empty() ? "" : ", ") + std::string(k_mono_file);
        std::string where = paths.assets_dir;
        if (where.empty()) where = g_searched.empty() ? "(no directory)" : g_searched;
        std::cerr << "[fonts] " << missing << " not found in " << where
                  << "; using ImGui's built-in font (set " << caliper_env::kFontsDir << ")"
                  << std::endl;
    }
    if (!g_fonts.display && !paths.display_font.empty()) {
        std::cerr << "[fonts] Caliper Display not found at "
                  << paths.display_font
                  << "; the wordmark uses the UI face" << std::endl;
    }
    return g_fonts.ok();
}

bool load_fonts_from_memory(const void* ui_ttf, size_t ui_size, const void* mono_ttf,
                            size_t mono_size) {
    ImGuiIO& io = ImGui::GetIO();
    ImFontAtlas* atlas = io.Fonts;
    g_fonts = Fonts{};
    g_display_kern.clear();
    // The atlas owns and frees what it is given, so each face gets an
    // ImGui-allocated copy, as read_face() would have read it.
    auto add = [&](const void* bytes, size_t size, const char* name, float px) -> ImFont* {
        if (!bytes || size <= 100) return nullptr;
        FaceFile face;
        face.data = ImGui::MemAlloc(size);
        std::memcpy(face.data, bytes, size);
        face.size = int(size);
        face.metrics = face_metrics(static_cast<const unsigned char*>(bytes), size);
        return add_face(atlas, face, name, px, face_config());
    };
    g_fonts.ui = add(ui_ttf, ui_size, k_ui_file, font_size::ui);
    if (!g_fonts.ui && atlas->Fonts.empty()) atlas->AddFontDefault();
    g_fonts.mono = add(mono_ttf, mono_size, k_mono_file, font_size::mono);
    if (g_fonts.ui) io.FontDefault = g_fonts.ui;
    return g_fonts.ok();
}

void release_fonts() {
    g_fonts = {};
    g_display_kern.clear();
}

const Fonts& fonts() { return g_fonts; }

float display_kern(unsigned int left_cp, unsigned int right_cp) {
    return g_fonts.display ? g_display_kern.lookup(left_cp, right_cp) : 0.0f;
}

std::string escape_missing_glyphs(ImFont* font, const std::string& text) {
    bool all_ascii = true;
    for (const unsigned char c : text) {
        if (c >= 0x80u) {
            all_ascii = false;
            break;
        }
    }
    if (all_ascii) return text;

    if (!font && ImGui::GetCurrentContext()) {
        font = ImGui::GetFont();
        ImGuiIO& io = ImGui::GetIO();
        if (!font) font = io.FontDefault;
        if (!font && io.Fonts && !io.Fonts->Fonts.empty()) font = io.Fonts->Fonts[0];
    }

    static constexpr char kHex[] = "0123456789abcdef";
    auto append_u4 = [](std::string& dst, std::uint32_t value) {
        dst += "\\u";
        dst += kHex[(value >> 12) & 0xFu];
        dst += kHex[(value >> 8) & 0xFu];
        dst += kHex[(value >> 4) & 0xFu];
        dst += kHex[value & 0xFu];
    };
    auto append_x2 = [](std::string& dst, unsigned char byte) {
        dst += "\\x";
        dst += kHex[(byte >> 4) & 0xFu];
        dst += kHex[byte & 0xFu];
    };

    std::string out;
    out.reserve(text.size() + 16);
    for (std::size_t i = 0; i < text.size();) {
        const unsigned char c = static_cast<unsigned char>(text[i]);
        if (c < 0x80u) {
            out.push_back(static_cast<char>(c));
            ++i;
            continue;
        }

        std::size_t len = 0;
        std::uint32_t cp = 0;
        std::uint32_t min_cp = 0;
        if ((c & 0xE0u) == 0xC0u) {
            len = 2;
            cp = c & 0x1Fu;
            min_cp = 0x80u;
        } else if ((c & 0xF0u) == 0xE0u) {
            len = 3;
            cp = c & 0x0Fu;
            min_cp = 0x800u;
        } else if ((c & 0xF8u) == 0xF0u) {
            len = 4;
            cp = c & 0x07u;
            min_cp = 0x10000u;
        } else {
            append_x2(out, c);
            ++i;
            continue;
        }

        bool ok = (i + len <= text.size());
        for (std::size_t k = 1; ok && k < len; ++k) {
            const unsigned char d = static_cast<unsigned char>(text[i + k]);
            if ((d & 0xC0u) != 0x80u) {
                ok = false;
            } else {
                cp = (cp << 6) | (d & 0x3Fu);
            }
        }
        if (!ok || cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
            append_x2(out, c);
            ++i;
            continue;
        }

        const bool has_glyph = font != nullptr && font->OwnerAtlas != nullptr &&
                               cp <= static_cast<std::uint32_t>(IM_UNICODE_CODEPOINT_MAX) &&
                               font->IsGlyphInFont(static_cast<ImWchar>(cp));
        if (has_glyph) {
            out.append(text, i, len);
        } else if (cp <= 0xFFFFu) {
            append_u4(out, cp);
        } else {
            const std::uint32_t u = cp - 0x10000u;
            append_u4(out, 0xD800u + (u >> 10));
            append_u4(out, 0xDC00u + (u & 0x3FFu));
        }
        i += len;
    }
    return out;
}

}  // namespace sternbild
