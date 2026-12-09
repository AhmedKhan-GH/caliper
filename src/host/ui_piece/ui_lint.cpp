#include "ui_piece/ui_vm_internal.h"

#include "caliper_codes.gen.h"

#include "Luau/Ast.h"
#include "Luau/Parser.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace caliper_ui {
namespace {

constexpr const char* kSrcReadability = "docs/agents/instrument-design.md#layout-and-readability";
constexpr const char* kSrcTextSizeMin = "ISO 9241-303:2011; docs/agents/instrument-design.md#layout-and-readability";
constexpr const char* kSrcChartStack =
    "Tufte, The Visual Display of Quantitative Information, 2001; docs/agents/instrument-design.md#dashboard-patterns-to-avoid";
constexpr const char* kSrcDirectManip =
    "Shneiderman, IEEE Computer 16(8):57-69, 1983; docs/agents/instrument-design.md#dashboard-patterns-to-avoid";
constexpr const char* kSrcRealTensors = "docs/agents/instrument-design.md#real-tensors-and-published-methods";

Luau::AstExpr* unwrap_group(Luau::AstExpr* expr) {
    while (expr != nullptr) {
        if (auto* g = expr->as<Luau::AstExprGroup>()) {
            expr = g->expr;
        } else if (auto* ta = expr->as<Luau::AstExprTypeAssertion>()) {
            expr = ta->expr;
        } else {
            break;
        }
    }
    return expr;
}

std::optional<std::string_view> extract_const_string(Luau::AstExpr* expr) {
    expr = unwrap_group(expr);
    if (!expr) return std::nullopt;
    if (auto* s = expr->as<Luau::AstExprConstantString>()) {
        return std::string_view(s->value.data, s->value.size);
    }
    return std::nullopt;
}

std::optional<double> extract_const_number(Luau::AstExpr* expr) {
    expr = unwrap_group(expr);
    if (!expr) return std::nullopt;
    if (auto* n = expr->as<Luau::AstExprConstantNumber>()) {
        if (std::isfinite(n->value)) return n->value;
        return std::nullopt;
    }
    if (auto* u = expr->as<Luau::AstExprUnary>()) {
        if (u->op == Luau::AstExprUnary::Op::Minus) {
            if (auto inner = extract_const_number(u->expr)) return -(*inner);
        }
    }
    return std::nullopt;
}

bool is_numeric_constant_leaf(Luau::AstExpr* expr, int depth = 0) {
    if (depth >= 16) return false;
    expr = unwrap_group(expr);
    if (!expr) return false;
    if (expr->is<Luau::AstExprConstantNumber>()) return true;
    if (auto* u = expr->as<Luau::AstExprUnary>()) {
        if (u->op == Luau::AstExprUnary::Op::Minus) {
            return is_numeric_constant_leaf(u->expr, depth + 1);
        }
    }
    return false;
}

std::optional<bool> extract_const_bool(Luau::AstExpr* expr) {
    expr = unwrap_group(expr);
    if (!expr) return std::nullopt;
    if (auto* b = expr->as<Luau::AstExprConstantBool>()) return b->value;
    return std::nullopt;
}

struct ApiCall {
    std::string_view table;
    std::string_view method;
};

std::optional<ApiCall> match_api_call(Luau::AstExprCall* call) {
    if (!call || !call->func) return std::nullopt;
    Luau::AstExpr* fn = unwrap_group(call->func);
    if (!fn) return std::nullopt;
    if (auto* idx = fn->as<Luau::AstExprIndexName>()) {
        Luau::AstExpr* base = unwrap_group(idx->expr);
        if (auto* glob = base ? base->as<Luau::AstExprGlobal>() : nullptr) {
            if (glob->name.value && idx->index.value) {
                return ApiCall{glob->name.value, idx->index.value};
            }
        }
    } else if (auto* idx_expr = fn->as<Luau::AstExprIndexExpr>()) {
        Luau::AstExpr* base = unwrap_group(idx_expr->expr);
        if (auto* glob = base ? base->as<Luau::AstExprGlobal>() : nullptr) {
            if (auto key = extract_const_string(idx_expr->index); key && glob->name.value) {
                return ApiCall{glob->name.value, *key};
            }
        }
    }
    return std::nullopt;
}

const Luau::AstLocal* root_local_of_expr(Luau::AstExpr* expr) {
    expr = unwrap_group(expr);
    while (expr != nullptr) {
        if (auto* loc = expr->as<Luau::AstExprLocal>()) return loc->local;
        if (auto* idx = expr->as<Luau::AstExprIndexName>()) {
            expr = unwrap_group(idx->expr);
        } else if (auto* idx_e = expr->as<Luau::AstExprIndexExpr>()) {
            expr = unwrap_group(idx_e->expr);
        } else {
            return nullptr;
        }
    }
    return nullptr;
}

std::string format_number(double v) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.1f", v);
    return std::string(buf);
}

bool is_visual_api_call(const ApiCall& api) {
    if (api.table == "ui") {
        return api.method != "avail_size" && api.method != "set_cursor_pos" && api.method != "set_next_width" &&
               api.method != "text_width" && api.method != "frame_height" && api.method != "text_line_height" &&
               api.method != "item_hovered" && api.method != "item_deactivated_after_edit" &&
               api.method != "disabled";
    }
    if (api.table == "plot") {
        return api.method == "begin" || api.method == "line" || api.method == "scatter" || api.method == "scatter3d" || api.method == "bars" ||
               api.method == "shaded" || api.method == "vline" || api.method == "hline" || api.method == "heatmap" ||
               api.method == "drag_line_x" || api.method == "drag_line_y" || api.method == "drag_point" ||
               api.method == "drag_rect" || api.method == "draw_line" || api.method == "draw_rect" ||
               api.method == "draw_rect_filled" || api.method == "draw_circle" || api.method == "draw_circle_filled" ||
               api.method == "draw_text";
    }
    if (api.table == "canvas") {
        return api.method != "input" && api.method != "local_pointer" && api.method != "hit" &&
               api.method != "to_local" && api.method != "to_screen" && api.method != "text_size" &&
               api.method != "finish" && api.method != "push_transform" && api.method != "pop_transform" &&
               api.method != "reset_transform" && api.method != "translate" && api.method != "rotate" &&
               api.method != "scale" && api.method != "set_space" && api.method != "get_space" &&
               api.method != "with_space" && api.method != "mark";
    }
    if (api.table == "scene") {
        return api.method == "begin" || api.method == "points" || api.method == "lines" || api.method == "draw_line" ||
               api.method == "draw_rect" || api.method == "draw_rect_filled" || api.method == "draw_circle" ||
               api.method == "draw_circle_filled" || api.method == "draw_text";
    }
    if (api.table == "axis") {
        return api.method == "draw_x" || api.method == "draw_y";
    }
    if (api.table == "colorbar" || api.table == "legend" || api.table == "class_bars" || api.table == "tensor_view") {
        return api.method == "draw";
    }
    return false;
}

bool is_state_read_call(const ApiCall& api) {
    if (api.table == "state")
        return api.method == "get";
    if (api.table == "state_typed") {
        return api.method == "number" || api.method == "int" || api.method == "bool" || api.method == "str" ||
               api.method == "numbers";
    }
    return false;
}

bool is_text_api_call(const ApiCall& api) {
    if (api.table == "ui") {
        return api.method == "text" || api.method == "text_muted" || api.method == "text_mono";
    }
    if (api.table == "canvas") {
        return api.method == "text" || api.method == "text_size";
    }
    if (api.table == "plot") {
        return api.method == "draw_text";
    }
    if (api.table == "scene") {
        return api.method == "draw_text";
    }
    return false;
}

bool is_plot_drag_call(const ApiCall& api) {
    return api.table == "plot" && (api.method == "drag_line_x" || api.method == "drag_line_y" ||
                                   api.method == "drag_point" || api.method == "drag_rect");
}

bool is_slider_call(const ApiCall& api) {
    return api.table == "ui" && (api.method == "slider" || api.method == "slider_int" || api.method == "range");
}

bool is_run_mutation_command(std::string_view cmd_name) {
    return cmd_name == "run.pause" || cmd_name == "run.set_param" || cmd_name == "run.start" ||
           cmd_name == "run.stop" || cmd_name == "run.fork";
}

bool is_layout_callback_call(const ApiCall& api) {
    return api.table == "ui" && (api.method == "row" || api.method == "column" || api.method == "group" ||
                                 api.method == "indent" || api.method == "disabled" || api.method == "scroll" ||
                                 api.method == "area" || api.method == "field_row");
}

bool is_canvas_vector_draw_method(std::string_view method) {
    return method == "line" || method == "rect" || method == "rect_filled" || method == "rounded_rect" ||
           method == "rounded_rect_filled" || method == "circle" || method == "circle_filled" ||
           method == "ellipse" || method == "ellipse_filled" || method == "polygon" || method == "polyline" ||
           method == "bezier_cubic" || method == "bezier_quad" || method == "move_to" || method == "line_to" ||
           method == "quad_to" || method == "cubic_to" || method == "arc" || method == "fill" || method == "stroke" ||
           method == "image" || method == "text" || method == "mark";
}

bool is_geometric_draw_call(const ApiCall& api) {
    if (api.table == "ui") return api.method == "image";
    if (api.table == "canvas") {
        return api.method == "begin" || api.method == "reserve" || is_canvas_vector_draw_method(api.method) ||
               api.method == "translate" || api.method == "rotate" || api.method == "scale" ||
               api.method == "drag" || api.method == "brush" || api.method == "lasso";
    }
    if (api.table == "scene") {
        return api.method == "begin" || api.method == "points" || api.method == "lines" || api.method == "draw_line" ||
               api.method == "draw_rect" || api.method == "draw_rect_filled" || api.method == "draw_circle" ||
               api.method == "draw_circle_filled" || api.method == "draw_text";
    }
    if (api.table == "plot") {
        return api.method == "begin" || api.method == "line" || api.method == "scatter" || api.method == "scatter3d" || api.method == "bars" ||
               api.method == "shaded" || api.method == "vline" || api.method == "hline" || api.method == "heatmap" ||
               api.method == "drag_line_x" || api.method == "drag_line_y" || api.method == "drag_point" ||
               api.method == "drag_rect" || api.method == "draw_line" || api.method == "draw_rect" ||
               api.method == "draw_rect_filled" || api.method == "draw_circle" || api.method == "draw_circle_filled" ||
               api.method == "draw_text";
    }
    if (api.table == "axis") {
        return api.method == "draw_x" || api.method == "draw_y";
    }
    if (api.table == "colorbar" || api.table == "legend" || api.table == "class_bars" || api.table == "tensor_view") {
        return api.method == "draw";
    }
    return false;
}

bool is_continuous_pointer_field(std::string_view field) {
    return field == "down" || field == "dragging" || field == "pressed" || field == "wheel" || field == "wheel_x" ||
           field == "buttons_down" || field == "buttons_pressed";
}

struct TableSizeLiteral {
    double size = 0.0;
    Luau::Location loc;
};

std::optional<TableSizeLiteral> find_table_size_literal(Luau::AstExprTable* tbl) {
    if (!tbl) return std::nullopt;
    for (const Luau::AstExprTable::Item& item : tbl->items) {
        if ((item.kind == Luau::AstExprTable::Item::Kind::Record ||
             item.kind == Luau::AstExprTable::Item::Kind::General) &&
            item.key != nullptr) {
            if (auto key = extract_const_string(item.key); key && *key == "size") {
                if (auto val = extract_const_number(item.value)) {
                    return TableSizeLiteral{*val, item.value->location};
                }
            }
        }
    }
    return std::nullopt;
}

std::optional<bool> find_table_bool_field(Luau::AstExprTable* tbl, std::string_view field) {
    if (!tbl) return std::nullopt;
    for (const Luau::AstExprTable::Item& item : tbl->items) {
        if ((item.kind == Luau::AstExprTable::Item::Kind::Record ||
             item.kind == Luau::AstExprTable::Item::Kind::General) &&
            item.key != nullptr) {
            if (auto key = extract_const_string(item.key); key && *key == field) {
                return extract_const_bool(item.value);
            }
        }
    }
    return std::nullopt;
}

std::optional<std::string_view> find_table_string_field(Luau::AstExprTable* tbl, std::string_view field) {
    if (!tbl) return std::nullopt;
    for (const Luau::AstExprTable::Item& item : tbl->items) {
        if ((item.kind == Luau::AstExprTable::Item::Kind::Record ||
             item.kind == Luau::AstExprTable::Item::Kind::General) &&
            item.key != nullptr) {
            if (auto key = extract_const_string(item.key); key && *key == field) {
                return extract_const_string(item.value);
            }
        }
    }
    return std::nullopt;
}

bool table_has_field(Luau::AstExprTable* tbl, std::string_view field) {
    if (!tbl) return false;
    for (const Luau::AstExprTable::Item& item : tbl->items) {
        if ((item.kind == Luau::AstExprTable::Item::Kind::Record ||
             item.kind == Luau::AstExprTable::Item::Kind::General) &&
            item.key != nullptr) {
            if (auto key = extract_const_string(item.key); key && *key == field) {
                return true;
            }
        }
    }
    return false;
}

// Pass 1: collect local/global/table-member functions, helper wrappers around state.get/state.set,
// and constant table literals with `size = <number>`.
struct FunctionCollector : Luau::AstVisitor {
    std::unordered_map<const Luau::AstLocal*, Luau::AstExprFunction*> local_funcs;
    std::unordered_map<std::string, Luau::AstExprFunction*> global_funcs;
    std::unordered_map<const Luau::AstLocal*, std::unordered_map<std::string, Luau::AstExprFunction*>> member_funcs;
    std::unordered_map<std::string, std::unordered_map<std::string, Luau::AstExprFunction*>> global_member_funcs;
    std::unordered_map<const Luau::AstLocal*, TableSizeLiteral> local_table_sizes;
    Luau::AstExprFunction* exported_draw = nullptr;
    Luau::Location draw_location;
    bool has_draw_location = false;

    Luau::AstExprFunction* resolve_func_expr(Luau::AstExpr* expr) const {
        expr = unwrap_group(expr);
        if (!expr) return nullptr;
        if (auto* fn = expr->as<Luau::AstExprFunction>()) {
            return fn;
        }
        if (auto* loc = expr->as<Luau::AstExprLocal>()) {
            if (loc->local) {
                if (auto it = local_funcs.find(loc->local); it != local_funcs.end()) {
                    return it->second;
                }
            }
            return nullptr;
        }
        if (auto* glob = expr->as<Luau::AstExprGlobal>()) {
            if (glob->name.value) {
                if (auto it = global_funcs.find(glob->name.value); it != global_funcs.end()) {
                    return it->second;
                }
            }
            return nullptr;
        }
        if (auto* idx = expr->as<Luau::AstExprIndexName>()) {
            Luau::AstExpr* base = unwrap_group(idx->expr);
            if (!base || !idx->index.value) return nullptr;
            if (auto* loc = base->as<Luau::AstExprLocal>(); loc && loc->local) {
                if (auto tit = member_funcs.find(loc->local); tit != member_funcs.end()) {
                    if (auto fit = tit->second.find(idx->index.value); fit != tit->second.end()) {
                        return fit->second;
                    }
                }
            } else if (auto* glob = base->as<Luau::AstExprGlobal>(); glob && glob->name.value) {
                if (auto tit = global_member_funcs.find(glob->name.value); tit != global_member_funcs.end()) {
                    if (auto fit = tit->second.find(idx->index.value); fit != tit->second.end()) {
                        return fit->second;
                    }
                }
            }
            return nullptr;
        }
        if (auto* idx_e = expr->as<Luau::AstExprIndexExpr>()) {
            Luau::AstExpr* base = unwrap_group(idx_e->expr);
            auto key = extract_const_string(idx_e->index);
            if (!base || !key) return nullptr;
            const std::string key_str(*key);
            if (auto* loc = base->as<Luau::AstExprLocal>(); loc && loc->local) {
                if (auto tit = member_funcs.find(loc->local); tit != member_funcs.end()) {
                    if (auto fit = tit->second.find(key_str); fit != tit->second.end()) {
                        return fit->second;
                    }
                }
            } else if (auto* glob = base->as<Luau::AstExprGlobal>(); glob && glob->name.value) {
                if (auto tit = global_member_funcs.find(glob->name.value); tit != global_member_funcs.end()) {
                    if (auto fit = tit->second.find(key_str); fit != tit->second.end()) {
                        return fit->second;
                    }
                }
            }
            return nullptr;
        }
        return nullptr;
    }

    void record_target_func(Luau::AstExpr* target, Luau::AstExprFunction* fn) {
        target = unwrap_group(target);
        if (!target || !fn) return;
        if (auto* glob = target->as<Luau::AstExprGlobal>(); glob && glob->name.value) {
            global_funcs[glob->name.value] = fn;
        } else if (auto* loc = target->as<Luau::AstExprLocal>(); loc && loc->local) {
            local_funcs[loc->local] = fn;
        } else if (auto* idx = target->as<Luau::AstExprIndexName>(); idx && idx->index.value) {
            Luau::AstExpr* base = unwrap_group(idx->expr);
            if (auto* loc = base ? base->as<Luau::AstExprLocal>() : nullptr; loc && loc->local) {
                member_funcs[loc->local][idx->index.value] = fn;
            } else if (auto* glob = base ? base->as<Luau::AstExprGlobal>() : nullptr; glob && glob->name.value) {
                global_member_funcs[glob->name.value][idx->index.value] = fn;
            }
        } else if (auto* idx_e = target->as<Luau::AstExprIndexExpr>()) {
            Luau::AstExpr* base = unwrap_group(idx_e->expr);
            if (auto key = extract_const_string(idx_e->index); base && key) {
                if (auto* loc = base->as<Luau::AstExprLocal>(); loc && loc->local) {
                    member_funcs[loc->local][std::string(*key)] = fn;
                } else if (auto* glob = base->as<Luau::AstExprGlobal>(); glob && glob->name.value) {
                    global_member_funcs[glob->name.value][std::string(*key)] = fn;
                }
            }
        }
    }

    void record_table_member_funcs(const Luau::AstLocal* tbl_local, Luau::AstExprTable* tbl) {
        if (!tbl_local || !tbl) return;
        for (const Luau::AstExprTable::Item& item : tbl->items) {
            if ((item.kind != Luau::AstExprTable::Item::Kind::Record &&
                 item.kind != Luau::AstExprTable::Item::Kind::General) ||
                !item.key) {
                continue;
            }
            if (auto k = extract_const_string(item.key)) {
                if (Luau::AstExprFunction* fn = resolve_func_expr(item.value)) {
                    member_funcs[tbl_local][std::string(*k)] = fn;
                }
            }
        }
    }

    void record_global_table_member_funcs(const std::string& tbl_name, Luau::AstExprTable* tbl) {
        if (tbl_name.empty() || !tbl) return;
        for (const Luau::AstExprTable::Item& item : tbl->items) {
            if ((item.kind != Luau::AstExprTable::Item::Kind::Record &&
                 item.kind != Luau::AstExprTable::Item::Kind::General) ||
                !item.key) {
                continue;
            }
            if (auto k = extract_const_string(item.key)) {
                if (Luau::AstExprFunction* fn = resolve_func_expr(item.value)) {
                    global_member_funcs[tbl_name][std::string(*k)] = fn;
                }
            }
        }
    }

    bool visit(Luau::AstStatLocalFunction* node) override {
        if (node->name && node->func) {
            local_funcs[node->name] = node->func;
        }
        return true;
    }

    bool visit(Luau::AstStatFunction* node) override {
        if (node->name && node->func) {
            record_target_func(node->name, node->func);
        }
        return true;
    }

    bool visit(Luau::AstStatLocal* node) override {
        const std::size_t n = std::min(node->vars.size, node->values.size);
        for (std::size_t i = 0; i < n; ++i) {
            if (!node->vars.data[i] || !node->values.data[i]) continue;
            Luau::AstExpr* v = unwrap_group(node->values.data[i]);
            if (!v) continue;
            if (Luau::AstExprFunction* fn = resolve_func_expr(v)) {
                local_funcs[node->vars.data[i]] = fn;
            } else if (auto* tbl = v->as<Luau::AstExprTable>()) {
                if (auto sz = find_table_size_literal(tbl)) {
                    local_table_sizes[node->vars.data[i]] = *sz;
                }
                record_table_member_funcs(node->vars.data[i], tbl);
            }
        }
        return true;
    }

    bool visit(Luau::AstStatAssign* node) override {
        const std::size_t n = std::min(node->vars.size, node->values.size);
        for (std::size_t i = 0; i < n; ++i) {
            if (!node->vars.data[i] || !node->values.data[i]) continue;
            Luau::AstExpr* v = unwrap_group(node->values.data[i]);
            if (!v) continue;
            if (Luau::AstExprFunction* fn = resolve_func_expr(v)) {
                record_target_func(node->vars.data[i], fn);
            } else if (auto* tbl = v->as<Luau::AstExprTable>()) {
                Luau::AstExpr* dst = unwrap_group(node->vars.data[i]);
                if (auto* loc = dst ? dst->as<Luau::AstExprLocal>() : nullptr; loc && loc->local) {
                    record_table_member_funcs(loc->local, tbl);
                } else if (auto* glob = dst ? dst->as<Luau::AstExprGlobal>() : nullptr; glob && glob->name.value) {
                    record_global_table_member_funcs(glob->name.value, tbl);
                }
            }
        }
        return true;
    }
};

struct StateHelperInfo {
    std::unordered_map<const Luau::AstLocal*, std::size_t> getters;
    std::unordered_map<const Luau::AstLocal*, std::pair<std::size_t, int>> setters;
};

struct StateWrapperScanner : Luau::AstVisitor {
    const Luau::AstArray<Luau::AstLocal*>& params;
    std::optional<std::size_t> getter_param;
    std::optional<std::pair<std::size_t, int>> setter_params;

    explicit StateWrapperScanner(const Luau::AstArray<Luau::AstLocal*>& p) : params(p) {}

    int find_param(Luau::AstExpr* expr) const {
        expr = unwrap_group(expr);
        auto* loc = expr ? expr->as<Luau::AstExprLocal>() : nullptr;
        if (!loc || !loc->local) return -1;
        for (std::size_t i = 0; i < params.size; ++i) {
            if (params.data[i] == loc->local) return static_cast<int>(i);
        }
        return -1;
    }

    bool visit(Luau::AstExprFunction*) override { return false; }

    bool visit(Luau::AstExprCall* call) override {
        if (auto api = match_api_call(call)) {
            if (is_state_read_call(*api) && call->args.size >= 1) {
                const int p = find_param(call->args.data[0]);
                if (p >= 0 && !getter_param) getter_param = static_cast<std::size_t>(p);
            } else if (api->table == "state" && api->method == "set" && call->args.size >= 2) {
                const int kp = find_param(call->args.data[0]);
                const int vp = find_param(call->args.data[1]);
                if (kp >= 0 && !setter_params) setter_params = {static_cast<std::size_t>(kp), vp};
            }
        }
        return true;
    }
};

StateHelperInfo find_state_helpers(const FunctionCollector& funcs) {
    StateHelperInfo info;
    for (const auto& [loc, fn] : funcs.local_funcs) {
        if (!fn || !fn->body || fn->args.size == 0) continue;
        StateWrapperScanner scanner(fn->args);
        fn->body->visit(&scanner);
        if (scanner.getter_param) info.getters[loc] = *scanner.getter_param;
        if (scanner.setter_params) info.setters[loc] = *scanner.setter_params;
    }
    return info;
}

void find_exported_draw(Luau::AstStatBlock* root, FunctionCollector& funcs) {
    if (!root) return;
    for (std::size_t i = 0; i < root->body.size; ++i) {
        Luau::AstStat* stat = root->body.data[i];
        auto* ret = stat ? stat->as<Luau::AstStatReturn>() : nullptr;
        if (!ret || ret->list.size < 1) continue;
        Luau::AstExpr* first = unwrap_group(ret->list.data[0]);
        if (!first) continue;

        if (auto* tbl = first->as<Luau::AstExprTable>()) {
            for (const Luau::AstExprTable::Item& item : tbl->items) {
                if ((item.kind != Luau::AstExprTable::Item::Kind::Record &&
                     item.kind != Luau::AstExprTable::Item::Kind::General) ||
                    !item.key) {
                    continue;
                }
                auto k = extract_const_string(item.key);
                if (!k || *k != "draw") continue;
                if (Luau::AstExprFunction* fn = funcs.resolve_func_expr(item.value)) {
                    funcs.exported_draw = fn;
                    funcs.draw_location = fn->location;
                    funcs.has_draw_location = true;
                    return;
                }
            }
        } else if (auto* loc = first->as<Luau::AstExprLocal>(); loc && loc->local) {
            auto tit = funcs.member_funcs.find(loc->local);
            if (tit != funcs.member_funcs.end()) {
                auto fit = tit->second.find("draw");
                if (fit != tit->second.end() && fit->second) {
                    funcs.exported_draw = fit->second;
                    funcs.draw_location = fit->second->location;
                    funcs.has_draw_location = true;
                    return;
                }
            }
        } else if (auto* glob = first->as<Luau::AstExprGlobal>(); glob && glob->name.value) {
            auto tit = funcs.global_member_funcs.find(glob->name.value);
            if (tit != funcs.global_member_funcs.end()) {
                auto fit = tit->second.find("draw");
                if (fit != tit->second.end() && fit->second) {
                    funcs.exported_draw = fit->second;
                    funcs.draw_location = fit->second->location;
                    funcs.has_draw_location = true;
                    return;
                }
            }
        }
    }
}

// Pass 2: primary AST signal & lint collector.
struct LintVisitor : Luau::AstVisitor {
    const FunctionCollector& funcs;
    const StateHelperInfo& state_helpers;

    int loop_depth = 0;

    bool has_visual_output = false;
    bool has_primary_geometric_view = false;  // canvas.begin, canvas.reserve, scene.begin, plot.begin
    bool has_geometric_view = false;          // primary + ui.image
    bool has_custom_geometry = false;         // canvas.begin, canvas.reserve, scene.begin, plot.drag_*

    // Rule 2: unreadable text findings
    std::vector<UiLintFinding> text_findings;

    // Rule 4: button panel signals
    std::size_t run_mutation_cmd_count = 0;
    Luau::Location run_mutation_loc;
    std::size_t fader_count = 0;
    Luau::Location fader_loc;
    bool has_looped_button = false;
    Luau::Location looped_button_loc;

    // Rule 5: discrete filter table signals
    bool has_table = false;
    Luau::Location table_loc;
    bool has_discrete_selection = false;
    bool has_continuous_control_rule5 = false;

    // Rule 7 / UiPieceAnalysis signals
    bool has_canvas_continuous_input = false;
    bool has_continuous_ui_gesture = false;
    bool has_interactive_scene = false;
    bool saw_noninteractive_scene = false;
    bool has_scene_coord_transform = false;
    bool has_scene_input_drag = false;
    bool has_plot_drag = false;
    bool has_cursor_control = false;
    bool has_run_eval = false;
    bool reads_cursor = false;
    bool reads_picks = false;
    bool reads_any_hover = false;
    bool reads_any_selection = false;

    std::unordered_set<const Luau::AstLocal*> canvas_input_locals;
    std::unordered_set<const Luau::AstLocal*> scene_input_locals;
    std::unordered_set<const Luau::AstLocal*> slider_tainted_locals;
    std::unordered_set<const Luau::AstLocal*> slider_changed_locals;
    std::set<std::string> state_keys_read;
    std::set<std::string> sources_read;
    std::set<std::string> key_spaces_used;
    std::set<std::string> highlight_key_spaces;
    std::set<std::string> hover_spaces_read;
    std::set<std::string> selection_spaces_read;

    void record_mark_opts_table(Luau::AstExpr* expr, std::string_view implicit_source = {}) {
        Luau::AstExpr* e = unwrap_group(expr);
        auto* tbl = e ? e->as<Luau::AstExprTable>() : nullptr;
        std::string_view src = implicit_source;
        if (tbl) {
            if (auto s = find_table_string_field(tbl, "source"); s && !s->empty()) {
                sources_read.emplace(*s);
                src = *s;
            }
        }
        const auto auto_hl = tbl ? find_table_bool_field(tbl, "auto_highlight") : std::nullopt;
        const bool highlight_on = !auto_hl.has_value() || *auto_hl;
        if (!highlight_on)
            return;
        if (tbl) {
            if (auto ks = find_table_string_field(tbl, "key_space"); ks && !ks->empty()) {
                key_spaces_used.emplace(*ks);
                highlight_key_spaces.emplace(*ks);
                return;
            }
            if (!src.empty()) {
                key_spaces_used.emplace(src);
                highlight_key_spaces.emplace(src);
                return;
            }
            if (table_has_field(tbl, "key") || table_has_field(tbl, "keys")) {
                key_spaces_used.emplace("default");
                highlight_key_spaces.emplace("default");
                return;
            }
        } else if (!src.empty()) {
            key_spaces_used.emplace(src);
            highlight_key_spaces.emplace(src);
        }
    }

    // Location of first plot.begin for stock chart stack reporting
    bool has_plot_loc = false;
    Luau::Location first_plot_loc;

    LintVisitor(const FunctionCollector& f, const StateHelperInfo& sh) : funcs(f), state_helpers(sh) {}

    void record_slider_binding(Luau::AstExprCall* call, const Luau::AstLocal* var0, const Luau::AstLocal* var1,
                               const Luau::AstLocal* var2, const ApiCall& api) {
        if (var0) slider_tainted_locals.insert(var0);
        if (api.method == "range") {
            if (var1) slider_tainted_locals.insert(var1);
            if (var2) slider_changed_locals.insert(var2);
            if (call->args.size >= 2) {
                if (const Luau::AstLocal* l = root_local_of_expr(call->args.data[1])) slider_tainted_locals.insert(l);
            }
            if (call->args.size >= 3) {
                if (const Luau::AstLocal* l = root_local_of_expr(call->args.data[2])) slider_tainted_locals.insert(l);
            }
        } else {
            if (var1) slider_changed_locals.insert(var1);
            if (call->args.size >= 2) {
                if (const Luau::AstLocal* l = root_local_of_expr(call->args.data[1])) slider_tainted_locals.insert(l);
            }
        }
    }

    void check_binding_rhs(Luau::AstExpr* rhs, const Luau::AstLocal* v0, const Luau::AstLocal* v1,
                           const Luau::AstLocal* v2) {
        Luau::AstExpr* e = unwrap_group(rhs);
        auto* call = e ? e->as<Luau::AstExprCall>() : nullptr;
        if (!call) return;
        auto api = match_api_call(call);
        if (!api) return;
        if (api->table == "canvas" && (api->method == "begin" || api->method == "input")) {
            if (v0) canvas_input_locals.insert(v0);
        } else if (api->table == "canvas" && api->method == "reserve") {
            if (v1) canvas_input_locals.insert(v1);
        } else if (api->table == "scene" && (api->method == "input" || api->method == "finish")) {
            if (v0) scene_input_locals.insert(v0);
        } else if (is_slider_call(*api)) {
            record_slider_binding(call, v0, v1, v2, *api);
        }
    }

    bool visit(Luau::AstStatLocal* node) override {
        for (std::size_t i = 0; i < node->values.size; ++i) {
            const Luau::AstLocal* v0 = (i < node->vars.size) ? node->vars.data[i] : nullptr;
            const Luau::AstLocal* v1 =
                (i + 1 == node->values.size && i + 1 < node->vars.size) ? node->vars.data[i + 1] : nullptr;
            const Luau::AstLocal* v2 =
                (i + 1 == node->values.size && i + 2 < node->vars.size) ? node->vars.data[i + 2] : nullptr;
            check_binding_rhs(node->values.data[i], v0, v1, v2);
        }
        return true;
    }

    bool visit(Luau::AstStatAssign* node) override {
        for (std::size_t i = 0; i < node->values.size; ++i) {
            const Luau::AstLocal* v0 = (i < node->vars.size) ? root_local_of_expr(node->vars.data[i]) : nullptr;
            const Luau::AstLocal* v1 = (i + 1 == node->values.size && i + 1 < node->vars.size)
                                           ? root_local_of_expr(node->vars.data[i + 1])
                                           : nullptr;
            const Luau::AstLocal* v2 = (i + 1 == node->values.size && i + 2 < node->vars.size)
                                           ? root_local_of_expr(node->vars.data[i + 2])
                                           : nullptr;
            check_binding_rhs(node->values.data[i], v0, v1, v2);
        }
        return true;
    }

    bool visit(Luau::AstStatFor* node) override {
        if (node->from) node->from->visit(this);
        if (node->to) node->to->visit(this);
        if (node->step) node->step->visit(this);
        ++loop_depth;
        if (node->body) node->body->visit(this);
        --loop_depth;
        return false;
    }

    bool visit(Luau::AstStatForIn* node) override {
        for (std::size_t i = 0; i < node->values.size; ++i) {
            if (node->values.data[i]) node->values.data[i]->visit(this);
        }
        ++loop_depth;
        if (node->body) node->body->visit(this);
        --loop_depth;
        return false;
    }

    bool visit(Luau::AstStatWhile* node) override {
        if (node->condition) node->condition->visit(this);
        ++loop_depth;
        if (node->body) node->body->visit(this);
        --loop_depth;
        return false;
    }

    bool visit(Luau::AstStatRepeat* node) override {
        ++loop_depth;
        if (node->body) node->body->visit(this);
        --loop_depth;
        if (node->condition) node->condition->visit(this);
        return false;
    }

    bool visit(Luau::AstStatLocalFunction* node) override {
        const int saved = loop_depth;
        loop_depth = 0;
        if (node->func) node->func->visit(this);
        loop_depth = saved;
        return false;
    }

    bool visit(Luau::AstStatFunction* node) override {
        const int saved = loop_depth;
        loop_depth = 0;
        if (node->func) node->func->visit(this);
        loop_depth = saved;
        return false;
    }

    bool visit(Luau::AstExprIndexName* node) override {
        if (node->index.value && is_continuous_pointer_field(node->index.value)) {
            Luau::AstExpr* base = unwrap_group(node->expr);
            if (auto* loc = base ? base->as<Luau::AstExprLocal>() : nullptr) {
                if (canvas_input_locals.count(loc->local)) has_canvas_continuous_input = true;
                if (scene_input_locals.count(loc->local)) has_scene_input_drag = true;
            } else if (auto* call = base ? base->as<Luau::AstExprCall>() : nullptr) {
                if (auto api = match_api_call(call)) {
                    if (api->table == "canvas" &&
                        (api->method == "begin" || api->method == "input" || api->method == "local_pointer")) {
                        has_canvas_continuous_input = true;
                    } else if (api->table == "scene" && (api->method == "input" || api->method == "finish")) {
                        has_scene_input_drag = true;
                    }
                }
            }
        }
        return true;
    }

    void check_text_size_arg(Luau::AstExprCall* call) {
        for (std::size_t i = 0; i < call->args.size; ++i) {
            Luau::AstExpr* arg = unwrap_group(call->args.data[i]);
            if (!arg) continue;
            std::optional<TableSizeLiteral> sz;
            if (auto* tbl = arg->as<Luau::AstExprTable>()) {
                sz = find_table_size_literal(tbl);
            } else if (auto* loc = arg->as<Luau::AstExprLocal>()) {
                auto it = funcs.local_table_sizes.find(loc->local);
                if (it != funcs.local_table_sizes.end()) sz = it->second;
            }
            if (sz && sz->size < limits::kLintTextSizeMinPx) {
                UiLintFinding f;
                f.code = caliper_codes::kPieceUiLintUnreadableText;
                f.source = kSrcTextSizeMin;
                f.line = static_cast<int>(sz->loc.begin.line) + 1;
                f.column = static_cast<int>(sz->loc.begin.column) + 1;
                f.message = "Text font size " + format_number(sz->size) + " px is below the " +
                            format_number(limits::kLintTextSizeMinPx) +
                            " px minimum; use theme.small_size, theme.ui_size, or theme.mono_size, or set size to at "
                            "least " +
                            std::to_string(static_cast<int>(limits::kLintTextSizeMinPx)) + " (source: " +
                            f.source + ").";
                text_findings.push_back(std::move(f));
            }
        }
    }

    bool visit(Luau::AstExprCall* call) override {
        // Check helper calls wrapping state.get("key")
        Luau::AstExpr* fn_expr = unwrap_group(call->func);
        if (auto* fn_loc = fn_expr ? fn_expr->as<Luau::AstExprLocal>() : nullptr; fn_loc && fn_loc->local) {
            auto it = state_helpers.getters.find(fn_loc->local);
            if (it != state_helpers.getters.end() && it->second < call->args.size) {
                if (auto key = extract_const_string(call->args.data[it->second])) {
                    state_keys_read.emplace(*key);
                }
            }
        }

        auto api = match_api_call(call);
        if (!api) return true;

        if (is_visual_api_call(*api)) has_visual_output = true;

        if (is_text_api_call(*api)) {
            check_text_size_arg(call);
        }

        if (api->table == "canvas") {
            if (api->method == "begin" || api->method == "reserve") {
                has_primary_geometric_view = true;
                has_geometric_view = true;
                has_custom_geometry = true;
            } else if (is_canvas_vector_draw_method(api->method)) {
                has_custom_geometry = true;
                if (api->method == "image" && call->args.size >= 5) {
                    if (auto src = extract_const_string(call->args.data[4]); src && !src->empty()) {
                        sources_read.emplace(*src);
                        Luau::AstExpr* opts_arg = (call->args.size >= 6) ? call->args.data[5] : nullptr;
                        record_mark_opts_table(opts_arg, *src);
                    } else {
                        for (std::size_t i = 4; i < call->args.size; ++i)
                            record_mark_opts_table(call->args.data[i]);
                    }
                } else if (call->args.size >= 1) {
                    record_mark_opts_table(call->args.data[call->args.size - 1]);
                }
            } else if (api->method == "local_pointer" || api->method == "input") {
                has_canvas_continuous_input = true;
            } else if (api->method == "drag" || api->method == "brush" || api->method == "lasso") {
                has_custom_geometry = true;
                has_canvas_continuous_input = true;
                has_continuous_control_rule5 = true;
                has_continuous_ui_gesture = true;
            } else if ((api->method == "set_space" || api->method == "with_space") && call->args.size >= 1) {
                if (auto sp = extract_const_string(call->args.data[0]); sp && *sp == "world") {
                    has_scene_coord_transform = true;
                }
            }
            if (api->method == "image" && call->args.size >= 5) {
                if (auto src = extract_const_string(call->args.data[4]); src && !src->empty()) {
                    sources_read.emplace(*src);
                }
            }
        } else if (api->table == "scene") {
            if (api->method == "begin") {
                has_primary_geometric_view = true;
                has_geometric_view = true;
                has_custom_geometry = true;
                bool explicit_false = false;
                if (call->args.size >= 4) {
                    Luau::AstExpr* opts_expr = unwrap_group(call->args.data[3]);
                    if (auto* tbl = opts_expr ? opts_expr->as<Luau::AstExprTable>() : nullptr) {
                        auto interactive = find_table_bool_field(tbl, "interactive");
                        if (interactive.has_value() && !(*interactive)) {
                            explicit_false = true;
                        }
                    }
                }
                if (explicit_false) {
                    saw_noninteractive_scene = true;
                } else {
                    has_interactive_scene = true;
                }
            } else if (api->method == "points" || api->method == "lines") {
                if (call->args.size >= 2) {
                    record_mark_opts_table(call->args.data[1]);
                }
            } else if (api->method == "world_to_pixels" || api->method == "pixels_to_world") {
                has_scene_coord_transform = true;
            }
        } else if (api->table == "plot") {
            if (api->method == "begin" || api->method == "scatter3d") {
                has_primary_geometric_view = true;
                has_geometric_view = true;
                if (!has_plot_loc) {
                    has_plot_loc = true;
                    first_plot_loc = call->location;
                }
            }
            if ((api->method == "heatmap" || api->method == "line" || api->method == "scatter" || api->method == "scatter3d") && call->args.size >= 2) {
                if (auto src = extract_const_string(call->args.data[1]); src && !src->empty()) {
                    sources_read.emplace(*src);
                    Luau::AstExpr* opts_arg = (call->args.size >= 3) ? call->args.data[2] : nullptr;
                    record_mark_opts_table(opts_arg, *src);
                } else if (call->args.size >= 3) {
                    record_mark_opts_table(call->args.data[call->args.size - 1]);
                }
            } else if ((api->method == "scatter" || api->method == "bars") && call->args.size >= 2) {
                if (auto src = extract_const_string(call->args.data[1]); src && !src->empty()) {
                    sources_read.emplace(*src);
                    Luau::AstExpr* opts_arg = (call->args.size >= 3) ? call->args.data[2] : nullptr;
                    record_mark_opts_table(opts_arg, *src);
                } else {
                    for (std::size_t i = 1; i < call->args.size; ++i)
                        record_mark_opts_table(call->args.data[i]);
                }
            } else if (is_plot_drag_call(*api)) {
                has_custom_geometry = true;
                has_plot_drag = true;
            }
        } else if (api->table == "ui") {
            if (api->method == "image") {
                has_geometric_view = true;
                if (call->args.size >= 2) {
                    if (auto src = extract_const_string(call->args.data[1]); src && !src->empty()) {
                        sources_read.emplace(*src);
                        Luau::AstExpr* opts_arg = (call->args.size >= 3) ? call->args.data[2] : nullptr;
                        record_mark_opts_table(opts_arg, *src);
                    } else if (call->args.size >= 3) {
                        record_mark_opts_table(call->args.data[call->args.size - 1]);
                    }
                }
            } else if (api->method == "begin_table") {
                if (!has_table) {
                    has_table = true;
                    table_loc = call->location;
                }
            } else if (api->method == "selectable") {
                has_discrete_selection = true;
            } else if (is_slider_call(*api)) {
                ++fader_count;
                if (fader_count == 1 || fader_count == limits::kLintFadersWithoutViewMax + 1) {
                    fader_loc = call->location;
                }
                has_continuous_control_rule5 = true;
                // Even if the slider's return value is discarded, seed its value arg.
                if (call->args.size >= 2) {
                    if (const Luau::AstLocal* l = root_local_of_expr(call->args.data[1]))
                        slider_tainted_locals.insert(l);
                }
                if (api->method == "range" && call->args.size >= 3) {
                    if (const Luau::AstLocal* l = root_local_of_expr(call->args.data[2]))
                        slider_tainted_locals.insert(l);
                }
            } else if ((api->method == "button" || api->method == "small_button") && loop_depth > 0) {
                if (!has_looped_button) {
                    has_looped_button = true;
                    looped_button_loc = call->location;
                }
            }
        } else if (api->table == "picks") {
            if (api->method == "selection" || api->method == "count" || api->method == "mask" || api->method == "is_selected") {
                has_discrete_selection = true;
                reads_picks = true;
                const std::size_t space_arg = api->method == "is_selected" ? 1 : 0;
                if (call->args.size > space_arg) {
                    if (auto ks = extract_const_string(call->args.data[space_arg]); ks && !ks->empty()) {
                        key_spaces_used.emplace(*ks);
                        selection_spaces_read.emplace(*ks);
                    } else {
                        reads_any_selection = true;
                    }
                } else {
                    reads_any_selection = true;
                }
            } else if (api->method == "hovered") {
                reads_picks = true;
                if (call->args.size >= 1) {
                    if (auto ks = extract_const_string(call->args.data[0]); ks && !ks->empty()) {
                        key_spaces_used.emplace(*ks);
                        hover_spaces_read.emplace(*ks);
                    } else {
                        reads_any_hover = true;
                    }
                } else {
                    reads_any_hover = true;
                }
            } else if (api->method == "version") {
                reads_picks = true;
                if (call->args.size >= 1) {
                    if (auto ks = extract_const_string(call->args.data[0]); ks && !ks->empty()) {
                        key_spaces_used.emplace(*ks);
                        hover_spaces_read.emplace(*ks);
                        selection_spaces_read.emplace(*ks);
                    } else {
                        reads_any_hover = true;
                        reads_any_selection = true;
                    }
                } else {
                    reads_any_hover = true;
                    reads_any_selection = true;
                }
            }
        } else if (api->table == "cursor") {
            if (api->method == "set" || api->method == "step") {
                has_continuous_control_rule5 = true;
                has_cursor_control = true;
            } else if (api->method == "get") {
                reads_cursor = true;
            }
        } else if (api->table == "sources") {
            if ((api->method == "series" || api->method == "series_bounds" || api->method == "series_nearest" || api->method == "tensor" ||
                 api->method == "table" || api->method == "resource") &&
                call->args.size >= 1) {
                if (auto src = extract_const_string(call->args.data[0]); src && !src->empty()) {
                    sources_read.emplace(*src);
                }
            }
        } else if (is_state_read_call(*api)) {
            if (call->args.size >= 1) {
                if (auto key = extract_const_string(call->args.data[0])) {
                    state_keys_read.emplace(*key);
                }
            }
        } else if (api->table == "cmd") {
            if (api->method == "run" && call->args.size >= 1) {
                if (auto cmd_name = extract_const_string(call->args.data[0])) {
                    if (is_run_mutation_command(*cmd_name)) {
                        ++run_mutation_cmd_count;
                        if (run_mutation_cmd_count == 1 ||
                            run_mutation_cmd_count == limits::kLintRunMutationCmdsMax + 1) {
                            run_mutation_loc = call->location;
                        }
                    } else if (*cmd_name == "run.eval") {
                        has_run_eval = true;
                    }
                }
            }
        }
        return true;
    }
};

// Reuse the piece dependency rules for each area. Follow only locals the
// callback uses, rather than assigning all earlier reads to every sibling.
struct AreaDefinitions : Luau::AstVisitor {
    std::unordered_map<const Luau::AstLocal*, std::vector<Luau::AstExpr*>> values;
    std::vector<Luau::AstExprCall*> areas;
    bool visit(Luau::AstStatLocal* node) override {
        for (std::size_t i = 0; i < std::min(node->vars.size, node->values.size); ++i)
            values[node->vars.data[i]].push_back(node->values.data[i]);
        return true;
    }
    bool visit(Luau::AstStatAssign* node) override {
        for (std::size_t i = 0; i < std::min(node->vars.size, node->values.size); ++i)
            if (auto* local = unwrap_group(node->vars.data[i])->as<Luau::AstExprLocal>())
                values[local->local].push_back(node->values.data[i]);
        return true;
    }
    bool visit(Luau::AstExprCall* call) override {
        if (auto api = match_api_call(call); api && api->table == "ui" && api->method == "area")
            areas.push_back(call);
        return true;
    }
};

struct AreaReads : Luau::AstVisitor {
    const AreaDefinitions& definitions;
    const FunctionCollector& funcs;
    LintVisitor reads;
    UiLinkReads result;
    std::unordered_set<const Luau::AstLocal*> visited_locals;
    std::unordered_set<const Luau::AstExprFunction*> visited_functions;
    int dependency_depth = 0;

    AreaReads(const AreaDefinitions& defs, const FunctionCollector& f, const StateHelperInfo& sh)
        : definitions(defs), funcs(f), reads(f, sh) {}

    // Function declarations and nested areas have their own execution scope.
    bool visit(Luau::AstExprFunction*) override { return false; }
    bool visit(Luau::AstExprLocal* expr) override {
        // Use the lint alias depth limit. Deeper dependencies need runtime reads.
        if (dependency_depth >= 16) return false;
        if (visited_locals.insert(expr->local).second) {
            ++dependency_depth;
            if (const auto it = definitions.values.find(expr->local); it != definitions.values.end())
                for (auto* value : it->second) value->visit(this);
            --dependency_depth;
        }
        return false;
    }
    bool visit(Luau::AstStatAssign* node) override {
        // A write-only local does not make its previous value an input.
        for (auto* value : node->values) value->visit(this);
        for (auto* target : node->vars)
            if (!unwrap_group(target)->is<Luau::AstExprLocal>()) target->visit(this);
        return false;
    }
    bool visit(Luau::AstExprCall* call) override {
        const auto api = match_api_call(call);
        if (api && api->table == "ui" && api->method == "area") return false;
        reads.visit(call);
        if (api && api->table == "params" && api->method == "get" && call->args.size)
            if (auto key = extract_const_string(call->args.data[0])) result.emplace(UiLinkReadKind::param, *key);
        if (auto* fn = funcs.resolve_func_expr(call->func); fn && dependency_depth < 16 && visited_functions.insert(fn).second) {
            ++dependency_depth;
            fn->body->visit(this);
            --dependency_depth;
        }
        return true;
    }
    UiLinkReads finish() {
        using R = UiLinkReadKind;
        for (const auto& key : reads.state_keys_read) result.emplace(R::state, key);
        for (const auto& key : reads.sources_read) result.emplace(R::source, key);
        for (const auto& key : reads.hover_spaces_read) result.emplace(R::hover, key);
        for (const auto& key : reads.selection_spaces_read) result.emplace(R::selection, key);
        for (const auto& key : reads.highlight_key_spaces) {
            result.emplace(R::hover, key);
            result.emplace(R::selection, key);
        }
        if (reads.reads_cursor) result.emplace(R::cursor, "");
        if (reads.reads_any_hover) result.emplace(R::hover, "");
        if (reads.reads_any_selection) result.emplace(R::selection, "");
        return std::move(result);
    }
};

std::map<std::string, UiLinkReads> collect_area_reads(Luau::AstStatBlock* root,
        const FunctionCollector& funcs, const StateHelperInfo& helpers) {
    AreaDefinitions definitions;
    root->visit(&definitions);
    std::map<std::string, UiLinkReads> result;
    std::map<std::string, std::size_t> name_counts;
    for (auto* area : definitions.areas)
        if (area->args.size)
            if (auto name = extract_const_string(area->args.data[0])) ++name_counts[std::string(*name)];
    for (auto* area : definitions.areas) {
        if (area->args.size < 6) continue;
        const auto name = extract_const_string(area->args.data[0]);
        auto* fn = funcs.resolve_func_expr(area->args.data[area->args.size - 1]);
        // Repeated names can belong to different ImGui scopes. Runtime reads
        // still identify those areas, but do not merge their captured values.
        if (!name || !fn || name_counts[std::string(*name)] != 1) continue;
        AreaReads visitor(definitions, funcs, helpers);
        fn->body->visit(&visitor);
        const auto reads = visitor.finish();
        auto& dest = result[std::string(*name)];
        dest.insert(reads.begin(), reads.end());
    }
    return result;
}

// Pass 3: slider taint propagation & geometry-feed check.
struct ExprRefsLocals : Luau::AstVisitor {
    const std::unordered_set<const Luau::AstLocal*>& target;
    const std::set<std::string>& slider_states;
    const StateHelperInfo& state_helpers;
    bool found = false;

    ExprRefsLocals(const std::unordered_set<const Luau::AstLocal*>& t, const std::set<std::string>& s,
                   const StateHelperInfo& sh)
        : target(t), slider_states(s), state_helpers(sh) {}

    bool visit(Luau::AstExprLocal* node) override {
        if (node->local && target.count(node->local)) found = true;
        return !found;
    }

    bool visit(Luau::AstExprCall* call) override {
        if (found) return false;
        if (auto api = match_api_call(call)) {
            if (is_state_read_call(*api) && call->args.size >= 1) {
                if (auto k = extract_const_string(call->args.data[0]); k && slider_states.count(std::string(*k))) {
                    found = true;
                    return false;
                }
            }
        } else if (Luau::AstExpr* fn_expr = unwrap_group(call->func);
                   fn_expr && fn_expr->is<Luau::AstExprLocal>()) {
            auto* fn_loc = fn_expr->as<Luau::AstExprLocal>();
            if (fn_loc && fn_loc->local) {
                auto it = state_helpers.getters.find(fn_loc->local);
                if (it != state_helpers.getters.end() && it->second < call->args.size) {
                    if (auto k = extract_const_string(call->args.data[it->second]);
                        k && slider_states.count(std::string(*k))) {
                        found = true;
                        return false;
                    }
                }
            }
        }
        return !found;
    }
};

bool expr_is_tainted(Luau::AstExpr* expr, const std::unordered_set<const Luau::AstLocal*>& tainted,
                     const std::set<std::string>& slider_states, const StateHelperInfo& state_helpers) {
    if (!expr) return false;
    ExprRefsLocals checker(tainted, slider_states, state_helpers);
    expr->visit(&checker);
    return checker.found;
}

struct TaintPropagator : Luau::AstVisitor {
    const FunctionCollector& funcs;
    const StateHelperInfo& state_helpers;
    std::unordered_set<const Luau::AstLocal*>& tainted;
    const std::unordered_set<const Luau::AstLocal*>& slider_changed;
    std::set<std::string>& slider_states;
    int in_changed_branch = 0;
    bool changed = false;

    TaintPropagator(const FunctionCollector& f, const StateHelperInfo& sh,
                    std::unordered_set<const Luau::AstLocal*>& t,
                    const std::unordered_set<const Luau::AstLocal*>& sc, std::set<std::string>& ss)
        : funcs(f), state_helpers(sh), tainted(t), slider_changed(sc), slider_states(ss) {}

    bool visit(Luau::AstStatIf* node) override {
        if (node->condition) node->condition->visit(this);
        const bool is_slider_if = expr_is_tainted(node->condition, slider_changed, {}, state_helpers);
        if (is_slider_if) ++in_changed_branch;
        if (node->thenbody) node->thenbody->visit(this);
        if (is_slider_if) --in_changed_branch;
        if (node->elsebody) node->elsebody->visit(this);
        return false;
    }

    bool visit(Luau::AstStatLocal* node) override {
        const std::size_t n = std::min(node->vars.size, node->values.size);
        for (std::size_t i = 0; i < n; ++i) {
            Luau::AstExpr* val = unwrap_group(node->values.data[i]);
            if (auto* call = val ? val->as<Luau::AstExprCall>() : nullptr) {
                if (auto api = match_api_call(call); api && is_slider_call(*api)) continue;
            }
            if (node->vars.data[i] && expr_is_tainted(node->values.data[i], tainted, slider_states, state_helpers)) {
                if (tainted.insert(node->vars.data[i]).second) changed = true;
            }
        }
        return true;
    }

    bool visit(Luau::AstStatAssign* node) override {
        const std::size_t n = std::min(node->vars.size, node->values.size);
        for (std::size_t i = 0; i < n; ++i) {
            Luau::AstExpr* val = unwrap_group(node->values.data[i]);
            if (auto* call = val ? val->as<Luau::AstExprCall>() : nullptr) {
                if (auto api = match_api_call(call); api && is_slider_call(*api)) continue;
            }
            if (expr_is_tainted(node->values.data[i], tainted, slider_states, state_helpers)) {
                if (const Luau::AstLocal* dst = root_local_of_expr(node->vars.data[i])) {
                    if (tainted.insert(dst).second) changed = true;
                }
            }
        }
        return true;
    }

    bool visit(Luau::AstStatCompoundAssign* node) override {
        if (expr_is_tainted(node->value, tainted, slider_states, state_helpers)) {
            if (const Luau::AstLocal* dst = root_local_of_expr(node->var)) {
                if (tainted.insert(dst).second) changed = true;
            }
        }
        return true;
    }

    bool visit(Luau::AstExprCall* call) override {
        if (auto api = match_api_call(call)) {
            if (api->table == "table" && api->method == "insert" && call->args.size >= 2) {
                Luau::AstExpr* val_arg = call->args.data[call->args.size - 1];
                if (expr_is_tainted(val_arg, tainted, slider_states, state_helpers)) {
                    if (const Luau::AstLocal* dst = root_local_of_expr(call->args.data[0])) {
                        if (tainted.insert(dst).second) changed = true;
                    }
                }
            } else if (api->table == "state" && api->method == "set" && call->args.size >= 2) {
                if (auto key = extract_const_string(call->args.data[0])) {
                    if (in_changed_branch > 0 ||
                        expr_is_tainted(call->args.data[1], tainted, slider_states, state_helpers)) {
                        if (slider_states.emplace(*key).second) changed = true;
                    }
                }
            }
        } else if (Luau::AstExpr* fn_expr = unwrap_group(call->func);
                   fn_expr && fn_expr->is<Luau::AstExprLocal>()) {
            auto* fn_loc = fn_expr->as<Luau::AstExprLocal>();
            if (!fn_loc || !fn_loc->local) return true;
            // Propagate slider-tainted arguments into local helper parameters
            auto fit = funcs.local_funcs.find(fn_loc->local);
            if (fit != funcs.local_funcs.end() && fit->second) {
                const std::size_t n = std::min(call->args.size, fit->second->args.size);
                for (std::size_t i = 0; i < n; ++i) {
                    if (fit->second->args.data[i] &&
                        expr_is_tainted(call->args.data[i], tainted, slider_states, state_helpers)) {
                        if (tainted.insert(fit->second->args.data[i]).second) changed = true;
                    }
                }
            }
            auto sit = state_helpers.setters.find(fn_loc->local);
            if (sit != state_helpers.setters.end() && sit->second.first < call->args.size) {
                if (auto key = extract_const_string(call->args.data[sit->second.first])) {
                    const bool val_tainted =
                        (sit->second.second >= 0 && static_cast<std::size_t>(sit->second.second) < call->args.size)
                            ? expr_is_tainted(call->args.data[sit->second.second], tainted, slider_states,
                                              state_helpers)
                            : false;
                    if (in_changed_branch > 0 || val_tainted) {
                        if (slider_states.emplace(*key).second) changed = true;
                    }
                }
            }
        }
        return true;
    }
};

struct SliderGeometryCheck : Luau::AstVisitor {
    const std::unordered_set<const Luau::AstLocal*>& tainted;
    const std::set<std::string>& slider_states;
    const StateHelperInfo& state_helpers;
    int tainted_control_depth = 0;
    bool drives_geometry = false;

    SliderGeometryCheck(const std::unordered_set<const Luau::AstLocal*>& t, const std::set<std::string>& s,
                        const StateHelperInfo& sh)
        : tainted(t), slider_states(s), state_helpers(sh) {}

    bool visit(Luau::AstStatIf* node) override {
        if (drives_geometry) return false;
        const bool t = expr_is_tainted(node->condition, tainted, slider_states, state_helpers);
        if (t) ++tainted_control_depth;
        if (node->thenbody) node->thenbody->visit(this);
        if (node->elsebody) node->elsebody->visit(this);
        if (t) --tainted_control_depth;
        return false;
    }

    bool visit(Luau::AstStatFor* node) override {
        if (drives_geometry) return false;
        const bool t = expr_is_tainted(node->from, tainted, slider_states, state_helpers) ||
                       expr_is_tainted(node->to, tainted, slider_states, state_helpers) ||
                       expr_is_tainted(node->step, tainted, slider_states, state_helpers);
        if (t) ++tainted_control_depth;
        if (node->body) node->body->visit(this);
        if (t) --tainted_control_depth;
        return false;
    }

    bool visit(Luau::AstExprCall* call) override {
        if (drives_geometry) return false;
        if (auto api = match_api_call(call); api && is_geometric_draw_call(*api)) {
            if (tainted_control_depth > 0) {
                drives_geometry = true;
                return false;
            }
            for (std::size_t i = 0; i < call->args.size; ++i) {
                if (expr_is_tainted(call->args.data[i], tainted, slider_states, state_helpers)) {
                    drives_geometry = true;
                    return false;
                }
            }
        }
        return true;
    }
};

// Pass 4: path-sensitive maximum simultaneous plot.begin calls.
class PlotPathAnalyzer {
public:
    static constexpr int kMaxAnalyzeDepth = 64;

    explicit PlotPathAnalyzer(const FunctionCollector& funcs) : funcs_(funcs) {}

    std::size_t count_block(Luau::AstStatBlock* block, int depth = 0) {
        if (!block) return 0;
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        return count_seq(block->body, depth);
    }

    std::size_t count_func(Luau::AstExprFunction* fn, int depth = 0) {
        if (!fn || !fn->body) return 0;
        if (auto it = memo_.find(fn); it != memo_.end()) return it->second;
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        if (!active_calls_.insert(fn).second) {
            ++truncation_events_;
            return 0;
        }
        const std::size_t events_before = truncation_events_;
        const std::size_t n = count_block(fn->body, depth + 1);
        active_calls_.erase(fn);
        if (truncation_events_ == events_before) {
            memo_.emplace(fn, n);
        }
        return n;
    }

private:
    const FunctionCollector& funcs_;
    std::unordered_map<const Luau::AstExprFunction*, std::size_t> memo_;
    std::unordered_set<const Luau::AstExprFunction*> active_calls_;
    std::size_t truncation_events_ = 0;

    static std::size_t sat_add(std::size_t a, std::size_t b) {
        const std::size_t max_v = std::numeric_limits<std::size_t>::max();
        return (a > max_v - b) ? max_v : (a + b);
    }

    static std::size_t sat_mul(std::size_t a, std::size_t b) {
        if (a == 0 || b == 0) return 0;
        const std::size_t max_v = std::numeric_limits<std::size_t>::max();
        return (a > max_v / b) ? max_v : (a * b);
    }

    static bool stat_always_returns(Luau::AstStat* stat, int depth) {
        if (!stat || depth >= kMaxAnalyzeDepth) return false;
        while (auto* ifs = stat->as<Luau::AstStatIf>()) {
            if (ifs->elsebody == nullptr || !block_always_returns(ifs->thenbody, depth + 1)) {
                return false;
            }
            stat = ifs->elsebody;
        }
        if (stat->is<Luau::AstStatReturn>()) return true;
        if (auto* blk = stat->as<Luau::AstStatBlock>()) return block_always_returns(blk, depth + 1);
        return false;
    }

    static bool block_always_returns(Luau::AstStatBlock* block, int depth) {
        if (!block || depth >= kMaxAnalyzeDepth) return false;
        for (std::size_t i = 0; i < block->body.size; ++i) {
            if (stat_always_returns(block->body.data[i], depth + 1)) return true;
        }
        return false;
    }

    std::size_t count_expr(Luau::AstExpr* expr, int depth) {
        if (!expr) return 0;
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        expr = unwrap_group(expr);
        if (!expr) return 0;
        if (auto* u = expr->as<Luau::AstExprUnary>()) return count_expr(u->expr, depth + 1);
        if (auto* b = expr->as<Luau::AstExprBinary>()) {
            return sat_add(count_expr(b->left, depth + 1), count_expr(b->right, depth + 1));
        }
        if (auto* ie = expr->as<Luau::AstExprIfElse>()) {
            const std::size_t c = count_expr(ie->condition, depth + 1);
            const std::size_t t = count_expr(ie->trueExpr, depth + 1);
            const std::size_t f = count_expr(ie->falseExpr, depth + 1);
            return sat_add(c, std::max(t, f));
        }
        if (auto* idx = expr->as<Luau::AstExprIndexName>()) return count_expr(idx->expr, depth + 1);
        if (auto* idxe = expr->as<Luau::AstExprIndexExpr>()) {
            return sat_add(count_expr(idxe->expr, depth + 1), count_expr(idxe->index, depth + 1));
        }
        if (auto* tbl = expr->as<Luau::AstExprTable>()) {
            std::size_t total = 0;
            for (const auto& item : tbl->items) {
                total = sat_add(total, sat_add(count_expr(item.key, depth + 1), count_expr(item.value, depth + 1)));
            }
            return total;
        }
        if (auto* interp = expr->as<Luau::AstExprInterpString>()) {
            std::size_t total = 0;
            for (std::size_t i = 0; i < interp->expressions.size; ++i) {
                total = sat_add(total, count_expr(interp->expressions.data[i], depth + 1));
            }
            return total;
        }
        if (auto* call = expr->as<Luau::AstExprCall>()) {
            return count_call(call, depth);
        }
        // Defining an AstExprFunction does not execute it.
        return 0;
    }

    std::size_t count_call(Luau::AstExprCall* call, int depth) {
        if (!call) return 0;
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        std::size_t total = count_expr(call->func, depth + 1);
        const auto api = match_api_call(call);
        const bool layout_cb = api.has_value() && is_layout_callback_call(*api);

        for (std::size_t i = 0; i < call->args.size; ++i) {
            Luau::AstExpr* arg = unwrap_group(call->args.data[i]);
            if (layout_cb) {
                if (Luau::AstExprFunction* cb_fn = funcs_.resolve_func_expr(arg)) {
                    total = sat_add(total, count_func(cb_fn, depth));
                    continue;
                }
            }
            total = sat_add(total, count_expr(arg, depth + 1));
        }

        if (api && api->table == "plot" && api->method == "begin") {
            return sat_add(total, 1);
        }

        if (Luau::AstExprFunction* callee_fn = funcs_.resolve_func_expr(call->func)) {
            total = sat_add(total, count_func(callee_fn, depth));
        }
        return total;
    }

    std::size_t count_single_stat(Luau::AstStat* stat, int depth) {
        if (!stat) return 0;
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        if (auto* blk = stat->as<Luau::AstStatBlock>()) return count_block(blk, depth + 1);
        if (auto* ifs = stat->as<Luau::AstStatIf>()) {
            std::size_t best = 0;
            std::size_t cond_prefix = 0;
            Luau::AstStat* cur = ifs;
            while (auto* cur_if = cur ? cur->as<Luau::AstStatIf>() : nullptr) {
                cond_prefix = sat_add(cond_prefix, count_expr(cur_if->condition, depth + 1));
                const std::size_t tb = count_block(cur_if->thenbody, depth + 1);
                best = std::max(best, sat_add(cond_prefix, tb));
                cur = cur_if->elsebody;
            }
            const std::size_t eb = cur ? count_single_stat(cur, depth + 1) : 0;
            return std::max(best, sat_add(cond_prefix, eb));
        }
        if (auto* expr_stat = stat->as<Luau::AstStatExpr>()) return count_expr(expr_stat->expr, depth);
        if (auto* loc = stat->as<Luau::AstStatLocal>()) {
            std::size_t total = 0;
            for (std::size_t i = 0; i < loc->values.size; ++i) {
                total = sat_add(total, count_expr(loc->values.data[i], depth + 1));
            }
            return total;
        }
        if (auto* asgn = stat->as<Luau::AstStatAssign>()) {
            std::size_t total = 0;
            for (std::size_t i = 0; i < asgn->vars.size; ++i) {
                total = sat_add(total, count_expr(asgn->vars.data[i], depth + 1));
            }
            for (std::size_t i = 0; i < asgn->values.size; ++i) {
                total = sat_add(total, count_expr(asgn->values.data[i], depth + 1));
            }
            return total;
        }
        if (auto* casgn = stat->as<Luau::AstStatCompoundAssign>()) {
            return sat_add(count_expr(casgn->var, depth + 1), count_expr(casgn->value, depth + 1));
        }
        if (auto* ret = stat->as<Luau::AstStatReturn>()) {
            std::size_t total = 0;
            for (std::size_t i = 0; i < ret->list.size; ++i) {
                total = sat_add(total, count_expr(ret->list.data[i], depth + 1));
            }
            return total;
        }
        if (auto* fl = stat->as<Luau::AstStatFor>()) {
            const std::size_t header =
                sat_add(sat_add(count_expr(fl->from, depth + 1), count_expr(fl->to, depth + 1)),
                        count_expr(fl->step, depth + 1));
            const std::size_t body = count_block(fl->body, depth + 1);
            if (body == 0) return header;
            std::size_t iters = 1;
            const auto from_v = extract_const_number(fl->from);
            const auto to_v = extract_const_number(fl->to);
            const double step_v = fl->step ? extract_const_number(fl->step).value_or(0.0) : 1.0;
            if (from_v && to_v && step_v != 0.0) {
                const double span = (*to_v - *from_v) / step_v;
                if (span >= 0.0) {
                    const double count = std::floor(span + 1e-9) + 1.0;
                    iters = static_cast<std::size_t>(std::min(count, 64.0));
                } else {
                    iters = 0;
                }
            }
            return sat_add(header, sat_mul(body, iters));
        }
        if (auto* fin = stat->as<Luau::AstStatForIn>()) {
            std::size_t header = 0;
            for (std::size_t i = 0; i < fin->values.size; ++i) {
                header = sat_add(header, count_expr(fin->values.data[i], depth + 1));
            }
            return sat_add(header, count_block(fin->body, depth + 1));
        }
        if (auto* wh = stat->as<Luau::AstStatWhile>()) {
            return sat_add(count_expr(wh->condition, depth + 1), count_block(wh->body, depth + 1));
        }
        if (auto* rp = stat->as<Luau::AstStatRepeat>()) {
            return sat_add(count_block(rp->body, depth + 1), count_expr(rp->condition, depth + 1));
        }
        return 0;
    }

    std::size_t count_seq(const Luau::AstArray<Luau::AstStat*>& body, int depth) {
        if (depth >= kMaxAnalyzeDepth) {
            ++truncation_events_;
            return 0;
        }
        std::size_t fallthrough = 0;
        std::size_t best_returned = 0;
        for (std::size_t i = 0; i < body.size; ++i) {
            Luau::AstStat* stat = body.data[i];
            if (!stat) continue;
            if (stat->is<Luau::AstStatReturn>()) {
                const std::size_t ret_cnt = sat_add(fallthrough, count_single_stat(stat, depth));
                return std::max(best_returned, ret_cnt);
            }
            if (auto* ifs = stat->as<Luau::AstStatIf>()) {
                const std::size_t base = sat_add(fallthrough, count_expr(ifs->condition, depth + 1));
                const bool then_ret = block_always_returns(ifs->thenbody, depth + 1);
                const bool else_ret =
                    ifs->elsebody != nullptr && stat_always_returns(ifs->elsebody, depth + 1);
                const std::size_t then_cnt = count_block(ifs->thenbody, depth + 1);
                const std::size_t else_cnt = ifs->elsebody ? count_single_stat(ifs->elsebody, depth + 1) : 0;
                if (then_ret && else_ret) {
                    return std::max(best_returned, sat_add(base, std::max(then_cnt, else_cnt)));
                }
                if (then_ret) {
                    best_returned = std::max(best_returned, sat_add(base, then_cnt));
                    fallthrough = sat_add(base, else_cnt);
                } else if (else_ret) {
                    best_returned = std::max(best_returned, sat_add(base, else_cnt));
                    fallthrough = sat_add(base, then_cnt);
                } else {
                    fallthrough = sat_add(base, std::max(then_cnt, else_cnt));
                }
                continue;
            }
            const std::size_t cur = count_single_stat(stat, depth);
            fallthrough = sat_add(fallthrough, cur);
            if (stat_always_returns(stat, depth)) {
                return std::max(best_returned, fallthrough);
            }
        }
        return std::max(best_returned, fallthrough);
    }
};

// Pass 5: detect baked static numeric tables exceeding kLintBakedNumericLiteralsMax.
struct BakedDataVisitor : Luau::AstVisitor {
    static constexpr int kMaxTableDepth = 64;
    std::vector<UiLintFinding> findings;

    static std::size_t count_numeric_constants(Luau::AstExpr* expr, int depth = 0) {
        if (!expr || depth >= kMaxTableDepth) return 0;
        expr = unwrap_group(expr);
        if (!expr) return 0;
        if (is_numeric_constant_leaf(expr)) return 1;
        if (auto* tbl = expr->as<Luau::AstExprTable>()) {
            std::size_t total = 0;
            for (const Luau::AstExprTable::Item& item : tbl->items) {
                total += count_numeric_constants(item.value, depth + 1);
            }
            return total;
        }
        return 0;
    }

    void visit_non_direct_children(Luau::AstExprTable* tbl, int depth = 0) {
        if (!tbl || depth >= kMaxTableDepth) return;
        for (const Luau::AstExprTable::Item& item : tbl->items) {
            if (item.key) item.key->visit(this);
            Luau::AstExpr* val = unwrap_group(item.value);
            if (!val || is_numeric_constant_leaf(val)) continue;
            if (auto* inner_tbl = val->as<Luau::AstExprTable>()) {
                visit_non_direct_children(inner_tbl, depth + 1);
            } else {
                val->visit(this);
            }
        }
    }

    bool visit(Luau::AstExprTable* node) override {
        const std::size_t count = count_numeric_constants(node);
        if (count > limits::kLintBakedNumericLiteralsMax) {
            UiLintFinding f;
            f.code = caliper_codes::kPieceUiLintBakedData;
            f.source = kSrcRealTensors;
            f.line = static_cast<int>(node->location.begin.line) + 1;
            f.column = static_cast<int>(node->location.begin.column) + 1;
            f.message = "Piece embeds a table literal with " + std::to_string(count) +
                        " numeric constants (max " + std::to_string(limits::kLintBakedNumericLiteralsMax) +
                        "); read live tensors through sources.tensor or a WGSL bridge and compute evaluations "
                        "dynamically with cmd.run(\"run.eval\", ...) instead of baking static snapshots (source: " +
                        f.source + ").";
            findings.push_back(std::move(f));
        }
        visit_non_direct_children(node);
        return false;
    }
};


// Keep token checks at API arguments. Numeric data, geometry, and freehand
// strokes are legal and must not look like style or handle state to the lint.
struct InterfaceLintVisitor : Luau::AstVisitor {
    std::unordered_map<const Luau::AstLocal*, Luau::AstExpr*> locals;
    std::unordered_set<const Luau::AstLocal*> reassigned;
    std::vector<UiLintFinding> findings;
    std::set<std::pair<unsigned, unsigned>> color_locations;

    // Mutable aliases require control-flow analysis. Do not use their initial
    // values as proof of a constant, including aliases captured by callbacks.
    struct Assignments : Luau::AstVisitor {
        std::unordered_set<const Luau::AstLocal*>& changed;
        explicit Assignments(std::unordered_set<const Luau::AstLocal*>& out) : changed(out) {}
        bool visit(Luau::AstStatAssign* node) override {
            for (auto* target : node->vars)
                if (const auto* local = root_local_of_expr(target)) changed.insert(local);
            return true;
        }
        bool visit(Luau::AstStatCompoundAssign* node) override {
            if (const auto* local = root_local_of_expr(node->var)) changed.insert(local);
            return true;
        }
    };
    explicit InterfaceLintVisitor(Luau::AstStatBlock* root) {
        Assignments assignments(reassigned);
        root->visit(&assignments);
    }

    Luau::AstExpr* resolve(Luau::AstExpr* expr, int depth = 0) const {
        expr = unwrap_group(expr);
        if (depth >= 16 || !expr) return expr;
        if (auto* local = expr->as<Luau::AstExprLocal>()) {
            auto it = locals.find(local->local);
            if (it != locals.end() && !reassigned.count(local->local)) return resolve(it->second, depth + 1);
        }
        return expr;
    }

    void add(const char* code, Luau::Location loc, const char* message) {
        UiLintFinding f;
        f.code = code;
        f.line = static_cast<int>(loc.begin.line) + 1;
        f.column = static_cast<int>(loc.begin.column) + 1;
        f.source = "docs/agents/instrument-design.md#ui-lint-rules";
        f.message = std::string(message) + " (source: " + f.source + ").";
        findings.push_back(std::move(f));
    }

    bool visit(Luau::AstStatLocal* node) override {
        for (std::size_t i = 0; i < std::min(node->vars.size, node->values.size); ++i)
            locals[node->vars.data[i]] = node->values.data[i];
        return true;
    }

    bool raw_color(Luau::AstExpr* expr, int depth = 0) const {
        if (depth >= 16) return false;
        expr = resolve(expr);
        if (!expr) return false;
        if (extract_const_number(expr)) return true;
        if (auto* call = expr->as<Luau::AstExprCall>()) {
            const auto api = match_api_call(call);
            if (!api || api->table != "theme") return false;
            if (api->method == "rgba" && call->args.size >= 3) {
                for (std::size_t i = 0; i < 3; ++i)
                    if (!extract_const_number(resolve(call->args.data[i]))) return false;
                return true;
            }
            return api->method == "with_alpha" && call->args.size > 0 &&
                   raw_color(call->args.data[0], depth + 1);
        }
        if (auto* index = expr->as<Luau::AstExprIndexExpr>()) {
            auto* base = resolve(index->expr);
            if (auto* table = base ? base->as<Luau::AstExprTable>() : nullptr) {
                for (const auto& item : table->items)
                    if (raw_color(item.value, depth + 1)) return true;
            }
        }
        return false;
    }

    void color(Luau::AstExpr* expr) {
        if (!expr || !raw_color(expr)) return;
        const auto loc = expr->location;
        if (color_locations.emplace(loc.begin.line, loc.begin.column).second)
            add(caliper_codes::kPieceUiLintRawColor, loc,
                "Use a theme color token, theme.series_color, or theme.colormap instead of a constant color");
    }

    void spacing(Luau::AstExpr* expr) {
        const auto value = extract_const_number(resolve(expr));
        // Zero removes spacing, negative values select layout defaults, and one
        // pixel dummy dimensions preserve a cursor row rather than add padding.
        if (value && *value > 1.0)
            add(caliper_codes::kPieceUiLintRawSpacing, expr->location,
                "Use theme.pad, theme.gap, theme.space_1, theme.space_2, theme.space_3, or theme.row_height instead of a pixel spacing constant");
    }

    bool visit(Luau::AstExprCall* call) override {
        const auto api = match_api_call(call);
        if (!api) return true;
        if (api->table == "theme" && api->method == "rgba") color(call);
        if (api->table == "ui") {
            if (api->method == "indent" || api->method == "unindent" || api->method == "same_line")
                for (auto* arg : call->args) spacing(arg);
            if (api->method == "dummy" && call->args.size == 2) {
                // A two-dimensional dummy reserves content, such as an image.
                const auto w = extract_const_number(resolve(call->args.data[0]));
                const auto h = extract_const_number(resolve(call->args.data[1]));
                if (w && *w <= 1.0) spacing(call->args.data[1]);
                if (h && *h <= 1.0) spacing(call->args.data[0]);
            }
        }
        if (!is_visual_api_call(*api) && !(api->table == "ui" && api->method == "area")) return true;
        std::string_view method = api->method;
        if (method.substr(0, 5) == "draw_") method.remove_prefix(5);
        int index = -1;
        if (api->table == "canvas" || api->table == "plot" || api->table == "scene") {
            if (method == "fill" || method == "stroke") index = 0;
            if (method == "polygon" || method == "polyline") index = 1;
            if (method == "circle" || method == "circle_filled" || method == "text") index = 3;
            if (method == "line" || method == "rect" || method == "rect_filled" ||
                method == "ellipse" || method == "ellipse_filled") index = 4;
            if (method == "rounded_rect" || method == "rounded_rect_filled") index = 5;
            if (method == "bezier_quad") index = 6;
            if (method == "bezier_cubic") index = 8;
        }
        if (index >= 0 && static_cast<std::size_t>(index) < call->args.size) color(call->args.data[index]);
        for (auto* arg : call->args) {
            auto* resolved = resolve(arg);
            auto* table = resolved ? resolved->as<Luau::AstExprTable>() : nullptr;
            if (!table) continue;
            for (const auto& item : table->items) {
                const auto key = extract_const_string(item.key);
                if (!key) continue;
                if (*key == "color" || *key == "bg" || *key == "tint" || *key == "text_color" ||
                    *key == "fill" || *key == "stroke") color(item.value);
                if (api->table == "ui" && api->method == "area" && *key == "padding") spacing(item.value);
            }
        }
        return true;
    }
};

struct ManualDragVisitor : Luau::AstVisitor {
    InterfaceLintVisitor& tokens;
    struct Capture {
        std::string key;
        Luau::Location location;
        const Luau::AstExprFunction* function = nullptr;
        bool moves = false;
        bool releases = false;
        bool stroke = false;
    };
    std::vector<Capture> captures;
    std::vector<Luau::AstExpr*> conditions;
    bool collect = true;
    const Luau::AstExprFunction* function = nullptr;
    explicit ManualDragVisitor(InterfaceLintVisitor& t) : tokens(t) {}

    bool pointer_expr(Luau::AstExpr* expr, int depth = 0) const {
        if (depth >= 16) return false;
        expr = tokens.resolve(expr);
        if (!expr) return false;
        if (auto* call = expr->as<Luau::AstExprCall>()) {
            auto api = match_api_call(call);
            if (api && ((api->table == "canvas" && (api->method == "input" || api->method == "local_pointer" ||
                                                   api->method == "begin" || api->method == "hit")) ||
                        (api->table == "scene" && api->method == "input"))) return true;
            for (auto* arg : call->args)
                if (pointer_expr(arg, depth + 1)) return true;
            return false;
        }
        if (auto* field = expr->as<Luau::AstExprIndexName>()) return pointer_expr(field->expr, depth + 1);
        if (auto* unary = expr->as<Luau::AstExprUnary>()) return pointer_expr(unary->expr, depth + 1);
        if (auto* binary = expr->as<Luau::AstExprBinary>())
            return pointer_expr(binary->left, depth + 1) || pointer_expr(binary->right, depth + 1);
        if (auto* table = expr->as<Luau::AstExprTable>())
            for (const auto& item : table->items)
                if (pointer_expr(item.value, depth + 1)) return true;
        return false;
    }

    bool coordinate_expr(Luau::AstExpr* expr, int depth = 0) const {
        if (depth >= 16) return false;
        expr = tokens.resolve(expr);
        if (!expr) return false;
        if (auto* field = expr->as<Luau::AstExprIndexName>()) {
            const std::string_view name = field->index.value;
            return (name == "x" || name == "y" || name == "dx" || name == "dy") && pointer_expr(field->expr);
        }
        if (auto* unary = expr->as<Luau::AstExprUnary>()) return coordinate_expr(unary->expr, depth + 1);
        if (auto* binary = expr->as<Luau::AstExprBinary>())
            return coordinate_expr(binary->left, depth + 1) || coordinate_expr(binary->right, depth + 1);
        if (auto* call = expr->as<Luau::AstExprCall>())
            for (auto* arg : call->args)
                if (coordinate_expr(arg, depth + 1)) return true;
        return false;
    }

    bool hit_expr(Luau::AstExpr* expr, int depth = 0) const {
        if (depth >= 16) return false;
        expr = tokens.resolve(expr);
        if (!expr) return false;
        if (auto* call = expr->as<Luau::AstExprCall>()) {
            auto api = match_api_call(call);
            return api && api->table == "canvas" && api->method == "hit";
        }
        if (auto* field = expr->as<Luau::AstExprIndexName>())
            return std::string_view(field->index.value) == "hit" && pointer_expr(field->expr);
        if (auto* unary = expr->as<Luau::AstExprUnary>()) return hit_expr(unary->expr, depth + 1);
        if (auto* binary = expr->as<Luau::AstExprBinary>()) {
            const auto op = binary->op;
            if ((op == Luau::AstExprBinary::CompareLt || op == Luau::AstExprBinary::CompareLe ||
                 op == Luau::AstExprBinary::CompareGt || op == Luau::AstExprBinary::CompareGe) &&
                (pointer_expr(binary->left) || pointer_expr(binary->right))) return true;
            return hit_expr(binary->left, depth + 1) || hit_expr(binary->right, depth + 1);
        }
        return false;
    }

    std::string key(Luau::AstExpr* expr) const {
        expr = unwrap_group(expr);
        if (!expr) return {};
        if (auto* local = expr->as<Luau::AstExprLocal>()) {
            const auto at = local->local->location.begin;
            return "local:" + std::to_string(at.line) + ":" + std::to_string(at.column);
        }
        if (auto* field = expr->as<Luau::AstExprIndexName>()) {
            const auto base = key(field->expr);
            if (!base.empty()) return base + "." + field->index.value;
        }
        if (auto* call = expr->as<Luau::AstExprCall>()) {
            const auto api = match_api_call(call);
            if (api && api->table == "state" && (api->method == "get" || api->method == "set") && call->args.size)
                if (auto name = extract_const_string(call->args.data[0])) return "state:" + std::string(*name);
        }
        return {};
    }

    bool flag_expr(Luau::AstExpr* expr, std::string_view field, int depth = 0) const {
        if (depth >= 16) return false;
        expr = tokens.resolve(expr);
        if (!expr) return false;
        if (auto* index = expr->as<Luau::AstExprIndexName>())
            return index->index.value == field && pointer_expr(index->expr);
        if (auto* binary = expr->as<Luau::AstExprBinary>(); binary && binary->op == Luau::AstExprBinary::And)
            return flag_expr(binary->left, field, depth + 1) || flag_expr(binary->right, field, depth + 1);
        return false;
    }

    bool has_flag(std::string_view field) const {
        return std::any_of(conditions.begin(), conditions.end(), [&](auto* condition) { return flag_expr(condition, field); });
    }

    bool uses_key(Luau::AstExpr* expr, const std::string& wanted, int depth = 0) const {
        if (depth >= 16) return false;
        expr = tokens.resolve(expr);
        if (!expr) return false;
        if (key(expr) == wanted) return true;
        if (auto* binary = expr->as<Luau::AstExprBinary>()) {
            if (binary->op == Luau::AstExprBinary::And)
                return uses_key(binary->left, wanted, depth + 1) || uses_key(binary->right, wanted, depth + 1);
            auto* value = unwrap_group(key(binary->left) == wanted ? binary->right : binary->left);
            const bool target = key(binary->left) == wanted || key(binary->right) == wanted;
            const bool clear = value && (value->is<Luau::AstExprConstantNil>() || extract_const_bool(value) == false ||
                                          extract_const_string(value) == "");
            const bool truthy = extract_const_bool(value) == true || extract_const_number(value).has_value() ||
                                (extract_const_string(value).has_value() && !clear);
            return target && ((binary->op == Luau::AstExprBinary::CompareNe && clear) ||
                              (binary->op == Luau::AstExprBinary::CompareEq && truthy));
        }
        return false;
    }

    bool held(const Capture& capture) const {
        return capture.function == function && (has_flag("down") || has_flag("dragging")) &&
            std::any_of(conditions.begin(), conditions.end(), [&](auto* condition) { return uses_key(condition, capture.key); });
    }

    void write(Luau::AstExpr* target, Luau::AstExpr* value, bool indexed) {
        const auto target_key = key(target);
        value = unwrap_group(value);
        if (!value) return;
        const bool clears = value->is<Luau::AstExprConstantNil>() || extract_const_bool(value) == false ||
                            extract_const_string(value) == "";
        if (collect) {
            const bool hit = hit_expr(value) || std::any_of(conditions.begin(), conditions.end(),
                [&](auto* condition) { return hit_expr(condition); });
            if (!target_key.empty() && !clears && has_flag("pressed") && hit &&
                std::none_of(captures.begin(), captures.end(), [&](const auto& c) { return c.key == target_key && c.function == function; }))
                captures.push_back({target_key, target->location, function});
            return;
        }
        for (auto& capture : captures) {
            if (capture.function == function && target_key == capture.key && clears && has_flag("released")) capture.releases = true;
            if (!held(capture)) continue;
            // Indexed writes retain stroke samples or pixels. They are not
            // evidence of a host handle, even when the stroke also stores x/y.
            if (indexed) capture.stroke = true;
            else if (target_key != capture.key && coordinate_expr(value)) capture.moves = true;
        }
    }

    bool visit(Luau::AstExprFunction* node) override {
        const auto previous = function;
        auto outer_conditions = std::move(conditions);
        conditions.clear();
        function = node;
        node->body->visit(this);
        function = previous;
        conditions = std::move(outer_conditions);
        return false;
    }

    bool visit(Luau::AstStatIf* node) override {
        node->condition->visit(this);
        conditions.push_back(node->condition);
        node->thenbody->visit(this);
        conditions.pop_back();
        if (node->elsebody) node->elsebody->visit(this);
        return false;
    }

    bool visit(Luau::AstStatAssign* node) override {
        for (std::size_t i = 0; i < std::min(node->vars.size, node->values.size); ++i) {
            auto* target = unwrap_group(node->vars.data[i]);
            write(target, node->values.data[i], target && target->is<Luau::AstExprIndexExpr>());
        }
        return true;
    }

    bool visit(Luau::AstExprCall* call) override {
        auto api = match_api_call(call);
        if (!api) return true;
        if (api->table == "state" && api->method == "set" && call->args.size >= 2)
            write(call, call->args.data[1], false);
        if (!collect && ((api->table == "table" && api->method == "insert") ||
            (api->table == "canvas" && (api->method == "line" || api->method == "polyline" || api->method == "line_to"))))
            for (auto& capture : captures)
                if (held(capture)) capture.stroke = true;
        return true;
    }

    void analyze(Luau::AstStatBlock* root) {
        root->visit(this);
        collect = false;
        root->visit(this);
        for (const auto& capture : captures)
            if (capture.moves && capture.releases && !capture.stroke)
                tokens.add(caliper_codes::kPieceUiLintManualDrag, capture.location,
                           "Replace manual pointer capture state with canvas.drag, canvas.brush, or canvas.lasso");
    }
};

}  // namespace

UiPieceAnalysis analyze_ui_piece_ast(Luau::AstStatBlock* root) {
    UiPieceAnalysis out;
    if (!root) return out;

    FunctionCollector funcs;
    root->visit(&funcs);
    find_exported_draw(root, funcs);

    const StateHelperInfo state_helpers = find_state_helpers(funcs);
    out.area_reads = collect_area_reads(root, funcs, state_helpers);

    LintVisitor visitor(funcs, state_helpers);
    root->visit(&visitor);

    // Propagate slider taint to fixed point if any slider/range exists.
    std::set<std::string> slider_states;
    bool slider_drives_local_geometry = false;
    if (visitor.fader_count > 0) {
        for (int iter = 0; iter < 6; ++iter) {
            TaintPropagator prop(funcs, state_helpers, visitor.slider_tainted_locals, visitor.slider_changed_locals,
                                 slider_states);
            root->visit(&prop);
            if (!prop.changed) break;
        }
        SliderGeometryCheck geom_check(visitor.slider_tainted_locals, slider_states, state_helpers);
        root->visit(&geom_check);
        slider_drives_local_geometry = geom_check.drives_geometry;
    }

    // Path-sensitive plot count starting from exported draw (or root + collected functions fallback).
    PlotPathAnalyzer plot_analyzer(funcs);
    std::size_t max_plots = 0;
    if (funcs.exported_draw && funcs.exported_draw->body) {
        max_plots = plot_analyzer.count_block(funcs.exported_draw->body);
    } else {
        max_plots = plot_analyzer.count_block(root);
        for (const auto& [loc, fn] : funcs.local_funcs) {
            (void)loc;
            max_plots = std::max(max_plots, plot_analyzer.count_func(fn));
        }
        for (const auto& [tbl, members] : funcs.member_funcs) {
            (void)tbl;
            for (const auto& [name, fn] : members) {
                (void)name;
                max_plots = std::max(max_plots, plot_analyzer.count_func(fn));
            }
        }
        for (const auto& [tbl, members] : funcs.global_member_funcs) {
            (void)tbl;
            for (const auto& [name, fn] : members) {
                (void)name;
                max_plots = std::max(max_plots, plot_analyzer.count_func(fn));
            }
        }
        for (const auto& [name, fn] : funcs.global_funcs) {
            (void)name;
            max_plots = std::max(max_plots, plot_analyzer.count_func(fn));
        }
    }

    // Populate summary fields for blueprint-level cross-checking.
    out.has_visual_output = visitor.has_visual_output;
    out.has_geometric_view = visitor.has_geometric_view;
    out.has_custom_geometry = visitor.has_custom_geometry;
    out.has_slider_control = visitor.fader_count > 0;
    out.reads_cursor = visitor.reads_cursor;
    out.reads_picks = visitor.reads_picks;
    out.reads_any_hover = visitor.reads_any_hover;
    out.reads_any_selection = visitor.reads_any_selection;
    out.max_simultaneous_plots = max_plots;

    const bool interactive_scene =
        visitor.has_interactive_scene ||
        (visitor.saw_noninteractive_scene && visitor.has_scene_coord_transform && visitor.has_scene_input_drag);

    out.has_continuous_ui_gesture = visitor.has_continuous_ui_gesture;
    out.has_continuous_gesture = visitor.has_continuous_ui_gesture || visitor.has_canvas_continuous_input ||
                                 interactive_scene || visitor.has_plot_drag || visitor.has_cursor_control ||
                                 visitor.has_run_eval || slider_drives_local_geometry;

    out.slider_written_states.assign(slider_states.begin(), slider_states.end());
    out.state_keys_read.assign(visitor.state_keys_read.begin(), visitor.state_keys_read.end());
    out.sources_read.assign(visitor.sources_read.begin(), visitor.sources_read.end());
    out.key_spaces_used.assign(visitor.key_spaces_used.begin(), visitor.key_spaces_used.end());
    out.highlight_key_spaces.assign(visitor.highlight_key_spaces.begin(), visitor.highlight_key_spaces.end());
    out.hover_spaces_read.assign(visitor.hover_spaces_read.begin(), visitor.hover_spaces_read.end());
    out.selection_spaces_read.assign(visitor.selection_spaces_read.begin(), visitor.selection_spaces_read.end());
    if (out.has_geometric_view) {
        for (const std::string& key : visitor.state_keys_read) {
            if (!slider_drives_local_geometry && slider_states.count(key) > 0) continue;
            out.state_keys_read_for_geometry.push_back(key);
        }
    }

    // Rule 1: piece.ui_lint_empty_panel
    if (!visitor.has_visual_output) {
        UiLintFinding f;
        f.code = caliper_codes::kPieceUiLintEmptyPanel;
        f.source = kSrcReadability;
        f.line = funcs.has_draw_location ? static_cast<int>(funcs.draw_location.begin.line) + 1 : 1;
        f.column = funcs.has_draw_location ? static_cast<int>(funcs.draw_location.begin.column) + 1 : 1;
        f.message = "UI piece renders no widgets, plots, canvas primitives, or scene geometry (source: " + f.source +
                    ").";
        out.lint.push_back(std::move(f));
    }

    // Rule 2: piece.ui_lint_unreadable_text
    for (UiLintFinding& f : visitor.text_findings) {
        out.lint.push_back(std::move(f));
    }

    // Rule 3: piece.ui_lint_stock_chart_stack
    if (max_plots > limits::kLintUnconditionalPlotsMax && !visitor.has_custom_geometry) {
        UiLintFinding f;
        f.code = caliper_codes::kPieceUiLintStockChartStack;
        f.source = kSrcChartStack;
        if (visitor.has_plot_loc) {
            f.line = static_cast<int>(visitor.first_plot_loc.begin.line) + 1;
            f.column = static_cast<int>(visitor.first_plot_loc.begin.column) + 1;
        }
        f.message = "UI piece stacks " + std::to_string(max_plots) +
                    " simultaneous stock ImPlot charts (limit " +
                    std::to_string(limits::kLintUnconditionalPlotsMax) +
                    ") without custom canvas, scene, or plot drag geometry; merge series into at most " +
                    std::to_string(limits::kLintUnconditionalPlotsMax) +
                    " plots or draw custom geometry with canvas or scene (source: " +
                    f.source + ").";
        out.lint.push_back(std::move(f));
    }

    // Rule 4: piece.ui_lint_button_panel
    const bool run_deck = visitor.run_mutation_cmd_count > limits::kLintRunMutationCmdsMax;
    const bool fader_bank =
        visitor.fader_count > limits::kLintFadersWithoutViewMax && !visitor.has_primary_geometric_view;
    const bool button_grid = visitor.has_looped_button && !visitor.has_primary_geometric_view;
    if (run_deck || fader_bank || button_grid) {
        UiLintFinding f;
        f.code = caliper_codes::kPieceUiLintButtonPanel;
        f.source = kSrcDirectManip;
        if (run_deck) {
            f.line = static_cast<int>(visitor.run_mutation_loc.begin.line) + 1;
            f.column = static_cast<int>(visitor.run_mutation_loc.begin.column) + 1;
            f.message = "UI piece issues " + std::to_string(visitor.run_mutation_cmd_count) +
                        " discrete run-mutation commands (limit " + std::to_string(limits::kLintRunMutationCmdsMax) +
                        "), forming a run-control button deck instead of a direct-manipulation instrument; replace "
                        "run-mutation buttons with a blueprint transport control or at most " +
                        std::to_string(limits::kLintRunMutationCmdsMax) + " run actions (source: " +
                        f.source + ").";
        } else if (fader_bank) {
            f.line = static_cast<int>(visitor.fader_loc.begin.line) + 1;
            f.column = static_cast<int>(visitor.fader_loc.begin.column) + 1;
            f.message = "UI piece places " + std::to_string(visitor.fader_count) +
                        " slider or range controls without any canvas, scene, or plot geometric view (limit " +
                        std::to_string(limits::kLintFadersWithoutViewMax) +
                        "); add a canvas, scene, or plot view or move standalone sliders to [[control]] entries "
                        "(source: " +
                        f.source + ").";
        } else {
            f.line = static_cast<int>(visitor.looped_button_loc.begin.line) + 1;
            f.column = static_cast<int>(visitor.looped_button_loc.begin.column) + 1;
            f.message = "UI piece renders a looped button grid without any canvas, scene, or plot geometric view; add "
                        "a canvas, scene, or plot view and select items directly on that geometry (source: " +
                        f.source + ").";
        }
        out.lint.push_back(std::move(f));
    }

    // Rule 5: piece.ui_lint_discrete_filter_table
    if (visitor.has_table && visitor.has_discrete_selection && !visitor.has_primary_geometric_view &&
        !visitor.has_continuous_control_rule5) {
        UiLintFinding f;
        f.code = caliper_codes::kPieceUiLintDiscreteFilterTable;
        f.source = kSrcDirectManip;
        f.line = static_cast<int>(visitor.table_loc.begin.line) + 1;
        f.column = static_cast<int>(visitor.table_loc.begin.column) + 1;
        f.message = "UI piece pairs a table with discrete selection without any canvas, scene, or plot geometric view "
                    "or continuous control; add a canvas, scene, or plot view or link a slider or canvas.drag control "
                    "to the selection (source: " +
                    f.source + ").";
        out.lint.push_back(std::move(f));
    }

    InterfaceLintVisitor interface_lint(root);
    root->visit(&interface_lint);
    ManualDragVisitor manual_drag(interface_lint);
    manual_drag.analyze(root);
    for (auto& finding : interface_lint.findings) out.lint.push_back(std::move(finding));

    // Rule 6: piece.ui_lint_baked_data
    BakedDataVisitor baked_visitor;
    root->visit(&baked_visitor);
    for (UiLintFinding& f : baked_visitor.findings) {
        out.lint.push_back(std::move(f));
    }

    return out;
}

UiPieceAnalysis analyze_ui_piece(std::string_view source) {
    if (source.empty() || source.size() > limits::kSourceBytesMax) return {};
    try {
        Luau::Allocator allocator;
        Luau::AstNameTable names(allocator);
        Luau::ParseOptions parse_opts;
        Luau::ParseResult parsed = Luau::Parser::parse(source.data(), source.size(), names, allocator, parse_opts);
        if (!parsed.root || !parsed.errors.empty()) return {};
        return analyze_ui_piece_ast(parsed.root);
    } catch (...) {
        return {};
    }
}

}  // namespace caliper_ui
