#!/usr/bin/env python3
"""Agent-built MNIST dashboard UI piece instrument via caliper-mcp (fixture: tests/fixtures/mnist_dashboard/).

Drives the hidden Caliper App exclusively through ``caliper-mcp`` on a managed run of canonical
``python/caliper/examples/mnist.py`` (with no person involved and no edits to ``mnist.py``):

1. Builds a live direct-interaction UI piece instrument through ``caliper-mcp`` alone:
   - ``mnist_ctrl`` (``primitive = "ui"``, ``mnist_training_control@1``): logarithmic learning-rate
     slider, quick presets, and ``Apply LR`` plus ``Pause``, ``Step``, and ``Resume`` buttons (all
     acting through ``cmd.run`` with their review cards), a live NLL loss plot from
     ``sources.series("loss")``, a live 10x10 probe confusion matrix (``plot.heatmap``) with hover
     readout (``plot.hovered`` + ``plot.mouse_pos``) and direct cell click selection
     (``plot.clicked`` -> ``(true_class, pred_class)``), and a per-class probe accuracy bar chart
     (``plot.bars``) with direct bar click selection (``plot.clicked`` -> ``true_class``);
   - ``digit_samples`` (``primitive = "ui"``, ``mnist_probe_digits@1``, title
     ``"Probe Digits (Linked Selection)"``): filters an 80-sample GPU-packed ``28x28`` MNIST probe
     bank by the linked ``(selected_true, selected_pred)`` selection and renders matching ``28x28``
     digits inline via ``ui.image`` alongside a clickable prediction breakdown table, with concise
     labels that fit or wrap cleanly and never end in an ellipsis.
2. Drives real ImGui pointer input in the hidden Caliper App (``CALIPER_TEST_BLUEPRINT_UI``) on
   ``Pause``, ``Step``, ``LR 0.25`` + ``Apply LR``, a ``10x10`` confusion-matrix cell (capturing a
   mid-interaction screenshot with the live hover readout active), a per-class accuracy bar, and
   ``Resume``, verifying ``UI piece`` review cards, run state transitions, and linked selection.
3. Opens the saved instrument's viewer link in Caliper Web (headless Chromium with WebGPU /
   SwiftShader when Node + Playwright + WebAssembly views are present, required with
   ``--require-web``), verifies direct bar click, confusion-matrix cell click, hover readout, and
   matching ``28x28`` ``ui.image`` tiles with zero HTTP write commands, and saves 1280x800 PNG
   screenshots of both surfaces.

Usage:
    python tests/acceptance/ui_piece_instrument.py [<capture_dir>]
        [--app <caliper>] [--mcp <caliper-mcp>] [--python <python>]
        [--data-dir <mnist_cache>] [--work <work_dir>] [--projects swiftshader]
        [--require-web] [--ctest]
    On Linux, run with the installed arm64 package's Python on Xorg.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from threading import Condition, Thread

from desktop_gpu import GPU, check_gpu, check_renderer
from mnist_history import HISTORY_STEPS, check_kept_steps, check_ui_data, history_ready, kept_source

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if GPU == "mps" and str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from caliper._env_gen import (  # noqa: E402
    CALIPER_AGENT_OFFLINE,
    CALIPER_API,
    CALIPER_AUTOLAUNCH,
    CALIPER_DATA_DIR,
    CALIPER_EXIT_AFTER,
    CALIPER_HIDDEN,
    CALIPER_INSTRUMENT_PATH,
    CALIPER_MNIST_DATA_DIR,
    CALIPER_RUN_PYTHON,
    CALIPER_TEST_APPROVALS,
    CALIPER_TEST_BLUEPRINT_UI,
    CALIPER_TEST_BLUEPRINT_UI_SHOTS,
    CALIPER_USER_INSTRUMENTS_DIR,
    CALIPER_WINDOW_SIZE,
    CALIPER_WORKSPACE,
)

TRAIN_SCRIPT = ROOT / "python" / "caliper" / "examples" / "mnist.py"
DEFAULT_DATA_DIR = Path(
    os.environ.get(CALIPER_MNIST_DATA_DIR, str(Path.home() / ".cache" / "caliper" / "mnist"))
).expanduser()

PLACES = {"caliper": "caliper", "caliper-mcp": "src/builder/mcp/caliper-mcp"}
META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
    "io.modelcontextprotocol/clientInfo": {"name": "mnist-dashboard-instrument", "version": "2"},
}
MCP_CARDS = {
    "blueprint_new", "blueprint_open", "run_start", "run_pause", "run_set_param", "run_fork", "run_stop",
    "piece_update", "state_create", "state_set", "panel_create", "panel_patch",
    "program_create", "source_add", "layout_place", "layout_set", "control_create",
    "control_patch", "cursor_set", "selection_set", "intervene_set", "intervene_clear",
    "program_remove", "panel_remove", "instrument_save",
}

# One-pass WGSL compute program producing a 10x10 live confusion count tensor
# (row = true digit 0..9, column = predicted digit 0..9) from probe.logits and probe.labels.
PROBE_CONFUSION_WGSL = """
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(1)
fn compute_confusion() {
    for (var k = 0u; k < 100u; k = k + 1u) {
        out[k] = 0.0;
    }
    let n = min(arrayLength(&labels), arrayLength(&logits) / 10u);
    for (var i = 0u; i < n; i = i + 1u) {
        let true_cls = labels[i];
        if (true_cls < 10u) {
            let base = i * 10u;
            var best_c = 0u;
            var best_v = logits[base];
            for (var c = 1u; c < 10u; c = c + 1u) {
                let v = logits[base + c];
                if (v > best_v) {
                    best_v = v;
                    best_c = c;
                }
            }
            let idx = true_cls * 10u + best_c;
            out[idx] = out[idx] + 1.0;
        }
    }
}
""".strip() + "\n"

# GPU compute program packing 80 diverse 28x28 MNIST probe digits (misclassified first, then
# balanced across all 10 classes) into an 8x10 atlas of shape [224, 280] (62,720 <= 65,536 floats).
PROBE_DIGIT_BANK_WGSL = """
@group(0) @binding(0) var<storage, read> images: array<f32>;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read> labels: array<u32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

fn pred_class(i: u32) -> u32 {
    let base = i * 10u;
    var best_c = 0u;
    var best_v = logits[base];
    for (var c = 1u; c < 10u; c = c + 1u) {
        let v = logits[base + c];
        if (v > best_v) {
            best_v = v;
            best_c = c;
        }
    }
    return best_c;
}

@compute @workgroup_size(1)
fn pack_digit_images() {
    let n_raw = min(min(arrayLength(&labels), arrayLength(&logits) / 10u), arrayLength(&images) / 784u);
    let n = min(n_raw, 512u);

    var taken: array<u32, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        taken[k] = 0u;
    }
    var class_cnt: array<u32, 10>;
    for (var d = 0u; d < 10u; d = d + 1u) {
        class_cnt[d] = 0u;
    }
    var sel_idx: array<u32, 80>;
    var count = 0u;

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 30u) { break; }
        let t = labels[i];
        if (t < 10u) {
            if (pred_class(i) != t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                sel_idx[count] = i;
                count = count + 1u;
            }
        }
    }

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 80u) { break; }
        if ((taken[i >> 5u] & (1u << (i & 31u))) != 0u) { continue; }
        let t = labels[i];
        if (t < 10u && class_cnt[t] < 5u) {
            if (pred_class(i) == t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                class_cnt[t] = class_cnt[t] + 1u;
                sel_idx[count] = i;
                count = count + 1u;
            }
        }
    }

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 80u) { break; }
        if ((taken[i >> 5u] & (1u << (i & 31u))) != 0u) { continue; }
        let t = labels[i];
        if (t < 10u && class_cnt[t] < 8u) {
            if (pred_class(i) == t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                class_cnt[t] = class_cnt[t] + 1u;
                sel_idx[count] = i;
                count = count + 1u;
            }
        }
    }

    for (var s = 0u; s < 80u; s = s + 1u) {
        let tr = s / 10u;
        let tc = s % 10u;
        if (s < count) {
            let src_base = sel_idx[s] * 784u;
            for (var py = 0u; py < 28u; py = py + 1u) {
                let dst_row = (tr * 28u + py) * 280u + tc * 28u;
                let src_row = src_base + py * 28u;
                for (var px = 0u; px < 28u; px = px + 1u) {
                    out[dst_row + px] = images[src_row + px];
                }
            }
        } else {
            for (var py = 0u; py < 28u; py = py + 1u) {
                let dst_row = (tr * 28u + py) * 280u + tc * 28u;
                for (var px = 0u; px < 28u; px = px + 1u) {
                    out[dst_row + px] = 0.0;
                }
            }
        }
    }
}
""".strip() + "\n"

# Companion [80, 5] metadata tensor: (sample_idx, true_cls, pred_cls, pred_conf, true_conf).
PROBE_DIGIT_META_WGSL = """
@group(0) @binding(0) var<storage, read> logits: array<f32>;
@group(0) @binding(1) var<storage, read> labels: array<u32>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

struct PredInfo {
    pred: u32,
    pred_conf: f32,
    true_conf: f32,
}

fn eval_sample(i: u32, true_cls: u32) -> PredInfo {
    let base = i * 10u;
    var best_c = 0u;
    var best_v = logits[base];
    for (var c = 1u; c < 10u; c = c + 1u) {
        let v = logits[base + c];
        if (v > best_v) {
            best_v = v;
            best_c = c;
        }
    }
    var sum_exp = 0.0;
    for (var c = 0u; c < 10u; c = c + 1u) {
        sum_exp = sum_exp + exp(logits[base + c] - best_v);
    }
    let inv_sum = 1.0 / max(sum_exp, 1e-12);
    let pred_conf = inv_sum;
    let true_conf = exp(logits[base + true_cls] - best_v) * inv_sum;
    return PredInfo(best_c, pred_conf, true_conf);
}

@compute @workgroup_size(1)
fn pack_digit_meta() {
    for (var k = 0u; k < 80u * 5u; k = k + 1u) {
        out[k] = -1.0;
    }
    let n = min(min(arrayLength(&labels), arrayLength(&logits) / 10u), 512u);
    var taken: array<u32, 16>;
    for (var k = 0u; k < 16u; k = k + 1u) {
        taken[k] = 0u;
    }
    var class_cnt: array<u32, 10>;
    for (var d = 0u; d < 10u; d = d + 1u) {
        class_cnt[d] = 0u;
    }
    var count = 0u;

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 30u) { break; }
        let t = labels[i];
        if (t < 10u) {
            let info = eval_sample(i, t);
            if (info.pred != t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                let b = count * 5u;
                out[b + 0u] = f32(i);
                out[b + 1u] = f32(t);
                out[b + 2u] = f32(info.pred);
                out[b + 3u] = info.pred_conf;
                out[b + 4u] = info.true_conf;
                count = count + 1u;
            }
        }
    }

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 80u) { break; }
        if ((taken[i >> 5u] & (1u << (i & 31u))) != 0u) { continue; }
        let t = labels[i];
        if (t < 10u && class_cnt[t] < 5u) {
            let info = eval_sample(i, t);
            if (info.pred == t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                class_cnt[t] = class_cnt[t] + 1u;
                let b = count * 5u;
                out[b + 0u] = f32(i);
                out[b + 1u] = f32(t);
                out[b + 2u] = f32(info.pred);
                out[b + 3u] = info.pred_conf;
                out[b + 4u] = info.true_conf;
                count = count + 1u;
            }
        }
    }

    for (var i = 0u; i < n; i = i + 1u) {
        if (count >= 80u) { break; }
        if ((taken[i >> 5u] & (1u << (i & 31u))) != 0u) { continue; }
        let t = labels[i];
        if (t < 10u && class_cnt[t] < 8u) {
            let info = eval_sample(i, t);
            if (info.pred == t) {
                taken[i >> 5u] = taken[i >> 5u] | (1u << (i & 31u));
                class_cnt[t] = class_cnt[t] + 1u;
                let b = count * 5u;
                out[b + 0u] = f32(i);
                out[b + 1u] = f32(t);
                out[b + 2u] = f32(info.pred);
                out[b + 3u] = info.pred_conf;
                out[b + 4u] = info.true_conf;
                count = count + 1u;
            }
        }
    }
}
""".strip() + "\n"

TRAINING_CONTROL_UI_LUAU = r"""--!strict

local function get_num_state(id: string, fallback: number): number
    local v = state.get(id)
    if type(v) == "number" then
        return v
    end
    return fallback
end

local function clamp_int(v: number, lo: number, hi: number): number
    local r = math.floor(v + 0.5)
    if r < lo then
        return lo
    end
    if r > hi then
        return hi
    end
    return r
end

local function draw_plot_box(x1: number, y1: number, x2: number, y2: number, color: number, thickness: number): ()
    local px1, py1 = plot.plot_to_pixels(x1, y1)
    local px2, py2 = plot.plot_to_pixels(x2, y2)
    local rx = math.min(px1, px2)
    local ry = math.min(py1, py2)
    local rw = math.abs(px2 - px1)
    local rh = math.abs(py2 - py1)
    if rw > 0.5 and rh > 0.5 then
        plot.draw_rect(rx, ry, rw, rh, color, thickness)
    end
end

local function draw_plot_filled_box(x1: number, y1: number, x2: number, y2: number, color: number): ()
    local px1, py1 = plot.plot_to_pixels(x1, y1)
    local px2, py2 = plot.plot_to_pixels(x2, y2)
    local rx = math.min(px1, px2)
    local ry = math.min(py1, py2)
    local rw = math.abs(px2 - px1)
    local rh = math.abs(py2 - py1)
    if rw > 0.5 and rh > 0.5 then
        plot.draw_rect_filled(rx, ry, rw, rh, color)
    end
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, avail_h = ui.avail_size()

        local lr = math.clamp(get_num_state("lr", 1.0), 0.005, 2.0)
        local sel_true = clamp_int(get_num_state("selected_true", 0), 0, 9)
        local sel_pred = clamp_int(get_num_state("selected_pred", -1), -1, 9)

        local loss_s = sources.series("loss")
        local lr_s = sources.series("lr_series")
        local cm = sources.tensor("confusion")

        local last_loss_str = "--"
        local last_step_num = ctx.step or 0
        if loss_s and #loss_s.y > 0 then
            local n = #loss_s.y
            last_loss_str = string.format("%.4f", loss_s.y[n])
            if #loss_s.x >= n and loss_s.x[n] > last_step_num then
                last_step_num = math.floor(loss_s.x[n] + 0.5)
            end
        end

        local applied_lr_str = "--"
        if lr_s and #lr_s.y > 0 then
            applied_lr_str = string.format("%.4f", lr_s.y[#lr_s.y])
        end

        local row_totals: { number } = table.create(10, 0)
        local diag_counts: { number } = table.create(10, 0)
        local acc_xs: { number } = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 }
        local acc_ys: { number } = table.create(10, 0)
        local total_probe = 0
        local total_correct = 0
        local cm_max = 1.0
        local has_cm = false

        if cm and #cm.values >= 100 then
            has_cm = true
            local vals = cm.values
            for r = 0, 9 do
                local rt = 0
                for c = 0, 9 do
                    local v = vals[r * 10 + c + 1] or 0
                    rt += v
                    if v > cm_max then
                        cm_max = v
                    end
                    if r == c then
                        diag_counts[r + 1] = v
                        total_correct += v
                    end
                end
                row_totals[r + 1] = rt
                total_probe += rt
                if rt > 0 then
                    acc_ys[r + 1] = (100.0 * diag_counts[r + 1]) / rt
                else
                    acc_ys[r + 1] = 0.0
                end
            end
        end

        local probe_acc_str = "--"
        if total_probe > 0 then
            probe_acc_str = string.format(
                "%.1f%% (%d/%d)",
                (100.0 * total_correct) / total_probe,
                math.floor(total_correct + 0.5),
                math.floor(total_probe + 0.5)
            )
        end

        ui.text_mono(string.format(
            "Step %d  |  Loss %s  |  Applied LR %s  |  Probe Acc %s",
            last_step_num,
            last_loss_str,
            applied_lr_str,
            probe_acc_str
        ))

        local next_lr, lr_changed = ui.slider("Learning Rate", lr, 0.005, 2.0, {
            logarithmic = true,
            format = "%.4f",
        })
        if lr_changed then
            lr = math.clamp(next_lr, 0.005, 2.0)
            state.set("lr", lr)
        end

        local function draw_lr_buttons(): ()
            if ui.small_button("LR 0.10") then
                lr = 0.10
                state.set("lr", lr)
            end
            if ui.small_button("LR 0.25") then
                lr = 0.25
                state.set("lr", lr)
            end
            if ui.small_button("LR 1.00") then
                lr = 1.00
                state.set("lr", lr)
            end
            if ui.button("Apply LR") then
                cmd.run("run.set_param", { name = "lr", value = lr })
            end
        end

        local function draw_run_buttons(): ()
            if ui.button("Pause") then
                cmd.run("run.pause", { op = "pause" })
            end
            if ui.button("Step") then
                cmd.run("run.pause", { op = "step", count = 1 })
            end
            if ui.button("Resume") then
                cmd.run("run.pause", { op = "resume" })
            end
        end

        if avail_w >= 500 then
            ui.row(function(): ()
                draw_lr_buttons()
                ui.dummy(8, 1)
                draw_run_buttons()
            end)
        else
            ui.row(draw_lr_buttons)
            ui.row(draw_run_buttons)
        end

        ui.separator()

        local loss_h = math.clamp(math.floor(avail_h * 0.24), 130, 185)
        if plot.begin("Training NLL Loss", {
            height = loss_h,
            x_label = "Step",
            y_label = "NLL Loss",
            legend = false,
        }) then
            if loss_s and #loss_s.y > 0 then
                plot.line("NLL Loss", loss_s.x, loss_s.y, {
                    color = theme.accent,
                    line_weight = 1.75,
                })
            end
            plot.finish()
        end

        ui.spacing()

        local side_by_side = avail_w >= 580
        local gap = 18
        local cm_w = side_by_side and math.floor((avail_w - gap) * 0.51) or avail_w
        local bar_w = side_by_side and math.max(215, avail_w - cm_w - gap) or avail_w
        local rem_h = avail_h - loss_h - 150
        local chart_h = side_by_side and math.clamp(rem_h, 255, 375) or 255

        local cm_hover_text: string? = nil
        local bar_hover_text: string? = nil

        local function draw_confusion_section(): ()
            if plot.begin("Probe Confusion Matrix (512)", {
                width = cm_w,
                height = chart_h,
                x_label = "Predicted Digit",
                y_label = "True Digit",
                x_min = -0.8,
                x_max = 10.0,
                y_min = -0.85,
                y_max = 10.8,
                legend = false,
            }) then
                if cm and has_cm then
                    plot.heatmap("cm", cm, {
                        colormap = "magma",
                        scale_min = 0.0,
                        scale_max = cm_max,
                        x_min = 0.0,
                        y_min = 0.0,
                        x_max = 10.0,
                        y_max = 10.0,
                    })

                    local label_color = theme.secondary
                    for d = 0, 9 do
                        local lx, ly = plot.plot_to_pixels(-0.48, 9.5 - d)
                        local row_col = (d == sel_true) and theme.accent or label_color
                        plot.draw_text(lx - 4, ly - 6, tostring(d), row_col, true)

                        local cx, cy = plot.plot_to_pixels(d + 0.5, 10.42)
                        local col_col = (d == sel_pred) and theme.accent or label_color
                        plot.draw_text(cx - 4, cy - 6, tostring(d), col_col, true)
                    end

                    local vals = cm.values
                    local err_border = theme.with_alpha(theme.warning, 210)
                    for r = 0, 9 do
                        for c = 0, 9 do
                            local v = vals[r * 10 + c + 1] or 0
                            if v > 0.5 then
                                local iv = math.floor(v + 0.5)
                                local cx, cy = plot.plot_to_pixels(c + 0.5, 9.5 - r)
                                local s = tostring(iv)
                                local tx = cx - (#s * 3.5)
                                local ty = cy - 6
                                local norm = v / cm_max
                                local txt_col = if r ~= c
                                    then theme.warning
                                    elseif norm > 0.55 then theme.deep
                                    else theme.text
                                plot.draw_text(tx, ty, s, txt_col, true)
                                if r ~= c then
                                    draw_plot_box(c + 0.04, 9 - r + 0.04, c + 0.96, 10 - r - 0.04, err_border, 1.5)
                                end
                            end
                        end
                    end

                    local sel_outline = theme.accent
                    local sel_inner = theme.rgba(255, 255, 255, 220)
                    if sel_pred >= 0 then
                        draw_plot_box(sel_pred, 9 - sel_true, sel_pred + 1, 10 - sel_true, sel_outline, 2.5)
                        draw_plot_box(
                            sel_pred + 0.06,
                            9 - sel_true + 0.06,
                            sel_pred + 0.94,
                            10 - sel_true - 0.06,
                            sel_inner,
                            1.0
                        )
                    else
                        draw_plot_box(0, 9 - sel_true, 10, 10 - sel_true, sel_outline, 2.5)
                    end

                    if plot.hovered() then
                        local mx, my = plot.mouse_pos()
                        if mx >= 0.0 and mx < 10.0 and my >= 0.0 and my < 10.0 then
                            local hc = clamp_int(math.floor(mx), 0, 9)
                            local hr = clamp_int(9 - math.floor(my), 0, 9)
                            local hv = vals[hr * 10 + hc + 1] or 0
                            local hrt = row_totals[hr + 1] or 0
                            local hpct = if hrt > 0 then (100.0 * hv) / hrt else 0.0
                            local hov_col = theme.with_alpha(theme.text, 200)
                            draw_plot_box(hc + 0.02, 9 - hr + 0.02, hc + 0.98, 10 - hr - 0.02, hov_col, 1.5)
                            cm_hover_text = string.format(
                                "Hover: T%d -> P%d | %d/%d (%.1f%%)",
                                hr,
                                hc,
                                math.floor(hv + 0.5),
                                math.floor(hrt + 0.5),
                                hpct
                            )
                        end
                    end

                    local clicked, px, py = plot.clicked()
                    if clicked then
                        if px >= 0.0 and px < 10.0 and py >= 0.0 and py < 10.0 then
                            local cc = clamp_int(math.floor(px), 0, 9)
                            local cr = clamp_int(9 - math.floor(py), 0, 9)
                            local cv = vals[cr * 10 + cc + 1] or 0
                            sel_true = cr
                            sel_pred = cc
                            state.set("selected_true", cr)
                            state.set("selected_pred", cc)
                            picks.select({
                                entity = "confusion_matrix",
                                row = cr,
                                column = cc,
                                index = cr * 10 + cc,
                                value = cv,
                                fields = { true_class = cr, pred_class = cc },
                            })
                        elseif px >= -0.8 and px < 0.0 and py >= 0.0 and py < 10.0 then
                            local cr = clamp_int(9 - math.floor(py), 0, 9)
                            sel_true = cr
                            sel_pred = -1
                            state.set("selected_true", cr)
                            state.set("selected_pred", -1)
                            picks.select({
                                entity = "confusion_matrix",
                                row = cr,
                                column = -1,
                                index = cr,
                                value = acc_ys[cr + 1],
                                fields = { true_class = cr, pred_class = -1 },
                            })
                        end
                    end
                end
                plot.finish()
            end

            if cm_hover_text then
                ui.tooltip(cm_hover_text)
                ui.text_mono(cm_hover_text)
            elseif has_cm and cm then
                local rt = row_totals[sel_true + 1] or 0
                if sel_pred >= 0 then
                    local cv = cm.values[sel_true * 10 + sel_pred + 1] or 0
                    local pct = if rt > 0 then (100.0 * cv) / rt else 0.0
                    ui.text_mono(string.format(
                        "Selected: T%d -> P%d | %d/%d (%.1f%%)",
                        sel_true,
                        sel_pred,
                        math.floor(cv + 0.5),
                        math.floor(rt + 0.5),
                        pct
                    ))
                else
                    local dg = diag_counts[sel_true + 1] or 0
                    local pct = if rt > 0 then (100.0 * dg) / rt else 0.0
                    ui.text_mono(string.format(
                        "Selected: T%d all | %d/%d (%.1f%%)",
                        sel_true,
                        math.floor(dg + 0.5),
                        math.floor(rt + 0.5),
                        pct
                    ))
                end
            else
                ui.text_muted("Waiting for probe confusion matrix...")
            end
        end

        local function draw_accuracy_section(): ()
            if plot.begin("Per-Class Probe Accuracy (%)", {
                width = bar_w,
                height = chart_h,
                x_label = "True Digit",
                y_label = "Accuracy (%)",
                x_min = -0.8,
                x_max = 9.8,
                y_min = 0.0,
                y_max = 109.0,
                legend = false,
            }) then
                if has_cm then
                    plot.hline("100%", { 100.0 }, { color = theme.rule, line_weight = 1.0 })
                    plot.bars("Class Accuracy", acc_xs, acc_ys, {
                        color = theme.accent,
                        bar_size = 0.65,
                    })

                    local sel_val = acc_ys[sel_true + 1] or 0.0
                    draw_plot_filled_box(
                        sel_true - 0.36,
                        0.0,
                        sel_true + 0.36,
                        107.0,
                        theme.with_alpha(theme.accent, 34)
                    )
                    draw_plot_box(
                        sel_true - 0.36,
                        0.0,
                        sel_true + 0.36,
                        math.max(sel_val, 3.0),
                        theme.rgba(255, 255, 255, 235),
                        2.0
                    )

                    local sx, sy = plot.plot_to_pixels(sel_true, math.min(sel_val + 4.5, 105.0))
                    local lim = plot.limits()
                    local left_px, _ = plot.plot_to_pixels(lim.x_min, 0.0)
                    local right_px, _ = plot.plot_to_pixels(lim.x_max, 0.0)
                    local sel_lbl = string.format("%.0f%%", sel_val)
                    local half_w = #sel_lbl * 3.5
                    local lbl_x = math.clamp(sx - half_w, left_px + 4.0, right_px - half_w * 2.0 - 4.0)
                    plot.draw_text(lbl_x, sy - 6, sel_lbl, theme.text, true)

                    if plot.hovered() then
                        local mx, my = plot.mouse_pos()
                        if mx >= -0.5 and mx <= 9.5 and my >= 0.0 and my <= 109.0 then
                            local hd = clamp_int(mx, 0, 9)
                            local hdg = diag_counts[hd + 1] or 0
                            local hrt = row_totals[hd + 1] or 0
                            local hacc = acc_ys[hd + 1] or 0.0
                            draw_plot_box(
                                hd - 0.38,
                                0.0,
                                hd + 0.38,
                                math.max(hacc, 3.0),
                                theme.with_alpha(theme.warning, 210),
                                1.5
                            )
                            bar_hover_text = string.format(
                                "Hover: Digit %d | %d/%d (%.1f%%)",
                                hd,
                                math.floor(hdg + 0.5),
                                math.floor(hrt + 0.5),
                                hacc
                            )
                        end
                    end

                    local clicked, px, py = plot.clicked()
                    if clicked and px >= -0.5 and px <= 9.5 and py >= 0.0 and py <= 109.0 then
                        local d = clamp_int(px, 0, 9)
                        sel_true = d
                        sel_pred = -1
                        state.set("selected_true", d)
                        state.set("selected_pred", -1)
                        picks.select({
                            entity = "class_accuracy",
                            row = d,
                            column = -1,
                            index = d,
                            value = acc_ys[d + 1],
                            fields = { true_class = d, pred_class = -1 },
                        })
                    end
                end
                plot.finish()
            end

            if bar_hover_text then
                ui.tooltip(bar_hover_text)
                ui.text_mono(bar_hover_text)
            elseif has_cm then
                local dg = diag_counts[sel_true + 1] or 0
                local rt = row_totals[sel_true + 1] or 0
                local acc = acc_ys[sel_true + 1] or 0.0
                ui.text_mono(string.format(
                    "Digit %d: %d/%d correct (%.1f%%)",
                    sel_true,
                    math.floor(dg + 0.5),
                    math.floor(rt + 0.5),
                    acc
                ))
            else
                ui.text_muted("Waiting for per-class accuracy...")
            end
        end

        if side_by_side then
            ui.group(draw_confusion_section)
            ui.same_line(0, gap)
            ui.group(draw_accuracy_section)
        else
            draw_confusion_section()
            ui.spacing()
            draw_accuracy_section()
        end

        ui.text_muted("Click a confusion cell for (True -> Pred) or an accuracy bar for all predictions of a digit.")
    end,
}
"""

PROBE_DIGITS_UI_LUAU = r"""--!strict

type SampleEntry = {
    slot: number,
    sample_idx: number,
    true_cls: number,
    pred_cls: number,
    pred_conf: number,
    true_conf: number,
}

type CachedTile = {
    slot: number,
    td: TensorData,
}

local tile_cache_sig = ""
local tile_cache: { CachedTile } = {}

local function get_num_state(id: string, fallback: number): number
    local v = state.get(id)
    if type(v) == "number" then
        return v
    end
    return fallback
end

local function clamp_int(v: number, lo: number, hi: number): number
    local r = math.floor(v + 0.5)
    if r < lo then
        return lo
    end
    if r > hi then
        return hi
    end
    return r
end

local function extract_tile(bank_vals: { number }, slot: number): TensorData
    local tr = math.floor(slot / 10)
    local tc = slot % 10
    local pixels: { number } = table.create(784, 0.0)
    local dst = 1
    for py = 0, 27 do
        local row_base = (tr * 28 + py) * 280 + tc * 28
        for px = 0, 27 do
            pixels[dst] = bank_vals[row_base + px + 1] or 0.0
            dst += 1
        end
    end
    return {
        dtype = "f32",
        shape = { 28, 28 },
        values = pixels,
    }
end

return {
    draw = function(ctx: UiContext): ()
        local avail_w, _avail_h = ui.avail_size()

        local sel_true = clamp_int(get_num_state("selected_true", 0), 0, 9)
        local sel_pred = clamp_int(get_num_state("selected_pred", -1), -1, 9)
        local linked = picks.selection("mnist_ctrl")
        if linked ~= nil and linked.fields ~= nil then
            local ft: number? = linked.fields.true_class
            local fp: number? = linked.fields.pred_class
            if ft ~= nil and sel_true == 0 and get_num_state("selected_true", -99) == -99 then
                sel_true = clamp_int(ft, 0, 9)
            end
            if fp ~= nil and sel_pred == -1 and get_num_state("selected_pred", -99) == -99 then
                sel_pred = clamp_int(fp, -1, 9)
            end
        end

        local cm = sources.tensor("confusion")
        local bank = sources.tensor("digit_bank")
        local meta = sources.tensor("digit_meta")

        local row_counts: { number } = table.create(10, 0)
        local row_total = 0
        local has_cm = false
        if cm and #cm.values >= 100 then
            has_cm = true
            for c = 0, 9 do
                local v = cm.values[sel_true * 10 + c + 1] or 0
                row_counts[c + 1] = v
                row_total += v
            end
        end

        local matched: { SampleEntry } = {}
        local bank_total = 0
        if meta and #meta.values >= 5 then
            local mvals = meta.values
            local slots = math.min(80, math.floor(#mvals / 5))
            for s = 0, slots - 1 do
                local b = s * 5
                local sidx = mvals[b + 1] or -1
                if sidx >= 0 then
                    bank_total += 1
                    local t_cls = clamp_int(mvals[b + 2] or -1, -1, 9)
                    local p_cls = clamp_int(mvals[b + 3] or -1, -1, 9)
                    local p_conf = math.clamp(mvals[b + 4] or 0.0, 0.0, 1.0)
                    local t_conf = math.clamp(mvals[b + 5] or 0.0, 0.0, 1.0)
                    if t_cls == sel_true and (sel_pred < 0 or p_cls == sel_pred) then
                        table.insert(matched, {
                            slot = s,
                            sample_idx = math.floor(sidx + 0.5),
                            true_cls = t_cls,
                            pred_cls = p_cls,
                            pred_conf = p_conf,
                            true_conf = t_conf,
                        })
                    end
                end
            end
        end

        if sel_pred >= 0 then
            local status = if sel_pred == sel_true then "Correct" else "Misclassified"
            ui.row(function(): ()
                ui.text(string.format("True %d -> Pred %d (%s)", sel_true, sel_pred, status))
                ui.dummy(8, 1)
                if ui.small_button("Show All Preds") then
                    sel_pred = -1
                    state.set("selected_pred", -1)
                    picks.select({
                        entity = "digit_samples",
                        row = sel_true,
                        column = -1,
                        index = sel_true,
                        fields = { true_class = sel_true, pred_class = -1 },
                    })
                end
            end)
        else
            ui.text(string.format("True %d (All Predictions)", sel_true))
        end

        if has_cm then
            if sel_pred >= 0 then
                local c_cnt = row_counts[sel_pred + 1] or 0
                local c_pct = if row_total > 0 then (100.0 * c_cnt) / row_total else 0.0
                ui.text_mono(string.format(
                    "Probe 512: %d of %d (%.1f%%)  |  Bank matches: %d",
                    math.floor(c_cnt + 0.5),
                    math.floor(row_total + 0.5),
                    c_pct,
                    #matched
                ))
            else
                local diag = row_counts[sel_true + 1] or 0
                local errs = row_total - diag
                local acc = if row_total > 0 then (100.0 * diag) / row_total else 0.0
                ui.text_mono(string.format(
                    "Correct: %d/%d (%.1f%%)  |  Errors: %d  |  Bank: %d",
                    math.floor(diag + 0.5),
                    math.floor(row_total + 0.5),
                    acc,
                    math.floor(errs + 0.5),
                    #matched
                ))
            end
        else
            ui.text_muted("Waiting for probe summary...")
        end

        ui.separator()

        if has_cm and row_total > 0 then
            ui.text_muted(string.format("Prediction breakdown for True %d (click a row to filter):", sel_true))
            if ui.begin_table("pred_breakdown", 4) then
                ui.table_setup_column("Predicted", 84)
                ui.table_setup_column("Count", 74)
                ui.table_setup_column("Share", 74)
                ui.table_setup_column("Outcome", 104)
                ui.table_headers_row()

                for c = 0, 9 do
                    local cnt = row_counts[c + 1] or 0
                    if cnt > 0.5 or c == sel_pred then
                        local pct = (100.0 * cnt) / row_total
                        local outcome = if c == sel_true then "Correct" else "Misclassified"
                        ui.table_next_row()
                        ui.table_next_column()
                        local is_sel = (sel_pred == c)
                        if ui.selectable(string.format("Pred %d##br_%d", c, c), is_sel) then
                            local next_p = if is_sel then -1 else c
                            sel_pred = next_p
                            state.set("selected_pred", next_p)
                            picks.select({
                                entity = "pred_breakdown",
                                row = sel_true,
                                column = next_p,
                                index = if next_p >= 0 then sel_true * 10 + next_p else sel_true,
                                value = cnt,
                                fields = { true_class = sel_true, pred_class = next_p },
                            })
                        end
                        ui.table_next_column()
                        ui.text_mono(string.format("%d/%d", math.floor(cnt + 0.5), math.floor(row_total + 0.5)))
                        ui.table_next_column()
                        ui.text_mono(string.format("%.1f%%", pct))
                        ui.table_next_column()
                        ui.text(outcome)
                    end
                end
                ui.end_table()
            end
            ui.separator()
        end

        local max_show = math.min(#matched, 12)
        if not bank or #bank.values < 62720 then
            ui.text_muted("Waiting for 28x28 probe digit bank...")
            return
        end

        if max_show == 0 then
            local cell_cnt = if has_cm and sel_pred >= 0 then (row_counts[sel_pred + 1] or 0) else 0
            if sel_pred >= 0 and cell_cnt < 0.5 then
                ui.text_muted(string.format("Zero probe samples match True %d -> Pred %d.", sel_true, sel_pred))
                ui.text_muted("Click a non-zero matrix cell or an accuracy bar to view digits.")
            else
                ui.text_muted(string.format("No matching examples in the %d-sample bank.", bank_total))
            end
            return
        end

        ui.text_muted(string.format("Showing %d of %d matching 28x28 probe digits:", max_show, #matched))
        ui.spacing()

        local sig_parts: { string } = {
            tostring(ctx.step or -1),
            tostring(sel_true),
            tostring(sel_pred),
            tostring(max_show),
        }
        for i = 1, max_show do
            local m = matched[i]
            table.insert(sig_parts, string.format("%d:%d:%.3f", m.slot, m.sample_idx, m.pred_conf))
        end
        local sig = table.concat(sig_parts, "|")
        if sig ~= tile_cache_sig then
            tile_cache = {}
            local bvals = bank.values
            for i = 1, max_show do
                local m = matched[i]
                table.insert(tile_cache, {
                    slot = m.slot,
                    td = extract_tile(bvals, m.slot),
                })
            end
            tile_cache_sig = sig
        end

        local cols = clamp_int(math.floor((avail_w + 8) / 148), 2, 4)
        local card_gap = 12
        local card_w = math.max(124, math.floor((avail_w - card_gap * (cols - 1)) / cols))
        local img_px = math.clamp(card_w - 28, 72, 108)

        for i = 1, max_show do
            local m = matched[i]
            local cached = tile_cache[i]
            local col_idx = (i - 1) % cols
            if col_idx > 0 then
                ui.same_line(col_idx * (card_w + card_gap), 0)
            elseif i > 1 then
                ui.spacing()
            end

            ui.group(function(): ()
                local img_in = ui.image("probe_tile_" .. tostring(i), cached.td, {
                    width = img_px,
                    height = img_px,
                    colormap = "greys",
                    min = 0.0,
                    max = 1.0,
                })
                local is_ok = (m.true_cls == m.pred_cls)
                if img_in.hovered then
                    ui.tooltip(string.format(
                        "Probe #%d\nTrue: %d  Pred: %d (%s)\nPred Conf: %.1f%%\nTrue Prob: %.1f%%",
                        m.sample_idx,
                        m.true_cls,
                        m.pred_cls,
                        if is_ok then "Correct" else "Misclassified",
                        m.pred_conf * 100.0,
                        m.true_conf * 100.0
                    ))
                end
                if img_in.clicked then
                    state.set("selected_true", m.true_cls)
                    state.set("selected_pred", m.pred_cls)
                    picks.select({
                        entity = "digit_tile",
                        row = m.true_cls,
                        column = m.pred_cls,
                        index = m.sample_idx,
                        value = m.pred_conf,
                        fields = { true_class = m.true_cls, pred_class = m.pred_cls },
                    })
                end

                ui.text_mono(string.format("#%d  T:%d P:%d", m.sample_idx, m.true_cls, m.pred_cls))
                if is_ok then
                    ui.text_muted(string.format("OK %.1f%%", m.pred_conf * 100.0))
                else
                    ui.text_mono(string.format("ERR %.0f%% (T %.0f%%)", m.pred_conf * 100.0, m.true_conf * 100.0))
                end
            end)
        end
    end,
}
"""


class Fail(Exception):
    pass


class Skip(Exception):
    pass


def find_built(name: str) -> str | None:
    folders = [
        f for f in list(ROOT.glob("cmake-build-*")) + list(ROOT.glob("build*"))
        if all((f / place).is_file() for place in PLACES.values())
    ]
    if not folders:
        return None
    newest = max(folders, key=lambda f: (f / PLACES["caliper"]).stat().st_mtime)
    return str(newest / PLACES[name])


def stop_proc(p: subprocess.Popen | None) -> None:
    if p is None or p.poll() is not None:
        return
    p.terminate()
    p.wait()


def desktop_runtime(args, find_built):
    if GPU is None:
        raise Skip("No desktop GPU test lane on this platform")
    if GPU == "cuda":
        if (os.uname().machine != "aarch64" or not os.environ.get("DISPLAY")
                or os.environ.get("XDG_SESSION_TYPE") == "wayland"):
            raise Skip("the Linux desktop lane requires arm64 and an Xorg display")
        app = args.app or shutil.which("caliper")
        if not app or not Path(app).is_file():
            raise Skip("caliper binary is not built")
        app_bin = Path(app).resolve().parent
        runtime = app_bin.parent / "share" / "caliper"
        if not (runtime / "examples" / "mnist" / "demo.toml").is_file():
            raise Fail(f"installed MNIST workspace missing under {runtime}")
        mcp = args.mcp or str(app_bin / "caliper-mcp")
        python = args.python or str(runtime / "venv" / "bin" / "python")
    else:
        app = args.app or find_built("caliper")
        mcp = args.mcp or find_built("caliper-mcp")
        python = args.python or sys.executable
        runtime = None

    for label, exe in (("caliper", app), ("caliper-mcp", mcp)):
        if not exe or not Path(exe).is_file():
            raise Skip(f"{label} binary is not built")

    env = {
        k: v for k, v in os.environ.items()
        if k not in (CALIPER_API, CALIPER_AUTOLAUNCH, CALIPER_EXIT_AFTER, CALIPER_INSTRUMENT_PATH)
        and not k.startswith("CALIPER_RUN_")
    }
    if runtime is None:
        env["PYTHONPATH"] = str(ROOT / "python") + os.pathsep + env.get("PYTHONPATH", "")
    else:
        env.pop("PYTHONPATH", None)
        if not Path(python).is_file():
            raise Fail(f"installed Python runtime missing: {python}")

    imports = "import numpy, torch, torchvision, caliper, caliper._netio, caliper._producer"
    if runtime is not None:
        imports += "; from importlib.util import find_spec; print(find_spec('caliper.examples.mnist').origin)"
    pre = subprocess.run(
        [python, "-c", imports],
        env=env, capture_output=True, text=True,
    )
    if pre.returncode != 0:
        raise Skip(f"Python runtime module missing: {pre.stderr.strip()[:300]}")
    check_gpu(python, env, Skip, Fail, missing="this machine has no Metal device")
    train_script = TRAIN_SCRIPT if runtime is None else Path(pre.stdout.splitlines()[-1])
    return app, mcp, python, env, runtime, train_script


class DesktopApp:
    """Wait for the app's own startup and UI gate records."""

    def __init__(self, exe: str, env: dict[str, str], log: Path):
        self.log = log
        self.changed = Condition()
        self.closed = False
        self.problem = None
        self.ui_done = False
        self.renderer = None
        self.api_ready = False
        self.markers = set()
        self.p = subprocess.Popen(
            [exe, "--hidden", "--api", "--api-port", "0"], env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
        )
        self.reader = Thread(target=self.read_output)
        self.reader.start()

    def read_output(self):
        try:
            with self.log.open("w", encoding="utf-8") as log, self.p.stdout as output:
                for line in output:
                    with self.changed:
                        log.write(line)
                        log.flush()
                        if line.startswith(("[ui] stopped:", "[api] not started:")) or (
                            "outside agents cannot find the API" in line
                        ):
                            self.problem = line.strip()
                        if line.strip() == "[ui] done":
                            self.ui_done = True
                        if line.startswith("[renderer] "):
                            self.renderer = line.removeprefix("[renderer] ").strip()
                        if line.startswith("[api] Caliper API on "):
                            self.api_ready = True
                        if line.startswith("[ui] touch "):
                            self.markers.add(line.removeprefix("[ui] touch ").strip())
                        self.changed.notify_all()
        except OSError as exc:
            with self.changed:
                self.problem = f"cannot record caliper output: {exc}"
        finally:
            with self.changed:
                self.closed = True
                self.changed.notify_all()

    def check(self, what: str, *, startup=False):
        if self.problem:
            raise Fail(f"{what}: {self.problem}")
        if self.closed:
            log = self.log.read_text(errors="replace") if self.log.exists() else ""
            if startup and GPU == "mps" and ("no Metal device" in log or "renderer could not start" in log):
                raise Skip("this machine has no Metal device")
            raise Fail(f"{what}: caliper closed its output (exit {self.p.poll()}):\n{log[-1600:]}")

    def wait_file(self, what: str, path: Path, *, startup=False):
        with self.changed:
            while True:
                self.check(what, startup=startup)
                ready = self.api_ready if startup else path.name in self.markers
                if ready:
                    if not path.is_file():
                        raise Fail(f"{what}: caliper reported success without {path.name}")
                    if startup and self.renderer is not None:
                        check_renderer(self.renderer, Skip)
                    return
                if self.ui_done:
                    raise Fail(f"{what}: UI script finished before it wrote {path.name}")
                self.changed.wait()

    def wait_ui_done(self):
        with self.changed:
            while not self.ui_done:
                self.check("desktop interaction completed")
                self.changed.wait()

    def close(self):
        stop_proc(self.p)
        self.reader.join()


def wait_for_state(session, what, predicate, *, run_id=None, states=(), ending=False, events=True):
    while True:
        session.app.check(what)
        run = session.runs().get(run_id) if run_id is not None else None
        if run_id is not None:
            if not run or run.get("state") == "failed":
                raise Fail(f"{what}: MNIST run unavailable: {run}")
            if run["state"] in ("finished", "exited", "stopped") and not ending:
                raise Fail(f"{what}: MNIST run ended: {run}")
            if states and run["state"] not in states:
                raise Fail(f"{what}: unexpected MNIST run state: {run}")
        value = predicate(run)
        if value:
            return value
        if not events:
            continue
        # The app can return an empty batch from its long poll. Recheck state.
        batch = session.call("events_wait", {"cursor": session.cursor})
        session.cursor = batch["cursor"]
        for event in batch["events"]:
            if event.get("kind") == "program" and event.get("change") in ("failed", "refused", "stopped"):
                raise Fail(f"{what}: program failed: {event}")
            if event.get("kind") == "approval" and event.get("state") in ("denied", "expired"):
                raise Fail(f"{what}: approval failed: {event}")


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    st = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
    return bool(st) and not st.startswith("Z")


def pids_of(script_path: Path) -> list[int]:
    out = subprocess.run(["ps", "-axo", "pid=,command="], capture_output=True, text=True).stdout
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.strip().partition(" ")
        if str(script_path) in cmd and int(pid) != os.getpid():
            found.append(int(pid))
    return found


def inspect_png(path: Path) -> tuple[int, int, int]:
    """Verify PNG signature and return (width, height, unique_sampled_byte_values)."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise Fail(f"{path.name} is not a valid PNG")
    pos, idat, hdr = 8, [], None
    while pos < len(data):
        n, tag = struct.unpack(">I4s", data[pos:pos + 8])
        if tag == b"IHDR":
            hdr = struct.unpack(">IIBBBBB", data[pos + 8:pos + 21])
        elif tag == b"IDAT":
            idat.append(data[pos + 8:pos + 8 + n])
        pos += 12 + n
    if hdr is None:
        raise Fail(f"{path.name} lacks IHDR")
    w, h, depth, ctype, _, _, interlace = hdr
    if depth != 8 or ctype not in (2, 6) or interlace:
        raise Fail(f"unsupported PNG header in {path.name}: {hdr}")
    bpp = 3 if ctype == 2 else 4
    stride = w * bpp
    raw = zlib.decompress(b"".join(idat))
    if len(raw) != h * (stride + 1):
        raise Fail(f"unexpected decompressed size in {path.name}: {len(raw)}")
    distinct = len(set(raw[:: max(1, len(raw) // 65536)]))
    return w, h, distinct


class McpClient:
    def __init__(self, argv: list[str], env: dict[str, str]):
        self.p = subprocess.Popen(
            argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, text=True, env=env,
        )
        self.n = 0

    def request(self, method: str, params: dict) -> dict:
        self.n += 1
        body = dict(params, _meta=META)
        assert self.p.stdin is not None and self.p.stdout is not None
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": body}) + "\n")
        self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise Fail("caliper-mcp closed its output")
            msg = json.loads(line)
            if msg.get("id") == self.n and "method" not in msg:
                return msg

    def call(self, tool: str, arguments: dict) -> dict:
        r = self.request("tools/call", {"name": tool, "arguments": arguments})
        if "result" not in r:
            raise Fail(f"{tool}: {r}")
        return r["result"]


class AgentSession:
    def __init__(self, mcp: McpClient, approvals: Path, transcript, app: DesktopApp):
        self.mcp = mcp
        self.app = app
        self.approvals = approvals
        self.transcript = transcript
        self.cursor = 0

    def call(self, tool: str, args: dict | None = None) -> dict:
        args = args or {}
        if tool in MCP_CARDS:
            with open(self.approvals, "a", encoding="utf-8") as f:
                f.write(f"approve {tool.replace('_', '.', 1)} mcp\n")
        r = self.mcp.call(tool, args)
        self.transcript.write(json.dumps({"tool": tool, "args": args, "error": bool(r.get("isError"))}) + "\n")
        self.transcript.flush()
        if r.get("isError"):
            if "program.compiler_unavailable" in json.dumps(r):
                raise Skip("build has no WGSL compiler library (CALIPER_WGSL_FROM_SOURCE=ON)")
            raise Fail(f"{tool} failed: {json.dumps(r)[:900]}")
        return r.get("structuredContent", {})

    def approve_ui_piece_cmd(self, command_name: str) -> None:
        with open(self.approvals, "a", encoding="utf-8") as f:
            f.write(f"approve {command_name} agent\n")

    def runs(self) -> dict[str, dict]:
        return {r["id"]: r for r in self.call("run_list", {}).get("runs", [])}

    def run_step(self, run_id: str) -> int:
        return int(self.call("run_state", {"run": run_id}).get("step") or 0)


def check_web_available(require_web: bool, views: Path) -> bool:
    has_node = bool(shutil.which("node"))
    has_pw = (ROOT / "web" / "node_modules" / "@playwright" / "test").exists()
    has_wasm = all((views / f).exists() for f in ("caliper-views-loader.js", "caliper-views.js", "caliper-views.wasm"))
    if has_node and has_pw and has_wasm:
        return True
    if require_web:
        raise Fail(
            f"Caliper Web verification required (--require-web) but missing prerequisites: "
            f"node={has_node}, playwright={has_pw}, wasm_views={has_wasm}"
        )
    return False


def run_web_viewer(url: str, project: str, shot_path: Path) -> dict:
    proc = subprocess.run(
        [
            "node",
            str(HERE / "ui_piece_viewer.mjs"),
            "--web", str(ROOT / "web"),
            "--url", url,
            "--project", project,
            "--shot", str(shot_path),
        ],
        capture_output=True,
        text=True,
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("{")]
    if not lines:
        raise Fail(f"ui_piece_viewer.mjs produced no JSON output (exit {proc.returncode}): {proc.stderr[-1200:]}")
    out = json.loads(lines[-1])
    if out.get("error"):
        raise Fail(f"Caliper Web ({project}) failed: {out['error']}; state={json.dumps(out.get('state'))[:1200]}; console={out.get('console')}")
    if proc.returncode:
        raise Fail(f"ui_piece_viewer.mjs exited ({proc.returncode}): {proc.stderr[-1200:]}")
    return out


def drive(args) -> dict:
    app_exe, mcp_exe, python, env, runtime, train_script = desktop_runtime(args, find_built)

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not (data_dir / "MNIST" / "raw").exists():
        raise Skip(f"cached MNIST dataset not found under {data_dir}")

    views = (ROOT / "python" / "caliper" / "_web" if runtime is None
             else Path(app_exe).resolve().with_name("web"))
    web_ready = check_web_available(args.require_web, views)

    work = Path(args.work).resolve()
    if work.exists():
        shutil.rmtree(work)
    (work / "data").mkdir(parents=True)
    (work / "user").mkdir()
    ws = work / "workspace"
    ws.mkdir()
    gates = work / "gates"
    gates.mkdir()
    ui_shots = work / "ui-shots"
    ui_shots.mkdir()
    capture_dir = Path(args.capture_dir).resolve()
    capture_dir.mkdir(parents=True, exist_ok=True)

    # Copy canonical mnist.py unmodified into workspace.
    shutil.copyfile(train_script, ws / "mnist.py")

    g_ready = gates / "01_ready"
    g_pause_card = gates / "02_pause_card"
    g_pause_done = gates / "03_pause_done"
    g_step_card = gates / "04_step_card"
    g_step_done = gates / "05_step_done"
    g_preset = gates / "lr_preset"
    g_preset_done = gates / "lr_preset_done"
    g_lr_card = gates / "06_lr_card"
    g_lr_done = gates / "07_lr_done"
    g_cm_done = gates / "08_cm_done"
    g_cm_checked = gates / "cm_checked"
    g_bar_go = gates / "09_bar_go"
    g_bar_done = gates / "10_bar_done"
    g_resume_go = gates / "11_resume_go"
    g_resume_card = gates / "12_resume_card"
    g_all_done = gates / "13_all_done"

    ui_script = "; ".join([
        "setup dismiss",
        f"wait-file {g_ready}",
        "page blueprint",
        "leave",
        "click ui:mnist_ctrl:Pause",
        "cards 1",
        "shot app_review_card",
        f"touch {g_pause_card}",
        f"wait-file {g_pause_done}",
        "click ui:mnist_ctrl:Step",
        "cards 1",
        f"touch {g_step_card}",
        f"wait-file {g_step_done}",
        "click ui:mnist_ctrl:LR_0.25",
        f"touch {g_preset}",
        f"wait-file {g_preset_done}",
        "click ui:mnist_ctrl:Apply_LR",
        "cards 1",
        f"touch {g_lr_card}",
        f"wait-file {g_lr_done}",
        # Direct click on a 10x10 confusion-matrix cell; leave pointer inside cell so shot captures live hover readout!
        "click ui:mnist_ctrl:Probe_Confusion_Matrix_(512) 0.55 0.44",
        f"touch {g_cm_done}",
        f"wait-file {g_cm_checked}",
        "shot app_interaction",
        f"wait-file {g_bar_go}",
        # At the default size the accuracy plot is below the matrix. The scrollbar
        # thumb is 12 logical points from the panel's right edge. If both plots fit,
        # the same drag stays in the right padding.
        "drag panel:mnist_ctrl -12 0.35 to panel:mnist_ctrl -12 0.95 steps 12",
        # Direct click on a per-class accuracy bar (digit ~7) -> selects that class across all predictions!
        "click ui:mnist_ctrl:Per-Class_Probe_Accuracy_(%) 0.79 0.52",
        "leave",
        "shot app_instrument",
        f"touch {g_bar_done}",
        f"wait-file {g_resume_go}",
        # Drag the lowered thumb back up to reach the run controls.
        "drag panel:mnist_ctrl -12 0.85 to panel:mnist_ctrl -12 0.25 steps 12",
        "click ui:mnist_ctrl:Resume",
        "cards 1",
        f"touch {g_resume_card}",
        f"wait-file {g_all_done}",
    ])

    approvals = work / "approvals.txt"
    approvals.write_text("", encoding="utf-8")
    app_log = work / "app.log"

    app_env = dict(env)
    app_env.update({
        CALIPER_AGENT_OFFLINE: "1",
        CALIPER_HIDDEN: "1",
        CALIPER_DATA_DIR: str(work / "data"),
        CALIPER_USER_INSTRUMENTS_DIR: str(work / "user"),
        CALIPER_WINDOW_SIZE: "1280x800",
        CALIPER_WORKSPACE: str(ws),
        CALIPER_RUN_PYTHON: python,
        CALIPER_MNIST_DATA_DIR: str(data_dir),
        CALIPER_TEST_APPROVALS: str(approvals),
        CALIPER_TEST_BLUEPRINT_UI: ui_script,
        CALIPER_TEST_BLUEPRINT_UI_SHOTS: str(ui_shots),
    })

    app = None
    mcp = None
    pids: set[int] = set()
    transcript = open(work / "transcript.jsonl", "w", encoding="utf-8")
    try:
        app = DesktopApp(app_exe, app_env, app_log)
        api_file = work / "data" / "api.json"
        app.wait_file("API startup", api_file, startup=True)

        mcp = McpClient([mcp_exe, "--api-file", str(api_file)], env)
        mcp.request("server/discover", {})
        s = AgentSession(mcp, approvals, transcript, app)

        # 1. Start canonical mnist.py via caliper-mcp and build the direct-interaction UI piece instrument.
        s.call("blueprint_new", {"title": "MNIST Training Control"})
        started = s.call("run_start", {
            "script": "mnist.py",
            "args": [
                "--epochs", "14",
                "--probe-every", "1",
                "--probe-size", "512",
                "--seed", "1",
                "--device", GPU,
                "--print-lr",
                "--log-every", "1",
                "--data-dir", str(data_dir),
            ],
        })
        run_id = started["run"]["id"]
        wait_for_state(s,
            "MNIST run running and attached",
            lambda run: run["state"] == "running" and run["attached"],
            run_id=run_id,
        )
        pids.update(pids_of(ws / "mnist.py"))

        def published(*ids, prefix=""):
            entries = s.call("catalog_list", {"kind": "live", "prefix": prefix})["entries"]
            return set(ids) <= {entry["id"] for entry in entries}

        wait_for_state(s, "loss and learning rate published",
                       lambda _: published("live:loss", "live:lr"), run_id=run_id)

        # Check and publish both UI pieces strictly through caliper-mcp.
        ctrl_piece = {
            "name": "mnist_training_control",
            "description": "MNIST training controls, live NLL loss, clickable 10x10 confusion matrix, and per-class accuracy bars",
            "ui": {},
            "files": {"ui": TRAINING_CONTROL_UI_LUAU},
        }
        digits_piece = {
            "name": "mnist_probe_digits",
            "description": "Linked MNIST 28x28 probe digit inspector and per-class prediction breakdown",
            "ui": {},
            "files": {"ui": PROBE_DIGITS_UI_LUAU},
        }
        for piece_def in (ctrl_piece, digits_piece):
            chk = s.call("piece_check", {"piece": piece_def})
            if not chk.get("ok", True):
                raise Fail(f"piece_check refused {piece_def['name']}: {chk}")
            s.call("piece_update", {"piece": piece_def})

        # State variables and GPU probe tensor programs.
        s.call("state_create", {
            "id": "lr", "type": "number", "default": 1.0, "min": 0.005, "max": 2.0, "title": "Learning Rate",
        })
        s.call("state_create", {
            "id": "selected_true", "type": "integer", "default": 0, "min": 0, "max": 9, "title": "Selected True Digit",
        })
        s.call("state_create", {
            "id": "selected_pred", "type": "integer", "default": -1, "min": -1, "max": 9, "title": "Selected Predicted Digit",
        })

        s.call("program_create", {
            "id": "probe_confusion",
            "title": "Probe Confusion Matrix",
            "wgsl": PROBE_CONFUSION_WGSL,
            "inputs": [
                {"var": "logits", "source": "live:probe.logits"},
                {"var": "labels", "source": "live:probe.labels"},
            ],
            "output": {"kind": "tensor", "shape": [10, 10]},
            "limits": {"every": 1},
            "workgroups": [1, 1, 1],
        })
        s.call("program_create", {
            "id": "probe_digit_bank",
            "title": "Probe Digit Bank Images",
            "wgsl": PROBE_DIGIT_BANK_WGSL,
            "inputs": [
                {"var": "images", "source": "live:probe.images"},
                {"var": "logits", "source": "live:probe.logits"},
                {"var": "labels", "source": "live:probe.labels"},
            ],
            "output": {"kind": "tensor", "shape": [224, 280]},
            "limits": {"every": 1},
            "workgroups": [1, 1, 1],
        })
        s.call("program_create", {
            "id": "probe_digit_meta",
            "title": "Probe Digit Bank Metadata",
            "wgsl": PROBE_DIGIT_META_WGSL,
            "inputs": [
                {"var": "logits", "source": "live:probe.logits"},
                {"var": "labels", "source": "live:probe.labels"},
            ],
            "output": {"kind": "tensor", "shape": [80, 5]},
            "limits": {"every": 1},
            "workgroups": [1, 1, 1],
        })

        wait_for_state(s, "probe programs publish their outputs",
                       lambda _: published("live:program.probe_confusion", "live:program.probe_digit_bank",
                                           "live:program.probe_digit_meta", prefix="program.probe_"),
                       run_id=run_id)

        s.call("source_add", {"id": "loss_raw", "catalog": "live:loss", "history": HISTORY_STEPS})
        s.call("source_add", {"id": "loss_win", "from": "loss_raw", "transform": [{"op": "window", "steps": 2048}]})
        s.call("source_add", {"id": "lr_series", "catalog": "live:lr", "history": 2048})
        s.call("source_add", {"id": "confusion", "catalog": "live:program.probe_confusion"})
        s.call("source_add", {"id": "digit_bank", "catalog": "live:program.probe_digit_bank"})
        s.call("source_add", {"id": "digit_meta", "catalog": "live:program.probe_digit_meta"})

        s.call("panel_create", {
            "id": "mnist_ctrl",
            "primitive": "ui",
            "title": "MNIST Training Control",
            "bind": {
                "loss": "loss_win",
                "lr_series": "lr_series",
                "confusion": "confusion",
            },
            "options": {
                "select": {"state": "selected_true", "field": "row"},
            },
        })
        s.call("panel_create", {
            "id": "digit_samples",
            "primitive": "ui",
            "title": "Probe Digits (Linked Selection)",
            "bind": {
                "confusion": "confusion",
                "digit_bank": "digit_bank",
                "digit_meta": "digit_meta",
            },
        })

        s.call("program_create", {
            "id": "mnist_ctrl_ui",
            "title": "MNIST Training Control UI",
            "piece": {"name": "mnist_training_control", "version": 1, "from": "workspace"},
            "panel": "mnist_ctrl",
        })
        s.call("program_create", {
            "id": "digit_samples_ui",
            "title": "MNIST Probe Digits UI",
            "piece": {"name": "mnist_probe_digits", "version": 1, "from": "workspace"},
            "panel": "digit_samples",
        })

        s.call("layout_set", {
            "layout": {
                "root": "root",
                "nodes": [
                    {"id": "root", "split": "horizontal", "children": ["mnist_ctrl", "digit_samples"], "ratio": 0.58},
                ],
            },
        })

        def dashboard_has_probe(_):
            for panel, slots in (("mnist_ctrl", ("confusion",)),
                                 ("digit_samples", ("confusion", "digit_bank", "digit_meta"))):
                data = s.call("panel_data", {"panel": panel})["data"]
                piece = data.get("ui_piece") or {}
                if piece.get("error") is not None:
                    raise Fail(f"{panel} failed: {piece}")
                if piece.get("state") != "ready" or not all(
                    (data.get("tensors", {}).get(slot) or {}).get("values") for slot in slots
                ):
                    return False
            return history_ready(s, "loss_raw")

        wait_for_state(s, "dashboard receives live probe data and fills loss history",
                       dashboard_has_probe, run_id=run_id)
        s.call("instrument_save", {"id": "mnist_ui_control", "overwrite": True})

        # 2. Release BlueprintUiDriver in hidden Caliper App to test Pause, Step, LR, Confusion Cell Click + Hover, Bar Click, and Resume!
        g_ready.write_text("ok\n", encoding="utf-8")

        # 2a. Pause via cmd.run -> review card -> approve -> paused
        app.wait_file("Pause review card shown", g_pause_card)
        review_shot_src = ui_shots / "app_review_card.png"
        if not review_shot_src.is_file():
            raise Fail("app_review_card.png was not written when Pause review card was shown")
        s.approve_ui_piece_cmd("run.pause")
        paused_step = wait_for_state(s, "MNIST run paused via UI piece cmd.run",
                                     lambda run: run["step"] if run["state"] == "paused" else None,
                                     run_id=run_id)
        g_pause_done.write_text("ok\n", encoding="utf-8")

        # 2b. Step via cmd.run -> review card -> approve -> +1 step and paused
        app.wait_file("Step review card shown", g_step_card)
        s.approve_ui_piece_cmd("run.pause")

        def single_step(run):
            step = run["step"]
            if step is None or step < paused_step or step > paused_step + 1:
                raise Fail(f"one Step advanced MNIST from {paused_step} to {step}")
            return step if step == paused_step + 1 and run["state"] == "paused" else None

        stepped_step = wait_for_state(s, "MNIST completes one Step and pauses", single_step, run_id=run_id)
        g_step_done.write_text("ok\n", encoding="utf-8")

        # 2c. Learning-rate preset (0.25) + Apply LR via cmd.run -> review card -> approve
        app.wait_file("Learning rate preset clicked", g_preset)
        lr_state = s.call("state_get", {"ids": ["lr"]})["states"]
        if not lr_state or lr_state[0]["value"] != 0.25:
            raise Fail(f"LR 0.25 preset did not set the learning rate: {lr_state}")
        g_preset_done.touch()
        app.wait_file("Apply LR review card shown", g_lr_card)
        s.approve_ui_piece_cmd("run.set_param")

        def lr_pending(_):
            params = s.call("run_state", {"run": run_id})["params"]
            lr = next((p for p in params if p["name"] == "lr"), {})
            return lr.get("pending") == 0.25 or lr.get("value") == 0.25

        wait_for_state(s, "MNIST receives the learning rate from Apply LR",
                       lr_pending, run_id=run_id, states=("paused",))
        s.call("run_pause", {"op": "step", "count": 1, "run": run_id})
        wait_for_state(s,
            "MNIST run applied lr=0.25",
            lambda run: run["state"] == "paused" and run["step"] > stepped_step and any(
                re.search(r"\blr 0\.25\b", ln.get("text", "") if isinstance(ln, dict) else str(ln))
                for ln in s.call("run_logs", {"run": run_id}).get("lines", [])
            ),
            run_id=run_id,
        )
        g_lr_done.write_text("ok\n", encoding="utf-8")

        # 2d. Direct click on a 10x10 confusion-matrix cell + mid-interaction screenshot (with active hover readout!)
        app.wait_file("Confusion matrix cell clicked", g_cm_done)
        inter_shot_src = ui_shots / "app_interaction.png"
        cm_sel = s.call("selection_get", {"panel": "mnist_ctrl"}).get("fields") or {}
        if cm_sel.get("entity") != "confusion_matrix":
            raise Fail(f"expected entity == 'confusion_matrix' after clicking confusion matrix cell, got: {cm_sel}")
        cm_row = cm_sel.get("row")
        cm_col = cm_sel.get("column")
        if not (isinstance(cm_row, int) and 0 <= cm_row <= 9 and isinstance(cm_col, int) and 0 <= cm_col <= 9):
            raise Fail(f"expected 0..9 (row, column) from confusion matrix click, got: {cm_sel}")
        st_map_cm = {
            st["id"]: st.get("value")
            for st in (s.call("state_get", {"ids": ["selected_true", "selected_pred"]}).get("states") or [])
        }
        if st_map_cm.get("selected_true") != cm_row or st_map_cm.get("selected_pred") != cm_col:
            raise Fail(f"expected state (selected_true={cm_row}, selected_pred={cm_col}), got: {st_map_cm}")
        dig_pd_cm = s.call("panel_data", {"panel": "digit_samples"})
        dig_states_cm = ((dig_pd_cm.get("data") or {}).get("states") or {})
        if dig_states_cm.get("selected_true") != cm_row or dig_states_cm.get("selected_pred") != cm_col:
            raise Fail(f"digit_samples panel did not observe confusion-matrix cell selection: {dig_states_cm}")
        g_cm_checked.touch()
        g_bar_go.write_text("ok\n", encoding="utf-8")

        # 2e. Direct click on a per-class accuracy bar -> selects that class (selected_pred == -1) + settled screenshot
        app.wait_file("Per-class accuracy bar clicked", g_bar_done)
        if not inter_shot_src.is_file():
            raise Fail("app_interaction.png was not written during confusion matrix interaction")
        app_shot_src = ui_shots / "app_instrument.png"
        if not app_shot_src.is_file():
            raise Fail("app_instrument.png was not written")
        bar_sel = s.call("selection_get", {"panel": "mnist_ctrl"}).get("fields") or {}
        if bar_sel.get("entity") != "class_accuracy":
            raise Fail(f"expected entity == 'class_accuracy' after clicking accuracy bar, got: {bar_sel}")
        bar_digit = bar_sel.get("row")
        if not (isinstance(bar_digit, int) and 5 <= bar_digit <= 9):
            raise Fail(f"expected clicked bar digit in 5..9, got: {bar_sel}")
        st_map_bar = {
            st["id"]: st.get("value")
            for st in (s.call("state_get", {"ids": ["selected_true", "selected_pred"]}).get("states") or [])
        }
        if st_map_bar.get("selected_true") != bar_digit or st_map_bar.get("selected_pred") != -1:
            raise Fail(f"expected state (selected_true={bar_digit}, selected_pred=-1), got: {st_map_bar}")

        # 2f. Click Resume via cmd.run -> review card -> approve -> running & advancing
        resume_base_step = s.run_step(run_id)
        g_resume_go.write_text("ok\n", encoding="utf-8")
        app.wait_file("Resume review card shown", g_resume_card)
        s.approve_ui_piece_cmd("run.pause")

        def resumed_loss_ready(run):
            if run["state"] != "running" or run["step"] <= resume_base_step:
                return False
            loss = kept_source(s, "loss_raw")
            last = loss.get("last")
            return last is not None and last > resume_base_step and loss["steps"] >= HISTORY_STEPS

        # Live history can fill without a run state or cursor event.
        wait_for_state(s, "MNIST resumes and fills loss history with new data",
                       resumed_loss_ready, run_id=run_id, events=False)

        # Pause cleanly and re-save so Caliper Web views steady live tensors & series.
        s.call("run_pause", {"op": "pause", "run": run_id})
        wait_for_state(s, "MNIST run paused for Web verification",
                       lambda run: run["state"] == "paused", run_id=run_id)
        s.call("instrument_save", {"id": "mnist_ui_control", "overwrite": True})
        g_all_done.write_text("ok\n", encoding="utf-8")
        app.wait_ui_done()

        # Copy and validate Caliper App screenshots (settled, mid-interaction hover+cell, and review card).
        app_shot_dst = capture_dir / "mnist_ui_piece_app.png"
        inter_shot_dst = capture_dir / "mnist_ui_piece_app_interaction.png"
        review_shot_dst = capture_dir / "mnist_ui_piece_app_review_card.png"
        shutil.copy2(app_shot_src, app_shot_dst)
        shutil.copy2(inter_shot_src, inter_shot_dst)
        shutil.copy2(review_shot_src, review_shot_dst)
        for shot_dst in (app_shot_dst, inter_shot_dst, review_shot_dst):
            sw, sh, scols = inspect_png(shot_dst)
            if sw < 1280 or sh < 800 or scols < 4:
                raise Fail(f"invalid screenshot {shot_dst.name}: {sw}x{sh}, colors={scols}")

        log_txt = app_log.read_text(errors="replace")
        if "[approval]" not in log_txt or "run.pause (agent) approved" not in log_txt or "run.set_param (agent) approved" not in log_txt:
            raise Fail(f"app log missing expected UI piece cmd.run approval records:\n{log_txt[-1500:]}")

        summary: dict = {
            "run_id": run_id,
            "paused_step": paused_step,
            "stepped_step": stepped_step,
            "final_step": s.run_step(run_id),
            "app_confusion_cell": [cm_row, cm_col],
            "app_bar_digit": bar_digit,
            "app_screenshot": str(app_shot_dst),
            "app_interaction_screenshot": str(inter_shot_dst),
            "app_review_card_screenshot": str(review_shot_dst),
            "web_ran": web_ready,
        }

        # 3. Verify in Caliper JS (headless Chromium) when browser + WASM views are present.
        if web_ready:
            api_info = json.loads(api_file.read_text(encoding="utf-8"))
            viewer_url = api_info["blueprint_url"] + "&instrument=mnist_ui_control"
            web_results = {}
            for idx_p, project in enumerate(p.strip() for p in args.projects.split(",") if p.strip()):
                web_shot = (
                    capture_dir / "mnist_ui_piece_web.png"
                    if idx_p == 0
                    else capture_dir / f"mnist_ui_piece_web_{project}.png"
                )
                wres = run_web_viewer(viewer_url, project, web_shot)
                if wres.get("writeCommands"):
                    raise Fail(f"Caliper Web ({project}) sent unexpected write commands: {wres['writeCommands']}")
                if (wres.get("commandsQueued") or 0) != 0:
                    raise Fail(f"Caliper Web ({project}) queued outbound cmd.run commands: {wres}")
                cell_pick = wres.get("afterCellPick") or {}
                bar_pick = wres.get("afterBarPick") or {}
                dig_st = wres.get("digitSamplesStates") or {}
                if cell_pick.get("entity") != "confusion_matrix" or bar_pick.get("entity") != "class_accuracy":
                    raise Fail(f"Caliper Web ({project}) direct plot clicks did not fire as expected: {wres}")
                if dig_st.get("selected_true") != cell_pick.get("row") or dig_st.get("selected_pred") != cell_pick.get("column"):
                    raise Fail(f"Caliper Web ({project}) confusion-matrix cell click did not link to digit_samples: {wres}")
                if (wres.get("digitTileCount") or 0) < 1:
                    raise Fail(f"Caliper Web ({project}) digit_samples rendered zero 28x28 ui.image tiles: {wres}")
                ui_pixels = (wres.get("counts") or {}).get("uiNonBg") or {}
                if (ui_pixels.get("mnist_ctrl") or 0) < 1000 or (ui_pixels.get("digit_samples") or 0) < 500:
                    raise Fail(f"Caliper Web ({project}) UI piece canvases drew too few pixels: {ui_pixels}")
                web_w, web_h, web_cols = inspect_png(web_shot)
                if web_w < 1280 or web_h < 800 or web_cols < 4:
                    raise Fail(f"invalid web screenshot {web_shot.name}: {web_w}x{web_h}, colors={web_cols}")
                web_results[project] = {
                    "shot": str(web_shot),
                    "afterBarPick": bar_pick,
                    "afterCellPick": cell_pick,
                    "digitSamplesStates": dig_st,
                    "digitTileCount": wres.get("digitTileCount"),
                    "ctrlStats": wres.get("ctrlStats"),
                    "digitStats": wres.get("digitStats"),
                }
            summary["web"] = web_results

        check_ui_data(s, {"mnist_ctrl": ("confusion",),
                          "digit_samples": ("confusion", "digit_bank", "digit_meta")}, Fail)
        summary["history"] = check_kept_steps(s, "loss_raw", Fail)
        s.call("run_stop", {"run": run_id})
        wait_for_state(s, "MNIST run stopped", lambda run: run["state"] in ("stopped", "exited"),
                       run_id=run_id, ending=True)
        app.check("desktop interaction completed")
        return summary
    finally:
        primary_exc = sys.exc_info()[0]
        transcript.close()
        if mcp is not None:
            stop_proc(mcp.p)
            mcp.p.stdin.close()
            mcp.p.stdout.close()
        if app is not None:
            app.close()
        left = [pid for pid in pids if alive(pid)]
        for pid in left:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if left and primary_exc is None:
            raise Fail(f"MNIST child process survived shutdown: {left}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("capture_dir", nargs="?", default=str(ROOT / "build" / "ui-piece-instrument-captures"))
    ap.add_argument("--app", default=os.environ.get("CALIPER_APP"))
    ap.add_argument("--mcp", default=os.environ.get("CALIPER_MCP"))
    ap.add_argument("--python")
    ap.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    ap.add_argument("--work", default=str(ROOT / "build" / "ui-piece-instrument-work"))
    ap.add_argument("--projects", default="swiftshader")
    ap.add_argument("--require-web", action="store_true")
    ap.add_argument("--ctest", action="store_true")
    args = ap.parse_args()

    try:
        summary = drive(args)
    except Skip as exc:
        print(f"caliper_mnist_ui_piece_acceptance skipped: {exc}", flush=True)
        return 1 if os.environ.get("CALIPER_REQUIRE_GPU") == "1" else (77 if args.ctest else 2)
    except Fail as exc:
        print(f"caliper_mnist_ui_piece_acceptance FAILED: {exc}", file=sys.stderr, flush=True)
        return 1

    print(json.dumps(summary, indent=2), flush=True)
    print("caliper_mnist_ui_piece_acceptance passed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
