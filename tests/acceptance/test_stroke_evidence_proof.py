"""Model-free positive and negative fixtures for the live pen trace checks."""
from __future__ import annotations

import copy
from itertools import chain
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, call

from stroke_evidence_live_pen import STOCK_ARGS, WINDOW_SIZE, ui_script, wait_stock_run
from stroke_evidence_proof import (
    DRAG_POINTS, DRAG_STEPS, LUT, RELEASE_POINT, SERIES, SLOTS, THEME, Marks, ProofError, centered_ink,
    bar_pixels, check_display, check_lane, check_release_ink, expected_pointer, map_pixels, motion_pair,
    pad_replay, stroke_events,
)


def ink(count):
    return [1.0 if i < count else 0.0 for i in range(784)]


def request(identity, revision):
    return {"id": identity, "revision": revision, "square": 6, "input": centered_ink(ink(revision))}


def display(number, revision, count, active=None, waiting=None, shown="", step=400):
    return {
        "frame": number, "input_ns": number * 10, "submit_ns": number * 10 + 1,
        "revision": revision, "raw": ink(revision), "submitted": count, "active": active,
        "waiting": waiting, "displayed": shown, "sources": {"draw_pad": {"held": False}}, "cursor_live": True,
        "panels": {panel: {"slots": {name: {"id": shown, "step": step}
                                    for name in names}} for panel, names in SLOTS.items()},
    }


def lane():
    # The IDs are intentionally in reverse lexical order.
    a, b = request("zeta", 1), request("alpha", 3)
    return [
        display(1, 0, 0), display(2, 1, 1, a), display(3, 2, 1, a, 2),
        display(4, 3, 2, b, shown="zeta"), display(5, 3, 2, b, shown="zeta"),
        display(6, 3, 2, shown="alpha"),
    ]


def motion_sample(frame, edit, tail, value, pixels):
    return frame, edit, tail, ((value,),) * len(pixels), tuple((pixel,) for pixel in pixels)


class Readback:
    """Independent RGB fixture with one bright cell per activation and one winning class."""

    regions = {
        "digit_pad": ("draw_pad", 280, 280), "probs_bars": ("draw_pad", 216, 134),
        "conv1_mosaic": ("conv_layers", 416, 52), "conv2_mosaic": ("conv_layers", 384, 96),
        "pool1_mosaic": ("pool_inspector", 192, 192), "zoom_channel": ("pool_inspector", 104, 104),
        "fc2_logits": ("dense_layers", 212, 109), "evidence": ("evidence", 280, 280),
        "scale": ("evidence", 84, 280),
    }
    width, height = 500 * len(regions), 280

    def __init__(self, result, stale=(), held=False):
        self.result, self.stale, self.held = result, stale, held

    def getpixel(self, point):
        x, y = point
        index, x = divmod(x, 500)
        name = list(self.regions)[index]
        k = 2 if name in self.stale else self.result
        if name == "digit_pad" and not self.held:
            return (255,) * 3 if y < 10 and x < k * 10 else (0,) * 3
        if name in ("digit_pad", "scale"):
            col, row = (x // 10, y // 10) if name == "digit_pad" else (x // 3, (y - 196) // 3)
            return (255,) * 3 if row == 14 and col in ((14,), (13, 14), (13, 14, 15))[k - 1] else (0,) * 3
        if name == "probs_bars":
            digit = (x - 8) // 20
            first = 53 if digit == k else 103
            fill = THEME["bronze"] if digit == k else SERIES[digit]
            if y == first - 1:
                return tuple(round((a + b) / 2) for a, b in zip(fill, THEME["plate"]))
            return THEME["plate"] if y < first else fill
        if name == "fc2_logits":
            if (x - 6) // 20 == k:
                if y == 7:
                    return (107, 82, 49)
                return (200, 148, 82) if 8 <= y < 48 else (14, 15, 16)
            if y == 88:
                return (37, 58, 81)
            return (60, 101, 145) if 48 <= y < 88 else (14, 15, 16)
        if name == "evidence":
            hot = ((x - 25) // 10, (y - 25) // 10) == (2 + k, 4)
            return LUT["viridis"][255 if hot else 0]
        if name == "zoom_channel":
            hot = (x // 4, y // 4) == (5 + 2 * k, 9)
        else:
            hot = (x // 2, y // 2) == (2 + k, 4)
        return LUT["magma"][255 if hot else 0]


def result_frame(number, k, image, verified, *, held=False, background=0.0):
    identity = "ABC"[k - 1]
    frame = display(number, k, k, shown=identity)
    frame["scale"] = (1, 1)
    req = dict(request(identity, k), step=400)
    probs = tuple(0.55 if i == k else 0.05 for i in range(10))
    logits = tuple(math.log(11) * (0.5 if i == k else -0.5) for i in range(10))
    baseline = (1, 400, *map(math.log, probs))
    other = (1, 400, *map(math.log, (0.55,) + (0.05,) * 9))
    rows = [other] * 23**2
    rows[4 * 23 + 2 + k] = baseline
    data = {
        "eval_result": ([1, 795], (400, *req["input"], *probs)), "eval_input": ([28, 28], req["input"]),
        "eval_probs": ([1, 10], probs), "eval_fc2": ([1, 10], logits),
        "eval_fc1": ([1, 128], (0,) * 128), "eval_fc1_pre": ([1, 128], (0,) * 128),
        "eval_reply": ([530, 12], baseline + tuple(chain.from_iterable(rows))),
    }
    for role, channels, side in (("eval_conv1", 32, 26), ("eval_conv2", 64, 24), ("eval_pool1", 64, 12)):
        values = [background] * (channels * side**2)
        values[4 * side + 2 + k if side == 12 else 9 * side + 5 + 2 * k] = 1
        data[role] = [channels, side, side], tuple(values)
    for panel in frame["panels"].values():
        panel["states"] = dict(selected_layer="conv1", selected_channel=0, act_mode="relu",
                               sort_mode="index", colormap="magma", target_class=-1, square_size=6)
        panel["canvases"] = {}
        for role, entry in panel["slots"].items():
            entry.update(shape=data[role][0], offset=role)
    for i, (name, (panel, w, h)) in enumerate(Readback.regions.items()):
        frame["panels"][panel]["canvases"][name] = (i * 500, 0, w, h)
    frame["cursor_live"] = not held
    return check_display(image, frame, req, lambda entry: data[entry["offset"]][1], verified, frame)


class MotionProofTests(unittest.TestCase):
    def test_all_ui_markers_use_the_private_work_directory(self):
        work = Path("/private/pen-run")
        for comparison in (None, "solo", "stock"):
            with self.subTest(comparison=comparison):
                steps = ui_script(comparison, work).split("; ")
                for phase in ("live", "finished"):
                    go = steps.index(f"wait-file {work}/{phase}-go")
                    self.assertEqual(steps[go + 1:go + 3], ["pen ready", f"pen {phase}"])
                markers = [s for s in steps if s.startswith(("touch ", "wait-file "))]
                self.assertEqual(markers, [
                    f"touch {work}/booted", f"wait-file {work}/live-go", f"wait-file {work}/live-settled",
                    f"touch {work}/scrub-ready", f"wait-file {work}/scrub-done", f"touch {work}/finished-ready",
                    f"wait-file {work}/finished-go", f"wait-file {work}/finished-settled",
                ])
        for invalid in ("relative", "/private/pen run", "/private/pen;quit"):
            with self.assertRaises(ProofError):
                ui_script(None, Path(invalid))

    def test_live_stroke_waits_for_the_first_attached_checkpoint(self):
        run = dict(id="model", script="mnist.py", args=STOCK_ARGS, managed=True, state="running", attached=True)
        trace, session = Mock(), Mock()
        trace.app.poll.return_value = None
        session.call.side_effect = [
            {"runs": [dict(run, attached=False, step=1)]}, {"cursor": 1},
            {"runs": [dict(run, step=None)]}, {"cursor": 2},
            {"runs": [dict(run, step=0)]}, {"cursor": 3},
            {"runs": [dict(run, step=1)]},
        ]
        self.assertEqual(wait_stock_run(trace, session, "running"), "model")
        self.assertEqual(session.call.call_args_list, [
            call("run_list"), call("events_wait", {"cursor": 0}),
            call("run_list"), call("events_wait", {"cursor": 1}),
            call("run_list"), call("events_wait", {"cursor": 2}), call("run_list"),
        ])

    def test_stale_b_under_c_after_real_early_change(self):
        verified = {}
        early = result_frame(5, 1, Readback(1), verified)
        middle = result_frame(8, 2, Readback(2), verified)
        # B differs from A in every mark. The old early-to-tail test alone
        # could credit those changes to C, even with the right tensors.
        with self.assertRaisesRegex(ProofError, "frame 15: probs_bars"):
            result_frame(15, 3, Readback(3, Readback.regions.keys() - {"digit_pad"}), verified)
        tail = result_frame(15, 3, Readback(3), verified)
        samples = [(5, 2, False, *early), (8, 6, False, *middle), (15, 12, True, *tail)]
        self.assertEqual(motion_pair(samples, 10, 18, 1), (5, 15))
        for region in Readback.regions:
            label = {"digit_pad": "Digit Canvas", "scale": "thumbnail"}.get(region, region)
            with self.subTest(region=region), self.assertRaisesRegex(ProofError, f"frame 16: {label}"):
                result_frame(16, 3, Readback(3, {region}), verified)
        self.assertEqual(result_frame(17, 3, Readback(3), verified), tail)

    def test_scrub_checks_centered_ink_and_the_held_result(self):
        verified = {}
        result_frame(5, 1, Readback(1), verified)
        result_frame(20, 1, Readback(1, held=True), verified, held=True)
        with self.assertRaisesRegex(ProofError, "Digit Canvas"):
            result_frame(21, 1, Readback(1), verified, held=True)
        with self.assertRaisesRegex(ProofError, "evidence"):
            result_frame(22, 1, Readback(1, {"evidence"}, held=True), verified, held=True)

    def test_consecutive_holds_keep_the_last_installed_ink(self):
        def draw(number, count, kept):
            frame = display(number, count, 0)
            frame["scale"] = (1, 1)
            frame["panels"]["draw_pad"]["canvases"] = {"digit_pad": (0, 0, 280, 280)}
            frame["sources"]["draw_pad"]["held"] = kept
            return frame

        initial = draw(1, 0, True)
        pad = pad_replay(initial)
        check_display(Readback(0), initial, None, None, {}, pad)
        first = draw(2, 1, False)
        pad = pad_replay(first, pad)
        for frame in (draw(3, 2, True), draw(4, 3, True)):
            pad = pad_replay(frame, pad)
            self.assertIs(pad, first)
            check_display(Readback(1), frame, None, None, {}, pad)
            with self.assertRaisesRegex(ProofError, "Digit Canvas"):
                check_display(Readback(2), frame, None, None, {}, pad)
        with self.assertRaisesRegex(ProofError, "settled pad"):
            pad_replay(draw(5, 3, True), pad, settled=True)
        fresh = draw(5, 3, False)
        pad = pad_replay(fresh, pad, settled=True)
        check_display(Readback(3), fresh, None, None, {}, pad)
        with self.assertRaisesRegex(ProofError, "Digit Canvas"):
            check_display(Readback(1), fresh, None, None, {}, pad)

    def test_replay_identity_across_cursor_changes(self):
        live = display(1, 0, 0, shown="A")
        pad = pad_replay(live)
        for cursor_live, kept, expected_live in ((False, True, True), (False, False, False),
                                                 (True, True, False), (True, False, True)):
            frame = display(2, 0, 0, shown="A")
            frame["cursor_live"] = cursor_live
            frame["sources"]["draw_pad"]["held"] = kept
            pad = pad_replay(frame, pad)
            self.assertIs(pad["cursor_live"], expected_live)
        frame["sources"]["draw_pad"]["held"] = True
        frame["displayed"] = "B"
        with self.assertRaisesRegex(ProofError, "changed its displayed result"):
            pad_replay(frame, live)
        del frame["sources"]["draw_pad"]["held"]
        with self.assertRaisesRegex(ProofError, "replay flag"):
            pad_replay(frame, live)
        with self.assertRaisesRegex(ProofError, "cleared live pad"):
            pad_replay(display(1, 1, 0))

    def test_distinct_activations_can_quantize_to_the_same_colors(self):
        before = result_frame(5, 1, Readback(1), {})
        after = result_frame(15, 1, Readback(1), {}, background=0.25 / 255)
        self.assertNotEqual(before[0].conv1, after[0].conv1)
        self.assertEqual(before[1], after[1])
        with self.assertRaisesRegex(ProofError, "no online tail result"):
            motion_pair([(5, 2, False, *before), (15, 12, True, *after)], 10, 18, 1)

    def test_image_border_cannot_hide_a_visible_outer_cell(self):
        def sample(point):
            x, y = point
            if min(x, y, 7 - x, 7 - y) < 3:
                return (75, 73, 69)  # The image border at two pixels per point.
            return LUT["magma"][255 if x < 4 and y < 4 else 0]

        image = Mock(getpixel=sample)
        args = image, {"frame": 1, "scale": (2, 2)}, "zoom_channel", (0, 0, 4, 4)
        observed = map_pixels(*args, (1, 0, 0, 0), 1, 1, 2)
        self.assertEqual(observed[0], LUT["magma"][255])
        with self.assertRaisesRegex(ProofError, "zoom_channel"):
            map_pixels(*args, (0, 0, 0, 0), 1, 1, 2)

    def test_prediction_edge_distinguishes_a_fractional_row_from_roundoff(self):
        def bars(delta):
            probs = [0.05, 0.55 + delta, 0.05 - delta] + [0.05] * 7
            return bar_pixels(Readback(1), {"frame": 5, "scale": (1, 1)},
                              "probs_bars", (500, 0, 216, 134), probs)

        self.assertEqual(bars(0), bars(math.ulp(0.55)))
        with self.assertRaisesRegex(ProofError, "probs_bars class 1"):
            bars(0.25 / 100)  # The height of this fixture is 100 points.

    def test_submitted_order_and_newest_reserve(self):
        _, submitted, shown = check_lane(lane(), 0)
        self.assertEqual(list(submitted), ["zeta", "alpha"])
        self.assertEqual(list(shown), ["zeta", "alpha"])

    def test_stock_return_cannot_count_the_retained_training_result(self):
        retained = display(1, 3, 2, shown="training", step=25)
        frames = [display(2, 0, 0, shown="training", step=25),
                  display(3, 1, 1, request("first", 1), shown="training", step=25),
                  display(4, 1, 1, shown="first")]
        _, submitted, shown = check_lane(frames, 0, retained=retained)
        self.assertEqual(list(submitted), ["first"])
        self.assertEqual(list(shown), ["first"])
        with self.assertRaisesRegex(ProofError, "submitted order"):
            check_lane(frames, 0)
        frames[1] = display(3, 1, 1, request("first", 1), shown="training", step=26)
        with self.assertRaisesRegex(ProofError, "changed its model step"):
            check_lane(frames, 0, retained=retained)

    def test_mixed_renderer_frame_between_images(self):
        frames = lane()
        frames[4]["panels"]["evidence"]["slots"]["eval_reply"]["id"] = "alpha"
        with self.assertRaisesRegex(ProofError, "frame 5: mixed"):
            check_lane(frames, 0)

    def test_step_must_match_all_displayed_regions(self):
        frames = lane()
        frames[4]["panels"]["evidence"]["slots"]["eval_reply"]["step"] = 399
        with self.assertRaisesRegex(ProofError, "mixed or absent model step"):
            check_lane(frames, 0)

    def test_second_request_cannot_lead_first_display(self):
        frames = lane()
        frames[3] = display(4, 3, 2, request("alpha", 3))
        with self.assertRaisesRegex(ProofError, "more than one outstanding"):
            check_lane(frames, 0)

    def test_ready_result_must_dispatch_newest_ink_in_same_frame(self):
        frames = lane()
        frames[3] = display(4, 3, 1, waiting=3, shown="zeta")
        with self.assertRaisesRegex(ProofError, "dispatch was delayed"):
            check_lane(frames, 0)

    def test_wrong_revision_cannot_win_over_newer_ink(self):
        frames = lane()
        frames[3]["active"] = request("alpha", 2)
        with self.assertRaisesRegex(ProofError, "newest accepted ink"):
            check_lane(frames, 0)

    def test_fixed_input_with_changed_model_weights(self):
        frames = lane()
        frames[3]["active"]["input"] = frames[1]["active"]["input"]
        frames[5]["panels"]["draw_pad"]["slots"]["eval_result"]["step"] = 401
        with self.assertRaisesRegex(ProofError, "independently centered ink"):
            check_lane(frames, 0)

    def test_tail_values_and_pixels_must_change_together(self):
        count = len(Marks._fields)
        early = motion_sample(5, 2, False, 0, [0] * count)
        tail = motion_sample(15, 12, True, 1, [1] * count)
        self.assertEqual(motion_pair([early, tail], 10, 18, 1), (5, 15))
        for region in range(count):
            pixels = [1] * count
            pixels[region] = 0
            stale = motion_sample(15, 12, True, 1, pixels)
            with self.subTest(region=region), self.assertRaisesRegex(ProofError, "values and pixels"):
                motion_pair([early, stale], 10, 18, 1)

    def test_early_results_and_a_result_after_release_fail(self):
        samples = [motion_sample(3, 2, False, 0, [0] * 6),
                   motion_sample(8, 4, False, 1, [1] * 6),
                   motion_sample(20, 12, True, 2, [2] * 6)]
        with self.assertRaisesRegex(ProofError, "no online tail result"):
            motion_pair(samples, 10, 18, 1)

    def test_stalled_request_through_new_tail_ink(self):
        frames = lane()[:4]
        outstanding = frames[-1]["active"]
        frames.extend(display(i, i, 2, outstanding, i, "zeta") for i in range(5, 9))
        _, _, shown = check_lane(frames, 0)
        self.assertEqual(list(shown), ["zeta"])
        with self.assertRaisesRegex(ProofError, "no online tail result"):
            motion_pair([motion_sample(4, 2, False, 0, [0] * 6)], 5, 8, 1)

    def test_delayed_horizontal_edit_during_tail_fails(self):
        samples = [motion_sample(3, 2, False, 0, [0] * 6),
                   motion_sample(15, 12, False, 1, [1] * 6)]
        with self.assertRaisesRegex(ProofError, "no online tail result"):
            motion_pair(samples, 10, 18, 1)

    def test_original_cadence_and_distinct_release(self):
        self.assertEqual(WINDOW_SIZE, "1728x1080")
        rect = (0, 56, 374, 822)
        points = [expected_pointer(rect, p) for p in DRAG_POINTS]
        self.assertEqual(points[0], (90, 171))
        release = list(expected_pointer(rect, RELEASE_POINT))
        pad = {"rect": rect, "canvases": {"digit_pad": (24, 152, 326, 326)}}
        frames = [
            {"frame": 1, "events": []},
            {"frame": 2, "events": [["move", *points[0]], ["button", 0, True]],
             "pointer": points[0], "panels": {"draw_pad": pad}},
        ]
        for leg, (start, end) in enumerate(zip(points, points[1:])):
            for step in range(1, DRAG_STEPS + 1):
                move = [int(a + (b - a) * step / DRAG_STEPS + 0.5) for a, b in zip(start, end)]
                frames.append({"frame": 2 + leg * DRAG_STEPS + step, "events": [["move", *move]]})
        frames.append({"frame": 2 * DRAG_STEPS + 4, "events": [["move", *release], ["button", 0, False]]})
        self.assertEqual(stroke_events(frames), (2, 48, 92, 94, release))
        missed = copy.deepcopy(frames)
        missed[1].update(pointer=(75, 150), events=[["move", 75, 150], ["button", 0, True]])
        missed[1]["panels"]["draw_pad"] = {"rect": (0, 56, 312, 672), "canvases": {"digit_pad": (18, 152, 276, 276)}}
        with self.assertRaisesRegex(ProofError, "missed the Digit Canvas"):
            stroke_events(missed)
        without_release_move = copy.deepcopy(frames)
        without_release_move[-1]["events"] = [["button", 0, False]]
        with self.assertRaisesRegex(ProofError, "same frame"):
            stroke_events(without_release_move)
        with self.assertRaisesRegex(ProofError, "did not send one move per display frame"):
            frames[5]["frame"] += 1
            stroke_events(frames)

    def test_distinct_release_must_add_ink_to_final_digit(self):
        start = [0.0] * 784
        end = start.copy()
        end[10 * 28 + 12] = 1.0
        check_release_ink(start, end, (12.5, 10.5), (0, 0, 28, 28))
        with self.assertRaisesRegex(ProofError, "did not extend"):
            check_release_ink(start, start, (12.5, 10.5), (0, 0, 28, 28))
        centered = centered_ink(end)
        self.assertAlmostEqual(centered[14 * 28 + 14], (1 - 0.1307) / 0.3081, delta=1e-6)
        self.assertAlmostEqual(centered[0], -0.1307 / 0.3081, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
