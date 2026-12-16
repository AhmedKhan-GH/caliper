"""Model-free positive and negative fixtures for the live pen trace checks."""
from __future__ import annotations

import copy
import unittest

from stroke_evidence_proof import (
    DRAG_POINTS, DRAG_STEPS, RELEASE_POINT, SLOTS, ProofError, centered_ink,
    check_lane, check_release_ink, expected_pointer, motion_pair, stroke_events,
)


def ink(count):
    return [1.0 if i < count else 0.0 for i in range(784)]


def request(identity, revision):
    return {"id": identity, "revision": revision, "square": 6, "input": centered_ink(ink(revision))}


def display(number, revision, count, active=None, waiting=None, shown="", step=400):
    return {
        "frame": number, "input_ns": number * 10, "submit_ns": number * 10 + 1,
        "revision": revision, "raw": ink(revision), "submitted": count, "active": active,
        "waiting": waiting, "displayed": shown, "sources": {},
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
    return frame, edit, tail, ((value,),) * 6, tuple((pixel,) for pixel in pixels)


class MotionProofTests(unittest.TestCase):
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
        early = motion_sample(5, 2, False, 0, [0] * 6)
        tail = motion_sample(15, 12, True, 1, [1] * 6)
        self.assertEqual(motion_pair([early, tail], 10, 18, 1), (5, 15))
        for region in range(6):
            pixels = [1] * 6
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
        rect = (0, 0, 450, 450)
        points = [expected_pointer(rect, p) for p in DRAG_POINTS]
        release = list(expected_pointer(rect, RELEASE_POINT))
        frames = [
            {"frame": 1, "events": []},
            {"frame": 2, "events": [["move", *points[0]], ["button", 0, True]],
             "pointer": points[0], "panels": {"draw_pad": {"rect": rect}}},
        ]
        for leg, (start, end) in enumerate(zip(points, points[1:])):
            for step in range(1, DRAG_STEPS + 1):
                move = [int(a + (b - a) * step / DRAG_STEPS + 0.5) for a, b in zip(start, end)]
                frames.append({"frame": 2 + leg * DRAG_STEPS + step, "events": [["move", *move]]})
        frames.append({"frame": 2 * DRAG_STEPS + 4, "events": [["move", *release], ["button", 0, False]]})
        self.assertEqual(stroke_events(frames), (2, 48, 92, 94, release))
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
