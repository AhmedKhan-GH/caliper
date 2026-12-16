"""Evidence checks for the hidden stock Stroke Evidence run."""
from __future__ import annotations

import math
import struct


class ProofError(Exception):
    """The trace does not establish the required display behavior."""


PAD_SIDE = 28
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
DRAG_STEPS = 45
DRAG_POINTS = ((0.24, 0.14), (0.78, 0.14), (0.44, 0.38))
RELEASE_POINT = (0.33, 0.47)
PANELS = ("draw_pad", "conv_layers", "pool_inspector", "dense_layers", "evidence")


def centered_ink(raw):
    """Build the expected MNIST input independently of the submitted tensor."""
    if len(raw) != PAD_SIDE**2 or not all(0 <= value <= 1 for value in raw):
        raise ProofError("invalid raw Digit Canvas values")
    weights = [value if value > 0.01 else 0 for value in raw]
    total = sum(weights)
    if total < 1e-3:
        x_shift = y_shift = 0
    else:
        x_shift = math.floor(14 - sum(i % PAD_SIDE * v for i, v in enumerate(weights)) / total)
        y_shift = math.floor(14 - sum(i // PAD_SIDE * v for i, v in enumerate(weights)) / total)
    shifted = []
    for y in range(PAD_SIDE):
        for x in range(PAD_SIDE):
            sx, sy = x - x_shift, y - y_shift
            value = raw[sy * PAD_SIDE + sx] if 0 <= sx < PAD_SIDE and 0 <= sy < PAD_SIDE else 0
            shifted.append((value - MNIST_MEAN) / MNIST_STD)
    return struct.unpack("<784f", struct.pack("<784f", *shifted))


def check_input(raw, submitted):
    expected = centered_ink(raw)
    if len(submitted) != len(expected) or any(
        not math.isclose(got, want, rel_tol=0, abs_tol=1e-6)
        for got, want in zip(submitted, expected)
    ):
        raise ProofError("submitted input differs from independently centered ink")
    return expected


def check_release_ink(before, after, endpoint, canvas):
    """The independent release point must add ink beyond the last motion."""
    x, y, w, h = canvas
    col = min(PAD_SIDE - 1, max(0, math.floor((endpoint[0] - x) / w * PAD_SIDE)))
    row = min(PAD_SIDE - 1, max(0, math.floor((endpoint[1] - y) / h * PAD_SIDE)))
    index = row * PAD_SIDE + col
    if before[index] != 0 or after[index] <= 0:
        raise ProofError("the distinct release endpoint did not extend the Digit Canvas")


def has_tail_ink(edit):
    """Require ink past the reach of the horizontal leg's stock brush."""
    pad = edit["panels"]["draw_pad"]
    _, turn_y = expected_pointer(pad["rect"], DRAG_POINTS[1])
    _, y, _, height = pad["canvases"]["digit_pad"]
    cell = height / PAD_SIDE
    return any(value > 0 and (y + (row // PAD_SIDE + 0.5) * cell - turn_y) / cell > 1.95
               for row, value in enumerate(edit["raw"]))


def check_ink_pixels(image, canvas, logical_size, raw):
    """Compare raw pad cell centers to the frame after the pointer leaves."""
    x, y, w, h = canvas
    sx, sy = image.width / logical_size[0], image.height / logical_size[1]
    for i, v in enumerate(raw):
        row, col = divmod(i, PAD_SIDE)
        # The center excludes cell edges, the grid, and the center crosshair.
        px = int((x + (col + 0.5) * w / PAD_SIDE) * sx)
        py = int((y + (row + 0.5) * h / PAD_SIDE) * sy)
        got = image.getpixel((px, py))[:3]
        expected = round(v * 255)
        if max(abs(ch - expected) for ch in got) > 1:
            raise ProofError(f"settled Digit Canvas cell ({col}, {row}) differs from raw ink")


SLOTS = {
    "draw_pad": ("eval_result", "eval_input", "eval_probs"),
    "conv_layers": ("eval_result", "eval_conv1", "eval_conv2", "eval_probs"),
    "pool_inspector": ("eval_result", "eval_pool1", "eval_conv1", "eval_conv2", "eval_probs"),
    "dense_layers": ("eval_result", "eval_fc1_pre", "eval_fc1", "eval_fc2", "eval_conv1",
                     "eval_conv2", "eval_pool1", "eval_probs"),
    "evidence": ("eval_result", "eval_reply"),
}


def panel_slots(frame, panel):
    return frame["panels"].get(panel, {}).get("slots", {})


def shown_result(frame):
    """Validate every shown role on a display frame, even without an image."""
    slots = [panel_slots(frame, panel).get(name, {}) for panel, names in SLOTS.items() for name in names]
    ids = {slot.get("id") or "" for slot in slots}
    if len(ids) != 1 or ids != {frame["displayed"]}:
        raise ProofError(f"frame {frame['frame']}: mixed or incomplete result")
    identity = ids.pop()
    if not identity:
        return "", None
    steps = {slot.get("step") for slot in slots}
    if len(steps) != 1 or None in steps:
        raise ProofError(f"frame {frame['frame']}: mixed or absent model step")
    step = steps.pop()
    for panel in PANELS:
        status = frame["sources"].get(panel, {})
        if status.get("empty") or status.get("partial") or status.get("error_card") or (
            status.get("loading") and not status.get("held")
        ):
            raise ProofError(f"frame {frame['frame']}: {panel} lost its result")
    return identity, step


def expected_pointer(rect, fraction):
    return tuple(math.floor(rect[i] + rect[i + 2] * fraction[i] + 0.5) for i in range(2))


def stroke_events(frames):
    """Return the press, start of the tail, last move and up frame."""
    press = release = None
    moves = []
    for frame in frames:
        events = frame["events"]
        for i, event in enumerate(events):
            if event == ["button", 0, True]:
                if press is not None:
                    raise ProofError("the trace contains another stroke press")
                press = frame
            elif event == ["button", 0, False] and press is not None:
                if release is not None or i == 0 or events[i - 1][0] != "move":
                    raise ProofError("release must include a distinct move and button-up in the same frame")
                release = frame
                endpoint = events[i - 1][1:]
                if moves and moves[-1][0] == frame["frame"]:
                    moves.pop()
            elif event[0] == "move" and press is not None and release is None:
                moves.append((frame["frame"], tuple(event[1:])))
    if press is None or release is None or len(moves) != 2 * DRAG_STEPS:
        raise ProofError("missing press, original two-leg cadence or release")
    if frames[0]["frame"] >= press["frame"]:
        raise ProofError("the trace must begin before the press")
    rect = press["panels"]["draw_pad"]["rect"]
    start, turn, end = [expected_pointer(rect, point) for point in DRAG_POINTS]
    if tuple(press["pointer"]) != start or tuple(endpoint) != expected_pointer(rect, RELEASE_POINT):
        raise ProofError("the press or release differs from the recorded gesture setup")
    move_frames = [number for number, _ in moves]
    if move_frames != list(range(move_frames[0], move_frames[0] + len(moves))):
        raise ProofError("the drag did not send one move per display frame")
    expected = [
        tuple(math.floor(a + (b - a) * k / DRAG_STEPS + 0.5) for a, b in zip(left, right))
        for left, right in ((start, turn), (turn, end)) for k in range(1, DRAG_STEPS + 1)
    ]
    if [point for _, point in moves] != expected:
        raise ProofError("the drag differs from the recorded two-leg gesture")
    return press["frame"], move_frames[DRAG_STEPS], move_frames[-1], release["frame"], endpoint


def check_lane(frames, initial_count, last_frame=None, *, retained=None):
    """Check ordered admissions and the current and waiting ink on every frame."""
    revisions, requests, first_shown = {}, {}, {}
    previous_id = ""
    # A stock tab return can restore the last training evaluation over a
    # cleared pad. It belongs to the earlier lane, never to this stroke.
    retained_id, retained_step = shown_result(retained) if retained else ("", None)
    if retained_id and frames[0]["displayed"] == retained_id:
        if any(frames[0]["raw"]) or frames[0]["active"] or frames[0]["waiting"] is not None:
            raise ProofError("the stock tab return did not start with a cleared pad")
        previous_id = retained_id
    previous_revision, previous_ink = frames[0]["revision"], frames[0]["raw"]
    count = initial_count
    outstanding = None
    prior_frame = frames[0]["frame"] - 1
    prior_ns = 0
    for frame in frames:
        number, now = frame["frame"], frame["input_ns"]
        if number != prior_frame + 1 or now <= prior_ns or frame["submit_ns"] < now:
            raise ProofError(f"frame {number}: display trace has a gap or invalid clock order")
        prior_frame, prior_ns = number, now
        revision, ink = frame["revision"], frame["raw"]
        if revision < previous_revision or (revision == previous_revision and ink != previous_ink):
            raise ProofError(f"frame {number}: ink changed without a new accepted revision")
        revisions.setdefault(revision, frame)
        identity, step = shown_result(frame)
        active, waiting = frame["active"], frame["waiting"]
        became_visible = bool(identity and identity != previous_id)
        if previous_id and not identity:
            raise ProofError(f"frame {number}: last complete result disappeared")
        if became_visible:
            if identity != outstanding:
                raise ProofError(f"frame {number}: result did not advance in submitted order")
            first_shown[identity] = frame
            requests[identity]["step"] = step
            outstanding = None
        elif identity:
            expected_step = retained_step if identity == retained_id else requests[identity]["step"]
            if expected_step != step:
                raise ProofError(f"frame {number}: a displayed result changed its model step")

        if frame["submitted"] != count:
            if frame["submitted"] != count + 1 or outstanding or not active:
                raise ProofError(f"frame {number}: more than one outstanding request")
            if active["id"] in requests or active["id"] == retained_id or active["revision"] != revision:
                raise ProofError(f"frame {number}: submission did not use the newest accepted ink")
            if previous_id in requests and revisions[requests[previous_id]["revision"]]["raw"] == ink:
                raise ProofError(f"frame {number}: a duplicate ink revision was submitted")
            check_input(ink, active["input"])
            count += 1
            outstanding = active["id"]
            requests[outstanding] = {**active, "frame": number}
        if (active["id"] if active else None) != outstanding:
            raise ProofError(f"frame {number}: active evaluation disappeared before presentation")
        if active and any(active[key] != requests[outstanding][key] for key in ("revision", "square", "input")):
            raise ProofError(f"frame {number}: active evaluation changed its frozen request")

        sent_revision = requests.get(outstanding or identity, {}).get("revision")
        if any(ink) and sent_revision != revision:
            if waiting != revision or not outstanding:
                raise ProofError(f"frame {number}: newest ink was lost or its dispatch was delayed")
        elif waiting is not None:
            raise ProofError(f"frame {number}: a duplicate or stale ink revision is waiting")

        previous_id, previous_revision, previous_ink = identity, revision, ink
        if number == last_frame:
            break
    return revisions, requests, first_shown


def close_values(got, want, tolerance=1e-6):
    return len(got) == len(want) and all(
        math.isclose(x, y, rel_tol=0, abs_tol=tolerance) for x, y in zip(got, want)
    )


def shown_values(frame, request, read):
    """Compare the exact values used by the five result regions."""
    params = {panel: frame["panels"][panel]["states"] for panel in PANELS}
    for panel in ("conv_layers", "pool_inspector"):
        for key, expected in (("selected_layer", "conv1"), ("selected_channel", 0),
                              ("act_mode", "relu"), ("sort_mode", "index"), ("colormap", "magma")):
            if params[panel].get(key) != expected:
                raise ProofError(f"{panel}: unexpected visible {key}")

    def tensor(panel, slot, count):
        entry = panel_slots(frame, panel)[slot]
        values = read(entry)
        if len(values) != count or not all(math.isfinite(value) for value in values):
            raise ProofError(f"{panel}/{slot}: invalid displayed tensor")
        return values

    row = tensor("draw_pad", "eval_result", 795)
    if row[0] != request["step"] or not close_values(row[1:785], request["input"]):
        raise ProofError("displayed classification has a different step or input")
    if any(tensor(panel, "eval_result", 795) != row for panel in PANELS[1:]):
        raise ProofError("the displayed regions disagree on the classification data")
    if not close_values(tensor("draw_pad", "eval_input", 784), row[1:785]):
        raise ProofError("displayed input role disagrees with the classification digit")
    probs = row[785:]
    if (not all(0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-5 or
            not close_values(probs, tensor("draw_pad", "eval_probs", 10), 1e-7)):
        raise ProofError("displayed classification probabilities are invalid")
    target_choice = params["evidence"].get("target_class")
    if target_choice != -1:
        raise ProofError("the stock stroke must use the displayed prediction as its target")
    target = max(range(10), key=probs.__getitem__)
    square = request["square"]
    if square not in (1, 3, 5, 6) or params["evidence"].get("square_size") != square:
        raise ProofError("visible Square does not match the submitted occlusion request")
    side = 29 - square
    entry = panel_slots(frame, "evidence")["eval_reply"]
    if entry["shape"] != [1 + side**2, 12]:
        raise ProofError("occlusion shape does not match visible Square")
    evidence = tensor("evidence", "eval_reply", (1 + side**2) * 12)
    for i in range(0, len(evidence), 12):
        values = evidence[i + 2:i + 12]
        if evidence[i] != 1 or evidence[i + 1] != request["step"] or (
            max(values) > 1e-6 or abs(sum(math.exp(value) for value in values) - 1) > 1e-5
        ):
            raise ProofError("the displayed occlusion row has invalid tag, step or log probabilities")
    if not close_values(tuple(math.exp(value) for value in evidence[2:12]), probs, 1e-5):
        raise ProofError("the occlusion baseline differs from the displayed classification")
    conv = tensor("conv_layers", "eval_conv1", 32 * 26**2)
    zoom = tensor("pool_inspector", "eval_conv1", 32 * 26**2)[:26**2]
    if zoom != conv[:26**2]:
        raise ProofError("visible channel detail differs from the selected convolution channel")
    return (
        probs, conv, tensor("pool_inspector", "eval_pool1", 64 * 12**2), tuple(max(0, value) for value in zoom),
        tensor("dense_layers", "eval_fc2", 10),
        tuple(math.exp(value) for value in evidence[14 + target::12]),
    )


def motion_pair(samples, tail_start, last_move, press):
    """Find two same-frame readbacks with changed values and pixels in every region."""
    early = []
    for frame, edit_frame, tail_ink, values, pixels in samples:
        if not press <= edit_frame <= frame <= last_move:
            continue
        if tail_ink and tail_start <= edit_frame and frame < last_move:
            for prior, prior_values, prior_pixels in early:
                if all(a != b for a, b in zip(prior_values, values)) and all(
                    pixels_changed(a, b) for a, b in zip(prior_pixels, pixels)
                ):
                    return prior, frame
        if edit_frame < tail_start:
            early.append((frame, values, pixels))
    raise ProofError("no online tail result changed the displayed values and pixels in every region")


def pixels_changed(before, after):
    # Ignore the logits zero line if it covers a row in either readback.
    return len(before) == len(after) and any(
        a is not None and b is not None and a != b for a, b in zip(before, after)
    )


def result_pixels(image, frame, square):
    """Sample data marks in the exact renderer readback."""
    scale_x, scale_y = frame["scale"]

    def crop(panel, name):
        x, y, w, h = frame["panels"][panel]["canvases"][name]
        rect = (round(x * scale_x), round(y * scale_y), round((x + w) * scale_x), round((y + h) * scale_y))
        if not (0 <= rect[0] < rect[2] <= image.width and 0 <= rect[1] < rect[3] <= image.height):
            raise ProofError(f"{panel}/{name} has no valid rendered bounds")
        return image.crop(rect)

    def mosaic(panel, name, columns, rows):
        img = crop(panel, name)
        # Interior samples avoid grid lines, channel outlines and the outer rule.
        positions = (0.25, 0.375, 0.5, 0.625, 0.75)
        return tuple(img.getpixel((int((col + dx) * img.width / columns),
                                   int((row + dy) * img.height / rows)))
                     for row in range(rows) for col in range(columns)
                     for dy in positions for dx in positions)

    def bars(panel, name, side, top, bottom):
        img = crop(panel, name)
        # The class labels sit below this crop. The digit, step and progress
        # banner sit in a different canvas. For logits, remove the zero line
        # wherever it spans the chart.
        left = round(side * scale_x)
        right = img.width - left
        first_y, last_y = round(top * scale_y), img.height - round(bottom * scale_y)
        if left >= right or first_y >= last_y:
            raise ProofError(f"{panel}/{name} has no visible bar area")
        signature = []
        for y in range(first_y, last_y):
            pixels = tuple(img.getpixel((x, y)) for x in range(left, right))
            if panel == "dense_layers" and len(set(pixels)) == 1:
                signature.append(None)
            else:
                signature.append(pixels)
        return tuple(signature)

    heatmap = crop("evidence", "evidence")
    side = 29 - square
    offset = (square - 1) / 2
    evidence = tuple(heatmap.getpixel((int((offset + x + 0.5) * heatmap.width / 28),
                                       int((offset + y + 0.5) * heatmap.height / 28)))
                     for y in range(side) for x in range(side))
    return (
        bars("draw_pad", "probs_bars", 8, 8, 24),
        mosaic("conv_layers", "conv1_mosaic", 16, 2),
        mosaic("pool_inspector", "pool1_mosaic", 8, 8),
        mosaic("pool_inspector", "zoom_channel", 1, 1),
        bars("dense_layers", "fc2_logits", 8, 4, 24),
        evidence,
    )
