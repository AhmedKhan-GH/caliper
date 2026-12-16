"""Evidence checks for the hidden stock Stroke Evidence run."""
from __future__ import annotations

import math
from pathlib import Path
import runpy
import struct
from typing import NamedTuple


class ProofError(Exception):
    """The trace does not establish the required display behavior."""


PAD_SIDE = 28
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081
DRAG_STEPS = 45
DRAG_POINTS = ((0.24, 0.14), (0.78, 0.14), (0.44, 0.38))
RELEASE_POINT = (0.33, 0.47)
PANELS = ("draw_pad", "conv_layers", "pool_inspector", "dense_layers", "evidence")


# The class_bars module uses Sternbild. Dense Layer Response uses the
# UiThemeTokens defaults in ui_vm.h for deep, accent and line.
# Load the data file directly. The trace fixtures need no installed Caliper.
_colors = runpy.run_path(str(Path(__file__).resolve().parents[2] / "python/caliper/_colors_gen.py"))
THEME = _colors["THEME_TOKENS"]
DENSE_DEEP, DENSE_ACCENT, DENSE_LINE = (14, 15, 16), (200, 148, 82), (204, 215, 220)
SERIES = _colors["HOUSE_PIGMENTS"] + _colors["CATEGORICAL_PALETTE"]
LUT = {name: tuple(tuple(word.to_bytes(4, "little")[:3]) for word in _colors["COLORMAP_LUTS"][name])
       for name in ("magma", "viridis", "greys")}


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


def canvas(image, frame, panel, name):
    rect = frame["panels"][panel]["canvases"].get(name)
    sx, sy = frame["scale"]
    if rect:
        x, y, w, h = rect
        if (sx > 0 and sy > 0 and 0 <= x < x + w <= image.width / sx
                and 0 <= y < y + h <= image.height / sy):
            return rect
    raise ProofError(f"frame {frame['frame']}: {panel}/{name} has no valid rendered bounds")


def color(palette, fraction):
    # evaluate_ui_colormap and decode_ui_image round halves up.
    return LUT[palette][int(max(0, min(1, fraction)) * 255 + 0.5)]


def pad_replay(frame, previous=None, *, settled=False):
    """A linked commit either publishes this draw or keeps the last installed body."""
    kept = frame["sources"].get("draw_pad", {}).get("held")
    if not frame["panels"].get("draw_pad") or type(kept) is not bool:
        raise ProofError(f"frame {frame['frame']}: missing installed pad or replay flag")
    if previous is None and (not frame["cursor_live"] or any(frame["raw"])):
        raise ProofError("the stroke must start with a cleared live pad")
    # A capture can start on a held frame. Its cleared ink and any retained
    # training result still require a readback on that frame.
    body = previous if kept and previous is not None else frame
    if body["displayed"] != frame["displayed"]:
        raise ProofError(f"frame {frame['frame']}: a retained pad changed its displayed result")
    if settled and (not body["cursor_live"] or body["revision"] != frame["revision"] or
                    body["raw"] != frame["raw"]):
        raise ProofError(f"frame {frame['frame']}: the settled pad retained stale ink")
    return body


def check_ink_pixels(image, frame, raw, held_digit=None):
    """Digit Canvas 6 draws raw live ink and the centered digit on a held replay."""
    x, y, w, h = canvas(image, frame, "draw_pad", "digit_pad")
    sx, sy = frame["scale"]
    ink = raw if held_digit is None else held_digit
    if len(ink) != PAD_SIDE**2 or not all(0 <= v <= 1 for v in ink):
        raise ProofError("invalid displayed Digit Canvas values")
    for i, v in enumerate(ink):
        row, col = divmod(i, PAD_SIDE)

        def sample(dx, dy):
            return image.getpixel((int((x + (col + dx) * w / PAD_SIDE) * sx),
                                   int((y + (row + dy) * h / PAD_SIDE) * sy)))

        expected = color("greys", v)
        got = sample(0.5, 0.5)
        if got == expected:
            continue
        # The brush ring is colored. If it covers the center, require an
        # uncovered gray pixel in this cell, away from the grid and crosshair.
        if (held_digit is None and len(set(got)) > 1 and
                any(sample(dx, dy) == expected for dx in (0.25, 0.75) for dy in (0.25, 0.75))):
            continue
        raise ProofError(f"frame {frame['frame']}: Digit Canvas cell ({col}, {row}) differs from the ink")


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
    pad = press["panels"].get("draw_pad", {})
    canvas_rect = pad.get("canvases", {}).get("digit_pad")
    if not canvas_rect:
        raise ProofError("the press has no displayed Digit Canvas")
    x, y, w, h = canvas_rect
    px, py = press["pointer"]
    if not (x <= px < x + w and y <= py < y + h):
        raise ProofError("the recorded press missed the Digit Canvas")
    rect = pad["rect"]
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


class Marks(NamedTuple):
    probabilities: tuple
    conv1: tuple
    conv2: tuple
    pool: tuple
    zoom: tuple
    logits: tuple
    evidence: tuple


def shown_values(frame, request, read):
    """Compare the exact values used by the five result regions."""
    params = {panel: frame["panels"][panel]["states"] for panel in PANELS}
    for panel in ("conv_layers", "pool_inspector"):
        for key, expected in (("selected_layer", "conv1"), ("selected_channel", 0),
                              ("act_mode", "relu"), ("sort_mode", "index"), ("colormap", "magma")):
            if params[panel].get(key) != expected:
                raise ProofError(f"{panel}: unexpected visible {key}")

    square = request["square"]
    if square not in (1, 3, 5, 6) or params["evidence"].get("square_size") != square:
        raise ProofError("visible Square does not match the submitted occlusion request")
    # The same shape and shared-role checks as finished_stock.stroke_evidence_result.
    shapes = {
        "eval_result": [1, 795], "eval_input": [28, 28], "eval_probs": [1, 10],
        "eval_conv1": [32, 26, 26], "eval_conv2": [64, 24, 24], "eval_pool1": [64, 12, 12],
        "eval_fc1_pre": [1, 128], "eval_fc1": [1, 128], "eval_fc2": [1, 10],
        "eval_reply": [1 + (29 - square)**2, 12],
    }
    tensors = {}
    for panel, names in SLOTS.items():
        for name in names:
            entry = panel_slots(frame, panel)[name]
            if entry.get("shape") != shapes[name] or "offset" not in entry:
                raise ProofError(f"{panel}/{name}: invalid or missing displayed tensor")
            values = read(entry)
            if len(values) != math.prod(shapes[name]) or not all(map(math.isfinite, values)):
                raise ProofError(f"{panel}/{name}: invalid displayed tensor")
            if tensors.setdefault(name, values) != values:
                raise ProofError(f"{panel}/{name}: the displayed regions disagree on the tensor")

    row = tensors["eval_result"]
    if row[0] != request["step"] or not close_values(row[1:785], request["input"]):
        raise ProofError("displayed classification has a different step or input")
    if not close_values(tensors["eval_input"], row[1:785]):
        raise ProofError("displayed input role disagrees with the classification digit")
    probs = row[785:]
    if (not all(0 <= p <= 1 for p in probs) or abs(sum(probs) - 1) > 1e-5 or
            not close_values(probs, tensors["eval_probs"], 1e-7)):
        raise ProofError("displayed classification probabilities are invalid")
    target_choice = params["evidence"].get("target_class")
    if target_choice != -1:
        raise ProofError("the stock stroke must use the displayed prediction as its target")
    target = max(range(10), key=probs.__getitem__)
    evidence = tensors["eval_reply"]
    for i in range(0, len(evidence), 12):
        values = evidence[i + 2:i + 12]
        if evidence[i] != 1 or evidence[i + 1] != request["step"] or (
            max(values) > 1e-6 or abs(sum(math.exp(value) for value in values) - 1) > 1e-5
        ):
            raise ProofError("the displayed occlusion row has invalid tag, step or log probabilities")
    if not close_values(tuple(math.exp(value) for value in evidence[2:12]), probs, 1e-5):
        raise ProofError("the occlusion baseline differs from the displayed classification")
    conv1 = tensors["eval_conv1"]
    digit = tuple(max(0, min(1, v * MNIST_STD + MNIST_MEAN)) for v in row[1:785])
    marks = Marks(
        probs, conv1, tensors["eval_conv2"], tensors["eval_pool1"],
        tuple(max(0, value) for value in conv1[:26**2]), tensors["eval_fc2"],
        tuple(min(1, math.exp(value)) for value in evidence[14 + target::12]),
    )
    return marks, digit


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


def pooled(values, width):
    """conv_layer_maps/4 takes the positive maximum of each 2 by 2 block."""
    return tuple(max(0, values[i], values[i + 1], values[i + width], values[i + width + 1])
                 for y in range(0, len(values), 2 * width) for i in range(y, y + width, 2))


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def cell_centers(start, span, tiles, side, scale, margin=1):
    # draw_rgba_image rounds small image edges in window points before
    # rasterization. A collapsed source cell has no observable pixel.
    step = f32((f32(start + span) - f32(start)) / (tiles * side))
    edges = [math.floor(f32(f32(start) + f32(i * step)) + 0.5) for i in range(tiles * side + 1)]
    for i, (a, b) in enumerate(zip(edges, edges[1:])):
        # UiImageOptions enables the one-point ImDrawList image border.
        # Its half-point inset, half-width and AA fringe reach 1.5 points.
        # Move the sample within the same cell if its center is covered.
        tile = i // side
        left = max(start + 1.5, start + tile * span / tiles + margin)
        right = min(start + span - 1.5, start + (tile + 1) * span / tiles - margin)
        first = math.floor(left * scale - 0.5) + 1
        last = math.ceil(right * scale - 0.5) - 1
        pixel = min(last, max(first, int((a + b) * scale / 2)))
        yield pixel if first <= last and a <= (pixel + 0.5) / scale < b else None


def map_pixels(image, frame, name, rect, values, columns, rows, side, palette="magma"):
    """Compare visible cells in channel order, independent of grid and outline pixels."""
    x, y, w, h = rect
    sx, sy = frame["scale"]
    xs = list(cell_centers(x, w, columns, side, sx))
    ys = list(cell_centers(y, h, rows, side, sy))
    high = max(1e-5, max(values)) if palette == "magma" else 1
    pixels = []
    for channel in range(columns * rows):
        row, col = divmod(channel, columns)
        # VectorSurface strokes extend half their width plus half the AA
        # fringe. The selected conv1 outline is inset one point, width two.
        xx, yy = xs[col * side:(col + 1) * side], ys[row * side:(row + 1) * side]
        if name == "conv1_mosaic" and channel == 0:
            xx = list(cell_centers(x, w, columns, side, sx, 2.5))[:side]
            yy = list(cell_centers(y, h, rows, side, sy, 2.5))[:side]
        visible = False
        for py in yy:
            for px in xx:
                if px is None or py is None:
                    pixels.append(None)
                    continue
                expected = color(palette, values[len(pixels)] / high)
                got = image.getpixel((px, py))
                if got != expected:
                    raise ProofError(f"frame {frame['frame']}: {name} pixel ({px}, {py}) "
                                     f"is {got}, expected {expected}")
                pixels.append(got)
                visible = True
        if not visible:
            raise ProofError(f"frame {frame['frame']}: {name} has no visible cells in channel {channel}")
    return tuple(pixels)


def evidence_pixels(image, frame, square, values, digit):
    # stroke_evidence/3 normalizes the selected column *after* exponentiation.
    # The flat case is the top of Viridis, even when the probability is low.
    low, high = min(values), max(values)
    span = high - low
    normalized = [1 if span < 4 * 2**-23 else (v - low) / span for v in values]
    x, y, w, h = canvas(image, frame, "evidence", "evidence")
    side, offset = 29 - square, (square - 1) / 2
    rect = x + offset * w / 28, y + offset * h / 28, side * w / 28, side * h / 28
    x, y, w, h = canvas(image, frame, "evidence", "scale")
    thumb = min(h * 0.3, w)
    map_pixels(image, frame, "thumbnail", (x, y + h - thumb, thumb, thumb), digit, 1, 1, 28, "greys")
    return map_pixels(image, frame, "evidence", rect, normalized, 1, 1, side, "viridis")


def bar_pixels(image, frame, name, rect, values):
    """Read every class down its center, including the blank part of its track."""
    x, y, w, h = rect
    sx, sy = frame["scale"]
    top = max(range(10), key=values.__getitem__)
    # class_bars measures the 14-point Sternbild small label. The dense
    # piece reserves UiThemeTokens.row_height instead.
    space_1, space_2, small, row = 4, 8, 14, 21
    dense = name == "fc2_logits"
    if dense:
        # dense_layer_response/4 uses different scales on either side of zero.
        pos, neg = max(0.5, max(values)), max(0.5, -min(values))
        zero = space_2 + max(1, h - space_2 - row) * min(0.72, max(0.28, pos / (pos + neg)))
        start, end = 1, h - 14
        background = DENSE_DEEP
    else:
        # Vertical class_bars in ui_host_modules.cpp. A uniform row reserves
        # the badge strip only if the chart is tall enough for the badge.
        start = space_2
        inner = h - 2 * space_2
        if max(values) - min(values) <= 1e-12 and inner >= small + 2 + max(small + 4, 16) + 4:
            start += small + 2 + 4
        end = h - space_2 - small - space_1
        background = THEME["plate"]
    if end <= start:
        raise ProofError(f"{name} has no visible bar area")

    pixels = []
    for i, value in enumerate(values):
        if dense:
            center = 6 + (i + 0.5) * (w - 12) / 10
            if value >= 0:
                height = value / pos * max(8, zero - space_2)
                first = zero - height
                fill, alpha = (DENSE_ACCENT, 255) if i == top else (DENSE_LINE, 195)
            else:
                height = -value / neg * max(8, h - row - zero)
                first = zero
                fill, alpha = SERIES[0], 210
            height = max(1.5, height)
        else:
            slot = (w - 2 * space_2) / 10
            center = space_2 + (i + 0.5) * slot - space_1 / 2
            height = value * (end - start)
            first = end - height
            fill, alpha = THEME["bronze"] if i == top else SERIES[i], 255
        # l_canvas_rect_filled casts the origin and height separately.
        # clean_contour_for_fill drops coincident vertices (kDupSq).
        last = f32(y + f32(f32(first) + f32(height))) - y
        first = f32(y + f32(first)) - y
        collapsed = (last - first)**2 <= 1e-10
        px = int((x + center) * sx)
        for py in range(math.ceil((y + start) * sy - 0.5), math.ceil((y + end) * sy - 0.5)):
            at = (py + 0.5) / sy - y
            if dense and abs(at - zero) <= 1:
                pixels.append(None)
                continue
            # emit_fill fades only alpha across a one-point outer fringe.
            # Even a subpixel change can move this edge. Bound a noninteger
            # BGRA8 blend by its adjacent bytes. Opaque marks must be exact.
            distance = max(first - at, at - last)
            opacity = 0 if collapsed else alpha * max(0, min(1, 1 - distance))
            expected = tuple((fg * opacity + bg * (255 - opacity)) / 255 for fg, bg in zip(fill, background))
            got = image.getpixel((px, py))
            if any(not math.floor(v) <= c <= math.ceil(v) for c, v in zip(got, expected)):
                raise ProofError(f"frame {frame['frame']}: {name} class {i} differs at ({px}, {py})")
            pixels.append(got)
    if not any(pixels):
        raise ProofError(f"{name} has no unobscured pixels")
    return tuple(pixels)


def result_pixels(image, frame, square, marks, digit):
    """Check each result mark in the actual readback before it can count as motion."""
    def rect(panel, name):
        return canvas(image, frame, panel, name)

    return Marks(
        bar_pixels(image, frame, "probs_bars", rect("draw_pad", "probs_bars"), marks.probabilities),
        map_pixels(image, frame, "conv1_mosaic", rect("conv_layers", "conv1_mosaic"),
                   pooled(marks.conv1, 26), 16, 2, 13),
        map_pixels(image, frame, "conv2_mosaic", rect("conv_layers", "conv2_mosaic"),
                   pooled(marks.conv2, 24), 16, 4, 12),
        map_pixels(image, frame, "pool1_mosaic", rect("pool_inspector", "pool1_mosaic"),
                   marks.pool, 8, 8, 12),
        map_pixels(image, frame, "zoom_channel", rect("pool_inspector", "zoom_channel"),
                   marks.zoom, 1, 1, 26),
        bar_pixels(image, frame, "fc2_logits", rect("dense_layers", "fc2_logits"), marks.logits),
        evidence_pixels(image, frame, square, marks.evidence, digit),
    )


def check_display(image, frame, request, read, verified, pad):
    """Check the current readback even when the same result appeared earlier."""
    if not request:
        if frame["displayed"] or "probs_bars" in frame["panels"]["draw_pad"]["canvases"]:
            raise ProofError(f"frame {frame['frame']}: prediction without a displayed request")
        check_ink_pixels(image, frame, pad["raw"])
        return
    identity, step = shown_result(frame)
    if (identity, step) != (request["id"], request["step"]):
        raise ProofError(f"frame {frame['frame']}: the displayed result differs from the request")
    marks, digit = shown_values(frame, request, read)
    if verified.setdefault(identity, (request, marks, digit)) != (request, marks, digit):
        raise ProofError(f"frame {frame['frame']}: displayed data changed for the same result")
    check_ink_pixels(image, frame, pad["raw"], None if pad["cursor_live"] else digit)
    return marks, result_pixels(image, frame, request["square"], marks, digit)
