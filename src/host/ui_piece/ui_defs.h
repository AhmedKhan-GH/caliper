#pragma once

#include <string_view>

namespace caliper_ui {

// Built-in Luau type declarations for the Caliper UI piece v1 host surface.
inline constexpr std::string_view kUiPieceDefinitions = R"luau(
export type UiContext = {
    width: number,
    height: number,
    dt: number,
    frame: number,
    step: number?,
    viewer_only: boolean,
    can_evaluate: boolean,
    run_state: string?,
    run: string?,
    props: { [string]: any }?,
}

export type SeriesData = {
    x: { number },
    y: { number },
}

export type TensorData = {
    shape: { number },
    dtype: string,
    values: { number },
    truncated: boolean?,
    generation: number?,
    steps: { number }?,
}

export type TableData = {
    columns: { string },
    rows: { { any } },
    total_rows: number,
    truncated: boolean?,
}

export type ResourceData = {
    step: number,
    count: number,
    stride: number,
    width: number,
    height: number,
    fields: { string },
    values: { any },
    truncated: boolean?,
}

export type PickKey = number | string
export type PickKeyList = { number } | { string } | { PickKey }

export type ColumnRef = string | number

export type PickData = {
    key: PickKey?,
    keys: { PickKey }?,
    panel: string?,
    version: number,
    entity: string?,
    space: string?,
    index: number?,
    row_id: number?,
    row: number?,
    column: number?,
    x: number?,
    y: number?,
    z: number?,
    value: number?,
    step: number?,
    annotation: string?,
    program: string?,
    item: number?,
    fields: { [string]: number }?,
}

export type PickTarget = number | string | {
    read clear: boolean?,
    read key: PickKey?,
    read keys: PickKeyList?,
    read entity: string?,
    read space: string?,
    read index: number?,
    read row_id: number?,
    read row: number?,
    read column: number?,
    read x: number?,
    read y: number?,
    read z: number?,
    read value: number?,
    read step: number?,
    read annotation: string?,
    read fields: { [string]: number }?,
}

export type SliderOpts = {
    logarithmic: boolean?,
    format: string?,
}

export type InputTextOpts = {
    hint: string?,
    max_length: number?,
    enter_only: boolean?,
}

export type TableOpts = {
    borders: boolean?,
    row_bg: boolean?,
    resizable: boolean?,
    scroll_y: boolean?,
    fixed_fit: boolean?,
    booktabs: boolean?,
    width: number?,
    height: number?,
    row_height: number?,
}

export type TableHeaderSwatch = {
    col: number,
    color: number,
    right: boolean?,
}

export type TableSourceRowsOpts = {
    numeric: { boolean }?,
    row_height: number?,
}

export type AreaOpts = {
    order: number?,
    bg: number?,
    border: boolean?,
    padding: number?,
    scroll: boolean?,
    interactive: boolean?,
}

export type PlotOpts = {
    width: number?,
    height: number?,
    x_label: string?,
    y_label: string?,
    x_min: number?,
    x_max: number?,
    y_min: number?,
    y_max: number?,
    x_log: boolean?,
    y_log: boolean?,
    legend: boolean?,
    panel_style: boolean?,
    no_inputs: boolean?,
    auto_fit_x: boolean?,
    auto_fit_y: boolean?,
    log_ticks_x: boolean?,
    log_ticks_y: boolean?,
    log_x_min: number?,
    log_x_max: number?,
    log_y_min: number?,
    log_y_max: number?,
}

export type PlotScatterSourceOpts = {
    x: ColumnRef?,
    y: ColumnRef?,
    color_col: ColumnRef?,
    size_col: ColumnRef?,
    color: number?,
    size: number?,
}

export type MarkKey = number | string

export type PlotScatter3DOpts = PlotScatterSourceOpts & {
    z: ColumnRef?,
    width: number?,
    height: number?,
    x_label: string?,
    y_label: string?,
    z_label: string?,
    fit: boolean?,
}

export type PlotSpec = {
    read color: number?,
    read line_weight: number?,
    read fill_color: number?,
    read fill_alpha: number?,
    read marker: string?,
    read marker_size: number?,
    read bar_size: number?,
    read horizontal: boolean?,
    read key: PickKey?,
    read keys: PickKeyList?,
    read key_space: string?,
    read source: string?,
    read x: ColumnRef?,
    read y: ColumnRef?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type CanvasRect = {
    x: number,
    y: number,
    w: number,
    h: number,
}

export type MouseButtons = {
    left: boolean,
    right: boolean,
    middle: boolean,
}

export type ModKeys = {
    ctrl: boolean,
    shift: boolean,
    alt: boolean,
    super: boolean,
}

export type CoordSpace = "pixels" | "plot" | "world"

export type FillOpts = {
    read rule: string?,
    read id: string?,
    read hit_padding: number?,
    read space: CoordSpace?,
    read z: number?,
    read screen_space: boolean?,
    read key: PickKey?,
    read key_space: string?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type StrokeOpts = {
    read join: string?,
    read cap: string?,
    read miter_limit: number?,
    read screen_space: boolean?,
    read id: string?,
    read hit_padding: number?,
    read space: CoordSpace?,
    read z: number?,
    read key: PickKey?,
    read key_space: string?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type CanvasTextOpts = {
    read mono: boolean?,
    read size: number?,
    read align_x: number?,
    read align_y: number?,
    read id: string?,
    read space: CoordSpace?,
    read z: number?,
    read key: PickKey?,
    read key_space: string?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type CanvasMarkOpts = {
    read key: PickKey?,
    read key_space: string?,
    read id: string?,
    read hit_padding: number?,
    read space: CoordSpace?,
    read z: number?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type DragOpts = {
    button: ("left" | "right")?,
    space: CoordSpace?,
    z: number?,
    axis: ("x" | "y")?,
    path: { { number } }?,
    min_x: number?,
    max_x: number?,
    min_y: number?,
    max_y: number?,
    snap_x: number?,
    snap_y: number?,
    snap_values: { number }?,
    radius: number?,
}

export type DragState = {
    active: boolean,
    started: boolean,
    changed: boolean,
    released: boolean,
    cancelled: boolean,
    hovered: boolean,
    dx: number,
    dy: number,
    t: number?,
}

export type GestureMark = {
    key: MarkKey,
    x: number,
    y: number,
    z: number?,
    key_space: string?,
}

export type BrushOpts = {
    space: CoordSpace?,
    z: number?,
    key_space: string?,
    draw: boolean?,
    clear_on_click: boolean?,
    marks: { GestureMark }?,
}

export type LassoOpts = {
    space: CoordSpace?,
    z: number?,
    key_space: string?,
    draw: boolean?,
    clear_on_click: boolean?,
    marks: { GestureMark }?,
}

export type RegionBounds = {
    x0: number,
    y0: number,
    x1: number,
    y1: number,
}

export type RegionGestureState = {
    active: boolean,
    started: boolean,
    changed: boolean,
    released: boolean,
    cancelled: boolean,
    cleared: boolean,
    has_selection: boolean,
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    plot_bounds: RegionBounds?,
    points: { { number } }?,
}

export type CanvasLocalPointer = {
    hovered: boolean,
    active: boolean,
    x: number,
    y: number,
    dx: number,
    dy: number,
    origin_x: number,
    origin_y: number,
    drag_x: number,
    drag_y: number,
    down: boolean,
    pressed: boolean,
    dragging: boolean,
    released: boolean,
    clicked: boolean,
    double_clicked: boolean,
}

export type CanvasInput = {
    hovered: boolean,
    active: boolean,
    x: number,
    y: number,
    dx: number,
    dy: number,
    origin_x: number,
    origin_y: number,
    drag_x: number,
    drag_y: number,
    wheel: number,
    wheel_x: number,
    down: boolean,
    pressed: boolean,
    dragging: boolean,
    clicked: boolean,
    double_clicked: boolean,
    released: boolean,
    buttons_down: MouseButtons,
    buttons_pressed: MouseButtons,
    buttons_clicked: MouseButtons,
    buttons_double_clicked: MouseButtons,
    buttons_released: MouseButtons,
    mods: ModKeys,
    hit: string?,
}

export type ImageInput = {
    hovered: boolean,
    active: boolean,
    x: number,
    y: number,
    dx: number,
    dy: number,
    drag_x: number,
    drag_y: number,
    wheel: number,
    wheel_x: number,
    down: boolean,
    clicked: boolean,
    double_clicked: boolean,
    released: boolean,
    buttons_down: MouseButtons,
    buttons_clicked: MouseButtons,
    buttons_double_clicked: MouseButtons,
    buttons_released: MouseButtons,
    mods: ModKeys,
    tex_x: number?,
    tex_y: number?,
    index: number?,
    space: string?,
    pick: PickData?,
    hover_pick: PickData?,
}

export type ImageOpts = {
    read width: number?,
    read height: number?,
    read colormap: string?,
    read min: number?,
    read max: number?,
    read border: boolean?,
    read selectable: boolean?,
    read space: CoordSpace?,
    read z: number?,
    read key: PickKey?,
    read key_space: string?,
    read auto_highlight: boolean?,
}

export type HeatmapOpts = {
    read colormap: string?,
    read scale_min: number?,
    read scale_max: number?,
    read min: number?,
    read max: number?,
    read label_format: string?,
    read x_min: number?,
    read x_max: number?,
    read y_min: number?,
    read y_max: number?,
    read col_major: boolean?,
    read selectable: boolean?,
    read key_space: string?,
    read auto_highlight: boolean?,
}

export type PlotDragOpts = {
    color: number?,
    thickness: number?,
    size: number?,
    no_fit: boolean?,
    no_inputs: boolean?,
    delayed: boolean?,
}

export type PlotLimits = {
    x_min: number,
    x_max: number,
    y_min: number,
    y_max: number,
}

export type CursorInfo = {
    step: number,
    first: number,
    latest: number,
    live: boolean,
    playing: boolean,
    speed: number,
    has_history: boolean,
    steps: { number },
}

export type CursorSetOpts = {
    step: number?,
    live: boolean?,
    playing: boolean?,
    speed: number?,
}

export type AnimCurve = "smooth" | "out_cubic" | "linear"

export type AnimOpts = {
    duration: number?,
    curve: AnimCurve?,
    from: number?,
    epsilon: number?,
}

export type SceneOpts = {
    key_space: string?,
    camera: string?,
    interactive: boolean?,
    y_down: boolean?,
    center_x: number?,
    center_y: number?,
    half_height: number?,
    lock_view: boolean?,
    target: { number }?,
    distance: number?,
    azimuth: number?,
    elevation: number?,
    up: string?,
    axes: boolean?,
    labels: boolean?,
    scale_bar: boolean?,
    program: string?,
    panel: string?,
    live_scene: string?,
    delegate: boolean?,
}

export type ScenePointsOpts = {
    read xs: { number }?,
    read ys: { number }?,
    read zs: { number }?,
    read colors: { number }?,
    read color: number?,
    read radii: { number }?,
    read size: number?,
    read source: string?,
    read x: ColumnRef?,
    read y: ColumnRef?,
    read z: ColumnRef?,
    read color_col: ColumnRef?,
    read size_col: ColumnRef?,
    read colormap: string?,
    read vmin: number?,
    read vmax: number?,
    read key: PickKey?,
    read keys: PickKeyList?,
    read key_space: string?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type SceneLinesOpts = {
    read xs: { number }?,
    read ys: { number }?,
    read zs: { number }?,
    read colors: { number }?,
    read color: number?,
    read width: number?,
    read strip: boolean?,
    read source: string?,
    read x: ColumnRef?,
    read y: ColumnRef?,
    read z: ColumnRef?,
    read color_col: ColumnRef?,
    read colormap: string?,
    read vmin: number?,
    read vmax: number?,
    read key: PickKey?,
    read keys: PickKeyList?,
    read key_space: string?,
    read auto_highlight: boolean?,
    read selectable: boolean?,
}

export type SceneInput = {
    hovered: boolean,
    active: boolean,
    x: number,
    y: number,
    dx: number,
    dy: number,
    drag_x: number,
    drag_y: number,
    wheel: number,
    wheel_x: number,
    down: boolean,
    clicked: boolean,
    double_clicked: boolean,
    released: boolean,
    buttons_down: MouseButtons,
    buttons_clicked: MouseButtons,
    buttons_double_clicked: MouseButtons,
    buttons_released: MouseButtons,
    mods: ModKeys,
    pick: PickData?,
    hover_pick: PickData?,
}

declare ui: {
    row: (fn: () -> ()) -> (),
    same_line: (offset: number?, spacing: number?) -> (),
    column: (fn: () -> ()) -> (),
    group: (fn: () -> ()) -> (),
    field_row: ((label: string, fn: () -> ()) -> ())
        & ((label: string, value_text: string?, fn: () -> ()) -> ()),
    separator: () -> (),
    spacing: () -> (),
    dummy: (w: number, h: number) -> (),
    indent: (w: number, fn: () -> ()) -> (),
    disabled: (disabled: boolean, fn: () -> ()) -> (),
    set_cursor_pos: (x: number, y: number) -> (),
    cursor_pos: () -> (number, number),
    set_next_width: (w: number) -> (),
    text_width: (text: string, mono: boolean?) -> number,
    frame_height: () -> number,
    text_line_height: () -> number,
    item_hovered: (allow_disabled: boolean?) -> boolean,
    item_deactivated_after_edit: () -> boolean,
    scroll: (id: string, w: number, h: number, fn: () -> ()) -> (),
    area: ((id: string, x: number, y: number, w: number, h: number, fn: () -> ()) -> ())
        & ((id: string, x: number, y: number, w: number, h: number, opts: AreaOpts?, fn: () -> ()) -> ()),
    begin_table: (id: string, cols: number, flags: TableOpts?) -> boolean,
    table_setup_column: (label: string, width: number?) -> (),
    table_headers_row: (swatches: { TableHeaderSwatch }?) -> (),
    table_source_rows: (source: string, opts: TableSourceRowsOpts?) -> (),
    table_next_row: () -> (),
    table_next_column: () -> boolean,
    end_table: () -> (),
    tabs: (id: string, items: { string }, current: number?) -> (number, boolean),
    begin_tab_bar: (id: string) -> boolean,
    begin_tab_item: (label: string) -> boolean,
    end_tab_item: () -> (),
    end_tab_bar: () -> (),
    collapsing_header: (label: string, default_open: boolean?) -> boolean,
    avail_size: () -> (number, number),

    text: (text: string) -> (),
    text_muted: (text: string) -> (),
    text_mono: (text: string) -> (),
    button: (label: string, width: number?, height: number?) -> boolean,
    small_button: (label: string) -> boolean,
    checkbox: (label: string, value: boolean) -> (boolean, boolean),
    toggle: (label: string, value: boolean) -> (boolean, boolean),
    slider: (label: string, value: number, min: number, max: number, opts: SliderOpts?) -> (number, boolean),
    slider_int: (label: string, value: number, min: number, max: number, opts: SliderOpts?) -> (number, boolean),
    range: (label: string, lo: number, hi: number, min: number, max: number, opts: SliderOpts?) -> (number, number, boolean),
    input_text: (label: string, value: string, opts: InputTextOpts?) -> (string, boolean),
    combo: (label: string, current: number, items: { string }) -> (number, boolean),
    segmented: (label: string, current: number, items: { string }) -> (number, boolean),
    selectable: (label: string, selected: boolean) -> boolean,
    progress_bar: (fraction: number, label: string?) -> (),
    scan_progress: (() -> ()) & ((completed: number, total: number) -> ()),
    tooltip: (text: string) -> (),
    image: ((id: string, source: string | TensorData, opts: ImageOpts?) -> ImageInput)
        & ((id: string, values: { number }, width: number, height: number, opts: ImageOpts?) -> ImageInput),
}

declare plot: {
    begin: (title: string, opts: PlotOpts?) -> boolean,
    line: ((label: string, ys: string | { number }, style: PlotSpec?) -> ())
        & ((label: string, xs: { number }, ys: { number }, style: PlotSpec?) -> ()),
    scatter: ((label: string, xs: { number }, ys: { number }, style: PlotSpec?) -> ())
        & ((label: string, source: string, opts: (PlotScatterSourceOpts | PlotSpec)?) -> ())
        & ((label: string, opts: PlotSpec) -> ()),
    scatter3d: (label: string, source: string, opts: PlotScatter3DOpts?) -> (),
    bars: ((label: string, values: { number }, style: PlotSpec?) -> ())
        & ((label: string, xs: { number }, ys: { number }, style: PlotSpec?) -> ())
        & ((label: string, source: string, style: PlotSpec?) -> ())
        & ((label: string, opts: PlotSpec) -> ()),
    shaded: ((label: string, xs: { number }, y1: { number }, style: PlotSpec?) -> ())
        & ((label: string, xs: { number }, y1: { number }, y2: { number } | number, style: PlotSpec?) -> ()),
    vline: (label: string, xs: { number } | number, style: PlotSpec?) -> (),
    hline: (label: string, ys: { number } | number, style: PlotSpec?) -> (),
    heatmap: ((label: string, source: string | TensorData, opts: HeatmapOpts?) -> ())
        & ((label: string, values: { number }, rows: number, cols: number, opts: HeatmapOpts?) -> ()),
    hovered: () -> boolean,
    mouse_pos: () -> (number, number),
    clicked: (button: (string | number)?) -> (boolean, number, number),
    double_clicked: (button: (string | number)?) -> (boolean, number, number),
    drag_line_x: (id: number | string, x: number, opts: PlotDragOpts?) -> (number, boolean),
    drag_line_y: (id: number | string, y: number, opts: PlotDragOpts?) -> (number, boolean),
    drag_point: (id: number | string, x: number, y: number, opts: PlotDragOpts?) -> (number, number, boolean),
    drag_rect: (id: number | string, x1: number, y1: number, x2: number, y2: number, opts: PlotDragOpts?) -> (number, number, number, number, boolean),
    plot_to_pixels: (x: number, y: number) -> (number, number),
    pixels_to_plot: (px: number, py: number) -> (number, number),
    limits: () -> PlotLimits,
    draw_line: (x1: number, y1: number, x2: number, y2: number, color: number, thickness: number?) -> (),
    draw_rect: (x: number, y: number, w: number, h: number, color: number, thickness: number?) -> (),
    draw_rect_filled: (x: number, y: number, w: number, h: number, color: number) -> (),
    draw_circle: (cx: number, cy: number, r: number, color: number, thickness: number?) -> (),
    draw_circle_filled: (cx: number, cy: number, r: number, color: number) -> (),
    draw_text: (x: number, y: number, text: string, color: number, mono: boolean?) -> (),
    finish: () -> (),
}

declare canvas: {
    begin: (id: string, w: number, h: number) -> CanvasInput,
    finish: () -> string?,
    hit: () -> string?,
    reserve: (id: string, w: number, h: number) -> (CanvasRect, CanvasInput),
    input: () -> CanvasInput,
    local_pointer: () -> CanvasLocalPointer,
    drag: (id: string, x: number, y: number, opts: DragOpts?) -> (number, number, DragState),
    brush: (id: string, opts: BrushOpts?) -> ({ MarkKey }, RegionGestureState),
    lasso: (id: string, opts: LassoOpts?) -> ({ MarkKey }, RegionGestureState),
    mark: ((key: MarkKey, x: number, y: number, opts: CanvasMarkOpts?) -> ())
        & ((x: number, y: number, w: number, h: number, opts: CanvasMarkOpts) -> boolean),
    set_space: (space: CoordSpace) -> (),
    get_space: () -> CoordSpace,
    with_space: (space: CoordSpace, fn: () -> ()) -> (),

    push_transform: () -> (),
    pop_transform: () -> (),
    reset_transform: () -> (),
    translate: (dx: number, dy: number) -> (),
    rotate: (radians: number) -> (),
    scale: (sx: number, sy: number?) -> (),
    to_local: (sx: number, sy: number) -> (number, number),
    to_screen: (lx: number, ly: number) -> (number, number),

    begin_path: () -> (),
    move_to: (x: number, y: number, z: number?) -> (),
    line_to: (x: number, y: number, z: number?) -> (),
    quad_to: (cx: number, cy: number, x: number, y: number, cz: number?, z: number?) -> (),
    cubic_to: (c1x: number, c1y: number, c2x: number, c2y: number, x: number, y: number, c1z: number?, c2z: number?, z: number?) -> (),
    arc: (cx: number, cy: number, r: number, a0: number, a1: number, ccw: boolean?, z: number?) -> (),
    close_path: () -> (),
    fill: (color: number, opts: FillOpts?) -> (),
    stroke: (color: number, thickness: number?, opts: StrokeOpts?) -> (),

    polygon: (points: { { number } } | { number }, color: number, opts: FillOpts?) -> (),
    polyline: (points: { { number } } | { number }, color: number, closed: boolean?, thickness: number?, opts: StrokeOpts?) -> (),
    line: (x1: number, y1: number, x2: number, y2: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    bezier_cubic: (x0: number, y0: number, c1x: number, c1y: number, c2x: number, c2y: number, x3: number, y3: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    bezier_quad: (x0: number, y0: number, cx: number, cy: number, x2: number, y2: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    rect: (x: number, y: number, w: number, h: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    rect_filled: (x: number, y: number, w: number, h: number, color: number, opts: FillOpts?) -> (),
    rounded_rect: (x: number, y: number, w: number, h: number, r: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    rounded_rect_filled: (x: number, y: number, w: number, h: number, r: number, color: number, opts: FillOpts?) -> (),
    circle: (cx: number, cy: number, r: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    circle_filled: (cx: number, cy: number, r: number, color: number, opts: FillOpts?) -> (),
    ellipse: (cx: number, cy: number, rx: number, ry: number, color: number, thickness: number?, opts: StrokeOpts?) -> (),
    ellipse_filled: (cx: number, cy: number, rx: number, ry: number, color: number, opts: FillOpts?) -> (),
    text: (x: number, y: number, text: string, color: number, mono_or_opts: (boolean | CanvasTextOpts)?) -> (),
    text_size: (text: string, mono_or_opts: (boolean | CanvasTextOpts)?) -> (number, number),
    image: ((x: number, y: number, w: number, h: number, source: string | TensorData, opts: ImageOpts?) -> ())
        & ((x: number, y: number, w: number, h: number, values: { number }, img_w: number, img_h: number, opts: ImageOpts?) -> ()),
}

declare scene: {
    begin: (id: string, w: number, h: number, opts: SceneOpts?) -> boolean,
    points: (id: string, opts: ScenePointsOpts) -> (),
    lines: (id: string, opts: SceneLinesOpts) -> (),
    rect: () -> CanvasRect,
    input: () -> SceneInput,
    world_to_pixels: (x: number, y: number, z: number?) -> (number, number),
    pixels_to_world: (px: number, py: number, z: number?) -> (number, number, number),
    draw_line: (x1: number, y1: number, x2: number, y2: number, color: number, thickness: number?) -> (),
    draw_rect: (x: number, y: number, w: number, h: number, color: number, thickness: number?) -> (),
    draw_rect_filled: (x: number, y: number, w: number, h: number, color: number) -> (),
    draw_circle: (cx: number, cy: number, r: number, color: number, thickness: number?) -> (),
    draw_circle_filled: (cx: number, cy: number, r: number, color: number) -> (),
    draw_text: (x: number, y: number, text: string, color: number, mono: boolean?) -> (),
    finish: () -> SceneInput,
}

declare theme: {
    ground: number,
    deep: number,
    plate: number,
    plate_hover: number,
    rule: number,
    rule_faint: number,
    text: number,
    secondary: number,
    faint: number,
    accent: number,
    focus: number,
    line: number,
    flat_point: number,
    warning: number,
    status_error: number,
    error_text: number,
    status_run: number,
    status_wait: number,
    ui_size: number,
    small_size: number,
    mono_size: number,
    text_scale: number,
    row_height: number,
    pad: number,
    gap: number,
    space_1: number,
    space_2: number,
    space_3: number,
    rule_width: number,
    series_color: (index: number) -> number,
    colormap: (name: string, t: number) -> number,
    rgba: (r: number, g: number, b: number, a: number?) -> number,
    with_alpha: (color: number, alpha: number) -> number,
}

declare state: {
    get: (id: string) -> any,
    set: (
        id: string,
        value: number | boolean | string | { number } | { string } | { boolean } | { number | string } | { number | string | boolean }
    ) -> (),
}

declare params: {
    get: (name: string) -> number?,
}

declare sources: {
    series: (slot: string) -> SeriesData?,
    series_bounds: (slot: string, x_log: boolean?, y_log: boolean?) -> { count: number, x_min: number?, x_max: number?, y_min: number?, y_max: number? }?,
    series_nearest: (slot: string, x: number) -> (number?, number?),
    tensor: (slot: string) -> TensorData?,
    tensor_step: (slot: string) -> number?,
    tensor_generation: ((slot: string) -> number?)?,
    evaluation_id: (slot: string) -> (string?, string?),
    table: (slot: string) -> TableData?,
    resource: (name: string) -> ResourceData?,
}

declare picks: {
    count: (space: string?) -> (number, number),
    mask: (space: string?) -> (buffer?, number),
    is_selected: (key: PickKey, space: string?) -> boolean,
    selection: (space_or_panel: string?) -> PickData?,
    hovered: (space_or_panel: string?) -> PickData?,
    select: (target: PickTarget?) -> (),
    hover: (target: PickTarget?) -> (),
    version: (space: string?) -> number,
}

declare cursor: {
    get: () -> CursorInfo,
    set: (target: number | CursorSetOpts) -> (),
    step: (delta: number) -> (),
    follow: () -> (),
}

declare anim: {
    value: (id: string, target: number, opts: AnimOpts?) -> number,
    vec2: (id: string, tx: number, ty: number, opts: AnimOpts?) -> (number, number),
    settled: (id: string?) -> boolean,
}

declare cmd: {
    run: (name: string, args: { [string]: any }?, parent_evaluation: string?) -> string?,
}

export type AxisOpts = {
    read max_ticks: number?,
    read label: string?,
    read tick_len: number?,
    read color: number?,
    read text_color: number?,
    read show_line: boolean?,
    read empty: boolean?,
    read truncated: boolean?,
    read side: string?,
    read max_label_width: number?,
}

export type AxisDefaults = {
    read max_ticks: number,
    read min_ticks: number,
    read max_ticks_cap: number,
}

export type AxisModule = {
    read DEFAULTS: AxisDefaults,
    read ticks: (lo: number, hi: number, max_ticks: number?) -> { number },
    read format_tick: (v: number) -> string,
    read draw_x: (x: number, y: number, w: number, lo: number, hi: number, opts: AxisOpts?) -> (),
    read draw_y: (x: number, y: number, h: number, lo: number, hi: number, opts: AxisOpts?) -> (),
}

export type ColorbarOpts = {
    read orientation: string?,
    read steps: number?,
    read max_ticks: number?,
    read label: string?,
    read empty: boolean?,
    read has_nan: boolean?,
    read truncated: boolean?,
    read show_labels: boolean?,
}

export type ColorbarDefaults = {
    read steps: number,
    read max_ticks: number,
    read default_colormap: string,
}

export type ColorbarModule = {
    read DEFAULTS: ColorbarDefaults,
    read draw: (x: number, y: number, w: number, h: number, cmap: string, lo: number, hi: number, opts: ColorbarOpts?) -> (),
}

export type LegendItem = {
    read key: string?,
    read label: string,
    read color: number?,
    read value: string?,
    read active: boolean?,
    read muted: boolean?,
}

export type LegendOpts = {
    read orientation: string?,
    read max_items: number?,
    read max_height: number?,
    read active_key: string?,
    read empty_text: string?,
    read swatch_size: number?,
    read on_click_only: boolean?,
}

export type LegendDefaults = {
    read max_items: number,
    read swatch_size: number,
    read empty_text: string,
}

export type LegendModule = {
    read DEFAULTS: LegendDefaults,
    read draw: (x: number, y: number, w: number, items: { read [number]: LegendItem }?, opts: LegendOpts?) -> string?,
}

export type ClassBarsOpts = {
    read orientation: ("horizontal" | "vertical")?,
    read labels: { read [number]: string }?,
    read true_class: number?,
    read pred_class: number?,
    read index_base: number?,
    read retained: boolean?,
    read max_bars: number?,
    read min_bar_width: number?,
    read is_logits: boolean?,
    read title: string?,
    read empty_text: string?,
    read truncated: boolean?,
    read show_values: boolean?,
}

export type ClassBarsDefaults = {
    read max_bars: number,
    read empty_text: string,
}

export type ClassBarsModule = {
    read DEFAULTS: ClassBarsDefaults,
    read draw: (x: number, y: number, w: number, h: number, probs_or_logits: (TensorData | { read [number]: number })?, opts: ClassBarsOpts?) -> number?,
}

export type TensorViewOpts = {
    read width: number?,
    read height: number?,
    read colormap: string?,
    read min: number?,
    read max: number?,
    read colorbar: boolean?,
    read show_caption: boolean?,
    read title: string?,
    read border: boolean?,
    read truncated: boolean?,
    read max_cells: number?,
}

export type TensorViewState = {
    read hovered: boolean,
    read clicked: boolean,
    read row: number?,
    read col: number?,
    read value: number?,
    read is_nan_cell: boolean,
    read min: number?,
    read max: number?,
    read width: number,
    read height: number,
    read nan_count: number,
    read empty: boolean,
    read constant: boolean,
    read truncated: boolean,
}

export type TensorViewDefaults = {
    read colormap: string,
    read max_side: number,
    read max_cells: number,
}

export type TensorViewModule = {
    read DEFAULTS: TensorViewDefaults,
    read draw: (id: string, x: number, y: number, w: number, h: number, tensor_or_values: (TensorData | { read [number]: number })?, opts: TensorViewOpts?) -> TensorViewState,
}

export type StateTypedModule = {
    read number: (id: string, fallback: number, min: number?, max: number?) -> number,
    read int: (id: string, fallback: number, min: number?, max: number?) -> number,
    read bool: (id: string, fallback: boolean) -> boolean,
    read str: (id: string, fallback: string, max_len: number?) -> string,
    read numbers: (id: string, fallback: { read [number]: number }, max_len: number?) -> { number },
}

declare axis: AxisModule
declare colorbar: ColorbarModule
declare legend: LegendModule
declare class_bars: ClassBarsModule
declare tensor_view: TensorViewModule
declare state_typed: StateTypedModule
)luau";

}  // namespace caliper_ui
