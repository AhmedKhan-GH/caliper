#pragma once

#include <string_view>

namespace caliper_ui {

// Built-in Luau type declarations for the Caliper UI piece host surface.
inline constexpr std::string_view kUiPieceDefinitions = R"luau(
export type UiContext = {
    width: number,
    height: number,
    dt: number,
    frame: number,
    step: number?,
    viewer_only: boolean,
}

export type SeriesData = {
    x: { number },
    y: { number },
}

export type PlotOpts = {
    width: number?,
    height: number?,
    x_label: string?,
    y_label: string?,
}

declare ui: {
    text: (text: string) -> (),
    text_muted: (text: string) -> (),
    text_mono: (text: string) -> (),
    button: (label: string, width: number?, height: number?) -> boolean,
    slider: (label: string, value: number, min: number, max: number) -> (number, boolean),
    checkbox: (label: string, value: boolean) -> (boolean, boolean),
}

declare plot: {
    begin: (title: string, opts: PlotOpts?) -> boolean,
    line: ((label: string, ys: { number }) -> ()) & ((label: string, xs: { number }, ys: { number }) -> ()),
    finish: () -> (),
}

declare state: {
    get: (id: string) -> any,
    set: (id: string, value: number | boolean | string | { number }) -> (),
}

declare params: {
    get: (name: string) -> number?,
}

declare sources: {
    series: (slot: string) -> SeriesData?,
}
)luau";

}  // namespace caliper_ui
