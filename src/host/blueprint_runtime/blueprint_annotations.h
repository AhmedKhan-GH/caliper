#pragma once
// Annotations, legends and bound texts in the blueprint runtime
// (design/instrument-interface.md, Annotations and Markers, Legends and
// Scale Bars, Bound Text).
//
// draw_plot_annotations() draws a 2-D panel's thresholds, bands, markers and
// labels in data units inside its ImPlot plot; draw_panel_overlays() draws
// what lies over a whole panel after it: its legend and the placed labels
// (label_layout.h). A scene panel's thresholds and bands go to its
// BlueprintScene as overlay batches (blueprint_entities.h). Defined in
// blueprint_annotations.cpp.
#include "blueprint_runtime/blueprint_live_host.h"

#include <nlohmann/json.hpp>

#include <map>
#include <string>
#include <vector>

namespace caliper_host {

// Inside the current ImPlot plot of a 2-D panel, between BeginPlot and
// EndPlot.
void draw_plot_annotations(const caliper_builder::blueprint::Panel& panel, const BlueprintLiveHost& host);

// Over the panel's content rectangle, after the panel draws.
void draw_panel_overlays(const caliper_builder::blueprint::Panel& panel, const ImRect& content, const BlueprintLook& look,
                         const BlueprintLiveHost& host);

// The annotations of a scene panel that can draw now, in blueprint order: a mark
// whose point, item or value has no value yet (a selection before the first
// pick) is left out. The runtime maps them through the scene's data box
// (apply_annotation_marks() in blueprint_prepare.h).
std::vector<SceneAnnotationMark> scene_annotation_marks(const caliper_builder::blueprint::Panel& panel,
                                                        const BlueprintLiveHost& host);

// The value that a reference reads now: the session's value, else its
// default, else null.
nlohmann::json blueprint_reference_value(const caliper_builder::blueprint::Reference& ref, const BlueprintLiveHost& host);
// The value of each field of a bound text, by name.
std::map<std::string, nlohmann::json> blueprint_bound_text_values(const caliper_builder::blueprint::BoundText& text,
                                                             const BlueprintLiveHost& host);
// A bound text formatted with the values of its fields and the `extra`
// values (such as a text panel's `value`); empty when the format does not
// parse.
std::string blueprint_bound_text_string(const caliper_builder::blueprint::BoundText& text, const BlueprintLiveHost& host,
                                   const std::map<std::string, nlohmann::json>& extra = {});

}  // namespace caliper_host
