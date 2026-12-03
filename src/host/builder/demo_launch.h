#pragma once

#include "demo_workspace.h"
#include "builder/runs_panel.h"
#include <caliper_builder/blueprint/blueprint.h>
#include <set>

namespace caliper_host {

// Validates workspace pieces, chooses unused run ids, and updates the
// instruments' run bindings. capture holds the live compute programs of
// every instrument that shares a run, for capture before a view opens.
bool prepare_demo_launch(BuiltInDemo& demo, const std::string& workspace,
                         caliper_builder::blueprint::Blueprint* capture, std::string* error);

// The same review card for built-in and installed demos. True when a card
// was queued or this run already exists in the current runner session.
bool review_demo_run(const BuiltInDemo& demo, const std::string& instrument,
                     RunsPanel& panel, caliper_builder::ModelRunner& runner,
                     const std::function<void(const std::string&)>& restore = {});

// Starts only forks whose schedule appeared in an approved parent card.
// Each schedule gets one attempt. Returns an error for Activity, if any.
std::string advance_demo_forks(const BuiltInDemo& demo, caliper_builder::ModelRunner& runner,
                               std::set<std::string>& attempted);

}  // namespace caliper_host
