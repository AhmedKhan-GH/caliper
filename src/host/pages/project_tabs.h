#pragma once

#include <imgui_internal.h>
#include <caliper_builder/source_gate.h>

#include <map>
#include <string>
#include <vector>

namespace caliper_host {

class InstrumentLoader;

void draw_project_loading(const ImRect& area, const caliper::SourceGate& gate);

// The loader already sorts instruments by name. Keep that order for the digit shortcuts.
class ProjectTabs {
public:
    void refresh(const InstrumentLoader& loader);
    std::string draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items);

private:
    struct Tab {
        std::string id, name, refusal;
        bool available;
        bool demo;
    };
    std::vector<Tab> tabs_;
    std::string last_current_;
    bool sync_selection_ = true;
};

}  // namespace caliper_host
