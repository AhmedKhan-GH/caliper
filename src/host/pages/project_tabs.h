#pragma once

#include <imgui_internal.h>

#include <map>
#include <string>
#include <vector>

namespace caliper_host {

class InstrumentLoader;
struct BuiltInDemo;

class ProjectTabs {
public:
    void refresh(const InstrumentLoader& loader, const BuiltInDemo* demo);
    std::string shortcut(const std::string& current) const;
    std::string draw(const std::string& current, bool busy, std::map<std::string, ImRect>& items);

private:
    struct Tab {
        std::string id, name, refusal;
        bool available;
        bool demo;
    };
    std::vector<Tab> tabs_;
    std::string last_current_;
    bool order_changed_ = false;
    bool sync_selection_ = true;
};

}  // namespace caliper_host
