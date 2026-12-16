#include <doctest/doctest.h>

#include "caliper_codes.gen.h"
#include "test_clock.h"
#include "test_tooltip_output.h"
#include "ui_piece/ui_imgui.h"
#include "ui_piece/ui_imgui_internal.h"
#include "ui_piece/ui_piece_input.h"
#include "ui_piece/ui_piece_render_owner.h"
#include "ui_piece/ui_piece_replay.h"
#include "ui_piece/ui_snapshot_filter.h"

#include <imgui_internal.h>
#include <implot.h>
#include <implot3d.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct PanelSurface {
    std::vector<ImGuiPlatformImeData> ime_requests;

    explicit PanelSurface(bool renderer_has_textures = true) {
        ImGui::CreateContext();
        ImPlot::CreateContext();
        ImPlot3D::CreateContext();
        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        io.DisplaySize = {520, 320};
        io.DeltaTime = 1.0f / 60.0f;
        if (renderer_has_textures) {
            io.BackendFlags |= ImGuiBackendFlags_RendererHasTextures | ImGuiBackendFlags_RendererHasVtxOffset;
        } else {
            unsigned char* pixels = nullptr;
            int width = 0, height = 0;
            io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
            io.Fonts->SetTexID(static_cast<ImTextureID>(1));
        }
        ImGuiPlatformIO& platform = ImGui::GetPlatformIO();
        platform.Platform_ImeUserData = this;
        platform.Platform_SetImeDataFn = [](ImGuiContext* context, ImGuiViewport*, ImGuiPlatformImeData* data) {
            auto* surface = static_cast<PanelSurface*>(context->PlatformIO.Platform_ImeUserData);
            surface->ime_requests.push_back(*data);
        };
    }

    ~PanelSurface() {
        ImPlot3D::DestroyContext();
        ImPlot::DestroyContext();
        ImGui::DestroyContext();
    }

    void begin(ImVec2 pointer, bool down) {
        ImGuiIO& io = ImGui::GetIO();
        io.AddMousePosEvent(pointer.x, pointer.y);
        io.AddMouseButtonEvent(ImGuiMouseButton_Left, down);
        ImGui::NewFrame();
        ImGui::SetNextWindowPos({0, 0});
        ImGui::SetNextWindowSize(io.DisplaySize);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, {0, 0});
        ImGui::Begin("##piece_test_surface", nullptr,
            ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoSavedSettings | ImGuiWindowFlags_NoMove);
    }

    void end(bool upload = true) {
        ImGui::End();
        ImGui::PopStyleVar();
        ImGui::Render();
        if (!upload) return;
        for (auto* texture : ImGui::GetPlatformIO().Textures) {
            if (texture->Status == ImTextureStatus_WantCreate ||
                texture->Status == ImTextureStatus_WantUpdates) {
                texture->SetTexID(reinterpret_cast<ImTextureID>(texture));
                texture->SetStatus(ImTextureStatus_OK);
            } else if (texture->Status == ImTextureStatus_WantDestroy) {
                texture->SetTexID(ImTextureID_Invalid);
                texture->SetStatus(ImTextureStatus_Destroyed);
            }
        }
    }
};

bool wrote(const caliper_ui::UiPanelDrawOutput& out, std::string_view id) {
    for (const auto& write : out.state_writes)
        if (write.id == id) return true;
    return false;
}

bool drew_color(ImU32 color) {
    for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists)
        for (const auto& vertex : list->VtxBuffer)
            if (vertex.col == color) return true;
    return false;
}

ImRect popup_clip() {
    ImRect clip;
    ImGuiViewport* viewport = ImGui::GetMainViewport();
    for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists) {
        if (!list->_OwnerName || std::string_view(list->_OwnerName).find("##Combo_") == std::string_view::npos)
            continue;
        for (const auto& command : list->CmdBuffer) {
            if (command.ElemCount == 0) continue;
            ImRect region(command.ClipRect);
            if (region.Min.x == viewport->Pos.x && region.Min.y == viewport->Pos.y &&
                region.GetWidth() == viewport->Size.x && region.GetHeight() == viewport->Size.y)
                continue;
            if (region.GetHeight() > clip.GetHeight()) clip = region;
        }
    }
    return clip;
}

} // namespace

TEST_CASE("ui_piece: popup replay takes input above a neighboring piece") {
    PanelSurface surface;
    caliper_ui::UiPanelHost opener, sibling;
    opener.set_piece("popup", "popup", R"luau(
return { draw = function(_ctx: UiContext)
    local mode, changed = ui.combo("Mode", 1, {"One", "Two", "Three", "Four", "Five", "Six",
        "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen"})
    if changed then state.set("mode", mode) end
    if state.get("scan") then ui.scan_progress(1, 2) end
end }
)luau");
    sibling.set_piece("sibling", "sibling", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    if ui.button("Mode", w, h) then state.set("clicked", true) end
end }
)luau");
    REQUIRE_MESSAGE(opener.diagnostic().ok(), opener.diagnostic().message);
    REQUIRE_MESSAGE(sibling.diagnostic().ok(), sibling.diagnostic().message);

    constexpr float boundary = 66;
    caliper_ui::UiFrameInput input;
    float host_scroll = 0.0f;
    float popup_scroll = 0.0f;
    bool scanning = false;
    auto draw = [&](ImVec2 pointer, bool down, bool with_scroll = false, bool hold_clipped = false) {
        surface.begin(pointer, down);
        ++input.frame;
        auto opener_input = input;
        if (scanning)
            opener_input.states["scan"] = true;
        if (hold_clipped) {
            opener_input.bound_sources = {{"slot", "input", caliper::SourceState::pending, {}}};
            ImGui::PushClipRect({0, boundary}, ImGui::GetIO().DisplaySize, true);
        }
        auto first = opener.draw({12, 12}, {260, boundary}, opener_input, {});
        if (hold_clipped)
            ImGui::PopClipRect();
        auto second = sibling.draw({12, boundary}, {300, 280}, input, {});
        if (with_scroll) {
            ImGui::SetCursorScreenPos({12, boundary});
            ImGui::SetNextWindowContentSize({0, 500});
            ImGui::BeginChild("Scrollable host", {288, 214});
            host_scroll = ImGui::GetScrollY();
            ImGui::EndChild();
            caliper_ui::UiPieceContextScope current;
            current.select(opener);
            for (const auto* window : ImGui::GetCurrentContext()->Windows)
                if (window->Active && (window->Flags & ImGuiWindowFlags_Popup))
                    popup_scroll = window->Scroll.y;
        }
        surface.end();
        REQUIRE_MESSAGE(first.error.ok(), first.error.message);
        REQUIRE_MESSAGE(second.error.ok(), second.error.message);
        return std::array{first, second};
    };

    const auto initial = draw({3, 3}, false);
    REQUIRE(initial[0].widgets.size() == 1);
    const auto& combo = initial[0].widgets.front().rect;
    const ImVec2 at_combo(combo[0] + combo[2] * 0.25f, combo[1] + combo[3] * 0.5f);
    draw(at_combo, false);
    draw(at_combo, true);
    draw(at_combo, false);
    // Dear ImGui measures a new combo popup for one frame before it paints it.
    draw(at_combo, false);
    const ImRect clip = popup_clip();
    REQUIRE(clip.Max.y > boundary);
    CHECK(clip.Max.y <= ImGui::GetMainViewport()->Size.y);
    const ImVec2 at_option(clip.GetCenter().x, clip.GetCenter().y);
    REQUIRE(at_option.y > boundary);
    draw(at_option, false);
    SUBCASE("click selects above the neighboring piece") {
        const auto pressed = draw(at_option, true);
        const auto released = draw(at_option, false);
        CHECK((wrote(pressed[0], "mode") || wrote(released[0], "mode")));
        CHECK_FALSE(wrote(pressed[1], "clicked"));
        CHECK_FALSE(wrote(released[1], "clicked"));
    }
    SUBCASE("wheel scrolls the popup above a scrollable host") {
        draw(at_option, false, true);
        draw(at_option, false, true);
        CHECK(host_scroll == 0.0f);
        CHECK(popup_scroll == 0.0f);
        ImGui::GetIO().AddMouseWheelEvent(0, -1);
        draw(at_option, false, true);
        CHECK(host_scroll == 0.0f);
        CHECK(popup_scroll > 0.0f);
    }
    SUBCASE("a passive middle press keeps the popup open") {
        auto& destination = *ImGui::GetCurrentContext();
        using Input = caliper_ui::UiPieceInput;
        const auto* owner = Input::popup_owner(destination);
        REQUIRE(owner != nullptr);
        const ImVec2 outside(430, 180);
        REQUIRE_FALSE(clip.Contains(outside));
        draw(outside, false);
        destination.IO.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
        draw(outside, false);
        CHECK(destination.IO.MouseClicked[ImGuiMouseButton_Middle]);
        CHECK(popup_clip().Contains(at_option));
        CHECK(Input::popup_owner(destination) == owner);

        destination.IO.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
        draw(outside, false);
        CHECK(destination.IO.MouseReleased[ImGuiMouseButton_Middle]);
        CHECK(popup_clip().Contains(at_option));
        CHECK(Input::popup_owner(destination) == owner);

        destination.IO.AddMouseButtonEvent(ImGuiMouseButton_Right, true);
        draw(outside, false);
        CHECK(destination.IO.MouseClicked[ImGuiMouseButton_Right]);
        CHECK(popup_clip().GetHeight() <= 0.0f);
        CHECK(Input::popup_owner(destination) == nullptr);
    }
    SUBCASE("a held popup gives up input when its replay anchor is clipped") {
        const auto held = draw(at_option, false, false, true);
        CHECK(held[0].loading);
        CHECK_FALSE(held[0].kept_last_good_frame);
        CHECK(popup_clip().GetHeight() <= 0.0f);

        const auto pressed = draw(at_option, true, false, true);
        const auto released = draw(at_option, false, false, true);
        CHECK_FALSE(wrote(pressed[0], "mode"));
        CHECK_FALSE(wrote(released[0], "mode"));
        CHECK(wrote(released[1], "clicked"));
    }
    SUBCASE("a scan retires an outside-dismissed popup while the body stays held") {
        REQUIRE_FALSE(initial[1].widgets.empty());
        const auto& rect = initial[1].widgets.front().rect;
        const ImRect sibling_button({rect[0], rect[1]}, {rect[0] + rect[2], rect[1] + rect[3]});
        const ImVec2 outside((clip.Max.x + sibling_button.Max.x) / 2.0f, at_option.y);
        REQUIRE(sibling_button.Contains(outside));
        REQUIRE_FALSE(clip.Contains(outside));
        REQUIRE(sibling_button.Contains(at_option));

        auto& destination = *ImGui::GetCurrentContext();
        using Input = caliper_ui::UiPieceInput;
        const auto* popup_owner = Input::popup_owner(destination);
        REQUIRE(popup_owner != nullptr);
        const auto check_scan = [](const caliper_ui::UiPanelDrawOutput& out) {
            REQUIRE(out.loading);
            REQUIRE(out.kept_last_good_frame);
            CHECK(out.held_mark);
        };

        scanning = true;
        check_scan(draw(outside, false)[0]);
        REQUIRE(popup_clip().Contains(at_option));
        REQUIRE(Input::popup_owner(destination) == popup_owner);

        const auto dismissed = draw(outside, true);
        check_scan(dismissed[0]);
        CHECK(popup_clip().GetHeight() <= 0.0f);
        CHECK(Input::popup_owner(destination) == nullptr);
        CHECK(Input::pointer_owner(destination) == popup_owner);
        CHECK_FALSE(wrote(dismissed[1], "clicked"));

        const auto released = draw(outside, false);
        check_scan(released[0]);
        CHECK(Input::pointer_owner(destination) == popup_owner);
        CHECK_FALSE(wrote(released[1], "clicked"));

        check_scan(draw(at_option, false)[0]);
        const auto next_press = draw(at_option, true);
        check_scan(next_press[0]);
        CHECK_FALSE(wrote(next_press[1], "clicked"));
        const auto next_release = draw(at_option, false);
        check_scan(next_release[0]);
        CHECK(wrote(next_release[1], "clicked"));
        CHECK(popup_clip().GetHeight() <= 0.0f);
    }
}

TEST_CASE("ui_piece: a held source dismisses a popup and retires input") {
    PanelSurface surface;
    auto& destination = *ImGui::GetCurrentContext();
    destination.IO.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    caliper_ui::UiPanelHost host;
    host.set_piece("source_hold", "source_hold", R"luau(
return { draw = function(_ctx: UiContext)
    ui.combo("Mode", 1, {"One", "Two", "Three"})
    if ui.button("Action", 120, 36) then state.set("clicked", true) end
    canvas.begin("mark", 60, 40)
    canvas.rect_filled(0, 0, 50, 30, 0xFF228844)
    canvas.finish()
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiFrameInput input;
    ImVec2 pointer{3, 3};
    const auto draw = [&](bool down = false) {
        surface.begin(pointer, down);
        ++input.frame;
        const auto frame = host.draw({12, 12}, {300, 230}, input, {});
        surface.end();
        REQUIRE_MESSAGE(frame.error.ok(), frame.error.message);
        return frame;
    };

    const auto initial = draw();
    const auto widget_point = [&](std::string_view label, float width_fraction) {
        const auto widget = std::find_if(initial.widgets.begin(), initial.widgets.end(),
            [&](const auto& item) { return item.label == label; });
        REQUIRE(widget != initial.widgets.end());
        const auto& rect = widget->rect;
        return ImVec2{rect[0] + rect[2] * width_fraction, rect[1] + rect[3] / 2};
    };
    const ImVec2 at_action = widget_point("Action", 0.5f);
    pointer = widget_point("Mode", 0.25f);
    draw();
    draw(true);
    draw();
    const auto visible = draw();
    REQUIRE(visible.source_gate.total == 0);
    const ImRect popup = popup_clip();
    REQUIRE(popup.GetWidth() > 0.0f);
    REQUIRE(popup.GetHeight() > 0.0f);

    ImGuiContext* piece = nullptr;
    {
        const caliper_ui::UiPieceContextScope current(host);
        piece = ImGui::GetCurrentContext();
    }
    REQUIRE(piece->OpenPopupStack.Size == 1);
    auto* const restore_window = piece->OpenPopupStack.back().RestoreNavWindow;
    const int private_frame = piece->FrameCount;
    using Input = caliper_ui::UiPieceInput;
    const auto* popup_owner = Input::popup_owner(destination);
    REQUIRE(popup_owner != nullptr);

    input.bound_sources = {{"source", "slot", caliper::SourceState::pending, 1}};
    const auto check_held = [&](const caliper_ui::UiPanelDrawOutput& frame) {
        REQUIRE(frame.loading);
        REQUIRE(frame.kept_last_good_frame);
        CHECK_FALSE(frame.source_gate.complete());
        CHECK(frame.frames == visible.frames);
        CHECK(piece->FrameCount == private_frame);
        CHECK(frame.state_writes.empty());
        CHECK(drew_color(0xFF228844u));
    };
    pointer = popup.GetCenter();
    check_held(draw());
    REQUIRE(popup_clip().Contains(pointer));
    REQUIRE(Input::popup_owner(destination) == popup_owner);
    REQUIRE(Input::popup_owns_pointer(destination));

    SUBCASE("an outside press closes the source popup") {
        pointer = {430, 180};
        REQUIRE_FALSE(popup.Contains(pointer));
        check_held(draw(true));
        CHECK(Input::pointer_owner(destination) == popup_owner);
        CHECK(popup_clip().GetHeight() <= 0.0f);
        CHECK(Input::popup_owner(destination) == nullptr);
        check_held(draw());
        CHECK(Input::pointer_owner(destination) == popup_owner);
    }
    SUBCASE("Escape closes the source popup") {
        REQUIRE(restore_window != nullptr);
        REQUIRE(piece->NavWindow == piece->OpenPopupStack.back().Window);
        destination.IO.AddKeyEvent(ImGuiKey_Escape, true);
        check_held(draw());
        CHECK(piece->NavWindow == restore_window);
        CHECK(popup_clip().GetHeight() <= 0.0f);
        CHECK(Input::popup_owner(destination) == nullptr);
        destination.IO.AddKeyEvent(ImGuiKey_Escape, false);
        check_held(draw());
    }
    CHECK(piece->OpenPopupStack.empty());

    pointer = at_action;
    check_held(draw());
    CHECK_FALSE(Input::popup_owns_pointer(destination));
    check_held(draw(true));
    destination.IO.AddKeyEvent(ImGuiKey_A, true);
    check_held(draw());
    destination.IO.AddKeyEvent(ImGuiKey_A, false);
    check_held(draw());
    input.bound_sources.front().state = caliper::SourceState::ready;
    const auto resumed = draw();
    REQUIRE_FALSE(resumed.loading);
    CHECK(resumed.frames == visible.frames + 1);
    CHECK(resumed.state_writes.empty());
    CHECK(piece->InputEventsQueue.empty());
    CHECK(std::none_of(piece->InputEventsTrail.begin(), piece->InputEventsTrail.end(),
        [](const ImGuiInputEvent& event) {
            return event.Type == ImGuiInputEventType_MouseButton || event.Type == ImGuiInputEventType_Key;
        }));
    CHECK_FALSE(wrote(draw(true), "clicked"));
    CHECK(wrote(draw(), "clicked"));
}

TEST_CASE("ui_piece: a passive middle press preserves text and the next left click") {
    PanelSurface surface;
    caliper_ui::UiPanelHost editor, passive;
    editor.set_piece("middle editor", "middle editor", R"luau(
return { draw = function(_ctx: UiContext)
    local name, changed = ui.input_text("Name", "")
    if changed then state.set("name", name) end
    if ui.button("Action", 120, 36) then state.set("clicked", true) end
    if state.get("show_slider") then
        ui.slider("Gain", 0.5, 0.0, 1.0)
        ui.tooltip("Adjust gain")
    end
end }
)luau");
    passive.set_piece("middle passive", "middle passive", R"luau(
return { draw = function(_ctx: UiContext) ui.text("Passive content") end }
)luau");
    REQUIRE_MESSAGE(editor.diagnostic().ok(), editor.diagnostic().message);
    REQUIRE_MESSAGE(passive.diagnostic().ok(), passive.diagnostic().message);

    caliper_ui::UiFrameInput input;
    const auto draw = [&](ImVec2 pointer, bool down = false) {
        surface.begin(pointer, down);
        ++input.frame;
        const auto shown = editor.draw({12, 12}, {260, 190}, input, {});
        const auto other = passive.draw({280, 12}, {510, 190}, input, {});
        surface.end();
        REQUIRE_MESSAGE(shown.error.ok(), shown.error.message);
        REQUIRE_MESSAGE(other.error.ok(), other.error.message);
        return shown;
    };
    const auto initial = draw({3, 3});
    REQUIRE(initial.widgets.size() == 2);
    const auto center = [](const auto& widget) {
        const auto& r = widget.rect;
        return ImVec2(r[0] + r[2] / 2.0f, r[1] + r[3] / 2.0f);
    };
    const auto field = center(initial.widgets[0]);
    const auto button = center(initial.widgets[1]);
    const ImVec2 passive_point(350, 120);
    draw(field);
    draw(field, true);
    draw(field);

    auto& io = ImGui::GetIO();
    io.AddInputCharacter(0x00e9);
    const auto before = draw(field);
    REQUIRE(before.state_writes.size() == 1);
    CHECK(before.state_writes.front().value == u8"\u00e9");
    draw(passive_point);
    io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
    draw(passive_point);
    CHECK(io.MouseClicked[ImGuiMouseButton_Middle]);
    CHECK(io.WantTextInput);
    {
        const caliper_ui::UiPieceContextScope scope(passive);
        CHECK(ImGui::GetIO().MouseDown[ImGuiMouseButton_Middle]);
        CHECK(ImGui::GetCurrentContext()->ActiveId == 0);
    }
    io.AddInputCharacter(0x00f6);
    const auto after = draw(passive_point);
    REQUIRE(after.state_writes.size() == 1);
    CHECK(after.state_writes.front().id == "name");
    CHECK(after.state_writes.front().value == u8"\u00e9\u00f6");

    draw(button);
    const auto press = draw(button, true);
    CHECK_FALSE(wrote(press, "clicked"));
    {
        const caliper_ui::UiPieceContextScope scope(editor);
        CHECK(ImGui::GetIO().MouseDown[ImGuiMouseButton_Left]);
        CHECK_FALSE(ImGui::GetIO().MouseDown[ImGuiMouseButton_Middle]);
    }
    CHECK(wrote(draw(button), "clicked"));
    io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
    CHECK_FALSE(wrote(draw(button), "clicked"));
    {
        const caliper_ui::UiPieceContextScope scope(passive);
        CHECK(ImGui::GetIO().MouseReleased[ImGuiMouseButton_Middle]);
    }

    SUBCASE("a sibling slider shows its tooltip during a passive hold") {
        const auto tooltip_paints = [] {
            const auto& lists = ImGui::GetDrawData()->CmdLists;
            return std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints);
        };
        input.states["show_slider"] = true;
        const auto with_slider = draw(passive_point);
        REQUIRE(with_slider.widgets.size() == 3);
        const ImVec2 slider = center(with_slider.widgets.back());

        // Dear ImGui measures a new tooltip for one frame before it paints it.
        draw(slider);
        draw(slider);
        REQUIRE(tooltip_paints());

        draw(passive_point);
        REQUIRE_FALSE(tooltip_paints());
        io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
        draw(passive_point);
        REQUIRE(io.MouseClicked[ImGuiMouseButton_Middle]);
        draw(slider);
        draw(slider);
        REQUIRE(io.MouseDown[ImGuiMouseButton_Middle]);
        CHECK(tooltip_paints());
    }
}

TEST_CASE("ui_piece: a body wheel event selects one scrolling window") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("scroll", "scroll", R"luau(
return { draw = function(_ctx: UiContext)
    if state.get("hover_probe") then
        ui.slider("Gain", 0.5, 0.0, 1.0)
        ui.tooltip("Adjust gain")
    end
    local count = if state.get("scrollable") then 24 else 1
    for i = 1, count do ui.text("Line " .. tostring(i)) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    enum class PassivePress { none, inside_host, outside };
    const auto verify = [&](bool private_scrollable, bool hold_neighbor = false,
                            PassivePress passive = PassivePress::none) {
        caliper_ui::UiPanelHost neighbor;
        if (hold_neighbor) {
            neighbor.set_piece("wheel neighbor", "wheel neighbor", R"luau(
return { draw = function(_ctx: UiContext)
    if ui.button("Hold", 120, 36) then state.set("clicked", true) end
end }
)luau");
            REQUIRE_MESSAGE(neighbor.diagnostic().ok(), neighbor.diagnostic().message);
        }
        input.states["scrollable"] = private_scrollable;
        input.states["hover_probe"] = passive != PassivePress::none;
        ImVec2 pointer{140, 100};
        ImVec2 slider;
        bool down = false;
        bool neighbor_clicked = false;
        bool host_claimed_wheel = false;
        bool over_host_window = false;
        bool outside_all_windows = false;
        const auto draw = [&] {
            surface.begin(pointer, down);
            const auto& destination = *ImGui::GetCurrentContext();
            over_host_window = destination.HoveredWindow == ImGui::GetCurrentWindow();
            outside_all_windows = destination.HoveredWindow == nullptr;
            host_claimed_wheel = destination.IO.MouseWheel == 0.0f &&
                std::any_of(destination.InputEventsTrail.begin(), destination.InputEventsTrail.end(),
                    [](const ImGuiInputEvent& event) { return event.Type == ImGuiInputEventType_MouseWheel; });
            ImGui::SetCursorScreenPos({8, 8});
            ImGui::SetNextWindowContentSize({0, 500});
            ImGui::BeginChild("Scrollable host", {330, 235});
            const float host_scroll = ImGui::GetScrollY();
            ++input.frame;
            const auto out = host.draw({12, 12}, {310, 190}, input, {});
            if (passive != PassivePress::none) {
                REQUIRE_FALSE(out.widgets.empty());
                REQUIRE(out.widgets.front().kind == "slider");
                const auto& rect = out.widgets.front().rect;
                slider = {rect[0] + rect[2] / 2.0f, rect[1] + rect[3] / 2.0f};
            }
            float piece_scroll = 0.0f;
            float piece_scroll_max = 0.0f;
            {
                caliper_ui::UiPieceContextScope piece(host);
                for (const auto* window : ImGui::GetCurrentContext()->Windows) {
                    if (window->Active && std::string_view(window->Name).find("##ui_piece_body") != std::string_view::npos) {
                        piece_scroll = window->Scroll.y;
                        piece_scroll_max = window->ScrollMax.y;
                    }
                }
            }
            ImGui::EndChild();
            if (hold_neighbor) {
                caliper_ui::UiFrameInput neighbor_input;
                neighbor_input.frame = input.frame;
                const auto right = neighbor.draw({350, 12}, {505, 190}, neighbor_input, {});
                REQUIRE_MESSAGE(right.error.ok(), right.error.message);
                neighbor_clicked = wrote(right, "clicked");
            }
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return std::array{host_scroll, piece_scroll, piece_scroll_max};
        };
        draw();
        const auto initial = draw();
        CHECK(initial[0] == 0.0f);
        CHECK(initial[1] == 0.0f);
        CHECK((initial[2] > 0.0f) == private_scrollable);
        if (passive != PassivePress::none) {
            const auto tooltip_paints = [] {
                const auto& lists = ImGui::GetDrawData()->CmdLists;
                return std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints);
            };
            auto& io = ImGui::GetIO();
            const bool inside = passive == PassivePress::inside_host;
            const ImVec2 at_slider = slider;
            pointer = at_slider;
            draw();
            draw();
            REQUIRE(tooltip_paints());

            pointer = {inside ? 405.0f : io.DisplaySize.x + 1.0f, 100.0f};
            draw();
            REQUIRE(over_host_window == inside);
            REQUIRE(outside_all_windows == !inside);
            REQUIRE_FALSE(tooltip_paints());
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, true);
            draw();
            REQUIRE(io.MouseClicked[ImGuiMouseButton_Middle]);
            pointer = at_slider;
            draw();
            draw();
            REQUIRE(io.MouseDown[ImGuiMouseButton_Middle]);
            CHECK(tooltip_paints() == inside);

            io.AddMouseWheelEvent(0, -1);
            const auto scrolled = draw();
            CHECK(host_claimed_wheel == inside);
            CHECK(scrolled[0] == 0.0f);
            CHECK((scrolled[1] > 0.0f) == inside);
            io.AddMouseButtonEvent(ImGuiMouseButton_Middle, false);
            draw();
            return;
        }
        using Input = caliper_ui::UiPieceInput;
        auto& destination = *ImGui::GetCurrentContext();
        const Input* owner = nullptr;
        if (hold_neighbor) {
            pointer = {405, 38};
            draw();
            down = true;
            draw();
            owner = Input::pointer_owner(destination);
            REQUIRE(owner != nullptr);
            {
                const caliper_ui::UiPieceContextScope scope(neighbor);
                REQUIRE_NE(ImGui::GetCurrentContext()->ActiveId, 0);
            }
            pointer = {140, 100};
            draw();
            REQUIRE(Input::pointer_owner(destination) == owner);
            REQUIRE(destination.WheelingWindow == nullptr);
            {
                const caliper_ui::UiPieceContextScope scope(host);
                REQUIRE(ImGui::GetCurrentContext()->WheelingWindow == nullptr);
            }
        }
        ImGui::GetIO().AddMouseWheelEvent(0, -1);
        const auto scrolled = draw();
        CAPTURE(scrolled[0]);
        CAPTURE(scrolled[1]);
        CHECK((scrolled[0] > 0.0f) == !private_scrollable);
        CHECK((scrolled[1] > 0.0f) == private_scrollable);
        if (hold_neighbor) {
            CHECK(host_claimed_wheel);
            CHECK(Input::pointer_owner(destination) == owner);
            CHECK_FALSE(neighbor_clicked);
            {
                const caliper_ui::UiPieceContextScope scope(host);
                CHECK_FALSE(ImGui::IsMousePosValid());
                CHECK(ImGui::GetCurrentContext()->InputEventsQueue.empty());
            }
            down = false;
            draw();
            CHECK(Input::pointer_owner(destination) == owner);
            CHECK_FALSE(neighbor_clicked);
        }
    };
    SUBCASE("scrollable private body") { verify(true); }
    SUBCASE("host fallback") { verify(false); }
    SUBCASE("a neighboring ordinary button keeps its release while the hovered body scrolls") { verify(true, true); }
    SUBCASE("a passive press in blank host space keeps piece hover and wheel") {
        verify(true, false, PassivePress::inside_host);
    }
    SUBCASE("a press outside all windows blocks piece hover and wheel") {
        verify(true, false, PassivePress::outside);
    }
}

TEST_CASE("ui_piece: the wheel lock follows motion across the panel boundary") {
    PanelSurface surface;
    caliper_ui::UiPanelHost piece;
    piece.set_piece("scroll edge", "scroll edge", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    ui.scroll("WheelScroll", w, h, function()
        for i = 1, 36 do ui.text("Line " .. tostring(i)) end
    end)
end }
)luau");
    REQUIRE_MESSAGE(piece.diagnostic().ok(), piece.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.flush_padding = true;
    const ImVec2 inside{210, 100};
    const ImVec2 near_chrome{206, 100};
    const ImVec2 far_chrome{100, 100};
    const float drag_threshold = ImGui::GetIO().MouseDragThreshold;
    bool check_hold = false;
    REQUIRE(inside.x - near_chrome.x <= drag_threshold);
    REQUIRE(inside.x - far_chrome.x > drag_threshold);

    const auto draw = [&](ImVec2 pointer) {
        surface.begin(pointer, false);
        ImGui::SetCursorScreenPos({8, 8});
        ImGui::SetNextWindowContentSize({0, 700});
        ImGui::BeginChild("Host scroll", {200, 250});
        const float host_scroll = ImGui::GetScrollY();
        ImGui::EndChild();
        ++input.frame;
        const auto out = piece.draw({208, 8}, {470, 258}, input, {});
        float piece_scroll = 0;
        {
            const caliper_ui::UiPieceContextScope scope(piece);
            for (const auto* window : ImGui::GetCurrentContext()->Windows)
                if (window->Active && std::string_view(window->Name).find("WheelScroll") != std::string_view::npos)
                    piece_scroll = window->Scroll.y;
        }
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        if (check_hold) {
            CHECK(out.loading);
            CHECK(out.kept_last_good_frame);
        }
        return std::array{host_scroll, piece_scroll};
    };
    const auto wheel = [&](ImVec2 pointer) {
        ImGui::GetIO().AddMouseWheelEvent(0, -1);
        return draw(pointer);
    };

    draw(inside);
    const auto initial = draw(inside);
    CHECK(initial[0] == 0);
    CHECK(initial[1] == 0);
    const auto locked = wheel(inside);
    REQUIRE(locked[1] > 0);
    CHECK(locked[0] == 0);

    draw(near_chrome);
    CHECK(caliper_ui::UiPieceInput::pointer_owner(*ImGui::GetCurrentContext()) == nullptr);
    const auto crossed = wheel(near_chrome);
    CHECK(crossed[0] == 0);
    CHECK(crossed[1] > locked[1]);

    const auto begin_hold = [&] {
        float remaining = 0.0f;
        {
            const caliper_ui::UiPieceContextScope scope(piece);
            remaining = ImGui::GetCurrentContext()->WheelingWindowReleaseTimer;
        }
        REQUIRE(remaining > 0.0f);
        check_hold = true;
        input.bound_sources = {{"slot", "input", caliper::SourceState::pending, 1}};
        return remaining;
    };
    SUBCASE("motion beyond the original drag threshold") {
        draw(far_chrome);
        const auto unlocked = wheel(far_chrome);
        CHECK(unlocked[0] > 0);
        CHECK(unlocked[1] == crossed[1]);
    }
    SUBCASE("original wheel duration elapses while the frame is held") {
        const float remaining = begin_hold();
        const int frames = static_cast<int>(std::ceil(remaining / ImGui::GetIO().DeltaTime));
        for (int i = 0; i < frames; ++i)
            draw(near_chrome);
        const auto unlocked = wheel(near_chrome);
        CHECK(unlocked[0] > 0);
        CHECK(unlocked[1] == crossed[1]);
    }
    SUBCASE("motion ends the held wheel lock before its original duration") {
        const double expires = ImGui::GetTime() + begin_hold();
        draw(far_chrome);
        draw(near_chrome);
        REQUIRE(ImGui::GetTime() + ImGui::GetIO().DeltaTime < expires);
        const auto unlocked = wheel(near_chrome);
        CHECK(unlocked[0] > 0);
        CHECK(unlocked[1] == crossed[1]);
    }
}

TEST_CASE("ui_piece: empty and failed private frames preserve neighboring output") {
    PanelSurface surface;
    auto* const host_imgui = ImGui::GetCurrentContext();
    auto* const host_plot = ImPlot::GetCurrentContext();
    auto* const host_plot3d = ImPlot3D::GetCurrentContext();
    caliper_ui::UiPanelHost first, second;
    const std::string first_source = R"luau(
return { draw = function(ctx: UiContext)
    if ctx.frame == 2 then return end
    ui.area("part", 0, 0, 1, 1, function()
        canvas.begin("ink", 90, 90)
        canvas.rect_filled(0, 0, 60, 60, 0xFF228844)
        if ctx.frame == 3 then error("private draw failed") end
        canvas.finish()
    end)
end }
)luau";
    first.set_piece("first", "first", first_source);
    second.set_piece("second", "second", R"luau(
return { draw = function(_ctx: UiContext)
    canvas.begin("ink", 90, 90)
    canvas.rect_filled(0, 0, 60, 60, 0xFF4455AA)
    canvas.finish()
end }
)luau");
    REQUIRE_MESSAGE(first.diagnostic().ok(), first.diagnostic().message);
    REQUIRE_MESSAGE(second.diagnostic().ok(), second.diagnostic().message);

    caliper_ui::UiFrameInput input;
    for (input.frame = 1; input.frame <= 5; ++input.frame) {
        // Script errors latch. A replacement source can publish a new frame.
        if (input.frame == 5)
            first.set_piece("first", "first-replacement", first_source);
        surface.begin({3, 3}, false);
        const auto left = first.draw({12, 12}, {220, 220}, input, {});
        CHECK(ImGui::GetCurrentContext() == host_imgui);
        CHECK(ImPlot::GetCurrentContext() == host_plot);
        CHECK(ImPlot3D::GetCurrentContext() == host_plot3d);
        const auto right = second.draw({240, 12}, {480, 220}, input, {});
        surface.end();
        CHECK(right.error.ok());
        CHECK(left.error_card == (input.frame == 3 || input.frame == 4));
        CHECK(drew_color(0xFF228844u) == (input.frame == 1 || input.frame == 5));
        CHECK(drew_color(0xFF4455AAu));
    }
}

TEST_CASE("ui_piece: an empty private frame permits the same-frame guard retry") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("guard", "guard", R"luau(
return { draw = function(ctx: UiContext)
    if ctx.frame == 1 then return end
    local _big = buffer.create(65 * 1024 * 1024)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        const auto out = host.draw({12, 12}, {240, 220}, input, {});
        surface.end();
        return out;
    };
    const auto empty = draw();
    REQUIRE_MESSAGE(empty.error.ok(), empty.error.message);
    CHECK_FALSE(empty.loading);
    CHECK_FALSE(empty.partial_frame);
    const auto failed = draw();
    CHECK(failed.error.code == caliper_codes::kProgramUiOverMemory);
    CHECK(failed.retried_after_gc);
    CHECK_FALSE(failed.kept_last_good_frame);
    CHECK(failed.error_card);
}

static constexpr char kScrollSource[] = R"luau(
local function rows()
    for i = 1, 40 do ui.text("Line " .. tostring(i)) end
end
return { draw = function(_ctx: UiContext)
    if state.get("nested") then
        if state.get("overlap") then
            ui.area("behind", 0, 0, 0.5, 0.5, { interactive = false }, function() end)
        end
        ui.area("nested", 0.1, 0.1, 0.55, 0.65, { scroll = true }, function()
            if state.get("clipped") then
                canvas.reserve("clipped", 40, 40)
                canvas.rect_filled(-60, -60, 10, 10, 0xFF228844)
                canvas.finish()
            elseif not state.get("empty") then
                rows()
            end
        end)
        if state.get("paint") then
            canvas.reserve("paint", 220, 110)
            canvas.rect_filled(state.get("x") :: number, state.get("y") :: number, 2, 2, 0xFF228844)
            canvas.finish()
        end
        ui.dummy(1, 400)
    elseif not state.get("empty") then
        ui.button("Visible Content")
        rows()
    end
end }
)luau";

TEST_CASE("ui_piece: a scrollbar cannot retain an empty frame for a new bound source") {
    enum class Case { Outer, ParentList, ChildList, Clipped, Paint };
    Case example = Case::Outer;
    SUBCASE("the wheel scrolls the outer body") { example = Case::Outer; }
    SUBCASE("the wheel scrolls an area with its bar on the parent list") { example = Case::ParentList; }
    SUBCASE("an overlapping sibling keeps the wheel target's bar on the child list") { example = Case::ChildList; }
    SUBCASE("the canvas clip excludes the entire rectangle") { example = Case::Clipped; }
    SUBCASE("the parent paints inside the child track") { example = Case::Paint; }

    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("scroll source", "scroll source", kScrollSource);
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    const bool nested = example != Case::Outer;
    const bool wheel = example != Case::Clipped && example != Case::Paint;
    input.states["nested"] = nested;
    input.states["overlap"] = example == Case::ChildList;
    const auto draw = [&] {
        surface.begin({80, 60}, false);
        ++input.frame;
        const auto result = host.draw({12, 12}, {280, 162}, input, {});
        surface.end();
        REQUIRE_MESSAGE(result.error.ok(), result.error.message);
        return result;
    };

    draw();
    draw();
    if (wheel) ImGui::GetIO().AddMouseWheelEvent(0, -1);
    input.bound_sources = {{"slot", "input", caliper::SourceState::ready, 1}};
    const auto shown = draw();
    REQUIRE_FALSE(shown.partial_frame);
    REQUIRE(shown.shown_step == 1);
    REQUIRE_FALSE(shown.widgets.empty());

    const auto check_bar = [&] {
        const caliper_ui::UiPieceContextScope scope(host);
        ImGuiWindow* target = nullptr;
        for (auto* window : ImGui::GetCurrentContext()->Windows) {
            const std::string_view name(window->Name);
            if (window->Active && name.find(nested ? "##area_nested" : "##ui_piece_body") != name.npos)
                target = window;
        }
        REQUIRE(target);
        REQUIRE(target->ScrollbarY);
        auto* outer = nested ? target->ParentWindow : target;
        REQUIRE(outer->ScrollbarY);
        const ImRect track = ImGui::GetWindowScrollbarRect(target, ImGuiAxis_Y);
        const auto has_track = [&](const ImDrawList* list) {
            for (const auto& v : list->VtxBuffer)
                if (v.col == ImGui::GetColorU32(ImGuiCol_ScrollbarBg) && track.Contains(v.pos)) return true;
            return false;
        };
        REQUIRE(has_track(example == Case::ChildList ? target->DrawList : outer->DrawList));
        if (wheel) CHECK(target->Scroll.y > 0);
        return track;
    };
    const auto track = check_bar();
    input.states["empty"] = true;
    input.states["clipped"] = example == Case::Clipped;
    input.states["paint"] = example == Case::Paint;
    input.states["x"] = track.GetCenter().x - 1;
    input.states["y"] = track.GetCenter().y - 1;
    input.bound_sources.front().step = 2;
    const auto next = draw();
    const auto current = check_bar();
    if (!wheel) {
        const caliper_ui::UiPieceContextScope scope(host);
        bool found = false;
        for (const auto* list : ImGui::GetDrawData()->CmdLists) {
            for (const auto& cmd : list->CmdBuffer) {
                const ImRect clip(cmd.ClipRect);
                for (unsigned i = 0; i < cmd.ElemCount; ++i) {
                    const auto& v = list->VtxBuffer[cmd.VtxOffset + list->IdxBuffer[cmd.IdxOffset + i]];
                    if (v.col != 0xFF228844u) continue;
                    found = true;
                    REQUIRE(clip.GetWidth() > 0);
                    REQUIRE(clip.GetHeight() > 0);
                    if (example == Case::Paint) {
                        CHECK(clip.Contains(v.pos));
                        CHECK(current.Contains(v.pos));
                    } else {
                        CHECK(v.pos.x < clip.Min.x);
                        CHECK(v.pos.y < clip.Min.y);
                    }
                }
            }
        }
        REQUIRE(found);
    }
    if (example == Case::Paint) {
        CHECK_FALSE(next.partial_frame);
        CHECK(next.shown_step == 2);
        CHECK(drew_color(0xFF228844u));
    } else {
        CHECK(next.partial_frame);
        CHECK(next.source_gate.unavailable);
        CHECK(next.source_gate.missing == "View Frame Cache Unavailable");
        CHECK(next.shown_step != 2);
    }
}

TEST_CASE("ui_piece: overlay-only output cannot retain a new bound source") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("overlay source", "overlay source", R"luau(
return { draw = function(_ctx: UiContext)
    if state.get("bound") and not sources.tensor("image") then return end
    canvas.reserve("hover", 100, 60)
    canvas.finish()
    ui.tooltip("Hover surface")
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.flush_padding = true;
    const auto draw = [&](ImVec2 pointer) {
        surface.begin(pointer, false);
        ++input.frame;
        const auto output = host.draw({12, 12}, {280, 162}, input, {});
        surface.end();
        REQUIRE_MESSAGE(output.error.ok(), output.error.message);
        return output;
    };
    const auto check_overlay_only = [&] {
        const caliper_ui::UiPieceContextScope scope(host);
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        REQUIRE(std::any_of(lists.begin(), lists.end(), caliper_test::tooltip_paints));
        const auto& windows = ImGui::GetCurrentContext()->Windows;
        const auto body = std::find_if(windows.begin(), windows.end(), [](const ImGuiWindow* window) {
            return window->Active && std::string_view(window->Name).find("##ui_piece_body") != std::string_view::npos;
        });
        REQUIRE(body != windows.end());
        const auto& commands = (*body)->DrawList->CmdBuffer;
        REQUIRE(std::none_of(commands.begin(), commands.end(), [](const ImDrawCmd& command) {
            return command.ElemCount != 0 || command.UserCallback != nullptr;
        }));
    };

    draw({3, 3});
    const ImVec2 at_hover{50, 50};
    // ImGui measures the tooltip before it paints it.
    draw(at_hover);
    const auto immediate = draw(at_hover);
    REQUIRE_FALSE(immediate.loading);
    REQUIRE_FALSE(immediate.partial_frame);
    check_overlay_only();
    const auto& visible = ImGui::GetDrawData()->CmdLists;
    REQUIRE(std::any_of(visible.begin(), visible.end(), caliper_test::tooltip_paints));

    input.states["bound"] = true;
    input.source_revision = 1;
    input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
    input.tensors["image"] = {{1, 1}, "f64", {0.5}};
    const auto bound = draw(at_hover);
    check_overlay_only();
    CHECK(bound.partial_frame);
    CHECK(bound.source_gate.unavailable);
    CHECK(bound.source_gate.missing == "View Frame Cache Unavailable");
}

TEST_CASE("ui_piece: a same-frame guard retry drops the failed tooltip") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("retry", "retry", R"luau(
local attempts = 0
return { draw = function(ctx: UiContext)
    if ctx.frame == 4 then
        attempts += 1
        if attempts == 2 then
            canvas.begin("recovered", 100, 60)
            canvas.rect_filled(0, 0, 48, 48, 0xFF228844)
            canvas.finish()
            return
        end
    end
    ui.button("Target", 100, 40)
    ui.tooltip("Discard this tooltip")
    if ctx.frame == 4 then
        if plot.begin("Checkpoint", { width = 120, height = 80 }) then plot.finish() end
        local _big = buffer.create(65 * 1024 * 1024)
    end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    bool failed_attempt_painted_tooltip = false;
    input.plot_overlay_hook = [&] {
        const auto* tooltip = ImGui::FindWindowByName("##Tooltip_00");
        failed_attempt_painted_tooltip = tooltip && tooltip->Active && !tooltip->Hidden &&
            !tooltip->DrawList->IdxBuffer.empty();
    };
    const auto draw = [&](ImVec2 pointer) {
        surface.begin(pointer, false);
        ++input.frame;
        const auto out = host.draw({12, 12}, {310, 285}, input, {});
        surface.end();
        return out;
    };
    const auto initial = draw({3, 3});
    REQUIRE(initial.widgets.size() == 1);
    const auto& button = initial.widgets.front().rect;
    const ImVec2 at_button(button[0] + button[2] / 2, button[1] + button[3] / 2);
    draw(at_button);
    draw(at_button);
    host.reset_frames();

    const auto recovered = draw(at_button);
    CHECK(failed_attempt_painted_tooltip);
    CHECK(recovered.retried_after_gc);
    CHECK(recovered.recovered_after_gc);
    CHECK(drew_color(0xFF228844u));
    for (const auto* list : ImGui::GetDrawData()->CmdLists) {
        if (list->_OwnerName && std::string_view(list->_OwnerName) == "##Tooltip_00")
            CHECK(list->IdxBuffer.empty());
    }
}

TEST_CASE("ui_piece: a pending image frame rebuilds when its destination closes") {
    caliper_ui::UiPanelHost host;
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"input", "image", caliper::SourceState::ready, 1}};
    input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
    const auto draw = [&](PanelSurface& surface, bool upload) {
        surface.begin({3, 3}, false);
        ++input.frame;
        const auto out = host.draw({12, 12}, {310, 300}, input, {});
        surface.end(upload);
        return out;
    };
    {
        PanelSurface previous;
        host.set_piece("pending", "pending", R"luau(
return { draw = function(ctx: UiContext)
    local image = sources.tensor("image")
    if image then ui.image("Image", image, { width = 256, height = 256, min = 0, max = 1 }) end
    state.set("frame", ctx.frame)
end }
)luau");
        REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
        CHECK(draw(previous, false).loading);
    }
    PanelSurface current;
    CHECK(draw(current, true).loading);
    const auto rebuilt = draw(current, true);
    REQUIRE_MESSAGE(rebuilt.error.ok(), rebuilt.error.message);
    CHECK_FALSE(rebuilt.loading);
    REQUIRE(rebuilt.state_writes.size() == 1);
    CHECK(rebuilt.state_writes.front().value == 2);
}

TEST_CASE("ui_piece: separate 16-bit lists replay beyond the legacy retained body range") {
    if constexpr (sizeof(ImDrawIdx) != 2)
        return;
    PanelSurface destination(false);
    auto* destination_context = ImGui::GetCurrentContext();
    std::unique_ptr<ImGuiContext, decltype(&ImGui::DestroyContext)> source(
        ImGui::CreateContext(), ImGui::DestroyContext);
    ImGui::SetCurrentContext(source.get());
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.DisplaySize = {520, 320};
    unsigned char* pixels = nullptr;
    int width = 0, height = 0;
    io.Fonts->GetTexDataAsRGBA32(&pixels, &width, &height);
    io.Fonts->SetTexID(static_cast<ImTextureID>(1));

    ImGui::NewFrame();
    ImGui::SetNextWindowPos({0, 0});
    ImGui::SetNextWindowSize(io.DisplaySize);
    ImGui::Begin("Source", nullptr, ImGuiWindowFlags_NoDecoration);
    ImGui::BeginChild("Body", {410, 260});
    ImGuiWindow* body = ImGui::GetCurrentWindow();
    const ImVec2 origin = body->Pos;
    constexpr auto index_max = std::numeric_limits<ImDrawIdx>::max();
    constexpr int rects_per_list = index_max / 8 + 1;
    constexpr ImU32 color = 0xFF228844u;
    constexpr ImU32 second_color = 0xFF884422u;
    const auto draw_list = [=](const char* name, ImU32 fill) {
        ImGui::BeginChild(name, {180, 160});
        ImDrawList* list = ImGui::GetWindowDrawList();
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        for (int i = 0; i < rects_per_list; ++i)
            list->AddRectFilled(pos, {pos.x + 24, pos.y + 24}, fill);
        CHECK(list->VtxBuffer.Size <= index_max);
        ImGui::EndChild();
    };
    draw_list("Left", color);
    ImGui::SameLine();
    draw_list("Right", second_color);
    ImGui::EndChild();
    ImGui::End();
    ImGui::Render();
    caliper_ui::UiPieceReplay frame;
    const bool captured = frame.capture(body, origin, destination_context);
    ImGui::SetCurrentContext(destination_context);
    REQUIRE(captured);
    CHECK_FALSE(frame.cacheable());

    destination.begin({3, 3}, false);
    ImGui::BeginChild("Destination", {410, 260});
    ImGuiWindow* anchor = ImGui::GetCurrentWindow();
    const auto clip = anchor->OuterRectClipped;
    CHECK(frame.replay(anchor, anchor->Pos, clip, clip));
    ImGui::EndChild();
    destination.end(false);
    CHECK(drew_color(color));
    CHECK(drew_color(second_color));

    destination_context->IO.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    io.BackendFlags |= ImGuiBackendFlags_RendererHasVtxOffset;
    constexpr int retained_body_cap = 524288;
    constexpr int vertices_per_rect = 4;
    constexpr int indices_per_rect = 6;
    const auto capture_at_budget = [&](int body_vertices, bool show_tooltip) {
        ImGui::SetCurrentContext(source.get());
        ImGui::NewFrame();
        ImGui::Begin("Source", nullptr, ImGuiWindowFlags_NoDecoration);
        ImGui::BeginChild("Body", {410, 260}, ImGuiChildFlags_None,
            ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoScrollbar);
        ImDrawList* list = ImGui::GetWindowDrawList();
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const int rects = body_vertices / vertices_per_rect;
        for (int i = 0; i < rects; ++i)
            list->AddRectFilled(pos, {pos.x + 24, pos.y + 24}, color);
        if (show_tooltip) {
            ImGui::SetNextWindowPos({432, 24});
            ImGui::SetNextWindowSize({72, 44});
            if (ImGui::BeginTooltip()) {
                ImGui::TextUnformatted("Overlay");
                ImGui::EndTooltip();
            }
        }
        ImGui::EndChild();
        ImGui::End();
        ImGui::Render();

        const auto& lists = ImGui::GetDrawData()->CmdLists;
        REQUIRE(std::find(lists.begin(), lists.end(), list) != lists.end());
        REQUIRE(list->VtxBuffer.Size == body_vertices);
        REQUIRE(list->IdxBuffer.Size == rects * indices_per_rect);
        REQUIRE(caliper_test::has_visible_indices(list));
        REQUIRE(std::any_of(list->CmdBuffer.begin(), list->CmdBuffer.end(), [](const ImDrawCmd& command) {
            return command.ElemCount != 0 && command.VtxOffset != 0;
        }));
        const auto tooltip = std::find_if(lists.begin(), lists.end(), caliper_test::tooltip_paints);
        const int tooltip_vertices = tooltip == lists.end() ? 0 : (*tooltip)->VtxBuffer.Size;
        const bool captured = frame.capture(body, body->Pos, destination_context);
        ImGui::SetCurrentContext(destination_context);
        REQUIRE(captured);
        return tooltip_vertices;
    };

    constexpr int inside_cap = retained_body_cap - vertices_per_rect;
    // ImGui measures a new tooltip for one frame before it paints it.
    REQUIRE(capture_at_budget(inside_cap, true) == 0);
    CHECK(frame.cacheable());
    const int tooltip_vertices = capture_at_budget(inside_cap, true);
    REQUIRE(inside_cap + tooltip_vertices > retained_body_cap);
    std::vector<caliper_ui::UiPieceOverlay> overlays;
    frame.collect_overlays(body->Pos, ImRect({0, 0}, io.DisplaySize), overlays);
    REQUIRE(overlays.size() == 1);
    CHECK((overlays.front().flags & ImGuiWindowFlags_Tooltip) != 0);
    CHECK(frame.cacheable());

    REQUIRE(capture_at_budget(retained_body_cap + vertices_per_rect, false) == 0);
    CHECK(frame.cacheable());
}

TEST_CASE("ui_piece: a first image upload preserves the host press") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("upload", "upload", R"luau(
return { draw = function(ctx: UiContext)
    local image = sources.tensor("image")
    if image then ui.image("Image", image, { width = 256, height = 256, min = 0, max = 1 }) end
    state.set("frame", ctx.frame)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
    input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
    const ImVec2 pointer{315, 85};
    surface.begin(pointer, false);
    surface.end();

    surface.begin(pointer, true);
    ++input.frame;
    const auto pending = host.draw({12, 12}, {460, 295}, input, {});
    CHECK(ImGui::GetCurrentContext()->IO.MouseClicked[ImGuiMouseButton_Left]);
    CHECK(ImGui::IsMouseClicked(ImGuiMouseButton_Left));
    surface.end();
    REQUIRE(pending.loading);
    CHECK(pending.state_writes.empty());
    CHECK(caliper_ui::UiPieceInput::pointer_owner(*ImGui::GetCurrentContext()) == nullptr);

    surface.begin(pointer, false);
    ++input.frame;
    const auto shown = host.draw({12, 12}, {460, 295}, input, {});
    surface.end();
    REQUIRE(shown.error.ok());
    REQUIRE_FALSE(shown.loading);
    REQUIRE(shown.state_writes.size() == 1);
    CHECK(shown.state_writes.front().value == 1);
}


TEST_CASE("ui_piece: an error card releases text and IME capture") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("editor", "editor", R"luau(
return { draw = function(ctx: UiContext)
    if ctx.frame == 5 then error("private editor failed") end
    local text, changed = ui.input_text("Name", "")
    if changed then state.set("name", text) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiFrameInput input;
    auto draw = [&](ImVec2 pointer, bool down) {
        surface.begin(pointer, down);
        ++input.frame;
        auto out = host.draw({12, 12}, {480, 260}, input, {});
        surface.end();
        return out;
    };

    const auto initial = draw({3, 3}, false);
    REQUIRE(initial.widgets.size() == 1);
    const auto& field = initial.widgets.front().rect;
    const ImVec2 at_field(field[0] + field[2] / 4, field[1] + field[3] / 2);
    draw(at_field, false);
    draw(at_field, true);
    ImGui::GetIO().AddInputCharacter(0x00e9);
    const auto typed = draw(at_field, false);
    REQUIRE(typed.state_writes.size() == 1);
    CHECK(typed.state_writes[0].id == "name");
    CHECK(typed.state_writes[0].value == u8"\u00e9");
    REQUIRE_FALSE(surface.ime_requests.empty());
    CHECK(surface.ime_requests.back().WantTextInput);

    const auto failed = draw(at_field, false);
    REQUIRE(failed.error_card);
    CHECK_FALSE(ImGui::GetIO().WantTextInput);
    CHECK_FALSE(surface.ime_requests.back().WantTextInput);
    CHECK_FALSE(surface.ime_requests.back().WantVisible);
}

TEST_CASE("ui_piece: clipped replay releases private input and preserves script output") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("hidden", "hidden", R"luau(
return { draw = function(ctx: UiContext)
    ui.input_text("Name", "")
    canvas.begin("mark", 60, 40)
    canvas.rect_filled(0, 0, 50, 30, 0xFF228844)
    canvas.finish()
    if state.get("upload") then
        local image = sources.tensor("image")
        if image then ui.image("Image", image, { width = 256, height = 256, min = 0, max = 1 }) end
    end
    state.set("frame", ctx.frame)
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiFrameInput input;
    ImGuiWindow* body = nullptr;
    const auto draw = [&](ImVec2 pointer, bool down, bool clipped = false) {
        surface.begin(pointer, down);
        if (clipped)
            ImGui::PushClipRect({0, 290}, ImGui::GetIO().DisplaySize, true);
        ++input.frame;
        const auto out = host.draw({12, 12}, {410, 275}, input, {});
        if (!body) {
            const auto& children = ImGui::GetCurrentWindow()->DC.ChildWindows;
            REQUIRE(children.Size == 1);
            body = children.front();
        }
        if (clipped)
            ImGui::PopClipRect();
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto initial = draw({3, 3}, false);
    REQUIRE_FALSE(initial.widgets.empty());
    const auto& field = initial.widgets.front().rect;
    const ImVec2 at_field(field[0] + field[2] / 4, field[1] + field[3] / 2);
    draw(at_field, false);
    draw(at_field, true);
    REQUIRE(drew_color(0xFF228844u));
    REQUIRE(ImGui::GetIO().WantTextInput);
    REQUIRE(body->DC.NavLayersActiveMask != 0);
    REQUIRE(caliper_ui::UiPieceInput::keyboard_captured(*ImGui::GetCurrentContext()));
    REQUIRE_FALSE(surface.ime_requests.empty());
    REQUIRE(surface.ime_requests.back().WantTextInput);

    const auto check_clipped = [&](std::uint64_t source_frame) {
        const auto hidden = draw(at_field, false, true);
        CHECK_FALSE(hidden.loading);
        REQUIRE(hidden.state_writes.size() == 1);
        CHECK(hidden.state_writes.front().id == "frame");
        CHECK(hidden.state_writes.front().value == source_frame);
        CHECK_FALSE(drew_color(0xFF228844u));
        CHECK(body->DC.NavLayersActiveMask == 0);
        CHECK_FALSE(ImGui::GetIO().WantTextInput);
        CHECK_FALSE(caliper_ui::UiPieceInput::keyboard_captured(*ImGui::GetCurrentContext()));
        CHECK_FALSE(surface.ime_requests.back().WantTextInput);
        CHECK_FALSE(surface.ime_requests.back().WantVisible);
    };
    SUBCASE("immediate frame") { check_clipped(input.frame + 1); }
    SUBCASE("ready pending frame") {
        input.states["upload"] = true;
        input.bound_sources = {{"input", "image", caliper::SourceState::ready, 1}};
        input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
        const auto waiting = draw(at_field, false);
        REQUIRE(waiting.loading);
        CHECK(waiting.state_writes.empty());
        check_clipped(input.frame);
    }
}

TEST_CASE("ui_piece: a loading placeholder cannot capture a press for its first frame") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("loading", "loading", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    if ui.button("Press", w, h) then state.set("pressed", true) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    input.bound_sources = {{"slot", "input", caliper::SourceState::pending, 1}};
    const auto draw = [&](bool down) {
        surface.begin({140, 85}, down);
        ++input.frame;
        const auto result = host.draw({12, 12}, {340, 255}, input, {});
        surface.end();
        REQUIRE_MESSAGE(result.error.ok(), result.error.message);
        return result;
    };

    const auto waiting = draw(false);
    REQUIRE(waiting.loading);
    CHECK_FALSE(waiting.kept_last_good_frame);
    const auto pressed = draw(true);
    REQUIRE(pressed.loading);
    CHECK(caliper_ui::UiPieceInput::pointer_owner(*ImGui::GetCurrentContext()) == nullptr);

    input.bound_sources.front().state = caliper::SourceState::ready;
    const auto first = draw(true);
    REQUIRE_FALSE(first.loading);
    REQUIRE_FALSE(first.widgets.empty());
    CHECK_FALSE(wrote(first, "pressed"));
    CHECK_FALSE(wrote(draw(false), "pressed"));
    draw(true);
    CHECK(wrote(draw(false), "pressed"));
}

TEST_CASE("ui_piece: keyboard navigation enters and leaves the piece body") {
    PanelSurface surface;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    caliper_ui::UiPanelHost host;
    host.set_piece("keyboard", "keyboard", R"luau(
return { draw = function(_ctx: UiContext)
    local text, changed = ui.input_text("Name", "")
    if changed then state.set("name", text) end
    if state.get("upload") then
        local image = sources.tensor("image")
        if image then ui.image("Image", image, { width = 256, height = 256, min = 0, max = 1 }) end
    end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    ImGuiID before = 0, body = 0, after = 0;
    const auto draw = [&](bool focus_before = false, bool upload = true) {
        surface.begin({-FLT_MAX, -FLT_MAX}, false);
        if (focus_before)
            ImGui::SetKeyboardFocusHere();
        ImGui::Button("Before");
        before = ImGui::GetItemID();
        ++input.frame;
        const auto out = host.draw({12, 50}, {350, 230}, input, {});
        body = ImGui::GetItemID();
        ImGui::SetCursorScreenPos({12, 242});
        ImGui::Button("After");
        after = ImGui::GetItemID();
        surface.end(upload);
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto press = [&](ImGuiKey key) {
        ImGui::GetIO().AddKeyEvent(key, true);
        draw();
        ImGui::GetIO().AddKeyEvent(key, false);
        draw();
    };
    draw(true);
    draw();
    REQUIRE(ImGui::GetCurrentContext()->NavId == before);
    ImGui::SetNavCursorVisible(true);
    press(ImGuiKey_Tab);
    REQUIRE(ImGui::GetCurrentContext()->NavId == body);
    press(ImGuiKey_Enter);
    press(ImGuiKey_Enter);

    ImGui::GetIO().AddInputCharacter(0x00e9);
    const auto typed = draw();
    REQUIRE(typed.state_writes.size() == 1);
    CHECK(typed.state_writes.front().id == "name");
    CHECK(typed.state_writes.front().value == u8"\u00e9");

    SUBCASE("immediate navigation exit") {
        press(ImGuiKey_Escape);
        press(ImGuiKey_Escape);
        CHECK(ImGui::GetCurrentContext()->NavId == body);
        press(ImGuiKey_Tab);
        CHECK(ImGui::GetCurrentContext()->NavId == after);
    }
    SUBCASE("ready upload presents the navigation exit") {
        press(ImGuiKey_Escape);
        ImGuiWindow* focused_piece = ImGui::GetCurrentContext()->NavWindow;
        REQUIRE(focused_piece != nullptr);
        REQUIRE((focused_piece->Flags & ImGuiWindowFlags_ChildWindow) != 0);

        input.states["upload"] = true;
        input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
        input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
        ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, true);
        const auto pending = draw(false, false);
        REQUIRE(pending.loading);
        REQUIRE(pending.kept_last_good_frame);
        CHECK(ImGui::GetCurrentContext()->NavWindow == focused_piece);

        ImGui::GetIO().AddKeyEvent(ImGuiKey_Escape, false);
        const auto held = draw(false, true);
        REQUIRE(held.loading);
        REQUIRE(held.kept_last_good_frame);
        CHECK(ImGui::GetCurrentContext()->NavWindow == focused_piece);

        const auto shown = draw();
        REQUIRE_FALSE(shown.loading);
        CHECK(ImGui::GetCurrentContext()->NavWindow != focused_piece);
        CHECK(ImGui::GetCurrentContext()->NavId == body);
    }
}

TEST_CASE("ui_piece: the first press reaches a new body or its covering host item") {
    PanelSurface surface;
    caliper_ui::UiPanelHost first, second;
    first.set_piece("first", "first", R"luau(
return { draw = function(_ctx: UiContext) ui.text("Existing panel") end }
)luau");
    second.set_piece("second", "second", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    if ui.button("Press", w, h) then state.set("clicked", true) end
end }
)luau");
    REQUIRE_MESSAGE(first.diagnostic().ok(), first.diagnostic().message);
    REQUIRE_MESSAGE(second.diagnostic().ok(), second.diagnostic().message);

    caliper_ui::UiFrameInput input;
    bool chrome_clicked = false;
    const ImVec2 pointer{320, 80};
    auto draw = [&](bool show_second, bool down, bool cover) {
        surface.begin(pointer, down);
        if (cover) {
            ImGui::SetCursorScreenPos({260, 20});
            chrome_clicked |= ImGui::InvisibleButton("Host action", {180, 140}, ImGuiButtonFlags_PressedOnClick);
        }
        ++input.frame;
        const auto left = first.draw({12, 12}, {230, 220}, input, {});
        CHECK(left.error.ok());
        caliper_ui::UiPanelDrawOutput right;
        if (show_second) right = second.draw({250, 12}, {500, 220}, input, {});
        surface.end();
        CHECK(right.error.ok());
        return right;
    };

    SUBCASE("body owns the first press through its release") {
        draw(false, false, false);
        draw(true, true, false);
        const auto released = draw(true, false, false);
        CHECK(wrote(released, "clicked"));
    }

    SUBCASE("host chrome over the body owns the first press") {
        draw(false, false, true);
        const auto pressed = draw(true, true, true);
        const auto released = draw(true, false, true);
        CHECK(chrome_clicked);
        CHECK_FALSE(wrote(pressed, "clicked"));
        CHECK_FALSE(wrote(released, "clicked"));
    }
}

TEST_CASE("ui_piece: the first piece does not receive a press that began in host chrome") {
    PanelSurface surface;
    caliper_ui::UiPanelHost piece;
    piece.set_piece("first", "first", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    if ui.button("Press", w, h) then state.set("clicked", true) end
end }
)luau");
    REQUIRE_MESSAGE(piece.diagnostic().ok(), piece.diagnostic().message);

    caliper_ui::UiFrameInput input;
    const auto chrome = [] {
        ImGui::SetCursorScreenPos({12, 12});
        ImGui::InvisibleButton("Host drag", {160, 140});
    };
    const ImVec2 chrome_point{52, 72};
    const ImVec2 piece_point{320, 72};
    surface.begin(chrome_point, false);
    chrome();
    surface.end();
    surface.begin(chrome_point, true);
    chrome();
    CHECK(ImGui::IsItemActive());
    surface.end();

    const auto draw = [&](bool down) {
        surface.begin(piece_point, down);
        chrome();
        ++input.frame;
        const auto result = piece.draw({250, 12}, {500, 220}, input, {});
        surface.end();
        CHECK(result.error.ok());
        return result;
    };
    const auto held = draw(true);
    CHECK_FALSE(wrote(held, "clicked"));
    const auto released = draw(false);
    CHECK_FALSE(wrote(released, "clicked"));
    const auto pressed = draw(true);
    CHECK_FALSE(wrote(pressed, "clicked"));
    CHECK(wrote(draw(false), "clicked"));
}

TEST_CASE("ui_piece: the cursor follows an owned drag across host chrome") {
    PanelSurface surface;
    caliper_ui::UiPanelHost piece;
    piece.set_piece("cursor", "cursor", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    ui.button("Drag", w, h)
end }
)luau");
    REQUIRE_MESSAGE(piece.diagnostic().ok(), piece.diagnostic().message);

    caliper_ui::UiFrameInput input;
    const ImVec2 chrome_point{55, 70};
    const ImVec2 piece_point{330, 70};
    const auto draw = [&](ImVec2 pointer, bool down) {
        surface.begin(pointer, down);
        ImGui::SetCursorScreenPos({12, 12});
        ImGui::InvisibleButton("Host resize", {160, 140});
        if (pointer.x < 172)
            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        ++input.frame;
        const auto out = piece.draw({250, 12}, {500, 220}, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
    };
    const auto check_owned_cursor = [&] {
        const auto* owner = caliper_ui::UiPieceInput::pointer_owner(*ImGui::GetCurrentContext());
        CHECK(owner == &piece.piece_input());
        const auto destination_cursor = ImGui::GetMouseCursor();
        const caliper_ui::UiPieceContextScope scope(piece);
        REQUIRE(ImGui::GetMouseCursor() != ImGuiMouseCursor_ResizeEW);
        CHECK(destination_cursor == ImGui::GetMouseCursor());
    };
    draw(chrome_point, false);
    CHECK(ImGui::GetMouseCursor() == ImGuiMouseCursor_ResizeEW);
    draw(piece_point, false);
    draw(piece_point, true);
    draw(chrome_point, true);
    check_owned_cursor();
    draw(chrome_point, false);
    check_owned_cursor();
    draw(chrome_point, false);
    CHECK(ImGui::GetMouseCursor() == ImGuiMouseCursor_ResizeEW);
}

TEST_CASE("ui_piece: keyboard activation follows a piece button click") {
    PanelSurface surface;
    ImGui::GetIO().ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    caliper_ui::UiPanelHost host;
    host.set_piece("focus", "focus", R"luau(
return { draw = function(_ctx: UiContext)
    if ui.button("Piece action", 120, 30) then state.set("piece", true) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    caliper_ui::UiFrameInput input;
    ImGuiID host_button = 0, body = 0;
    int host_clicks = 0;
    const auto draw = [&](ImVec2 pointer, bool down, bool focus_host = false) {
        surface.begin(pointer, down);
        if (focus_host)
            ImGui::SetKeyboardFocusHere();
        host_clicks += ImGui::Button("Host action");
        host_button = ImGui::GetItemID();
        ++input.frame;
        const auto out = host.draw({12, 50}, {350, 230}, input, {});
        body = ImGui::GetItemID();
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto initial = draw({-FLT_MAX, -FLT_MAX}, false, true);
    REQUIRE(initial.widgets.size() == 1);
    const auto& button = initial.widgets.front().rect;
    const ImVec2 at_button(button[0] + button[2] / 2, button[1] + button[3] / 2);
    draw(at_button, false);
    REQUIRE(ImGui::GetCurrentContext()->NavId == host_button);
    host_clicks = 0;
    draw(at_button, true);
    CHECK(wrote(draw(at_button, false), "piece"));
    REQUIRE(ImGui::GetCurrentContext()->NavWindow != nullptr);
    CHECK(ImGui::GetCurrentContext()->NavWindow->ChildId == body);
    {
        caliper_ui::UiPieceContextScope piece(host);
        ImGui::SetNavCursorVisible(true);
    }
    ImGui::SetNavCursorVisible(true);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, true);
    const auto activated = draw(at_button, false);
    ImGui::GetIO().AddKeyEvent(ImGuiKey_Enter, false);
    const auto released = draw(at_button, false);
    CHECK((wrote(activated, "piece") || wrote(released, "piece")));
    CHECK(host_clicks == 0);
}


TEST_CASE("ui_piece: renderer-free replay resolves atlas references") {
    PanelSurface surface(false);
    caliper_ui::UiPanelHost host;
    host.set_piece("text", "text", R"luau(
return { draw = function(_ctx: UiContext) ui.text("Private atlas") end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    surface.begin({3, 3}, false);
    const auto out = host.draw({12, 12}, {240, 220}, {}, {});
    surface.end();
    REQUIRE_MESSAGE(out.error.ok(), out.error.message);

    const ImTextureData* atlas = nullptr;
    for (const ImDrawList* list : ImGui::GetDrawData()->CmdLists) {
        if (!list->_OwnerName || std::string_view(list->_OwnerName).find("##ui_piece_body") == std::string_view::npos)
            continue;
        for (const auto& command : list->CmdBuffer)
            if (command.ElemCount > 0 && command.TexRef._TexData) atlas = command.TexRef._TexData;
    }
    REQUIRE(atlas != nullptr);
    CHECK(atlas->Status == ImTextureStatus_OK);
    CHECK(atlas->GetTexID() != ImTextureID_Invalid);
    CHECK(atlas->Pixels != nullptr);
}

TEST_CASE("ui_piece: a held upload dismisses a popup without clicking its sibling") {
    PanelSurface surface;
    caliper_ui::UiPanelHost opener, sibling;
    opener.set_piece("held_popup", "held_popup", R"luau(
local function draw_mark(upload)
    canvas.begin("mark", 60, 40)
    canvas.rect_filled(0, 0, 50, 30, if upload then 0xFF884422 else 0xFF228844)
    canvas.finish()
end

return { draw = function(ctx: UiContext)
    local upload = state.get("upload")
    local mark_before_combo = state.get("mark_before_combo")
    if mark_before_combo then
        draw_mark(upload)
        ui.same_line()
    end
    local mode, changed = ui.combo("Mode", 1, {"One", "Two", "Three", "Four", "Five", "Six",
        "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve", "Thirteen", "Fourteen"})
    if changed then state.set("mode", mode) end
    if not mark_before_combo then draw_mark(upload) end
    if upload then
        local image = sources.tensor("image")
        if image then ui.image("Image", image, { width = 256, height = 256, min = 0, max = 1 }) end
    end
    state.set("frame", ctx.frame)
end }
)luau");
    sibling.set_piece("held_sibling", "held_sibling", R"luau(
return { draw = function(_ctx: UiContext)
    local w, h = ui.avail_size()
    if ui.button("Mode", w, h) then state.set("clicked", true) end
end }
)luau");
    REQUIRE_MESSAGE(opener.diagnostic().ok(), opener.diagnostic().message);
    REQUIRE_MESSAGE(sibling.diagnostic().ok(), sibling.diagnostic().message);

    constexpr ImU32 old_body = 0xFF228844u;
    constexpr ImU32 new_body = 0xFF884422u;
    constexpr float boundary = 110;
    caliper_ui::UiFrameInput input, sibling_input;
    const auto draw = [&](ImVec2 pointer, bool down, bool upload = true, bool clip_anchor = false) {
        surface.begin(pointer, down);
        sibling_input.frame = ++input.frame;
        CAPTURE(input.frame);
        if (clip_anchor)
            ImGui::PushClipRect({0, boundary}, ImGui::GetIO().DisplaySize, true);
        const auto first = opener.draw({12, 12}, {260, boundary}, input, {});
        if (clip_anchor)
            ImGui::PopClipRect();
        const auto second = sibling.draw({12, boundary}, {500, 280}, sibling_input, {});
        surface.end(upload);
        REQUIRE_MESSAGE(first.error.ok(), first.error.message);
        REQUIRE_MESSAGE(second.error.ok(), second.error.message);
        CHECK_FALSE(first.retried_after_gc);
        CHECK_FALSE(second.retried_after_gc);
        CHECK_FALSE(second.loading);
        CHECK(second.frames == input.frame);
        return std::array{first, second};
    };
    const auto initial = draw({3, 3}, false);
    REQUIRE_FALSE(initial[0].loading);
    REQUIRE(initial[0].widgets.size() == 2);
    REQUIRE(initial[1].widgets.size() == 1);
    const auto& combo = initial[0].widgets.front().rect;
    const ImVec2 at_combo(combo[0] + combo[2] / 4, combo[1] + combo[3] / 2);
    draw(at_combo, false);
    draw(at_combo, true);
    draw(at_combo, false);
    auto visible = draw(at_combo, false);
    REQUIRE_FALSE(visible[0].loading);
    REQUIRE(visible[0].frames == input.frame);
    REQUIRE(drew_color(old_body));

    const ImRect clip = popup_clip();
    const auto& rect = initial[1].widgets.front().rect;
    const ImRect button({rect[0], rect[1]}, {rect[0] + rect[2], rect[1] + rect[3]});
    ImRect overlap = clip;
    overlap.ClipWith(button);
    REQUIRE(overlap.GetWidth() > 0.0f);
    REQUIRE(overlap.GetHeight() > 0.0f);
    const ImVec2 at_popup = overlap.GetCenter();
    const ImVec2 outside{(clip.Max.x + button.Max.x) / 2, at_popup.y};
    REQUIRE(button.Contains(outside));
    REQUIRE_FALSE(clip.Contains(outside));

    using Input = caliper_ui::UiPieceInput;
    ImGuiContext& destination = *ImGui::GetCurrentContext();
    const auto* popup_owner = Input::popup_owner(destination);
    REQUIRE(popup_owner != nullptr);
    ImGuiContext* piece = nullptr;
    {
        caliper_ui::UiPieceContextScope current(opener);
        piece = ImGui::GetCurrentContext();
    }

    std::uint64_t upload_frame = 0;
    const ImTextureData* image = nullptr;
    int private_frame = 0;
    const auto request_upload = [&] {
        upload_frame = input.frame + 1;
        input.states["upload"] = true;
        input.source_revision = 1;
        input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
        input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
        const auto pending = draw(at_popup, false, false);
        private_frame = piece->FrameCount;
        for (const auto* texture : ImGui::GetPlatformIO().Textures)
            if (texture->Width == 256 && texture->Height == 256 && texture->Status == ImTextureStatus_WantCreate)
                image = texture;
        REQUIRE(image != nullptr);
        return pending;
    };
    const auto start_upload = [&] {
        const auto pending = request_upload();
        REQUIRE(piece->OpenPopupStack.Size == 1);
        const ImGuiWindow* popup = piece->OpenPopupStack.back().Window;
        REQUIRE(popup != nullptr);
        REQUIRE(popup->Active);
        REQUIRE_FALSE(popup->Hidden);
        return pending;
    };
    const auto check_held = [&](const caliper_ui::UiPanelDrawOutput& frame) {
        REQUIRE(frame.loading);
        REQUIRE(frame.kept_last_good_frame);
        CHECK(frame.source_gate.step == 1);
        CHECK(frame.shown_step == visible[0].shown_step);
        CHECK(frame.frames == visible[0].frames);
        CHECK(frame.state_writes.empty());
        CHECK(piece->FrameCount == private_frame);
        CHECK(drew_color(old_body));
    };
    const auto check_dismissed = [&] {
        CHECK(popup_clip().GetHeight() <= 0.0f);
        CHECK(Input::popup_owner(destination) == nullptr);
    };

    SUBCASE("outside dismissal") {
        const auto pending = start_upload();
        check_held(pending[0]);
        REQUIRE(Input::popup_owns_pointer(destination));
        const auto before_dismissal = draw(outside, false, false);
        check_held(before_dismissal[0]);
        REQUIRE(popup_clip().Contains(at_popup));
        REQUIRE(Input::popup_owner(destination) == popup_owner);

        const auto dismissed = draw(outside, true, false);
        check_held(dismissed[0]);
        check_dismissed();
        CHECK(Input::pointer_owner(destination) == popup_owner);
        CHECK_FALSE(wrote(dismissed[1], "clicked"));

        const auto released = draw(outside, false, false);
        check_held(released[0]);
        check_dismissed();
        CHECK(Input::pointer_owner(destination) == popup_owner);
        CHECK_FALSE(wrote(released[1], "clicked"));

        // The next click lands where the popup previously covered the sibling.
        const auto hovered = draw(at_popup, false, false);
        check_held(hovered[0]);
        const auto* sibling_owner = Input::pointer_owner(destination);
        REQUIRE(sibling_owner != nullptr);
        REQUIRE(sibling_owner != popup_owner);
        CHECK_FALSE(Input::popup_owns_pointer(destination));
        CHECK_FALSE(wrote(hovered[1], "clicked"));

        const auto fresh_press = draw(at_popup, true, false);
        check_held(fresh_press[0]);
        CHECK(Input::pointer_owner(destination) == sibling_owner);
        CHECK_FALSE(wrote(fresh_press[1], "clicked"));
        const auto fresh_release = draw(at_popup, false, false);
        check_held(fresh_release[0]);
        CHECK(wrote(fresh_release[1], "clicked"));
        REQUIRE(image->Status == ImTextureStatus_WantCreate);

        const auto ack = draw(at_popup, false);
        check_held(ack[0]);
        CHECK_FALSE(wrote(ack[1], "clicked"));
        REQUIRE(image->Status == ImTextureStatus_OK);
        const auto promoted = draw(at_popup, false);
        REQUIRE_FALSE(promoted[0].loading);
        CHECK(promoted[0].frames == visible[0].frames + 1);
        CHECK(promoted[0].shown_step == 1);
        CHECK(piece->FrameCount == private_frame);
        REQUIRE(promoted[0].state_writes.size() == 1);
        CHECK(promoted[0].state_writes.front().id == "frame");
        CHECK(promoted[0].state_writes.front().value == upload_frame);
        CHECK(drew_color(new_body));
        CHECK_FALSE(drew_color(old_body));
        check_dismissed();
        CHECK(Input::pointer_owner(destination) == sibling_owner);
        CHECK_FALSE(wrote(promoted[1], "clicked"));
    }

    SUBCASE("Escape dismissal") {
        destination.IO.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        check_held(start_upload()[0]);
        REQUIRE(popup_clip().Contains(at_popup));
        REQUIRE(Input::popup_owner(destination) == popup_owner);
        REQUIRE(Input::popup_owns_pointer(destination));

        const auto& opened = piece->OpenPopupStack.back();
        const auto* restore_window = opened.RestoreNavWindow;
        REQUIRE(restore_window != nullptr);
        REQUIRE(restore_window == opened.Window->ParentWindow);
        REQUIRE(restore_window->WasActive);
        REQUIRE(piece->NavWindow == opened.Window);
        REQUIRE(piece->NavLayer == ImGuiNavLayer_Main);
        REQUIRE(piece->ActiveId == 0);
        REQUIRE((opened.Window->Flags & ImGuiWindowFlags_Modal) == 0);
        REQUIRE((piece->IO.ConfigFlags & ImGuiConfigFlags_NavEnableKeyboard) != 0);
        {
            caliper_ui::UiPieceContextScope current(opener);
            REQUIRE(ImGui::TestKeyOwner(ImGuiKey_Escape, ImGuiKeyOwner_NoOwner));
        }

        const auto check_closed = [&] {
            check_dismissed();
            CHECK_FALSE(Input::popup_owns_pointer(destination));
            CHECK(piece->OpenPopupStack.empty());
            CHECK(piece->NavWindow == restore_window);
        };

        destination.IO.AddKeyEvent(ImGuiKey_Escape, true);
        const auto dismissed = draw(at_popup, false, false);
        REQUIRE(std::any_of(destination.InputEventsTrail.begin(), destination.InputEventsTrail.end(),
            [](const ImGuiInputEvent& event) {
                return event.Type == ImGuiInputEventType_Key && event.Key.Key == ImGuiKey_Escape && event.Key.Down;
            }));
        check_held(dismissed[0]);
        REQUIRE(image->Status == ImTextureStatus_WantCreate);
        check_closed();
        CHECK_FALSE(wrote(dismissed[1], "clicked"));

        destination.IO.AddKeyEvent(ImGuiKey_Escape, false);
        const auto ack = draw(at_popup, false);
        check_held(ack[0]);
        CHECK_FALSE(ImGui::GetKeyData(&destination, ImGuiKey_Escape)->Down);
        REQUIRE(image->Status == ImTextureStatus_OK);

        const auto promoted = draw(at_popup, false);
        REQUIRE_FALSE(promoted[0].loading);
        CHECK(promoted[0].frames == visible[0].frames + 1);
        CHECK(promoted[0].shown_step == 1);
        CHECK(piece->FrameCount == private_frame);
        REQUIRE(promoted[0].state_writes.size() == 1);
        CHECK(promoted[0].state_writes.front().id == "frame");
        CHECK(promoted[0].state_writes.front().value == upload_frame);
        CHECK(drew_color(new_body));
        CHECK_FALSE(drew_color(old_body));
        check_closed();
    }

    SUBCASE("dismissal when the anchor clips before promotion") {
        const auto pending = start_upload();
        REQUIRE(pending[0].loading);
        REQUIRE(popup_clip().Contains(at_popup));
        REQUIRE(drew_color(old_body));

        const auto clipped = draw(at_popup, false, false, true);
        REQUIRE(clipped[0].loading);
        REQUIRE_FALSE(drew_color(old_body));
        REQUIRE(popup_clip().GetHeight() <= 0.0f);
        REQUIRE(image->Status == ImTextureStatus_WantCreate);

        const auto ack = draw(at_popup, false);
        REQUIRE(ack[0].loading);
        REQUIRE(drew_color(old_body));
        REQUIRE(image->Status == ImTextureStatus_OK);

        const auto promoted = draw(at_popup, false);
        REQUIRE_FALSE(promoted[0].loading);
        REQUIRE(drew_color(new_body));
        REQUIRE(promoted[0].state_writes.size() == 1);
        REQUIRE(promoted[0].state_writes.front().id == "frame");
        REQUIRE(promoted[0].state_writes.front().value == upload_frame);
        CHECK(popup_clip().GetHeight() <= 0.0f);
    }

    const auto popup_left = [] {
        float left = std::numeric_limits<float>::infinity();
        for (const auto* list : ImGui::GetDrawData()->CmdLists) {
            if (!list->_OwnerName || std::string_view(list->_OwnerName).compare(0, 8, "##Combo_") != 0)
                continue;
            for (const auto& vertex : list->VtxBuffer)
                left = std::min(left, vertex.pos.x);
        }
        return left;
    };
    const auto check_promotion = [&](const caliper_ui::UiPanelDrawOutput& frame) {
        REQUIRE_FALSE(frame.loading);
        CHECK(frame.frames == visible[0].frames + 1);
        CHECK(frame.shown_step == 1);
        CHECK(piece->FrameCount == private_frame);
        REQUIRE(frame.state_writes.size() == 1);
        CHECK(frame.state_writes.front().id == "frame");
        CHECK(frame.state_writes.front().value == upload_frame);
        CHECK(drew_color(new_body));
        CHECK_FALSE(drew_color(old_body));
    };

    SUBCASE("the surface clips the held popup while the body stays visible") {
        // Keep the body mark to the left of the ordinary combo for this resize.
        input.states["mark_before_combo"] = true;
        visible = draw(at_popup, false);
        REQUIRE_FALSE(visible[0].loading);
        REQUIRE(visible[0].widgets.size() == 2);
        REQUIRE(visible[0].widgets.front().kind == "canvas");
        REQUIRE(drew_color(old_body));
        REQUIRE(piece->OpenPopupStack.Size == 1);
        const ImGuiWindow* popup = piece->OpenPopupStack.back().Window;
        REQUIRE(popup != nullptr);
        const ImRect recorded_popup = popup->OuterRectClipped;

        check_held(start_upload()[0]);
        REQUIRE(popup->OuterRectClipped.GetWidth() > 0.0f);
        REQUIRE(recorded_popup.GetWidth() > 0.0f);
        REQUIRE(popup_clip().GetWidth() > 0.0f);
        const float vertex_left = popup_left();
        REQUIRE(std::isfinite(vertex_left));
        REQUIRE(Input::popup_owner(destination) == popup_owner);

        const ImVec2 full_size = destination.IO.DisplaySize;
        const ImVec2 origin = ImGui::GetMainViewport()->Pos;
        const float right = std::floor(std::min({recorded_popup.Min.x, popup->OuterRectClipped.Min.x, vertex_left}));
        const ImRect resized(origin, {right, origin.y + full_size.y});
        const auto& mark = visible[0].widgets.front().rect;
        REQUIRE(resized.Contains(ImRect({mark[0], mark[1]}, {mark[0] + mark[2], mark[1] + mark[3]})));
        ImRect visible_button = button;
        visible_button.ClipWith(resized);
        REQUIRE(visible_button.GetWidth() > 0.0f);
        REQUIRE(visible_button.GetHeight() > 0.0f);
        const ImVec2 at_sibling = visible_button.GetCenter();
        CAPTURE(right);
        destination.IO.DisplaySize.x = resized.GetWidth();
        const auto clipped = draw(at_sibling, false, false);
        REQUIRE(ImGui::GetMainViewport()->Pos.x + ImGui::GetMainViewport()->Size.x == right);
        check_held(clipped[0]);
        CHECK(popup_left() >= right);
        CHECK(Input::popup_owner(destination) == nullptr);
        CHECK_FALSE(Input::popup_owns_pointer(destination));

        const auto press = draw(at_sibling, true, false);
        check_held(press[0]);
        const auto* press_owner = Input::pointer_owner(destination);
        CHECK(press_owner != nullptr);
        CHECK(press_owner != popup_owner);
        CHECK_FALSE(Input::popup_owns_pointer(destination));
        CHECK_FALSE(wrote(press[1], "clicked"));
        const auto release = draw(at_sibling, false, false);
        check_held(release[0]);
        CHECK(Input::pointer_owner(destination) == press_owner);
        CHECK(wrote(release[1], "clicked"));
        REQUIRE(image->Status == ImTextureStatus_WantCreate);

        const auto ack = draw(at_sibling, false);
        check_held(ack[0]);
        REQUIRE(image->Status == ImTextureStatus_OK);
        destination.IO.DisplaySize = full_size;
        const auto promoted = draw(at_popup, false);
        check_promotion(promoted[0]);
        check_dismissed();
        CHECK_FALSE(std::isfinite(popup_left()));
        CHECK_FALSE(Input::popup_owns_pointer(destination));
    }

    SUBCASE("Escape closes the combo on the draw that requests the upload") {
        destination.IO.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        REQUIRE(piece->OpenPopupStack.Size == 1);
        const auto& opened = piece->OpenPopupStack.back();
        const auto* restore_window = opened.RestoreNavWindow;
        REQUIRE(opened.Window != nullptr);
        REQUIRE(restore_window != nullptr);
        REQUIRE(restore_window == opened.Window->ParentWindow);
        REQUIRE(restore_window->Active);
        REQUIRE(piece->NavWindow == opened.Window);
        REQUIRE(piece->NavLayer == ImGuiNavLayer_Main);
        REQUIRE(piece->ActiveId == 0);
        REQUIRE((opened.Window->Flags & ImGuiWindowFlags_Modal) == 0);
        const int before_upload = piece->FrameCount;

        const auto check_closed = [&] {
            check_dismissed();
            CHECK_FALSE(std::isfinite(popup_left()));
            CHECK_FALSE(Input::popup_owns_pointer(destination));
            CHECK(piece->OpenPopupStack.empty());
            CHECK(piece->NavWindow == restore_window);
        };

        destination.IO.AddKeyEvent(ImGuiKey_Escape, true);
        const auto pending = request_upload();
        REQUIRE(private_frame == before_upload + 1);
        REQUIRE(std::any_of(piece->InputEventsTrail.begin(), piece->InputEventsTrail.end(),
            [](const ImGuiInputEvent& event) {
                return event.Type == ImGuiInputEventType_Key && event.Key.Key == ImGuiKey_Escape && event.Key.Down;
            }));
        REQUIRE(piece->OpenPopupStack.empty());
        REQUIRE(image->Status == ImTextureStatus_WantCreate);
        check_held(pending[0]);
        check_closed();

        destination.IO.AddKeyEvent(ImGuiKey_Escape, false);
        const auto ack = draw(at_popup, false);
        check_held(ack[0]);
        check_closed();
        REQUIRE(image->Status == ImTextureStatus_OK);

        const auto promoted = draw(at_popup, false);
        check_promotion(promoted[0]);
        check_closed();
    }
}

TEST_CASE("ui_piece: a held upload drops committed text before the next script frame") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host;
    host.set_piece("held_editor", "held_editor", R"luau(
return { draw = function(_ctx: UiContext)
    local value = state.get("name")
    local text, changed = ui.input_text("Name", if type(value) == "string" then value else "")
    if changed then state.set("name", text) end
    if state.get("upload") then
        local image = sources.tensor("image")
        if image then ui.image("Image", image, { width = 256, height = 128, min = 0, max = 1 }) end
    end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);

    caliper_ui::UiFrameInput input;
    ImVec2 pointer{3, 3};
    ImVec2 displacement{0, 0};
    const auto draw = [&](bool down = false, bool upload = true, unsigned int character = 0) {
        if (character)
            ImGui::GetIO().AddInputCharacter(character);
        surface.begin(pointer, down);
        if (character) {
            const auto& characters = ImGui::GetIO().InputQueueCharacters;
            CHECK((characters.Size == 1 && characters.front() == character));
        }
        ++input.frame;
        CAPTURE(input.frame);
        const auto out = host.draw({12 + displacement.x, 12 + displacement.y},
                                   {480 + displacement.x, 300 + displacement.y}, input, {});
        CAPTURE(out.partial_frame);
        CAPTURE(out.source_gate.missing);
        surface.end(upload);
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        CHECK_FALSE(out.retried_after_gc);
        return out;
    };

    const auto initial = draw();
    REQUIRE_FALSE(initial.loading);
    REQUIRE(initial.widgets.size() == 1);
    const auto& field = initial.widgets.front().rect;
    pointer = {field[0] + field[2] / 4, field[1] + field[3] / 2};
    draw();
    draw(true);
    const auto typed = draw(false, true, 0x00e9);
    REQUIRE_FALSE(typed.loading);
    REQUIRE(typed.frames == input.frame);
    REQUIRE(typed.state_writes.size() == 1);
    CHECK(typed.state_writes.front().id == "name");
    REQUIRE(typed.state_writes.front().value == u8"\u00e9");
    input.states["name"] = typed.state_writes.front().value;

    ImGuiContext* piece = nullptr;
    {
        caliper_ui::UiPieceContextScope current(host);
        piece = ImGui::GetCurrentContext();
    }
    const ImGuiID editor = piece->InputTextState.ID;
    REQUIRE(editor != 0);
    const auto check_focus = [&] {
        CHECK(piece->ActiveId == editor);
        CHECK(ImGui::GetIO().WantTextInput);
        CHECK(caliper_ui::UiPieceInput::keyboard_captured(*ImGui::GetCurrentContext()));
    };
    check_focus();
    REQUIRE_FALSE(surface.ime_requests.empty());
    CHECK(surface.ime_requests.back().WantTextInput);

    input.states["upload"] = true;
    input.source_revision = 1;
    input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
    input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
    const auto pending = draw(false, false);
    REQUIRE(pending.loading);
    REQUIRE(pending.kept_last_good_frame);
    CHECK(pending.frames == typed.frames);
    CHECK(pending.state_writes.empty());
    check_focus();
    const int private_frame = piece->FrameCount;

    bool move_editor = false;
    SUBCASE("keeps committed text in its display frame") {}
    SUBCASE("moves the reported caret with held and promoted output") { move_editor = true; }
    const auto original_caret = surface.ime_requests.back().InputPos;
    const auto check_caret = [&] {
        const auto& ime = surface.ime_requests.back();
        CHECK(ime.WantTextInput);
        CHECK(ime.WantVisible);
        CHECK(ime.InputPos.x == original_caret.x + displacement.x);
        CHECK(ime.InputPos.y == original_caret.y + displacement.y);
    };
    if (move_editor) {
        REQUIRE(surface.ime_requests.back().WantVisible);
        displacement = {24, 12};
    }

    // The destination acknowledges the image only after this held frame ends.
    const auto held = draw(false, true, 0x00f1);
    REQUIRE(held.loading);
    REQUIRE(held.kept_last_good_frame);
    CHECK(held.source_gate.complete());
    CHECK(held.source_gate.step == 1);
    CHECK(held.frames == typed.frames);
    CHECK(held.state_writes.empty());
    CHECK(piece->FrameCount == private_frame);
    check_focus();
    if (move_editor) {
        check_caret();
        displacement = {32, 16};
    }

    const auto promoted = draw();
    REQUIRE_FALSE(promoted.loading);
    CHECK(promoted.shown_step == 1);
    CHECK(promoted.frames == typed.frames + 1);
    CHECK(promoted.state_writes.empty());
    CHECK(piece->FrameCount == private_frame);
    check_focus();
    if (move_editor) check_caret();

    const auto next = draw();
    REQUIRE_FALSE(next.loading);
    CHECK(next.frames == promoted.frames + 1);
    CHECK(next.state_writes.empty());
    CHECK(piece->FrameCount == private_frame + 1);
    check_focus();

    const auto fresh = draw(false, true, 0x00f6);
    REQUIRE_FALSE(fresh.loading);
    CHECK(fresh.frames == next.frames + 1);
    REQUIRE(fresh.state_writes.size() == 1);
    CHECK(fresh.state_writes.front().id == "name");
    CHECK(fresh.state_writes.front().value == u8"\u00e9\u00f6");
}

TEST_CASE("ui_piece: a held upload expires actions and cancels an old capture") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host, sibling;
    host.set_piece("held_actions", "held_actions", R"luau(
return { draw = function(_ctx: UiContext)
    if ui.button("Action", 120, 36) then state.set("clicked", true) end
    ui.scroll("Wheel", 180, 65, function()
        for i = 1, 20 do ui.text(tostring(i)) end
    end)
    if state.get("upload") then
        local image = sources.tensor("image")
        if image then ui.image("Image", image, { width = 128, height = 128, min = 0, max = 1 }) end
    end
end }
)luau");
    sibling.set_piece("held_neighbor", "held_neighbor", R"luau(
return { draw = function(_ctx: UiContext)
    if ui.button("Sibling", 110, 50) then state.set("clicked", true) end
end }
)luau");
    REQUIRE_MESSAGE(host.diagnostic().ok(), host.diagnostic().message);
    REQUIRE_MESSAGE(sibling.diagnostic().ok(), sibling.diagnostic().message);

    caliper_ui::UiFrameInput input;
    ImVec2 pointer{3, 3};
    bool sibling_clicked = false;
    bool host_claimed_wheel = false;
    const auto draw = [&](bool down = false, bool acknowledge = false) {
        surface.begin(pointer, down);
        const auto& destination = *ImGui::GetCurrentContext();
        host_claimed_wheel = destination.IO.MouseWheel == 0.0f &&
            std::any_of(destination.InputEventsTrail.begin(), destination.InputEventsTrail.end(),
                [](const ImGuiInputEvent& event) { return event.Type == ImGuiInputEventType_MouseWheel; });
        ++input.frame;
        caliper_ui::UiFrameInput sibling_input;
        sibling_input.frame = input.frame;
        // The sibling can collect this frame's input before the upload path runs.
        const auto next = sibling.draw({350, 70}, {480, 150}, sibling_input, {});
        sibling_clicked = wrote(next, "clicked");
        const auto out = host.draw({12, 12}, {320, 300}, input, {});
        surface.end(acknowledge);
        REQUIRE_MESSAGE(next.error.ok(), next.error.message);
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto initial = draw(false, true);
    REQUIRE_FALSE(initial.widgets.empty());
    const auto& rect = initial.widgets.front().rect;
    const ImVec2 button{rect[0] + rect[2] / 2, rect[1] + rect[3] / 2};
    pointer = button;
    draw(false, true);
    ImGuiContext* piece = nullptr;
    const ImGuiWindow* scroll = nullptr;
    {
        const caliper_ui::UiPieceContextScope scope(host);
        piece = ImGui::GetCurrentContext();
        for (const auto* window : piece->Windows)
            if (window->Active && std::string_view(window->Name).find("Wheel") != std::string_view::npos)
                scroll = window;
    }
    REQUIRE(scroll != nullptr);
    REQUIRE(scroll->ScrollMax.y > 0.0f);
    const ImVec2 scroll_center = ImFloor(scroll->InnerRect.GetCenter());
    const auto check_held = [](const caliper_ui::UiPanelDrawOutput& out) {
        REQUIRE(out.loading);
        REQUIRE(out.kept_last_good_frame);
        CHECK(out.state_writes.empty());
    };
    const auto start_upload = [&](bool down) {
        input.states["upload"] = true;
        input.source_revision = 1;
        input.bound_sources = {{"slot", "image", caliper::SourceState::ready, 1}};
        input.tensors["image"] = {{256, 256}, "f64", std::vector<double>(256 * 256, 0.5)};
        check_held(draw(down));
        const auto& textures = ImGui::GetPlatformIO().Textures;
        REQUIRE(std::any_of(textures.begin(), textures.end(), [](const ImTextureData* texture) {
            return texture->Width == 256 && texture->Height == 256 && texture->Status == ImTextureStatus_WantCreate;
        }));
    };

    bool shift_held = false;
    SUBCASE("a new inside click and the other transient actions expire") {
        start_upload(false);
        const int frame = piece->FrameCount;
        check_held(draw(true));
        check_held(draw(false));
        CHECK(piece->FrameCount == frame);
        CHECK(piece->InputEventsQueue.empty());
        CHECK_FALSE(piece->IO.MouseDown[ImGuiMouseButton_Left]);

        auto& io = ImGui::GetIO();
        io.AddKeyEvent(ImGuiMod_Shift, true);
        io.AddKeyEvent(ImGuiKey_A, true);
        check_held(draw());
        shift_held = true;
        CHECK(piece->IO.KeyShift);
        CHECK_FALSE(piece->IO.KeysData[ImGuiKey_A - ImGuiKey_NamedKey_BEGIN].Down);
        io.AddKeyEvent(ImGuiKey_A, false);
        io.AddKeyEvent(ImGuiMod_Shift, false);
        check_held(draw());
        pointer = scroll_center;
        check_held(draw());
        CHECK(piece->IO.MousePos.x == scroll_center.x);
        CHECK(piece->IO.MousePos.y == scroll_center.y);
        io.AddMouseWheelEvent(0.0f, -1.0f);
        check_held(draw());
        CHECK(host_claimed_wheel);
        CHECK(piece->IO.MouseWheel == 0.0f);
        CHECK(scroll->Scroll.y == 0.0f);
        io.AddFocusEvent(false);
        check_held(draw());
        CHECK(piece->IO.AppFocusLost);
        CHECK_FALSE(piece->IO.KeyShift);
        io.AddFocusEvent(true);
        io.AddKeyEvent(ImGuiMod_Shift, true);
        pointer = button;
        check_held(draw(false, true));
        CHECK_FALSE(piece->IO.AppFocusLost);
        CHECK(piece->IO.KeyShift);
        CHECK(piece->FrameCount == frame);
    }
    SUBCASE("an old private press keeps its owner until cancellation and release") {
        const auto pressed = draw(true, true);
        REQUIRE_FALSE(pressed.loading);
        REQUIRE_NE(piece->ActiveId, 0);
        auto& destination = *ImGui::GetCurrentContext();
        const auto* owner = caliper_ui::UiPieceInput::pointer_owner(destination);
        REQUIRE(owner != nullptr);
        start_upload(true);
        pointer = {405, 95};
        check_held(draw(true));
        CHECK(piece->ActiveId == 0);
        CHECK(caliper_ui::UiPieceInput::pointer_owner(destination) == owner);
        check_held(draw(false, true));
        CHECK(caliper_ui::UiPieceInput::pointer_owner(destination) == owner);
        CHECK_FALSE(sibling_clicked);
        pointer = button;
    }

    const int pending_frame = piece->FrameCount;
    const auto promoted = draw(false, true);
    REQUIRE_FALSE(promoted.loading);
    REQUIRE(promoted.shown_step == 1);
    CHECK(promoted.state_writes.empty());
    CHECK(piece->FrameCount == pending_frame);
    const auto resumed = draw(false, true);
    REQUIRE(resumed.frames == promoted.frames + 1);
    CHECK(resumed.state_writes.empty());
    CHECK(piece->InputEventsQueue.empty());
    CHECK(piece->IO.KeyShift == shift_held);
    CHECK(std::none_of(piece->InputEventsTrail.begin(), piece->InputEventsTrail.end(),
        [](const ImGuiInputEvent& event) {
            return event.Type == ImGuiInputEventType_MouseButton || event.Type == ImGuiInputEventType_MouseWheel ||
                (event.Type == ImGuiInputEventType_Key && event.Key.Key == ImGuiKey_A);
        }));
    CHECK(scroll->Scroll.y == 0.0f);
    CHECK_FALSE(wrote(draw(true, true), "clicked"));
    CHECK(wrote(draw(false, true), "clicked"));
}

TEST_CASE("ui_piece: simultaneous cold contexts draw text and plots") {
    std::promise<void> start;
    const auto go = start.get_future().share();
    const auto draw = [&](std::promise<void>& ready) {
        ready.set_value();
        go.wait();
        PanelSurface surface(false);
        surface.begin({3, 3}, false);
        ImGui::TextUnformatted("Cold fallback atlas");
        constexpr double samples[] = {0.0, 1.0};
        const bool plot = ImPlot::BeginPlot("Two axes", {180, 110});
        if (plot) {
            ImPlot::PlotScatter("Points", samples, samples, 2);
            ImPlot::EndPlot();
        }
        const bool plot3d = ImPlot3D::BeginPlot("Three axes", {180, 110});
        if (plot3d) {
            ImPlot3D::PlotScatter("Points", samples, samples, samples, 2);
            ImPlot3D::EndPlot();
        }
        surface.end();
        return plot && plot3d && ImGui::GetDrawData()->TotalVtxCount > 0;
    };

    std::promise<void> first_ready, second_ready;
    auto first = std::async(std::launch::async, [&] { return draw(first_ready); });
    auto second = std::async(std::launch::async, [&] { return draw(second_ready); });
    first_ready.get_future().wait();
    second_ready.get_future().wait();
    start.set_value();
    CHECK(first.get());
    CHECK(second.get());
}

// Use the GPU scene fixture's hang guard, independent of the frame clock.
template<class Draw, class Ready>
static auto draw_live_until(const Draw& draw, const Ready& ready) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    auto output = draw();
    while (!ready(output) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        output = draw();
    }
    REQUIRE(ready(output));
    return output;
}

TEST_CASE("ui_piece: live publication preserves newer state edits") {
    using namespace caliper_ui;
    PanelSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    // Without a quality budget the display does not wait for a draw, so an
    // edit can arrive between the submission and the collection.
    UiFrameLimits limits;
    limits.quality_frame_ms = 0;
    host.set_piece("probe", "probe", R"luau(
return { draw = function(_ctx: UiContext)
    local x = state.get("probe_x") :: number
    local y = state.get("probe_y") :: number
    local w = state.get("cover_width") :: number
    local h = state.get("cover_height") :: number
    ui.text("Probe")
    state.set("cover_width", w)
    state.set("cover_height", h)
    state.set("probe_x", x)
    state.set("probe_y", y)
    state.set("score_case", y * (29 - w) + x + 1)
    state.set("positions", (29 - w) * (29 - h))
end }
)luau", limits);
    UiFrameInput input;
    input.states = {{"probe_x", 9}, {"probe_y", 21}, {"cover_width", 6}, {"cover_height", 6}};
    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 250}, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto publish = [&] {
        auto out = draw_live_until(draw, [](const auto& frame) { return frame.published; });
        for (const auto& write : out.state_writes) input.states[write.id] = write.value;
        return out;
    };

    publish();
    REQUIRE(input.states["score_case"] == 493);
    REQUIRE(input.states["positions"] == 529);
    // The next draw takes the old coordinates. Edit only x before collection.
    // All non-scan writes from the stale frame drop together so related keys cannot mix.
    REQUIRE_FALSE(draw().published);
    input.states["probe_x"] = 10;
    const auto previous = publish();
    CHECK_FALSE(wrote(previous, "probe_x"));
    CHECK_FALSE(wrote(previous, "probe_y"));
    CHECK_FALSE(wrote(previous, "score_case"));
    CHECK(previous.state_writes.empty());
    CHECK(input.states["probe_x"] == 10);
    publish();
    CHECK(input.states["score_case"] == 494);

    REQUIRE_FALSE(draw().published);
    input.states["cover_width"] = 9;
    input.states["cover_height"] = 5;
    publish();
    CHECK(input.states["cover_width"] == 9);
    CHECK(input.states["cover_height"] == 5);
    publish();
    CHECK(input.states["positions"] == 480);
}

TEST_CASE("ui_piece: a live nested scrollbar preserves the last complete bound body") {
    using namespace caliper_ui;
    PanelSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_piece("live scroll", "live scroll", kScrollSource);
    UiFrameInput input;
    input.states["nested"] = true;
    UiLookColors look;
    look.text = 0xFF12AB34u;
    const auto collect = [&] {
        return draw_live_until([&] {
            surface.begin({80, 60}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {280, 162}, input, look);
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        }, [](const auto& out) { return out.published || out.partial_frame; });
    };

    REQUIRE(collect().published);
    input.bound_sources = {{"slot", "input", caliper::SourceState::ready, 1}};
    const auto shown = collect();
    REQUIRE(shown.published);
    REQUIRE(shown.shown_step == 1);
    REQUIRE(drew_color(look.text));
    REQUIRE(drew_color(ImGui::GetColorU32(ImGuiCol_ScrollbarBg)));
    input.states["empty"] = true;
    input.bound_sources.front().step = 2;
    const auto refused = collect();
    CHECK(refused.source_gate.missing == "View Frame Cache Unavailable");
    CHECK_FALSE(refused.published);
    CHECK(refused.kept_last_good_frame);
    CHECK(refused.shown_step == 1);
    CHECK(drew_color(look.text));
}

TEST_CASE("ui_piece: late collection preserves live frame quality") {
    using namespace caliper_ui;
    // CTest fixes the worker clock. Only the display clock advances after completion.
    ScopedUiClock display_clock;
    PanelSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    // A budget below one tick of the wait clock keeps the collection late:
    // the display does not wait for the draw inside its frame.
    UiFrameLimits limits;
    limits.quality_frame_ms = 1e-7;
    host.set_piece("quality", "quality", R"luau(
return { draw = function(_ctx: UiContext) ui.text("Simple frame") end }
)luau", limits);
    UiFrameInput input;
    UiLookColors look;
    look.plate = 0xFF12AB34u;
    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 250}, input, look);
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto check_frame = [&] {
        const auto out = draw_live_until(draw, [](const auto& frame) { return frame.published; });
        CHECK(out.frame_ms == 0.0);
        CHECK_FALSE(out.slow_frame);
        CHECK_FALSE(drew_color(look.plate));
    };
    check_frame();
    REQUIRE_FALSE(draw().published);
    draw_live_until([&] { return host.busy(); }, [](bool busy) { return !busy; });
    const auto budget = std::chrono::duration<double, std::milli>(limits.quality_frame_ms);
    display_clock.time += std::chrono::duration_cast<UiClock::Clock::duration>(budget) + UiClock::Clock::duration{1};
    check_frame();
}

TEST_CASE("ui_piece: live coordinate reads use the current viewport projection") {
    using namespace caliper_ui;
    PanelSurface surface;
    struct Projection final : UiPieceProjection {
        explicit Projection(float origin) : offset(origin) {}
        float offset;
        std::pair<float, float> world_to_pixels(double x, double y, double) const override {
            return {float(x) + offset, float(y)};
        }
        std::tuple<double, double, double> pixels_to_world(float x, float y, double z) const override {
            return {x - offset, y, z};
        }
    };
    struct Scene final : UiSceneProvider, UiPieceProjectionSource {
        bool owned = false;
        float offset = 0;
        BeginResult begin_viewport(std::string_view, std::string_view id, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            owned = id == "owned";
            offset = 10;
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override { offset = 20; }
        void stage_lines(std::string_view, const UiSceneLines&) override {}
        std::unique_ptr<const UiPieceProjection> piece_projection() const override {
            if (!owned) return {};
            return std::make_unique<Projection>(offset);
        }
        std::pair<float, float> world_to_pixels(double, double, double) const override {
            CHECK_FALSE(owned);
            return {31, 2};
        }
        std::tuple<double, double, double> pixels_to_world(float, float, double z) const override {
            CHECK_FALSE(owned);
            return {1, 2, z};
        }
        UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } scene;
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    host.set_piece("projection", "projection", R"luau(
return { draw = function(_ctx: UiContext)
    if scene.begin("owned", 120, 60) then
        local x = scene.world_to_pixels(1, 2)
        scene.points("anchor", {xs = {1}, ys = {2}})
        local px, py = scene.world_to_pixels(1, 2)
        local wx, wy, wz = scene.pixels_to_world(px, py, 3)
        scene.finish()
        if x == 11 and px == 21 and wx == 1 and wy == 2 and wz == 3 then state.set("updated", true) end
    end
    if scene.begin("borrowed", 120, 60) then
        local x, y = scene.world_to_pixels(1, 2)
        local wx = scene.pixels_to_world(x, y, 3)
        scene.finish()
        if x == 31 and wx == 1 then state.set("direct", true) end
    end
end }
)luau");
    UiFrameInput input;
    const auto out = draw_live_until([&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto output = host.draw({12, 12}, {300, 250}, input, {});
        surface.end();
        REQUIRE_MESSAGE(output.error.ok(), output.error.message);
        return output;
    }, [](const auto& output) { return output.published; });
    CHECK(wrote(out, "updated"));
    CHECK(wrote(out, "direct"));
}

TEST_CASE("ui_piece: a quick live draw with scene requests publishes in its display frame") {
    using namespace caliper_ui;
    struct Scene final : UiSceneProvider {
        int requests = 0;
        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            ++requests;
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override { ++requests; }
        void stage_lines(std::string_view, const UiSceneLines&) override { ++requests; }
        std::pair<float, float> world_to_pixels(double x, double y, double) const override { return {float(x), float(y)}; }
        std::tuple<double, double, double> pixels_to_world(float x, float y, double z) const override { return {x, y, z}; }
        UiSceneInput finish_viewport(ImDrawList*) override {
            ++requests;
            return {};
        }
        void abort_viewport() override {}
    };
    const char* source = R"luau(
return { draw = function(_ctx: UiContext)
    if scene.begin("axes", 120, 60) then
        scene.lines("grid", {xs = {0, 1}, ys = {0, 1}})
        scene.points("digits", {xs = {1}, ys = {2}})
        scene.lines("trajectory", {xs = {0, 2}, ys = {0, 2}})
        scene.finish()
    end
    state.set("echo", state.get("turn"))
end }
)luau";
    // Each live draw posts five renderer requests.
    const auto run = [&](double quality_frame_ms, const auto& check) {
        PanelSurface surface;
        Scene scene;
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = quality_frame_ms;
        host.set_piece("axes", "axes", source, limits);
        UiFrameInput input;
        input.states = {{"turn", 0}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        draw_live_until(draw, [](const auto& frame) { return frame.published; });
        check(scene, input, draw);
    };

    SUBCASE("the display serves all requests of a draw within the wait") {
        // The wait is long so that a sanitizer or a busy machine cannot hold the draw.
        run(10000, [](Scene& scene, UiFrameInput& input, const auto& draw) {
            for (int turn = 1; turn <= 4; ++turn) {
                input.states["turn"] = turn;
                const int before = scene.requests;
                const auto out = draw();
                REQUIRE(out.published);
                CHECK_FALSE(out.kept_last_good_frame);
                CHECK(scene.requests == before + 5);
                REQUIRE(wrote(out, "echo"));
                for (const auto& write : out.state_writes)
                    if (write.id == "echo") CHECK(write.value == turn);
            }
        });
    }
    SUBCASE("without a wait the display serves one request in each frame") {
        run(0, [](Scene& scene, UiFrameInput&, const auto& draw) {
            int draws = 0;
            const int before = scene.requests;
            draw_live_until([&] {
                const int served = scene.requests;
                auto out = draw();
                ++draws;
                CHECK(scene.requests <= served + 1);
                return out;
            }, [](const auto& frame) { return frame.published; });
            CHECK(scene.requests == before + 5);
            CHECK(draws >= 6);
        });
    }
}

TEST_CASE("ui_piece: native Stop retains output and Restart starts a new VM") {
    using namespace caliper_ui;
    PanelSurface surface;
    struct LoopScene final : UiSceneProvider {
        std::promise<std::thread::id> began;
        std::atomic<unsigned> calls{0};

        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            if (calls.fetch_add(1) == 0)
                began.set_value(std::this_thread::get_id());
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override {}
        void stage_lines(std::string_view, const UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
    } provider;
    auto began = provider.began.get_future();
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&provider);
    host.set_piece("live_stop", "live_stop", R"luau(
local first = true
return { draw = function(_ctx: UiContext)
    ui.combo("Mode", 1, {"One", "Two", "Three"})
    if ui.button("Loop", 120, 36) or state.get("loop_with_popup") then
        state.set("uncommitted", true)
        if scene.begin("attempt", 120, 60) then scene.finish() end
        while true do end
    end
    if first then
        state.set("fresh", true)
        first = false
    end
    canvas.begin("mark", 60, 40)
    canvas.rect_filled(0, 0, 50, 30, 0xFF228844)
    canvas.finish()
end }
)luau");

    UiFrameInput input;
    ImVec2 pointer{3, 3};
    const auto draw = [&](bool down = false) {
        surface.begin(pointer, down);
        ++input.frame;
        host.control_press();
        auto output = host.draw({12, 12}, {300, 250}, input, {});
        surface.end();
        REQUIRE_MESSAGE(output.error.ok(), output.error.message);
        CHECK_FALSE(wrote(output, "uncommitted"));
        return output;
    };
    const auto first = draw_live_until(draw, [](const auto& out) { return out.published; });
    CHECK(wrote(first, "fresh"));
    const auto widget_point = [](const auto& out, std::string_view label) {
        const auto item = std::find_if(out.widgets.begin(), out.widgets.end(),
            [&](const auto& widget) { return widget.label == label; });
        REQUIRE(item != out.widgets.end());
        const auto& rect = item->rect;
        return ImVec2{rect[0] + rect[2] / 2, rect[1] + rect[3] / 2};
    };
    bool popup_open = false;
    SUBCASE("a short press and release reaches the live widget in order") {
        pointer = widget_point(first, "Loop");
        draw();
        draw(true);
        draw();
    }
    SUBCASE("the held popup keeps its pixels and yields to Stop") {
        pointer = widget_point(first, "Mode");
        draw();
        draw(true);
        draw();
        draw_live_until(draw, [](const auto&) { return popup_clip().GetHeight() > 0; });
        popup_open = true;
        input.states["loop_with_popup"] = true;
    }

    const auto held = draw_live_until(draw, [&](const auto& out) {
        return out.running && began.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    });
    CHECK(began.get() == std::this_thread::get_id());
    CHECK(held.kept_last_good_frame);
    CHECK(drew_color(0xFF228844u));
    if (popup_open)
        CHECK(popup_clip().GetHeight() > 0);

    pointer = widget_point(held, "Stop");
    const auto stopped = draw(true);
    REQUIRE(stopped.stopped);
    CHECK(stopped.kept_last_good_frame);
    CHECK(stopped.state_writes.empty());
    CHECK(drew_color(0xFF228844u));
    CHECK(popup_clip().GetHeight() == 0);
    draw();

    input.states.erase("loop_with_popup");
    pointer = widget_point(stopped, "Restart");
    CHECK_FALSE(draw(true).stopped);
    draw();
    const auto fresh = draw_live_until(draw, [](const auto& out) { return out.published; });
    CHECK(wrote(fresh, "fresh"));
    CHECK_FALSE(fresh.stopped);
    CHECK(drew_color(0xFF228844u));
    CHECK(provider.calls.load() == 1);
}

TEST_CASE("ui_piece: native Stop reaches the first-load cover") {
    PanelSurface surface;
    caliper_ui::UiPanelHost host{caliper_ui::UiPanelHost::Mode::Live};
    host.set_piece("first_load", "first_load", R"luau(
while true do end
return { draw = function(_ctx: UiContext) ui.text("Unreachable") end }
)luau");
    caliper_ui::UiFrameInput input;
    input.held_mark_in_chrome = false;
    ImVec2 pointer{3, 3};
    caliper_ui::UiLookColors look;
    look.accent = 0xFF319462u;
    ImDrawList* menu_list = nullptr;
    ImRect row;
    bool clicked = false;
    const auto draw = [&](bool down = false, bool open_menu = false) {
        surface.begin(pointer, down);
        ++input.frame;
        host.control_press();
        const auto out = host.draw({12, 12}, {300, 250}, input, look);
        // The page submits its panel menu after it draws all the panels.
        if (open_menu) ImGui::OpenPopup("##panel.menu");
        if (ImGui::IsPopupOpen("##panel.menu"))
            ImGui::SetNextWindowPos({pointer.x - 12, pointer.y - 8});
        if (ImGui::BeginPopup("##panel.menu")) {
            menu_list = ImGui::GetWindowDrawList();
            if (ImGui::InvisibleButton("Remove panel", {160, 26})) {
                clicked = true;
                ImGui::CloseCurrentPopup();
            }
            row = ImRect(ImGui::GetItemRectMin(), ImGui::GetItemRectMax());
            menu_list->AddText(row.Min, IM_COL32_WHITE, "Remove panel");
            ImGui::EndPopup();
        }
        surface.end();
        CHECK_MESSAGE(out.error.ok(), out.error.message);
        CHECK_FALSE(out.published);
        CHECK_FALSE(out.kept_last_good_frame);
        return out;
    };
    draw();
    const auto held = draw();
    REQUIRE(held.running);
    REQUIRE(held.loading);
    const auto stop = std::find_if(held.widgets.begin(), held.widgets.end(),
        [](const auto& widget) { return widget.label == "Stop"; });
    REQUIRE(stop != held.widgets.end());
    const auto& rect = stop->rect;
    pointer = {rect[0] + rect[2] / 2, rect[1] + rect[3] / 2};
    SUBCASE("Stop on the uncovered chip") {}
    SUBCASE("the host menu paints above Stop and owns the overlapping press") {
        draw(false, true);
        const auto visible = draw();
        REQUIRE(visible.running);
        REQUIRE_FALSE(visible.widgets.empty());
        REQUIRE(visible.widgets.back().label == "Stop");
        const auto& button = visible.widgets.back().rect;
        REQUIRE(ImRect(button[0], button[1], button[0] + button[2], button[1] + button[3]).Contains(pointer));
        REQUIRE(row.Contains(pointer));
        const auto& lists = ImGui::GetDrawData()->CmdLists;
        const auto menu = std::find(lists.begin(), lists.end(), menu_list);
        REQUIRE(menu != lists.end());
        const auto chip = std::find_if(lists.begin(), lists.end(), [&](const ImDrawList* list) {
            return std::any_of(list->VtxBuffer.begin(), list->VtxBuffer.end(),
                [&](const ImDrawVert& vertex) { return vertex.col == look.accent; });
        });
        REQUIRE(chip != lists.end());
        CHECK(chip < menu);
        CHECK(draw(true).running);
        CHECK(draw().running);
        REQUIRE(clicked);
        draw();
    }
    const auto stopped = draw(true);
    CHECK(stopped.stopped);
    CHECK_FALSE(stopped.running);
    CHECK_FALSE(stopped.loading);
}

TEST_CASE("ui_piece: a renderer exception retires the live frame and permits restart") {
    using namespace caliper_ui;
    PanelSurface surface;
    auto* const display = ImGui::GetCurrentContext();
    auto* const plot = ImPlot::GetCurrentContext();
    auto* const plot3d = ImPlot3D::GetCurrentContext();
    struct Scene final : UiSceneProvider {
        UiPanelHost* stop_on_exception = nullptr;
        const std::map<std::string, UiKeySpaceSnapshot>* borrowed_spaces = nullptr;
        bool open = false;
        int finishes = 0;
        int commits = 0;
        int rollbacks = 0;

        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            open = true;
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override {}
        void stage_lines(std::string_view, const UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        UiSceneInput finish_viewport(ImDrawList*) override {
            if (++finishes == 1) {
                if (stop_on_exception)
                    stop_on_exception->stop();
                throw std::runtime_error("Fixture renderer failure");
            }
            open = false;
            return {};
        }
        void abort_viewport() override { open = false; }
        void set_key_spaces(const std::map<std::string, UiKeySpaceSnapshot>* spaces) override {
            borrowed_spaces = spaces;
        }
        void finish_key_mask_frame(bool commit) override {
            if (commit) ++commits;
            else ++rollbacks;
        }
    } scene;
    UiPanelHost host{UiPanelHost::Mode::Live};
    host.set_scene_provider(&scene);
    SUBCASE("a renderer failure reports its diagnostic") {}
    SUBCASE("Stop during the request takes priority over the renderer error") {
        scene.stop_on_exception = &host;
    }
    host.set_piece("renderer_failure", "renderer_failure", R"luau(
return { draw = function(_ctx: UiContext)
    state.set("attempt", true)
    if scene.begin("target", 120, 60) then
        scene.finish()
    end
    state.set("complete", true)
    ui.text("Render finished")
end }
)luau");

    UiFrameInput input;
    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 250}, input, {});
        REQUIRE(ImGui::GetCurrentContext() == display);
        REQUIRE(ImPlot::GetCurrentContext() == plot);
        REQUIRE(ImPlot3D::GetCurrentContext() == plot3d);
        CHECK(scene.borrowed_spaces == nullptr);
        surface.end();
        return out;
    };
    const auto next_result = [&] {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        auto out = draw();
        while (out.error.ok() && !out.published && !out.stopped &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            out = draw();
        }
        REQUIRE((!out.error.ok() || out.published || out.stopped));
        return out;
    };

    const auto failed = next_result();
    if (scene.stop_on_exception) {
        CHECK(failed.stopped);
        CHECK(failed.error.ok());
    } else {
        CHECK(failed.error_card);
        CHECK(failed.error.code == caliper_codes::kProgramUiError);
        CHECK(failed.error.message.find("Fixture renderer failure") != std::string::npos);
    }
    CHECK_FALSE(host.busy());
    CHECK_FALSE(failed.published);
    CHECK(failed.state_writes.empty());
    CHECK(scene.finishes == 1);
    CHECK(scene.commits == 0);
    CHECK(scene.rollbacks == 1);
    CHECK_FALSE(scene.open);

    host.restart();
    const auto restarted = next_result();
    REQUIRE_MESSAGE(restarted.error.ok(), restarted.error.message);
    CHECK(restarted.published);
    CHECK(wrote(restarted, "complete"));
    CHECK(scene.finishes == 2);
    CHECK(scene.commits == 1);
    CHECK_FALSE(scene.open);
}

TEST_CASE("ui_piece: live pick writes compare against dispatch snapshot and guard key masks") {
    using namespace caliper_ui;
    PanelSurface surface;
    struct MaskScene final : UiSceneProvider {
        int commits = 0;
        int rollbacks = 0;
        std::set<std::string> skipped;
        std::optional<UiPickData> emit_pick;

        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override {}
        void stage_lines(std::string_view, const UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        UiSceneInput finish_viewport(ImDrawList*) override {
            UiSceneInput out;
            out.pick = emit_pick;
            return out;
        }
        void abort_viewport() override {}
        void finish_key_mask_frame(bool commit) override {
            if (commit) ++commits;
            else ++rollbacks;
        }
        void skip_key_mask_merge(const std::set<std::string>& spaces) override {
            skipped.insert(spaces.begin(), spaces.end());
        }
    } scene;

    auto make_pick = [](std::string space, std::int64_t key) {
        UiPickData pk;
        pk.space = std::move(space);
        pk.key = UiPickKey::from_int(key);
        pk.keys = {*pk.key};
        pk.index = key;
        return pk;
    };

    SUBCASE("explicit picks.select drops on external edit to target space and keeps uncontested writes") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_pick_select", "live_pick_select", R"luau(
return { draw = function(_ctx: UiContext)
    ui.text("Pick")
    if state.get("do_select") then
        picks.select({ space = "items", key = 2 })
    end
end }
)luau", limits);
        UiFrameInput input;
        input.panel_id = "panel_a";
        input.states = {{"do_select", false}};
        input.key_spaces["items"].selection = make_pick("items", 0);
        input.key_spaces["items"].selection_seq = 1;
        input.key_spaces["other"].selection = make_pick("other", 10);
        input.key_spaces["other"].selection_seq = 1;

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& frame) { return frame.published; });
        };

        REQUIRE(publish().published);

        // Dispatch a frame that writes picks.select("items", 2), then externally edit "items" to key 1.
        input.states["do_select"] = true;
        REQUIRE_FALSE(draw().published);
        input.key_spaces["items"].selection = make_pick("items", 1);
        input.key_spaces["items"].selection_seq = 2;
        scene.skipped.clear();
        const int rollbacks_before = scene.rollbacks;
        const auto contested = publish();
        CHECK(contested.pick_writes.empty());
        CHECK_FALSE(contested.pick_write.has_value());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("items") == 1);

        // An uncontested pick write survives even if an unrelated space changes and "items" is hovered.
        REQUIRE_FALSE(draw().published);
        input.key_spaces["other"].selection = make_pick("other", 11);
        input.key_spaces["other"].selection_seq = 2;
        input.key_spaces["items"].hovered = make_pick("items", 99);
        input.key_spaces["items"].hover_seq = 5;
        input.key_spaces["items"].version = 9;
        scene.skipped.clear();
        const int commits_before = scene.commits;
        const auto uncontested = publish();
        REQUIRE(uncontested.pick_writes.size() == 1);
        REQUIRE(uncontested.pick_write.has_value());
        CHECK(uncontested.pick_writes.front().space == "items");
        CHECK(uncontested.pick_writes.front().fields["key"] == 2);
        CHECK(uncontested.pick_write->space == "items");
        CHECK(uncontested.pick_write->fields["key"] == 2);
        CHECK(scene.commits == commits_before + 1);
        CHECK(scene.skipped.count("other") == 1);
        CHECK(scene.skipped.count("items") == 0);
    }

    SUBCASE("clear-all pick write drops when any space changes externally") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_pick_clear_all", "live_pick_clear_all", R"luau(
return { draw = function(_ctx: UiContext)
    ui.text("Clear")
    if state.get("do_clear") then
        picks.select(nil)
    end
end }
)luau", limits);
        UiFrameInput input;
        input.panel_id = "panel_a";
        input.states = {{"do_clear", false}};
        input.key_spaces["other"].selection = make_pick("other", 10);
        input.key_spaces["other"].selection_seq = 1;

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& frame) { return frame.published; });
        };

        REQUIRE(publish().published);

        input.states["do_clear"] = true;
        REQUIRE_FALSE(draw().published);
        input.key_spaces["other"].selection = make_pick("other", 11);
        input.key_spaces["other"].selection_seq = 2;
        const auto dropped = publish();
        CHECK(dropped.pick_writes.empty());
        CHECK_FALSE(dropped.pick_write.has_value());

        // Without an external selection edit, clear-all publishes normally.
        REQUIRE_FALSE(draw().published);
        const auto kept = publish();
        REQUIRE(kept.pick_writes.size() == 1);
        REQUIRE(kept.pick_write.has_value());
        CHECK(kept.pick_writes.front().clear);
        CHECK(kept.pick_writes.front().space.empty());
        CHECK(kept.pick_write->clear);
    }

    SUBCASE("implicit mark pick from scene drops on external edit to target space") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_mark_pick", "live_mark_pick", R"luau(
return { draw = function(_ctx: UiContext)
    if scene.begin("vp", 120, 60) then
        scene.finish()
    end
    ui.text("Scene")
end }
)luau", limits);
        UiFrameInput input;
        input.panel_id = "panel_a";
        input.key_spaces["items"].selection = make_pick("items", 0);
        input.key_spaces["items"].selection_seq = 1;

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& frame) { return frame.published; });
        };

        REQUIRE(publish().published);

        scene.emit_pick = make_pick("items", 7);
        REQUIRE_FALSE(draw().published);
        input.key_spaces["items"].selection = make_pick("items", 4);
        input.key_spaces["items"].selection_seq = 2;
        scene.skipped.clear();
        const int rollbacks_before = scene.rollbacks;
        const auto stale_mark = publish();
        CHECK(stale_mark.pick_writes.empty());
        CHECK_FALSE(stale_mark.pick_write.has_value());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("items") == 1);

        // Next frame with no external edit publishes the implicit mark pick.
        REQUIRE_FALSE(draw().published);
        const auto fresh_mark = publish();
        REQUIRE(fresh_mark.pick_writes.size() == 1);
        REQUIRE(fresh_mark.pick_write.has_value());
        CHECK(fresh_mark.pick_writes.front().space == "items");
        CHECK(fresh_mark.pick_writes.front().fields["key"] == 7);
        CHECK(fresh_mark.pick_write->fields["key"] == 7);
    }

    SUBCASE("GPU mask selection edit drops stale pick write and paired state write atomically") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_mask_pick", "live_mask_pick", R"luau(
return { draw = function(_ctx: UiContext)
    local _c = picks.count("items")
    ui.text("Mask")
    if state.get("do_write") then
        picks.select({ space = "items", key = 2 })
        picks.select({ space = "extra", key = 3 })
        state.set("derived_from_pick", 123)
    end
end }
)luau", limits);
        auto make_mask = [](std::uint32_t bit_mask, std::uint32_t count, std::uint64_t version) {
            auto m = std::make_shared<caliper_pick::MaskSnapshot>();
            m->count = count;
            m->capacity = 32;
            m->version = version;
            m->bits = {bit_mask};
            return m;
        };
        UiFrameInput input;
        input.panel_id = "panel_a";
        input.states = {{"do_write", false}};
        input.key_spaces["items"].mask = make_mask(1u << 5, 1, 1);

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& frame) { return frame.published; });
        };

        REQUIRE(publish().published);

        // Mutate only the GPU mask selection bits mid-flight (key 5 -> keys 5 and 6).
        input.states["do_write"] = true;
        REQUIRE_FALSE(draw().published);
        input.key_spaces["items"].mask = make_mask((1u << 5) | (1u << 6), 2, 2);
        scene.skipped.clear();
        const int rollbacks_before = scene.rollbacks;
        const auto dropped = publish();
        CHECK(dropped.pick_writes.empty());
        CHECK_FALSE(dropped.pick_write.has_value());
        CHECK(dropped.state_writes.empty());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("items") == 1);
        CHECK(scene.skipped.count("extra") == 1);

        // Hover-only change on the GPU mask does not drop writes.
        REQUIRE_FALSE(draw().published);
        auto hover_only = make_mask((1u << 5) | (1u << 6), 2, 3);
        hover_only->hovered = 9;
        input.key_spaces["items"].mask = hover_only;
        const auto kept = publish();
        REQUIRE(kept.pick_writes.size() == 2);
        REQUIRE(kept.pick_write.has_value());
        CHECK(kept.pick_write->space == "extra");
        CHECK(kept.pick_write->fields["key"] == 3);
        CHECK(wrote(kept, "derived_from_pick"));
    }
}

TEST_CASE("ui_piece: live cmd.run commands respect dispatch snapshot") {
    using namespace caliper_ui;
    PanelSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    UiFrameLimits limits;
    limits.quality_frame_ms = 0;
    host.set_piece("live_cmd_snapshot", "live_cmd_snapshot", R"luau(
return { draw = function(_ctx: UiContext)
    local x = state.get("probe_x") :: number
    local sel = picks.selection("items")
    ui.text("Cmd")
    if state.get("emit") then
        cmd.run("run.set_param", { x = x, sel = if sel and sel.key then sel.key else -1 })
    end
end }
)luau", limits);

    auto make_pick = [](std::string space, std::int64_t key) {
        UiPickData pk;
        pk.space = std::move(space);
        pk.key = UiPickKey::from_int(key);
        pk.keys = {*pk.key};
        pk.index = key;
        return pk;
    };

    UiFrameInput input;
    input.panel_id = "cmd_panel";
    input.states = {{"probe_x", 9}, {"emit", false}, {"other_k", 1}};
    input.key_spaces["items"].selection = make_pick("items", 3);
    input.key_spaces["items"].selection_seq = 1;
    input.key_spaces["other_space"].selection = make_pick("other_space", 10);
    input.key_spaces["other_space"].selection_seq = 1;

    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 250}, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto publish = [&] {
        return draw_live_until(draw, [](const auto& frame) { return frame.published; });
    };

    REQUIRE(publish().published);

    // Editing read state key probe_x mid-flight drops cmd.run.
    input.states["emit"] = true;
    REQUIRE_FALSE(draw().published);
    input.states["probe_x"] = 10;
    const auto stale_state = publish();
    CHECK(stale_state.commands.empty());
    CHECK(stale_state.commands_queued == 0);

    // Editing read key space "items" mid-flight drops cmd.run.
    REQUIRE_FALSE(draw().published);
    input.key_spaces["items"].selection = make_pick("items", 4);
    input.key_spaces["items"].selection_seq = 2;
    const auto stale_pick = publish();
    CHECK(stale_pick.commands.empty());
    CHECK(stale_pick.commands_queued == 0);

    // Editing an unrelated unread state key and unrelated key space preserves cmd.run.
    REQUIRE_FALSE(draw().published);
    input.states["other_k"] = 99;
    input.key_spaces["other_space"].selection = make_pick("other_space", 20);
    input.key_spaces["other_space"].selection_seq = 2;
    const auto preserved = publish();
    REQUIRE(preserved.commands.size() == 1);
    CHECK(preserved.commands_queued == 1);
    CHECK(preserved.commands.front().name == "run.set_param");
    CHECK(preserved.commands.front().args["x"] == 10);
    CHECK(preserved.commands.front().args["sel"] == 4);
}

TEST_CASE("ui_piece: live scan commands keep private progress on unrelated edits and drop stale evaluations") {
    using namespace caliper_ui;
    PanelSurface surface;
    const char* kScanSource = R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("scan_active") :: boolean
    local x = state.get("probe_x") :: number
    if not active then
        ui.text("Idle")
        return
    end
    local stage = (state.get("scan_stage") :: number?) or 0
    if stage < 2 then
        state.set("scan_stage", stage + 1)
        cmd.run("run.eval", { x = x, stage = stage })
        ui.scan_progress(stage, 2)
        return
    end
    state.set("scan_result", x * 10 + stage)
    ui.text("Done")
end }
)luau";

    auto setup = [&](UiPanelHost& host, UiFrameInput& input) {
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_scan_cmd", "live_scan_cmd", kScanSource, limits);
        input.panel_id = "scan_panel";
        input.run = "run_a";
        input.cursor.live = false;
        input.cursor.step = 5;
        input.states = {{"scan_active", false}, {"probe_x", 9}, {"other_k", 0}};
    };

    SUBCASE("unrelated external edits preserve scan progress and run.eval commands") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameInput input;
        setup(host, input);
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        // Stage 0: edit unrelated key mid-stage.
        input.states["scan_active"] = true;
        REQUIRE_FALSE(draw().published);
        input.states["other_k"] = 1;
        const auto stage0 = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        REQUIRE(stage0.commands.size() == 1);
        CHECK(stage0.commands_queued == 1);
        CHECK(stage0.commands.front().name == "run.eval");
        CHECK(stage0.commands.front().args["x"] == 9);
        CHECK(stage0.commands.front().args["stage"] == 0);

        // Stage 1 is already dispatched at the end of stage0's draw; edit unrelated key again.
        input.states["other_k"] = 2;
        const auto stage1 = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        REQUIRE(stage1.commands.size() == 1);
        CHECK(stage1.commands.front().args["x"] == 9);
        CHECK(stage1.commands.front().args["stage"] == 1);

        // Final publish: edit unrelated key again; both private scan_stage and scan_result publish.
        input.states["other_k"] = 3;
        const auto done = draw_live_until(draw, [](const auto& f) { return f.published; });
        CHECK(wrote(done, "scan_stage"));
        CHECK(wrote(done, "scan_result"));
        for (const auto& w : done.state_writes) {
            if (w.id == "scan_stage") CHECK(w.value == 2);
            if (w.id == "scan_result") CHECK(w.value == 92);
        }
    }

    SUBCASE("editing a read non-scan key mid-scan drops stale run.eval") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameInput input;
        setup(host, input);
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        input.states["scan_active"] = true;
        REQUIRE_FALSE(draw().published);
        input.states["probe_x"] = 10;
        const auto dropped = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        CHECK(dropped.commands.empty());
        CHECK(dropped.commands_queued == 0);

        // Next stage runs against probe_x == 10 and emits stage 0 with x == 10.
        const auto fresh = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        REQUIRE(fresh.commands.size() == 1);
        CHECK(fresh.commands.front().args["x"] == 10);
        CHECK(fresh.commands.front().args["stage"] == 0);
    }

    SUBCASE("changing run or cursor step mid-scan drops stale run.eval") {
        for (const bool change_run : {true, false}) {
            CAPTURE(change_run);
            UiPanelHost host{UiPanelHost::Mode::Live};
            UiFrameInput input;
            setup(host, input);
            const auto draw = [&] {
                surface.begin({3, 3}, false);
                ++input.frame;
                auto out = host.draw({12, 12}, {300, 250}, input, {});
                surface.end();
                REQUIRE_MESSAGE(out.error.ok(), out.error.message);
                return out;
            };

            REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

            input.states["scan_active"] = true;
            REQUIRE_FALSE(draw().published);
            if (change_run) input.run = "run_b";
            else input.cursor.step = 6;
            const auto dropped = draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            });
            CHECK(dropped.commands.empty());
            CHECK(dropped.commands_queued == 0);
        }
    }
}

TEST_CASE("ui_piece: live state writes drop atomically without mixing related keys and keep scan keys") {
    using namespace caliper_ui;
    PanelSurface surface;

    SUBCASE("paired writes (k1, k2) never mix when k1 changes externally") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_paired_writes", "live_paired_writes", R"luau(
return { draw = function(_ctx: UiContext)
    ui.text("Paired")
    if state.get("write_pair") then
        state.set("k1", 2)
        state.set("k2", 20)
    end
end }
)luau", limits);
        UiFrameInput input;
        input.states = {{"write_pair", false}, {"k1", 1}, {"k2", 10}, {"unrelated", 0}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& f) { return f.published; });
        };

        REQUIRE(publish().published);

        input.states["write_pair"] = true;
        REQUIRE_FALSE(draw().published);
        input.states["k1"] = 3;
        const auto mixed_attempt = publish();
        CHECK(mixed_attempt.state_writes.empty());
        CHECK(input.states["k1"] == 3);
        CHECK(input.states["k2"] == 10);

        // Editing only an unrelated unread/unwritten key preserves the paired writes.
        REQUIRE_FALSE(draw().published);
        input.states["unrelated"] = 42;
        const auto clean = publish();
        CHECK(wrote(clean, "k1"));
        CHECK(wrote(clean, "k2"));
    }

    SUBCASE("read-then-write drops derived write and preserves private scan keys") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_derived_and_scan", "live_derived_and_scan", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    local k1 = state.get("k1") :: number
    state.set("k2", k1 * 10 + acc)
    ui.text("Published")
end }
)luau", limits);
        UiFrameInput input;
        input.states = {{"active", false}, {"k1", 1}, {"k2", 10}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);
        // Wait for scan stage to complete; that draw dispatches the final frame with k1 = 1, scan_acc = 7.
        REQUIRE(draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        }).held_mark);
        // Edit k1 externally before the final frame publishes.
        input.states["k1"] = 3;
        const auto out = draw_live_until(draw, [](const auto& f) { return f.published; });
        CHECK_FALSE(wrote(out, "k2"));
        REQUIRE(wrote(out, "scan_acc"));
        for (const auto& w : out.state_writes) {
            if (w.id == "scan_acc") CHECK(w.value == 7);
        }
    }
}

TEST_CASE("ui_piece: live stage-1 scan invalidation clears scan state and restarts cleanly (F1)") {
    using namespace caliper_ui;
    PanelSurface surface;

    auto make_pick = [](std::string space, std::int64_t key) {
        UiPickData pk;
        pk.space = std::move(space);
        pk.key = UiPickKey::from_int(key);
        pk.keys = {*pk.key};
        pk.index = key;
        return pk;
    };

    SUBCASE("editing probe_x, run, cursor step, param, or key space during stage 1 resets stage 0 scan keys") {
        const char* kMultiStageScan = R"luau(
return { draw = function(ctx: UiContext)
    local active = state.get("scan_active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local stage = (state.get("scan_stage") :: number?) or 0
    if stage == 0 then
        local x = state.get("probe_x") :: number
        local gain = params.get("gain") or 1
        local sel = picks.selection("items")
        local sel_key = if sel and sel.key then sel.key :: number else -1
        state.set("scan_stage", 1)
        state.set("scan_tag", x * 100 + gain * 10 + sel_key)
        cmd.run("run.eval", { run = ctx.run, stage = 0, x = x, gain = gain, sel = sel_key })
        ui.scan_progress(0, 2)
        return
    elseif stage == 1 then
        -- Stage 1 deliberately reads only scan_stage and scan_tag (not probe_x/gain/items)
        -- to verify accumulated scan read dependencies from stage 0 invalidate stage 1.
        local tag = (state.get("scan_tag") :: number?) or -1
        state.set("scan_stage", 2)
        cmd.run("run.eval", { run = ctx.run, stage = 1, tag = tag })
        ui.scan_progress(1, 2)
        return
    end
    local tag = (state.get("scan_tag") :: number?) or -1
    state.set("scan_final_tag", tag)
    ui.text("Done")
end }
)luau";

        // Modes: 0 = probe_x, 1 = run, 2 = cursor_step, 3 = param, 4 = key_space
        for (const int mode : {0, 1, 2, 3, 4}) {
            CAPTURE(mode);
            UiPanelHost host{UiPanelHost::Mode::Live};
            UiFrameLimits limits;
            limits.quality_frame_ms = 0;
            host.set_piece("live_stage1_inval", "live_stage1_inval", kMultiStageScan, limits);

            UiFrameInput input;
            input.panel_id = "scan_panel";
            input.run = "run_a";
            input.cursor.live = false;
            input.cursor.step = 5;
            input.states = {{"scan_active", false}, {"probe_x", 9}};
            input.params = {{"gain", 2.0}};
            input.key_spaces["items"].selection = make_pick("items", 3);
            input.key_spaces["items"].selection_seq = 1;

            const auto draw = [&] {
                surface.begin({3, 3}, false);
                ++input.frame;
                auto out = host.draw({12, 12}, {300, 250}, input, {});
                surface.end();
                REQUIRE_MESSAGE(out.error.ok(), out.error.message);
                return out;
            };

            REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

            // Complete Stage 0 cleanly so scan_ holds scan_stage = 1 and scan_tag = 923.
            input.states["scan_active"] = true;
            REQUIRE_FALSE(draw().published);
            const auto stage0 = draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            });
            REQUIRE(stage0.commands.size() == 1);
            CHECK(stage0.commands.front().args["stage"] == 0);
            CHECK(stage0.commands.front().args["x"] == 9);

            // Stage 1 is now in flight with Stage 0's scan_ overlaid. Inject an external edit.
            if (mode == 0) input.states["probe_x"] = 4;
            else if (mode == 1) input.run = "run_b";
            else if (mode == 2) input.cursor.step = 6;
            else if (mode == 3) input.params["gain"] = 5.0;
            else {
                input.key_spaces["items"].selection = make_pick("items", 7);
                input.key_spaces["items"].selection_seq = 2;
            }

            const auto dropped_stage1 = draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            });
            CHECK(dropped_stage1.commands.empty());
            CHECK(dropped_stage1.commands_queued == 0);

            // Next scan stage must restart cleanly from Stage 0 with the new inputs (not Stage 1 with old scan_tag).
            const auto restarted_stage0 = draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            });
            REQUIRE(restarted_stage0.commands.size() == 1);
            CHECK(restarted_stage0.commands.front().args["stage"] == 0);
            if (mode == 0) CHECK(restarted_stage0.commands.front().args["x"] == 4);
            else if (mode == 1) CHECK(restarted_stage0.commands.front().args["run"] == "run_b");
            else if (mode == 3) CHECK(restarted_stage0.commands.front().args["gain"] == 5.0);
            else if (mode == 4) CHECK(restarted_stage0.commands.front().args["sel"] == 7);

            // Stage 1 and final frame must carry the recomputed tag, never Stage 0's stale 923.
            const auto restarted_stage1 = draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            });
            REQUIRE(restarted_stage1.commands.size() == 1);
            CHECK(restarted_stage1.commands.front().args["stage"] == 1);
            const double expected_tag =
                (mode == 0 ? 4 : 9) * 100 + (mode == 3 ? 5 : 2) * 10 + (mode == 4 ? 7 : 3);
            CHECK(restarted_stage1.commands.front().args["tag"] == expected_tag);

            const auto done = draw_live_until(draw, [](const auto& f) { return f.published; });
            REQUIRE(wrote(done, "scan_final_tag"));
            for (const auto& w : done.state_writes) {
                if (w.id == "scan_final_tag") CHECK(w.value == expected_tag);
            }
        }
    }

    SUBCASE("discarding a post-scan candidate on run or cursor change clears scan state") {
        struct UploadGateScene final : UiSceneProvider {
            bool ready = true;
            bool upload_requested = false;
            std::function<bool()> end_panel_frame() override {
                upload_requested = true;
                return [this] { return ready; };
            }
            BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                       const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
                return {true, {}};
            }
            void stage_points(std::string_view, const UiScenePoints&) override {}
            void stage_lines(std::string_view, const UiSceneLines&) override {}
            std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
            std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
            UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
            void abort_viewport() override {}
        } scene;

        for (const bool change_run : {true, false}) {
            CAPTURE(change_run);
            scene.ready = true;
            scene.upload_requested = false;
            UiPanelHost host{UiPanelHost::Mode::Live};
            host.set_scene_provider(&scene);
            UiFrameLimits limits;
            limits.quality_frame_ms = 0;
            host.set_piece("live_postscan_stale", "live_postscan_stale", R"luau(
return { draw = function(ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local tag = state.get("scan_tag") :: string?
    if not tag then
        state.set("scan_tag", (ctx.run or "") .. ":" .. tostring(cursor.get().step))
        ui.scan_progress(1, 2)
        return
    end
    state.set("published_tag", tag)
    ui.text("Done " .. tag)
end }
)luau", limits);

            UiFrameInput input;
            input.panel_id = "postscan_panel";
            input.run = "run_a";
            input.cursor.live = false;
            input.cursor.step = 5;
            input.states = {{"active", false}};

            const auto draw = [&] {
                surface.begin({3, 3}, false);
                ++input.frame;
                auto out = host.draw({12, 12}, {300, 250}, input, {});
                surface.end();
                REQUIRE_MESSAGE(out.error.ok(), out.error.message);
                return out;
            };

            REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

            // Stage 0 completes with scan_tag = "run_a:5", and holds final frame upload.
            scene.upload_requested = false;
            input.states["active"] = true;
            scene.ready = false;
            REQUIRE_FALSE(draw().published);
            REQUIRE(draw_live_until(draw, [](const auto& f) {
                return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
            }).held_mark);

            // Wait deterministically until candidate_ is captured and blocked on scene.ready == false.
            const auto waiting = draw_live_until(draw, [&](const auto&) { return scene.upload_requested; });
            REQUIRE_FALSE(waiting.published);

            // Switch run or cursor step so candidate_ is discarded on the if (stale) path.
            if (change_run) input.run = "run_b";
            else input.cursor.step = 6;
            scene.ready = true;

            const auto done = draw_live_until(draw, [](const auto& f) { return f.published; });
            const std::string expected = change_run ? "run_b:5" : "run_a:6";
            REQUIRE(wrote(done, "published_tag"));
            for (const auto& w : done.state_writes) {
                if (w.id == "published_tag") CHECK(w.value == expected);
                if (w.id == "scan_tag") CHECK(w.value == expected);
            }
        }
    }
}

TEST_CASE("ui_piece: live mask rollback covers clear-all drops and GPU region gestures (F2, F3)") {
    using namespace caliper_ui;
    PanelSurface surface;
    struct RegionMaskScene final : UiSceneProvider {
        int commits = 0;
        int rollbacks = 0;
        std::set<std::string> skipped;
        std::set<std::string> mutated_spaces;

        BeginResult begin_viewport(std::string_view, std::string_view, ImVec2, ImVec2,
                                   const UiSceneOpts&, const UiCanvasInput&, const UiLookColors&) override {
            return {true, {}};
        }
        void stage_points(std::string_view, const UiScenePoints&) override {}
        void stage_lines(std::string_view, const UiSceneLines&) override {}
        std::pair<float, float> world_to_pixels(double, double, double) const override { return {}; }
        std::tuple<double, double, double> pixels_to_world(float, float, double) const override { return {}; }
        UiSceneInput finish_viewport(ImDrawList*) override { return {}; }
        void abort_viewport() override {}
        void finish_key_mask_frame(bool commit) override {
            if (commit) ++commits;
            else ++rollbacks;
        }
        void skip_key_mask_merge(const std::set<std::string>& spaces) override {
            skipped.insert(spaces.begin(), spaces.end());
        }
        std::set<std::string> mutated_key_mask_spaces() const override { return mutated_spaces; }
    } scene;

    auto make_mask = [](std::uint32_t bits, std::uint32_t count, std::uint64_t version) {
        auto m = std::make_shared<caliper_pick::MaskSnapshot>();
        m->count = count;
        m->capacity = 32;
        m->version = version;
        m->bits = {bits};
        return m;
    };

    SUBCASE("dropped clear-all pick write triggers rollback and empty-string skip-all marker (F2)") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_clear_all_mask", "live_clear_all_mask", R"luau(
return { draw = function(_ctx: UiContext)
    local k1 = state.get("k1") :: number
    ui.text("Clear " .. tostring(k1))
    if state.get("do_clear") then
        picks.select(nil)
    end
end }
)luau", limits);

        UiFrameInput input;
        input.panel_id = "clear_panel";
        input.states = {{"do_clear", false}, {"k1", 1}};
        input.key_spaces["items"].mask = make_mask(1u << 2, 1, 1);

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& f) { return f.published; });
        };

        REQUIRE(publish().published);

        // External edit hits only k1 (selection spaces unchanged) while frame emits picks.select(nil).
        input.states["do_clear"] = true;
        REQUIRE_FALSE(draw().published);
        input.states["k1"] = 2;
        scene.skipped.clear();
        const int rollbacks_before = scene.rollbacks;
        const auto dropped = publish();
        CHECK(dropped.pick_writes.empty());
        CHECK_FALSE(dropped.pick_write.has_value());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("") == 1);
    }

    SUBCASE("GPU region gesture rolls back on read state change and on external mask conflict (F3)") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        host.set_scene_provider(&scene);
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_region_mask", "live_region_mask", R"luau(
return { draw = function(_ctx: UiContext)
    local k1 = state.get("k1") :: number
    if scene.begin("vp", 120, 60) then
        scene.finish()
    end
    if state.get("emit_state") then
        state.set("derived", k1 * 10)
    end
    ui.text("Region")
end }
)luau", limits);

        UiFrameInput input;
        input.panel_id = "region_panel";
        input.states = {{"k1", 1}, {"emit_state", false}};
        input.key_spaces["items"].mask = make_mask(1u << 1, 1, 1);
        input.key_spaces["other"].mask = make_mask(1u << 4, 1, 1);

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& f) { return f.published; });
        };

        REQUIRE(publish().published);

        // Case 1: GPU region gesture mutates "items" (pick_writes empty) and read k1 changes externally.
        scene.mutated_spaces = {"items"};
        input.states["emit_state"] = true;
        REQUIRE_FALSE(draw().published);
        input.states["k1"] = 2;
        scene.skipped.clear();
        int rollbacks_before = scene.rollbacks;
        const auto state_stale = publish();
        CHECK(state_stale.state_writes.empty());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("items") == 1);

        // Case 2: GPU region gesture mutates "items" (pick_writes empty) and external GPU edit changes "items".
        REQUIRE_FALSE(draw().published);
        input.key_spaces["items"].mask = make_mask((1u << 1) | (1u << 2), 2, 2);
        scene.skipped.clear();
        rollbacks_before = scene.rollbacks;
        const auto mask_conflict = publish();
        CHECK(mask_conflict.state_writes.empty());
        CHECK(scene.rollbacks == rollbacks_before + 1);
        CHECK(scene.skipped.count("items") == 1);

        // Case 3: External edit hits only unrelated space "other" -> gesture + state write commit,
        // while "other" is skipped from mask merge.
        REQUIRE_FALSE(draw().published);
        input.key_spaces["other"].mask = make_mask(1u << 5, 1, 2);
        scene.skipped.clear();
        const int commits_before = scene.commits;
        const auto uncontested = publish();
        CHECK(wrote(uncontested, "derived"));
        CHECK(scene.commits == commits_before + 1);
        CHECK(scene.skipped.count("other") == 1);
        CHECK(scene.skipped.count("items") == 0);
    }
}

TEST_CASE("ui_piece: live scan keys separate final-frame overwrites, scan reads, and external edits (F4)") {
    using namespace caliper_ui;
    PanelSurface surface;

    SUBCASE("stale final-frame overwrite of a scan key drops while uncorrupted staged value survives") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_scan_overwrite", "live_scan_overwrite", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    local k1 = state.get("k1") :: number
    state.set("scan_acc", k1 * 100)
    state.set("k2", k1 * 10 + acc)
    ui.text("Done")
end }
)luau", limits);

        UiFrameInput input;
        input.states = {{"active", false}, {"k1", 1}, {"k2", 0}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);
        REQUIRE(draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        }).held_mark);

        // Edit k1 externally before the final frame publishes: final-frame writes (scan_acc=100, k2=17)
        // must both drop, leaving only Stage 0's uncorrupted staged scan_acc=7.
        input.states["k1"] = 3;
        const auto out = draw_live_until(draw, [](const auto& f) { return f.published; });
        CHECK_FALSE(wrote(out, "k2"));
        REQUIRE(out.state_writes.size() == 1);
        CHECK(out.state_writes.front().id == "scan_acc");
        CHECK(out.state_writes.front().value == 7);
    }

    SUBCASE("external edit to a key read during the scan stage drops staged scan keys too") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_scan_read_dep", "live_scan_read_dep", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local acc = state.get("scan_acc") :: number?
    if not acc then
        local k1 = state.get("k1") :: number
        state.set("scan_acc", k1 * 7)
        ui.scan_progress(1, 2)
        return
    end
    state.set("k2", acc + 1)
    ui.text("Done")
end }
)luau", limits);

        UiFrameInput input;
        input.states = {{"active", false}, {"k1", 1}, {"k2", 0}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);
        REQUIRE(draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        }).held_mark);

        // k1 was read in Stage 0; editing k1 before final publication must drop both k2 and scan_acc.
        input.states["k1"] = 3;
        const auto out = draw_live_until(draw, [](const auto& f) { return f.published; });
        CHECK(out.state_writes.empty());
    }

    SUBCASE("external display edit to a scan key wins over staged scan writes") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_scan_ext_edit", "live_scan_ext_edit", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local acc = state.get("scan_acc") :: number?
    if not acc then
        state.set("scan_acc", 7)
        ui.scan_progress(1, 2)
        return
    end
    state.set("observed_acc", acc)
    ui.text("Done " .. tostring(acc))
end }
)luau", limits);

        UiFrameInput input;
        input.states = {{"active", false}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);
        REQUIRE(draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        }).held_mark);

        // External display edit sets scan_acc = 99 before publication.
        input.states["scan_acc"] = 99;
        const auto dropped = draw_live_until(draw, [](const auto& f) { return f.published; });
        CHECK(dropped.state_writes.empty());

        // Next draw must observe display's scan_acc = 99 with no stale scan_ overlay.
        const auto fresh = draw_live_until(draw, [](const auto& f) { return f.published; });
        REQUIRE(wrote(fresh, "observed_acc"));
        for (const auto& w : fresh.state_writes) {
            if (w.id == "observed_acc") CHECK(w.value == 99);
        }
    }
}

TEST_CASE("ui_piece: snapshot filter avoids legacy selection and string/duplicate mask false positives (F5)") {
    using namespace caliper_ui;

    auto make_int_pick = [](std::string space, std::vector<std::int64_t> keys, std::string panel = {}) {
        UiPickData pk;
        pk.space = std::move(space);
        if (!panel.empty()) pk.panel = std::move(panel);
        for (const std::int64_t k : keys) pk.keys.push_back(UiPickKey::from_int(k));
        if (!keys.empty()) {
            pk.key = UiPickKey::from_int(keys.front());
            pk.index = keys.front();
        }
        return pk;
    };

    SUBCASE("panel switching last_pick from managed space 'other' to 'items' does not conflict on 'other'") {
        UiFrameInput before;
        before.key_spaces["other"].selection = make_int_pick("other", {10}, "panel_b");
        before.key_spaces["other"].selection_seq = 1;
        before.key_spaces["items"].selection = make_int_pick("items", {1}, "panel_a");
        before.key_spaces["items"].selection_seq = 1;
        before.selections = {
            {"panel_b", {{"space", "other"}, {"key", 10}}},
            {"panel_a", {{"space", "items"}, {"key", 1}}},
        };

        UiFrameInput now = before;
        // Panel B now selects in "items"; "other" stays unchanged in key_spaces.
        now.key_spaces["items"].selection = make_int_pick("items", {20}, "panel_b");
        now.key_spaces["items"].selection_seq = 2;
        now.selections["panel_b"] = {{"space", "items"}, {"key", 20}};

        CHECK_FALSE(selection_space_changed(
            before.key_spaces, before.selections, now.key_spaces, now.selections, "other"));
        CHECK(selection_space_changed(
            before.key_spaces, before.selections, now.key_spaces, now.selections, "items"));

        // An uncontested pick write on "other" survives filter_published_outputs.
        UiPickWrite pw;
        pw.space = "other";
        pw.fields = {{"key", 2}};
        std::vector<UiStateWrite> state_writes{{"derived_other", 42}};
        std::vector<UiPickWrite> pick_writes{pw};
        std::optional<UiPickWrite> pick_write = pw;
        std::vector<UiCursorWrite> cursor_writes;
        std::vector<UiCommandCall> commands;
        std::size_t commands_queued = 0;

        const auto res = filter_published_outputs(
            make_dispatch_snapshot(before),
            make_dispatch_snapshot(now),
            {}, {}, {"other"}, nullptr,
            state_writes, pick_writes, pick_write, cursor_writes, commands, commands_queued);
        CHECK_FALSE(res.dropped_effects);
        CHECK_FALSE(res.dropped_picks);
        CHECK_FALSE(res.key_space_conflict);
        CHECK(pick_writes.size() == 1);
        CHECK(state_writes.size() == 1);
        CHECK(res.skipped_mask_spaces.count("items") == 1);
        CHECK(res.skipped_mask_spaces.count("other") == 0);
    }

    SUBCASE("string-key CPU selection with hover-only GPU mask produces no false conflict") {
        UiFrameInput before;
        UiPickData str_pick;
        str_pick.space = "items";
        str_pick.key = UiPickKey::from_string("alpha");
        str_pick.keys = {*str_pick.key};
        before.key_spaces["items"].selection = str_pick;
        before.key_spaces["items"].selection_seq = 1;

        UiFrameInput now = before;
        auto hover_mask = std::make_shared<caliper_pick::MaskSnapshot>();
        hover_mask->version = 1;
        hover_mask->count = 0;
        hover_mask->hovered = 3;
        hover_mask->capacity = 32;
        hover_mask->bits = {0u};
        now.key_spaces["items"].mask = hover_mask;

        CHECK_FALSE(selection_space_changed(
            before.key_spaces, before.selections, now.key_spaces, now.selections, "items"));
    }

    SUBCASE("string-key CPU selection detects non-empty GPU mask conflict and checks mixed int keys (R2-F3)") {
        // String-only CPU selection conflicts with a later non-empty GPU region selection.
        {
            UiFrameInput before;
            UiPickData str_pick;
            str_pick.space = "items";
            str_pick.key = UiPickKey::from_string("alpha");
            str_pick.keys = {*str_pick.key};
            before.key_spaces["items"].selection = str_pick;
            before.key_spaces["items"].selection_seq = 1;

            UiFrameInput now = before;
            auto gpu_mask = std::make_shared<caliper_pick::MaskSnapshot>();
            gpu_mask->version = 1;
            gpu_mask->count = 1;
            gpu_mask->capacity = 32;
            gpu_mask->bits = {1u << 4};
            now.key_spaces["items"].mask = gpu_mask;

            CHECK(selection_space_changed(
                before.key_spaces, before.selections, now.key_spaces, now.selections, "items"));
        }

        // Mixed string + integer CPU selection matches mirrored integer keys and rejects mismatches.
        {
            UiFrameInput before;
            UiPickData mixed;
            mixed.space = "items";
            mixed.key = UiPickKey::from_string("alpha");
            mixed.keys = {
                UiPickKey::from_string("alpha"),
                UiPickKey::from_int(2),
                UiPickKey::from_int(5),
                UiPickKey::from_int(-1),
            };
            before.key_spaces["items"].selection = mixed;
            before.key_spaces["items"].selection_seq = 1;

            UiFrameInput now_match = before;
            auto mask_match = std::make_shared<caliper_pick::MaskSnapshot>();
            mask_match->version = 1;
            mask_match->count = 2;
            mask_match->capacity = 32;
            mask_match->bits = {(1u << 2) | (1u << 5)};
            now_match.key_spaces["items"].mask = mask_match;
            CHECK_FALSE(selection_space_changed(
                before.key_spaces, before.selections, now_match.key_spaces, now_match.selections, "items"));

            UiFrameInput now_mismatch = before;
            auto mask_mismatch = std::make_shared<caliper_pick::MaskSnapshot>();
            mask_mismatch->version = 1;
            mask_mismatch->count = 2;
            mask_mismatch->capacity = 32;
            mask_mismatch->bits = {(1u << 2) | (1u << 6)};
            now_mismatch.key_spaces["items"].mask = mask_mismatch;
            CHECK(selection_space_changed(
                before.key_spaces, before.selections, now_mismatch.key_spaces, now_mismatch.selections, "items"));

            UiFrameInput now_count = before;
            auto mask_count = std::make_shared<caliper_pick::MaskSnapshot>();
            mask_count->version = 1;
            mask_count->count = 1;
            mask_count->capacity = 32;
            mask_count->bits = {1u << 2};
            now_count.key_spaces["items"].mask = mask_count;
            CHECK(selection_space_changed(
                before.key_spaces, before.selections, now_count.key_spaces, now_count.selections, "items"));
        }
    }

    SUBCASE("duplicate integer keys in CPU selection match deduplicated GPU mask count") {
        UiFrameInput before;
        before.key_spaces["items"].selection = make_int_pick("items", {2, 2, 5, 2});
        before.key_spaces["items"].selection_seq = 1;

        UiFrameInput now = before;
        auto mask = std::make_shared<caliper_pick::MaskSnapshot>();
        mask->version = 1;
        mask->count = 2;
        mask->capacity = 32;
        mask->bits = {(1u << 2) | (1u << 5)};
        now.key_spaces["items"].mask = mask;

        CHECK_FALSE(selection_space_changed(
            before.key_spaces, before.selections, now.key_spaces, now.selections, "items"));
    }
}

TEST_CASE("ui_piece: live params.get reads and cursor_writes drop atomically (F6, F7)") {
    using namespace caliper_ui;
    PanelSurface surface;

    SUBCASE("external edit to read param drops state_writes, cursor_writes, and commands atomically") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_param_cursor", "live_param_cursor", R"luau(
return { draw = function(_ctx: UiContext)
    local gain = params.get("gain") or 0
    ui.text("Gain " .. tostring(gain))
    if state.get("emit") then
        state.set("scaled", gain * 10)
        cursor.set({ step = 7 })
        cmd.run("run.set_param", { gain = gain })
    end
end }
)luau", limits);

        UiFrameInput input;
        input.panel_id = "param_panel";
        input.states = {{"emit", false}};
        input.params = {{"gain", 2.0}, {"unused", 1.0}};
        input.cursor.has_history = true;
        input.cursor.steps = {1, 5, 7, 10};
        input.cursor.step = 5;
        input.cursor.live = false;

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };
        const auto publish = [&] {
            return draw_live_until(draw, [](const auto& f) { return f.published; });
        };

        REQUIRE(publish().published);

        // Mutate read param "gain" mid-flight: state_writes, cursor_writes, and commands all drop.
        input.states["emit"] = true;
        REQUIRE_FALSE(draw().published);
        input.params["gain"] = 3.0;
        const auto dropped = publish();
        CHECK(dropped.state_writes.empty());
        CHECK(dropped.cursor_writes.empty());
        CHECK(dropped.commands.empty());
        CHECK(dropped.commands_queued == 0);

        // Mutate only unread param "unused": all outputs survive.
        REQUIRE_FALSE(draw().published);
        input.params["unused"] = 99.0;
        const auto kept = publish();
        CHECK(wrote(kept, "scaled"));
        REQUIRE(kept.cursor_writes.size() == 1);
        CHECK(kept.cursor_writes.front().step == 7);
        REQUIRE(kept.commands.size() == 1);
        CHECK(kept.commands.front().args["gain"] == 3.0);
    }

    SUBCASE("stop and restart cancel active scan cleanly without leaking pending scan state (F7)") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_cancel_scan", "live_cancel_scan", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local stage = (state.get("scan_stage") :: number?) or 0
    if stage < 2 then
        state.set("scan_stage", stage + 1)
        cmd.run("run.eval", { stage = stage })
        ui.scan_progress(stage, 2)
        return
    end
    state.set("done_stage", stage)
    ui.text("Done")
end }
)luau", limits);

        UiFrameInput input;
        input.states = {{"active", false}};
        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        // Complete Stage 0 (scan_stage = 1 staged) and start Stage 1.
        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);
        const auto s0 = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        REQUIRE(s0.commands.size() == 1);
        CHECK(s0.commands.front().args["stage"] == 0);

        // Stop and restart while Stage 1 is in flight; scan_ and pending_scan_ must clear cleanly.
        host.stop();
        host.restart();

        const auto after_restart = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan;
        });
        REQUIRE(after_restart.commands.size() == 1);
        CHECK(after_restart.commands.front().args["stage"] == 0);
    }
}

TEST_CASE("ui_piece: live multi-stage scan records per-dependency first-touch baselines without false reset (R2-F2)") {
    using namespace caliper_ui;
    PanelSurface surface;

    auto make_pick = [](std::string space, std::int64_t key) {
        UiPickData pk;
        pk.space = std::move(space);
        pk.key = UiPickKey::from_int(key);
        pk.keys = {*pk.key};
        pk.index = key;
        return pk;
    };

    SUBCASE("changes to untouched key, param, and key space between Stage 0 and Stage 1 complete without reset") {
        UiPanelHost host{UiPanelHost::Mode::Live};
        UiFrameLimits limits;
        limits.quality_frame_ms = 0;
        host.set_piece("live_multistage_baseline", "live_multistage_baseline", R"luau(
return { draw = function(_ctx: UiContext)
    local active = state.get("active") :: boolean
    if not active then
        ui.text("Idle")
        return
    end
    local stage = (state.get("scan_stage") :: number?) or 0
    if stage == 0 then
        local ka = state.get("k_a") :: number
        state.set("scan_stage", 1)
        state.set("seen_a", ka)
        cmd.run("run.eval", { stage = 0 })
        ui.scan_progress(1, 3)
        return
    elseif stage == 1 then
        local kb = state.get("k_b") :: number
        local pb = params.get("p_b") or 0
        local sel = picks.selection("ks_b")
        local sel_key = if sel and sel.key then sel.key else -1
        state.set("scan_stage", 2)
        state.set("seen_b", kb)
        state.set("seen_p", pb)
        state.set("seen_ks", sel_key)
        cmd.run("run.eval", { stage = 1 })
        ui.scan_progress(2, 3)
        return
    end
    local seen_a = state.get("seen_a") :: number
    local seen_b = state.get("seen_b") :: number
    local seen_p = state.get("seen_p") :: number
    local seen_ks = state.get("seen_ks") :: number
    state.set("summary", seen_a * 1000 + seen_b * 10 + seen_p + seen_ks)
    ui.text("Done")
end }
)luau", limits);

        UiFrameInput input;
        input.panel_id = "live_scan_baseline_panel";
        input.run = "run_a";
        input.states = {{"active", false}, {"k_a", 1}, {"k_b", 10}};
        input.params = {{"p_b", 1.0}};
        input.key_spaces["ks_b"].selection = make_pick("ks_b", 1);
        input.key_spaces["ks_b"].selection_seq = 1;

        const auto draw = [&] {
            surface.begin({3, 3}, false);
            ++input.frame;
            auto out = host.draw({12, 12}, {300, 250}, input, {});
            surface.end();
            REQUIRE_MESSAGE(out.error.ok(), out.error.message);
            return out;
        };

        REQUIRE(draw_live_until(draw, [](const auto& f) { return f.published; }).published);

        // Dispatch Stage 0 with k_b=10, p_b=1.0, ks_b=1.
        input.states["active"] = true;
        REQUIRE_FALSE(draw().published);

        // Before Stage 0 finishes (so Stage 1 will be dispatched with the updated values),
        // update k_b, p_b, and ks_b externally. Stage 0 never touched any of them.
        input.states["k_b"] = 20;
        input.params["p_b"] = 2.0;
        input.key_spaces["ks_b"].selection = make_pick("ks_b", 3);
        input.key_spaces["ks_b"].selection_seq = 2;

        // Stage 0 completes and immediately dispatches Stage 1 with k_b=20, p_b=2.0, ks_b=3.
        const auto s0 = draw_live_until(draw, [](const auto& f) {
            return f.held_mark && f.held_stage.id == caliper::LoadStageId::scan && !f.commands.empty();
        });
        REQUIRE(s0.commands.size() == 1);
        CHECK(s0.commands.front().args["stage"] == 0);

        // Stage 1 completes, records first-touch baselines (20, 2.0, 3), and dispatches Final without resetting!
        int stage0_count = 1;
        int stage1_count = 0;
        const auto done = draw_live_until(draw, [&](const auto& f) {
            for (const auto& cmd : f.commands) {
                if (cmd.name == "run.eval") {
                    if (cmd.args["stage"] == 0) ++stage0_count;
                    if (cmd.args["stage"] == 1) ++stage1_count;
                }
            }
            return f.published;
        });
        CHECK(stage0_count == 1);
        CHECK(stage1_count == 1);
        REQUIRE(wrote(done, "summary"));
        for (const auto& w : done.state_writes) {
            if (w.id == "seen_b") CHECK(w.value == 20);
            if (w.id == "seen_p") CHECK(w.value == 2.0);
            if (w.id == "seen_ks") CHECK(w.value == 3);
            if (w.id == "summary") CHECK(w.value == 1000 + 200 + 2 + 3);
        }
    }

    SUBCASE("editing a Stage-1 first-touch dependency after Stage 1 invalidates the scan cleanly") {
        UiStagedScan scan;
        UiFrameInput stage0_in;
        stage0_in.run = "run_a";
        stage0_in.states = {{"k_a", 1}, {"k_b", 10}};
        stage0_in.params = {{"p_b", 1.0}};
        stage0_in.key_spaces["ks_b"].selection = make_pick("ks_b", 1);
        stage0_in.key_spaces["ks_b"].selection_seq = 1;

        scan.record_stage(make_dispatch_snapshot(stage0_in), {"k_a"}, {}, {}, {{"stage", 1}});

        // Edit k_b, p_b, ks_b between Stage 0 and Stage 1 before Stage 1 touches them.
        UiFrameInput stage1_in = stage0_in;
        stage1_in.states["k_b"] = 20;
        stage1_in.params["p_b"] = 2.0;
        stage1_in.key_spaces["ks_b"].selection = make_pick("ks_b", 3);
        stage1_in.key_spaces["ks_b"].selection_seq = 2;

        CHECK_FALSE(staged_scan_stale(scan, make_dispatch_snapshot(stage1_in)));
        scan.record_stage(make_dispatch_snapshot(stage1_in), {"k_b"}, {"p_b"}, {"ks_b"}, {{"stage", 2}, {"seen_b", 20}});
        CHECK_FALSE(staged_scan_stale(scan, make_dispatch_snapshot(stage1_in)));

        // Mutating k_b after Stage 1 read it must invalidate.
        UiFrameInput after_kb = stage1_in;
        after_kb.states["k_b"] = 30;
        CHECK(staged_scan_stale(scan, make_dispatch_snapshot(after_kb)));

        // Mutating p_b after Stage 1 read it must invalidate.
        UiFrameInput after_pb = stage1_in;
        after_pb.params["p_b"] = 3.0;
        CHECK(staged_scan_stale(scan, make_dispatch_snapshot(after_pb)));

        // Mutating ks_b after Stage 1 read it must invalidate with key_space_conflict.
        UiFrameInput after_ks = stage1_in;
        after_ks.key_spaces["ks_b"].selection = make_pick("ks_b", 4);
        after_ks.key_spaces["ks_b"].selection_seq = 3;
        bool ks_conflict = false;
        std::set<std::string> changed;
        CHECK(staged_scan_stale(scan, make_dispatch_snapshot(after_ks), &ks_conflict, &changed));
        CHECK(ks_conflict);
        CHECK(changed.count("ks_b") == 1);
    }
}

TEST_CASE("ui_piece: completed live draw preserves read-only run.eval across sibling display state edits") {
    using namespace caliper_ui;
    PanelSurface surface;
    UiPanelHost host{UiPanelHost::Mode::Live};
    UiFrameLimits limits;
    limits.quality_frame_ms = 0;
    host.set_piece("live_stateful_run_eval", "live_stateful_run_eval", R"luau(
local pending_tag: number? = nil
local completed_digits = 0

return { draw = function(_ctx: UiContext)
    local reply_tag = (state.get("reply_tag") :: number?) or 0
    if pending_tag ~= nil and reply_tag == pending_tag then
        completed_digits = 512
        pending_tag = nil
    end
    if completed_digits == 0 and pending_tag == nil and state.get("start_scan") then
        pending_tag = 77
        cmd.run("run.eval", { key = "scan", tag = 77 })
        cmd.run("run.set_param", { lr = 0.05 })
    end
    local land_done = state.get("sr_land_done") :: number
    state.set("sr_scan_digits", completed_digits)
    state.set("seen_land_done", land_done)
    ui.text(string.format("digits=%d land=%d", completed_digits, land_done))
end }
)luau", limits);

    UiFrameInput input;
    input.panel_id = "probe_scores";
    input.run = "run_a";
    input.cursor.live = true;
    input.states = {{"start_scan", false}, {"sr_land_done", 0}, {"reply_tag", 0}};

    const auto draw = [&] {
        surface.begin({3, 3}, false);
        ++input.frame;
        auto out = host.draw({12, 12}, {300, 250}, input, {});
        surface.end();
        REQUIRE_MESSAGE(out.error.ok(), out.error.message);
        return out;
    };
    const auto publish = [&] {
        return draw_live_until(draw, [](const auto& frame) { return frame.published; });
    };

    REQUIRE(publish().published);

    // Dispatch a completed worker draw that commits pending_tag = 77 in VM state,
    // emits run.eval + run.set_param, and reads sibling display state sr_land_done.
    input.states["start_scan"] = true;
    REQUIRE_FALSE(draw().published);
    // Sibling panel updates sr_land_done before probe_scores publishes.
    input.states["sr_land_done"] = 13;
    const auto first_pub = publish();
    CHECK(first_pub.state_writes.empty());
    REQUIRE(first_pub.commands.size() == 1);
    CHECK(first_pub.commands_queued == 1);
    CHECK(first_pub.commands.front().name == "run.eval");
    CHECK(first_pub.commands.front().args["key"] == "scan");
    CHECK(first_pub.commands.front().args["tag"] == 77);

    // Deliver the evaluation reply for tag 77: the piece completes 512 digits without stalling.
    input.states["reply_tag"] = 77;
    REQUIRE_FALSE(draw().published);
    const auto finished_pub = publish();
    bool saw_completed = false;
    for (const auto& w : finished_pub.state_writes) {
        if (w.id == "sr_scan_digits") {
            CHECK(w.value == 512);
            saw_completed = true;
        }
    }
    CHECK(saw_completed);

    // Changing run or cursor step in filter_published_outputs still drops run.eval.
    for (const bool change_run : {true, false}) {
        UiFrameInput before_in;
        before_in.run = "run_a";
        before_in.cursor.live = false;
        before_in.cursor.step = 40;
        before_in.states = {{"sr_land_done", 0}};
        UiFrameInput now_in = before_in;
        if (change_run) now_in.run = "run_b";
        else now_in.cursor.step = 41;

        std::vector<UiStateWrite> writes = {{"sr_scan_digits", 512}};
        std::vector<UiPickWrite> pick_writes;
        std::optional<UiPickWrite> pick_write;
        std::vector<UiCursorWrite> cursor_writes;
        std::vector<UiCommandCall> commands;
        UiCommandCall eval_cmd;
        eval_cmd.name = "run.eval";
        eval_cmd.args = {{"key", "scan"}, {"tag", 77}};
        commands.push_back(eval_cmd);
        std::size_t queued = commands.size();

        const auto res = filter_published_outputs(
            make_dispatch_snapshot(before_in),
            make_dispatch_snapshot(now_in),
            {"sr_land_done"}, {}, {}, nullptr,
            writes, pick_writes, pick_write, cursor_writes, commands, queued);
        CHECK(res.dropped_effects);
        CHECK(commands.empty());
        CHECK(queued == 0);
    }
}
