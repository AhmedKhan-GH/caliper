#include "host/desktop_menu.h"

#define GLFW_EXPOSE_NATIVE_COCOA
#include <GLFW/glfw3.h>
#include <GLFW/glfw3native.h>

#import <AppKit/AppKit.h>

#include <imgui.h>
#include <imgui_internal.h>

#include <algorithm>
#include <deque>
#include <utility>

namespace {

using Action = caliper_host::DesktopMenu::Action;
constexpr NSEventModifierFlags command_mask = NSEventModifierFlagCommand;
constexpr NSEventModifierFlags shift_mask = NSEventModifierFlagShift;
constexpr NSEventModifierFlags chord_mask = command_mask | shift_mask |
    NSEventModifierFlagOption | NSEventModifierFlagControl;

struct Binding {
    NSString* title;
    unichar equivalent;
    NSEventModifierFlags modifiers;
    ImGuiKey key;
};

const Binding bindings[] = {
    {@"Settings…", ',', command_mask, ImGuiKey_Comma},
    {@"Open Project…", NSF2FunctionKey, 0, ImGuiKey_F2},
    {@"New Instrument", NSF3FunctionKey, 0, ImGuiKey_F3},
    {@"Attach Session…", NSF4FunctionKey, 0, ImGuiKey_F4},
    {@"Live Page", NSF5FunctionKey, 0, ImGuiKey_F5},
    {@"Undo", 'z', command_mask, ImGuiKey_Z},
    {@"Redo", 'z', command_mask | shift_mask, ImGuiKey_Z},
    {@"Command", 'k', command_mask, ImGuiKey_K},
    {@"Save", 's', command_mask, ImGuiKey_S},
    {@"Close Window", 'w', command_mask, ImGuiKey_W},
    {@"Find", 'f', command_mask, ImGuiKey_F},
    {@"Zoom In", '=', command_mask, ImGuiKey_Equal},
    {@"Zoom Out", '-', command_mask, ImGuiKey_Minus},
    {@"Actual Size", '0', command_mask, ImGuiKey_0},
};

const Binding& binding(Action action) { return bindings[static_cast<int>(action)]; }

struct Selection {
    Action action;
    ImGuiID active_item;
};

// Keep a click's chord separate from real input already in the frame. ImGui's
// input queue processes the press before the release and modifier restoration.
void queue_chord(const Binding& chord) {
    ImGuiIO& io = ImGui::GetIO();
    const ImGuiKey command = io.ConfigMacOSXBehaviors ? ImGuiMod_Ctrl : ImGuiMod_Super;
    ImGuiKeyChord mods = ImGuiMod_None;
    if (chord.modifiers & command_mask) mods |= command;
    if (chord.modifiers & shift_mask) mods |= ImGuiMod_Shift;

    const ImGuiKeyChord before = io.KeyMods;
    const auto set_modifiers = [&](ImGuiKeyChord desired) {
        if ((before ^ mods) & ImGuiMod_Ctrl)
            io.AddKeyEvent(io.ConfigMacOSXBehaviors ? ImGuiMod_Super : ImGuiMod_Ctrl, desired & ImGuiMod_Ctrl);
        if ((before ^ mods) & ImGuiMod_Super)
            io.AddKeyEvent(io.ConfigMacOSXBehaviors ? ImGuiMod_Ctrl : ImGuiMod_Super, desired & ImGuiMod_Super);
        if ((before ^ mods) & ImGuiMod_Shift)
            io.AddKeyEvent(ImGuiMod_Shift, desired & ImGuiMod_Shift);
        if ((before ^ mods) & ImGuiMod_Alt)
            io.AddKeyEvent(ImGuiMod_Alt, desired & ImGuiMod_Alt);
    };
    set_modifiers(mods);
    io.AddKeyEvent(chord.key, true);
    io.AddKeyEvent(chord.key, false);
    set_modifiers(before);
}

}  // namespace

@interface CaliperDesktopMenuTarget : NSObject <NSMenuItemValidation> {
@public
    __weak NSWindow* window;
    caliper_host::DesktopMenu::Enabled enabled;
    std::deque<Selection> pending;
}
- (BOOL)hasActiveWindow;
- (void)selectItem:(NSMenuItem*)item;
@end

@implementation CaliperDesktopMenuTarget
- (BOOL)hasActiveWindow {
    NSWindow* host = window;
    return host.isVisible && NSApp.isActive && NSApp.keyWindow == host && !NSApp.modalWindow &&
           !host.attachedSheet && host.firstResponder == host.contentView;
}

- (BOOL)validateMenuItem:(NSMenuItem*)item {
    return [self hasActiveWindow] && enabled(static_cast<Action>(item.tag));
}

- (void)selectItem:(NSMenuItem*)item {
    if (![self validateMenuItem:item]) return;
    const Action action = static_cast<Action>(item.tag);
    NSEvent* event = NSApp.currentEvent;
    if (event.type == NSEventTypeKeyDown && (!event.window || event.window == window) &&
        (event.modifierFlags & chord_mask) == item.keyEquivalentModifierMask &&
        [event.charactersIgnoringModifiers.lowercaseString isEqualToString:item.keyEquivalent.lowercaseString]) {
        // AppKit consumes this key equivalent. Give the original event to the
        // same responder that receives the other GLFW key presses and releases.
        [window.contentView keyDown:event];
        return;
    }
    if (event.type == NSEventTypeKeyDown && event.isARepeat) return;
    pending.push_back({action, ImGui::GetActiveID()});
}
@end

namespace caliper_host {

struct DesktopMenu::Impl {
    CaliperDesktopMenuTarget* target = [CaliperDesktopMenuTarget new];
    NSMutableArray<NSMenuItem*>* installed = [NSMutableArray new];

    NSMenuItem* item(Action action) {
        const auto& chord = binding(action);
        NSString* equivalent = [NSString stringWithCharacters:&chord.equivalent length:1];
        NSMenuItem* item = [[NSMenuItem alloc] initWithTitle:chord.title
                                                    action:@selector(selectItem:) keyEquivalent:equivalent];
        item.target = target;
        item.tag = static_cast<int>(action);
        item.keyEquivalentModifierMask = chord.modifiers;
        item.allowsAutomaticKeyEquivalentLocalization = NO;
        return item;
    }

    NSMenu* submenu(NSMenu* bar, NSString* title) {
        NSMenuItem* item = [[NSMenuItem alloc] initWithTitle:title action:nullptr keyEquivalent:@""];
        NSMenu* menu = [[NSMenu alloc] initWithTitle:title];
        item.submenu = menu;
        NSMenu* window_menu = NSApp.windowsMenu;
        const NSInteger window_index = window_menu ? [bar indexOfItemWithSubmenu:window_menu] : -1;
        [bar insertItem:item atIndex:window_index < 0 ? bar.numberOfItems : window_index];
        [installed addObject:item];
        return menu;
    }
};

DesktopMenu::DesktopMenu(GLFWwindow* window, Enabled enabled)
    : impl_(std::make_unique<Impl>()) {
    @autoreleasepool {
        NSMenu* bar = NSApp.mainMenu;
        if (!bar.numberOfItems) return;
        impl_->target->window = glfwGetCocoaWindow(window);
        impl_->target->enabled = std::move(enabled);

#if CALIPER_WITH_BUILDER
        if (NSMenu* app = [bar itemAtIndex:0].submenu) {
            NSMenu* services_menu = NSApp.servicesMenu;
            const NSInteger services = services_menu ? [app indexOfItemWithSubmenu:services_menu] : -1;
            const NSInteger index = services < 0 ? app.numberOfItems : services;
            NSMenuItem* settings = impl_->item(Action::settings);
            NSMenuItem* separator = [NSMenuItem separatorItem];
            [app insertItem:settings atIndex:index];
            [app insertItem:separator atIndex:index + 1];
            [impl_->installed addObjectsFromArray:@[settings, separator]];
        }
#endif

        NSMenu* file = impl_->submenu(bar, @"File");
        [file addItem:impl_->item(Action::open_project)];
#if CALIPER_WITH_BUILDER
        [file addItem:impl_->item(Action::new_instrument)];
#endif
        [file addItem:impl_->item(Action::attach_session)];
#if CALIPER_WITH_BUILDER
        [file addItem:impl_->item(Action::save)];
#endif
        [file addItem:impl_->item(Action::close)];

        NSMenu* edit = impl_->submenu(bar, @"Edit");
        [edit addItem:impl_->item(Action::undo)];
        [edit addItem:impl_->item(Action::redo)];
        [edit addItem:impl_->item(Action::find)];

        NSMenu* view = impl_->submenu(bar, @"View");
        [view addItem:impl_->item(Action::command)];
        [view addItem:impl_->item(Action::live_page)];
        [view addItem:[NSMenuItem separatorItem]];
        [view addItem:impl_->item(Action::zoom_in)];
        [view addItem:impl_->item(Action::zoom_out)];
        [view addItem:impl_->item(Action::zoom_reset)];
    }
}

DesktopMenu::~DesktopMenu() {
    @autoreleasepool {
        for (NSMenuItem* item in impl_->installed) [item.menu removeItem:item];
    }
}

void DesktopMenu::dispatch() {
    auto& pending = impl_->target->pending;
    if (pending.empty()) return;
    const auto& events = ImGui::GetCurrentContext()->InputEventsQueue;
    if (![impl_->target hasActiveWindow] ||
        std::any_of(events.begin(), events.end(), [](const auto& event) {
            return event.Type == ImGuiInputEventType_Focus && !event.AppFocused.Focused;
        })) {
        pending.clear();
        return;
    }
    if (std::any_of(events.begin(), events.end(), [](const auto& event) {
            return event.Type != ImGuiInputEventType_MousePos;
        })) return;

    const auto selection = pending.front();
    pending.pop_front();
    const auto& chord = binding(selection.action);
    if (selection.active_item == ImGui::GetActiveID() && impl_->target->enabled(selection.action) &&
        !ImGui::IsKeyDown(chord.key))
        queue_chord(chord);
}

}  // namespace caliper_host
