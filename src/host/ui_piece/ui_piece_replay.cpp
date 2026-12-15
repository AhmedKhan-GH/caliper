#include "ui_piece_replay.h"

#include "../ui/frame_textures.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace caliper_ui {
namespace {


enum class Layer { Body, Popup, Tooltip };
enum class RendererOp { None, Reset, Nearest, Linear };

struct Command {
    ImDrawCmd draw;
    RendererOp op = RendererOp::None;
};

struct CapturedList {
    ImVector<ImDrawVert> vertices;
    ImVector<ImDrawIdx> indices;
    std::vector<Command> commands;
    std::string name;
    Layer layer = Layer::Body;
    ImRect bounds;
    ImGuiWindowFlags flags = ImGuiWindowFlags_None;
    ImDrawListFlags list_flags = ImDrawListFlags_None;
    bool popup_owned = false;
};

struct Destination;

using Texture = std::shared_ptr<ImTextureData>;
using DrawListOwners = std::unordered_map<const ImDrawList*, ImGuiWindow*>;

DrawListOwners draw_list_owners(const ImGuiContext& context) {
    DrawListOwners owners;
    owners.reserve(static_cast<std::size_t>(context.Windows.Size));
    for (ImGuiWindow* window : context.Windows)
        owners.emplace(window->DrawList, window);
    return owners;
}

const ImGuiWindow* draw_root(const ImGuiWindow* window) {
    while ((window->Flags & ImGuiWindowFlags_ChildWindow) && window->ParentWindow)
        window = window->ParentWindow;
    return window;
}

Layer overlay_layer(const ImGuiWindow* window) {
    const ImGuiWindowFlags flags = draw_root(window)->Flags;
    if (flags & ImGuiWindowFlags_Tooltip)
        return Layer::Tooltip;
    if (flags & ImGuiWindowFlags_Popup)
        return Layer::Popup;
    return Layer::Body;
}

bool belongs_to_popup(const ImGuiWindow* window) {
    for (; window; window = window->ParentWindowInBeginStack)
        if (window->Flags & ImGuiWindowFlags_Popup)
            return true;
    return false;
}

bool popup_measuring(const ImGuiPopupData& popup) {
    return !popup.Window || popup.Window->HiddenFramesCannotSkipItems > 0;
}

const FrameTextures* find_frame_textures(const ImGuiContext& context) {
    for (const ImGuiContextHook& hook : context.Hooks)
        if (hook.Callback == release_frame_textures)
            return static_cast<const FrameTextures*>(hook.UserData);
    return nullptr;
}

bool capture_operation(const ImGuiPlatformIO& platform, Command& command) {
    const ImDrawCallback callback = command.draw.UserCallback;
    if (!callback)
        return true;
    if (command.draw.UserCallbackData || command.draw.UserCallbackDataSize)
        return false;

    if (callback == platform.DrawCallback_ResetRenderState
#ifndef IMGUI_DISABLE_OBSOLETE_FUNCTIONS
        || callback == ImDrawCallback_ResetRenderState
#endif
    ) {
        command.op = RendererOp::Reset;
    } else if (callback == platform.DrawCallback_SetSamplerNearest) {
        command.op = RendererOp::Nearest;
    } else if (callback == platform.DrawCallback_SetSamplerLinear) {
        command.op = RendererOp::Linear;
    } else {
        return false;
    }
    command.draw.UserCallback = nullptr;
    command.draw.TexRef = {};
    return true;
}

ImDrawCallback replay_operation(const ImGuiPlatformIO& platform, RendererOp op) {
    switch (op) {
        case RendererOp::Reset: return platform.DrawCallback_ResetRenderState;
        case RendererOp::Nearest: return platform.DrawCallback_SetSamplerNearest;
        case RendererOp::Linear: return platform.DrawCallback_SetSamplerLinear;
        case RendererOp::None: return nullptr;
    }
    return nullptr;
}

}  // namespace

struct UiPieceReplayData {
    std::weak_ptr<Destination> destination;
    std::vector<CapturedList> lists;
    std::vector<Texture> atlas_textures;
    FrameTextures textures;
    bool has_body_commands = false;
    bool retainable_body = true;
    ImGuiID popup_id = 0;
    int popup_frame = -1;
    bool measuring_popup = false;
};

namespace {

struct Placement {
    std::shared_ptr<const UiPieceReplayData> frame;
    ImVec2 origin;
    ImRect body_clip;
    ImRect surface_clip;
    bool popups_dismissed;
    bool overlays_dismissed;
};

struct ColorRefresh {
    std::weak_ptr<const void> source_frame;
    const ImDrawList* source = nullptr;
    std::weak_ptr<const UiPieceReplayData> frame;
};

struct DeleteDrawList {
    void operator()(ImDrawList* list) const { IM_DELETE(list); }
};

struct Destination {
    ImGuiContext* context = nullptr;
    std::vector<Texture> atlas_textures;
    std::vector<std::unique_ptr<Placement>> placements;
    std::vector<std::unique_ptr<ImDrawList, DeleteDrawList>> output;
    std::unordered_map<ImGuiID, ImDrawList*> controls;
    std::unordered_map<const CapturedList*, ColorRefresh> colors;

    void retire_textures() {
        for (auto it = atlas_textures.begin(); it != atlas_textures.end();) {
            ImTextureData* texture = it->get();
            if (it->use_count() == 1)
                texture->WantDestroyNextFrame = true;
            if (texture->WantDestroyNextFrame && texture->Status == ImTextureStatus_Destroyed) {
                ImGui::UnregisterUserTexture(texture);
                context->PlatformIO.Textures.find_erase(texture);
                it = atlas_textures.erase(it);
            } else {
                ++it;
            }
        }
    }

    ImDrawList* keep(ImDrawList* list) {
        output.emplace_back(list);
        return list;
    }
};

struct SourceGeneration {
    int id = 0;
    Texture shadow;
};

struct Source {
    std::weak_ptr<Destination> destination;
    std::unordered_map<ImTextureData*, SourceGeneration> generations;
    std::shared_ptr<const void> frame;
    std::unordered_set<ImGuiID> color_windows;
};

using DestinationOwner = std::shared_ptr<Destination>;

void draw_anchor(const ImDrawList*, const ImDrawCmd*) {}

ImRect translate_clip(ImRect rect, ImVec2 origin, const ImRect& limit) {
    rect.Translate(origin);
    rect.ClipWith(limit);
    rect.Max = ImMax(rect.Max, rect.Min);
    return rect;
}

bool has_area(const ImRect& rect) {
    return rect.Min.x < rect.Max.x && rect.Min.y < rect.Max.y;
}

ImDrawList* materialize(Destination& destination, const Placement& placement, const CapturedList& source) {
    auto* list = destination.keep(IM_NEW(ImDrawList)(nullptr));
    list->_OwnerName = source.name.c_str();
    list->Flags = source.list_flags;
    list->VtxBuffer = source.vertices;
    list->IdxBuffer = source.indices;

    // Same-frame scene publications can change the live colors after capture.
    // Keep those writes out of the packet used for pending and held frames.
    const auto colors = destination.colors.find(&source);
    if (colors != destination.colors.end()) {
        const ColorRefresh& refresh = colors->second;
        if (!refresh.source_frame.expired() && refresh.frame.lock() == placement.frame &&
            refresh.source->VtxBuffer.Size == list->VtxBuffer.Size) {
            for (int i = 0; i < list->VtxBuffer.Size; ++i)
                list->VtxBuffer[i].col = refresh.source->VtxBuffer[i].col;
        }
    }

    for (ImDrawVert& vertex : list->VtxBuffer) {
        vertex.pos.x += placement.origin.x;
        vertex.pos.y += placement.origin.y;
    }

    const ImRect& limit = source.layer == Layer::Body ? placement.body_clip : placement.surface_clip;
    const ImGuiPlatformIO& platform = destination.context->PlatformIO;
    list->CmdBuffer.reserve(static_cast<int>(source.commands.size()));
    for (const Command& recorded : source.commands) {
        ImDrawCmd cmd = recorded.draw;
        cmd.UserCallback = replay_operation(platform, recorded.op);
        if (!cmd.UserCallback && cmd.ElemCount == 0)
            continue;
        cmd.ClipRect = translate_clip(ImRect(cmd.ClipRect), placement.origin, limit).ToVec4();
        list->CmdBuffer.push_back(cmd);
    }
    return list;
}

void append_commands(Destination& destination, ImVector<ImDrawList*>& output,
                     ImDrawList& source, int begin, int end) {
    if (begin == end)
        return;
    if (begin == 0 && end == source.CmdBuffer.Size) {
        output.push_back(&source);
        return;
    }

    ImDrawList* part = destination.keep(source.CloneOutput());
    part->_OwnerName = source._OwnerName;
    part->CmdBuffer.resize(end - begin);
    std::copy(source.CmdBuffer.Data + begin, source.CmdBuffer.Data + end, part->CmdBuffer.Data);
    output.push_back(part);
}

// ImGui normally paints the panel's marks at the end of its last child list.
bool append_mark(ImDrawList& body, const ImDrawList& anchor) {
    if (anchor.CmdBuffer.Size < 2)
        return true;
    for (int i = 1; i < anchor.CmdBuffer.Size; ++i)
        if (anchor.CmdBuffer[i].UserCallback)
            return false;

    const bool vtx_offset = (body.Flags & ImDrawListFlags_AllowVtxOffset) != 0;
    const unsigned int base_vertex = static_cast<unsigned int>(body.VtxBuffer.Size);
    const unsigned int base_index = static_cast<unsigned int>(body.IdxBuffer.Size);
    if (!vtx_offset && base_vertex + static_cast<unsigned int>(anchor.VtxBuffer.Size) >
            std::numeric_limits<ImDrawIdx>::max())
        return false;

    body.VtxBuffer.resize(body.VtxBuffer.Size + anchor.VtxBuffer.Size);
    std::copy(anchor.VtxBuffer.begin(), anchor.VtxBuffer.end(), body.VtxBuffer.Data + base_vertex);
    body.IdxBuffer.resize(body.IdxBuffer.Size + anchor.IdxBuffer.Size);
    for (int i = 0; i < anchor.IdxBuffer.Size; ++i)
        body.IdxBuffer[base_index + i] =
            static_cast<ImDrawIdx>(anchor.IdxBuffer[i] + (vtx_offset ? 0 : base_vertex));
    for (int i = 1; i < anchor.CmdBuffer.Size; ++i) {
        ImDrawCmd command = anchor.CmdBuffer[i];
        command.IdxOffset += base_index;
        if (vtx_offset)
            command.VtxOffset += base_vertex;
        body.CmdBuffer.push_back(command);
    }
    return true;
}

void compose_anchor(Destination& destination, ImDrawList& anchor, ImVector<ImDrawList*>& body,
                    ImVector<ImDrawList*>& popups, ImVector<ImDrawList*>& tooltips) {
    int begin = 0;
    for (int i = 0; i < anchor.CmdBuffer.Size; ++i) {
        const ImDrawCmd& cmd = anchor.CmdBuffer[i];
        if (cmd.UserCallback != draw_anchor)
            continue;

        append_commands(destination, body, anchor, begin, i);
        if (!cmd.UserCallbackData) {
            begin = i + 1;
            continue;
        }
        const auto& placement = *static_cast<const Placement*>(cmd.UserCallbackData);
        ImDrawList* last_body = nullptr;
        for (const CapturedList& captured : placement.frame->lists) {
            if ((placement.popups_dismissed && captured.popup_owned) ||
                (placement.overlays_dismissed && captured.layer != Layer::Body))
                continue;
            ImDrawList* list = materialize(destination, placement, captured);
            if (list->CmdBuffer.empty())
                continue;
            switch (captured.layer) {
                case Layer::Body: body.push_back(last_body = list); break;
                case Layer::Popup: popups.push_back(list); break;
                case Layer::Tooltip: tooltips.push_back(list); break;
            }
        }
        if (last_body && i == 0 && append_mark(*last_body, anchor))
            return;
        begin = i + 1;
    }
    append_commands(destination, body, anchor, begin, anchor.CmdBuffer.Size);
}

void compose(Destination& destination) {
    if (destination.placements.empty() && destination.controls.empty())
        return;
    ImGuiContext& context = *destination.context;
    const auto owners = draw_list_owners(context);
    for (ImGuiViewportP* viewport : context.Viewports) {
        ImDrawData& data = viewport->DrawDataP;
        ImVector<ImDrawList*> body, popups, tooltips;
        int popup_at = -1;
        int tooltip_at = -1;

        for (ImDrawList* list : data.CmdLists) {
            const auto window = owners.find(list);
            const bool foreground = list == viewport->BgFgDrawLists[1];
            const Layer layer = window == owners.end() ? Layer::Body : overlay_layer(window->second);
            // Keep host popups above piece popups and the foreground above both tooltip layers.
            if (popup_at < 0 && (foreground || layer != Layer::Body))
                popup_at = body.Size;
            if (tooltip_at < 0 && (foreground || layer == Layer::Tooltip))
                tooltip_at = body.Size;
            compose_anchor(destination, *list, body, popups, tooltips);
        }
        if (popup_at < 0)
            popup_at = body.Size;
        if (tooltip_at < 0)
            tooltip_at = body.Size;

        context.IO.MetricsRenderVertices -= data.TotalVtxCount;
        context.IO.MetricsRenderIndices -= data.TotalIdxCount;
        data.CmdLists.resize(0);
        data.CmdLists.reserve(body.Size + popups.Size + tooltips.Size);
        data.TotalIdxCount = data.TotalVtxCount = 0;
        auto add = [&](ImDrawList* list) {
            data.CmdLists.push_back(list);
            data.TotalIdxCount += list->IdxBuffer.Size;
            data.TotalVtxCount += list->VtxBuffer.Size;
        };
        for (int i = 0; i <= body.Size; ++i) {
            if (i == popup_at)
                for (ImDrawList* list : popups) add(list);
            if (i == tooltip_at)
                for (ImDrawList* list : tooltips) add(list);
            if (i == popup_at) {
                const auto control = destination.controls.find(viewport->ID);
                if (control != destination.controls.end()) {
                    control->second->_PopUnusedDrawCmd();
                    add(control->second);
                }
            }
            if (i < body.Size)
                add(body[i]);
        }
        data.CmdListsCount = data.CmdLists.Size;
        context.IO.MetricsRenderVertices += data.TotalVtxCount;
        context.IO.MetricsRenderIndices += data.TotalIdxCount;
    }
}

void destination_hook(ImGuiContext*, ImGuiContextHook* hook) {
    auto* owner = static_cast<DestinationOwner*>(hook->UserData);
    if (hook->Type == ImGuiContextHookType_Shutdown) {
        delete owner;
    } else if (hook->Type == ImGuiContextHookType_RenderPost) {
        compose(**owner);
        (*owner)->colors.clear();
    } else {
        (*owner)->colors.clear();
        (*owner)->controls.clear();
        (*owner)->output.clear();
        (*owner)->placements.clear();
        (*owner)->retire_textures();
    }
}

DestinationOwner destination_state(ImGuiContext* context) {
    for (const ImGuiContextHook& hook : context->Hooks)
        if (hook.Callback == destination_hook)
            return *static_cast<DestinationOwner*>(hook.UserData);

    auto* owner = new DestinationOwner(std::make_shared<Destination>());
    (*owner)->context = context;
    ImGuiContextHook hook;
    hook.UserData = owner;
    hook.Callback = destination_hook;
    hook.Type = ImGuiContextHookType_NewFramePre;
    ImGui::AddContextHook(context, &hook);
    hook.Type = ImGuiContextHookType_RenderPost;
    ImGui::AddContextHook(context, &hook);
    hook.Type = ImGuiContextHookType_Shutdown;
    ImGui::AddContextHook(context, &hook);
    return *owner;
}

bool is_atlas_texture(const ImGuiContext& context, ImTextureData* texture) {
    for (const ImFontAtlas* atlas : context.FontAtlases)
        if (atlas->TexList.contains(texture))
            return true;
    return false;
}

void source_hook(ImGuiContext* context, ImGuiContextHook* hook) {
    auto* source = static_cast<Source*>(hook->UserData);
    if (hook->Type == ImGuiContextHookType_Shutdown) {
        delete source;
        return;
    }

    source->frame.reset();
    source->color_windows.clear();
    // The adapter owns only the destination copies. Let ImGui free the retired source records.
    for (ImFontAtlas* atlas : context->FontAtlases)
        for (ImTextureData* texture : atlas->TexList)
            if (texture->WantDestroyNextFrame)
                texture->SetTexID(ImTextureID_Invalid);

    for (auto it = source->generations.begin(); it != source->generations.end();) {
        ImTextureData* texture = it->first;
        if (!is_atlas_texture(*context, texture) || texture->UniqueID != it->second.id ||
            texture->WantDestroyNextFrame) {
            it = source->generations.erase(it);
        } else {
            ++it;
        }
    }
}

Source& source_state(ImGuiContext* context) {
    for (const ImGuiContextHook& hook : context->Hooks)
        if (hook.Callback == source_hook)
            return *static_cast<Source*>(hook.UserData);

    auto* source = new Source;
    ImGuiContextHook hook;
    hook.UserData = source;
    hook.Callback = source_hook;
    hook.Type = ImGuiContextHookType_NewFramePre;
    ImGui::AddContextHook(context, &hook);
    hook.Type = ImGuiContextHookType_Shutdown;
    ImGui::AddContextHook(context, &hook);
    return *source;
}

Texture transfer_atlas(Source& source, ImTextureData& texture, Destination& destination, bool renderer_has_textures) {
    auto& generation = source.generations[&texture];
    const bool create = !generation.shadow || generation.id != texture.UniqueID;
    if (create) {
        generation.id = texture.UniqueID;
        generation.shadow = std::make_shared<ImTextureData>();
        generation.shadow->UniqueID = texture.UniqueID;
        generation.shadow->Create(texture.Format, texture.Width, texture.Height);
        if (renderer_has_textures) {
            ImGuiContext* private_context = ImGui::GetCurrentContext();
            ImGui::SetCurrentContext(destination.context);
            ImGui::RegisterUserTexture(generation.shadow.get());
            ImGui::SetCurrentContext(private_context);
            destination.atlas_textures.push_back(generation.shadow);
        } else {
            // Headless callers inspect draw commands with a CPU texture ID.
            generation.shadow->SetTexID(reinterpret_cast<ImTextureID>(generation.shadow.get()));
        }
    }

    ImTextureData& shadow = *generation.shadow;
    if (create || texture.Status == ImTextureStatus_WantCreate) {
        std::memcpy(shadow.Pixels, texture.Pixels, static_cast<std::size_t>(texture.GetSizeInBytes()));
        shadow.UsedRect = texture.UsedRect;
        if (renderer_has_textures && shadow.Status != ImTextureStatus_WantCreate)
            ImTextureDataQueueUpload(&shadow, 0, 0, texture.Width, texture.Height);
    } else if (texture.Status == ImTextureStatus_WantUpdates) {
        for (const ImTextureRect& rect : texture.Updates) {
            ImFontAtlasTextureBlockCopy(&texture, rect.x, rect.y, &shadow, rect.x, rect.y, rect.w, rect.h);
            if (renderer_has_textures)
                ImTextureDataQueueUpload(&shadow, rect.x, rect.y, rect.w, rect.h);
        }
    }
    shadow.UseColors = texture.UseColors;
    if (!renderer_has_textures) {
        shadow.UsedRect = texture.UsedRect;
        shadow.SetStatus(ImTextureStatus_OK);
    }

    // The CPU copy completes the upload for the private atlas.
    texture.SetTexID(static_cast<ImTextureID>(1));
    texture.SetStatus(ImTextureStatus_OK);
    return generation.shadow;
}

}  // namespace

ImDrawList* UiPieceReplay::control_draw_list() {
    auto* context = ImGui::GetCurrentContext();
    auto* viewport = ImGui::GetWindowViewport();
    if (context->OpenPopupStack.empty())
        return ImGui::GetForegroundDrawList(viewport);

    // The host can submit its menus after the panels. Use their final draw
    // order, including when first load has no piece frame to replay.
    auto destination = destination_state(context);
    auto*& list = destination->controls[viewport->ID];
    if (!list) {
        list = destination->keep(IM_NEW(ImDrawList)(ImGui::GetDrawListSharedData()));
        list->_OwnerName = "##PieceControls";
        list->_ResetForNewFrame();
        list->PushTexture(context->IO.Fonts->TexRef);
        list->PushClipRect(viewport->Pos,
            ImVec2(viewport->Pos.x + viewport->Size.x, viewport->Pos.y + viewport->Size.y));
    }
    return list;
}

std::weak_ptr<const void> UiPieceReplay::track_color_updates(ImDrawList* list) {
    Source& source = source_state(ImGui::GetCurrentContext());
    if (!source.frame)
        source.frame = std::make_shared<int>();
    if (list->_OwnerName)
        source.color_windows.insert(ImHashStr(list->_OwnerName));
    return source.frame;
}

bool UiPieceReplay::capture(ImGuiWindow* body, ImVec2 content_origin, ImGuiContext* destination) {
    clear();
    const ImDrawData* draw_data = ImGui::GetDrawData();
    if (!body || !draw_data || !draw_data->Valid || !destination)
        return false;

    const ImGuiIO& io = destination->IO;
    const bool renderer_has_textures = (io.BackendFlags & ImGuiBackendFlags_RendererHasTextures) != 0;
    if (!renderer_has_textures && (io.BackendRendererName || io.BackendRendererUserData))
        return false;

    auto* context = ImGui::GetCurrentContext();
    auto captured = std::make_shared<UiPieceReplayData>();
    if (!context->OpenPopupStack.empty()) {
        const auto& popup = context->OpenPopupStack.front();
        captured->popup_id = popup.PopupId;
        captured->popup_frame = popup.OpenFrameCount;
        captured->measuring_popup = popup_measuring(popup);
    }
    Source& source = source_state(context);
    std::vector<std::pair<std::size_t, const ImDrawList*>> colors;
    const auto owners = draw_list_owners(*context);
    const ImVec2 relative(-content_origin.x, -content_origin.y);
    std::size_t body_vertices = 0;
    for (const ImDrawList* draw_list : draw_data->CmdLists) {
        const auto owner = owners.find(draw_list);
        if (owner == owners.end())
            continue;

        ImGuiWindow* window = owner->second;
        const Layer layer = overlay_layer(window);
        if (layer == Layer::Body && !ImGui::IsWindowChildOf(window, body, false, false))
            continue;

        if (source.color_windows.count(window->ID))
            colors.emplace_back(captured->lists.size(), draw_list);
        auto& list = captured->lists.emplace_back();
        list.layer = layer;
        list.popup_owned = layer == Layer::Popup || (layer == Layer::Tooltip && belongs_to_popup(window));
        list.bounds = window->OuterRectClipped;
        list.bounds.Translate(relative);
        list.flags = window->Flags;
        if (layer == Layer::Popup)
            list.flags |= ImGuiWindowFlags_Popup;
        if (layer == Layer::Tooltip)
            list.flags |= ImGuiWindowFlags_Tooltip | ImGuiWindowFlags_NoInputs;
        list.list_flags = draw_list->Flags;
        if (draw_list->_OwnerName)
            list.name = draw_list->_OwnerName;

        list.commands.reserve(static_cast<std::size_t>(draw_list->CmdBuffer.Size));
        for (const ImDrawCmd& command : draw_list->CmdBuffer) {
            if (command.ElemCount == 0 && !command.UserCallback)
                continue;
            Command recorded{command};
            if (!capture_operation(context->PlatformIO, recorded))
                return false;
            if (ImTextureData* texture = recorded.draw.TexRef._TexData)
                if (!destination->UserTextures.contains(texture) && !is_atlas_texture(*context, texture))
                    return false;
            ImRect clip(recorded.draw.ClipRect);
            clip.Translate(relative);
            recorded.draw.ClipRect = clip.ToVec4();
            list.commands.push_back(recorded);
        }

        list.vertices = draw_list->VtxBuffer;
        for (ImDrawVert& vertex : list.vertices) {
            vertex.pos.x += relative.x;
            vertex.pos.y += relative.y;
        }
        list.indices = draw_list->IdxBuffer;
        if (layer == Layer::Body) {
            body_vertices += static_cast<std::size_t>(list.vertices.Size);
            captured->has_body_commands |= !list.commands.empty();
        }
    }
    // The original retained body flattened its child lists into one index range.
    if (sizeof(ImDrawIdx) == 2 && !(io.BackendFlags & ImGuiBackendFlags_RendererHasVtxOffset))
        captured->retainable_body = body_vertices <= std::numeric_limits<ImDrawIdx>::max();

    const auto owner = destination_state(destination);
    captured->destination = owner;
    if (source.destination.lock() != owner) {
        source.generations.clear();
        source.destination = owner;
    }
    const FrameTextures* private_leases = find_frame_textures(*context);
    const FrameTextures* destination_leases = find_frame_textures(*destination);
    std::unordered_map<ImTextureData*, ImTextureData*> shadows;
    for (CapturedList& list : captured->lists) {
        for (Command& command : list.commands) {
            ImTextureRef& ref = command.draw.TexRef;
            if (ref._TexData && !destination->UserTextures.contains(ref._TexData)) {
                auto [it, inserted] = shadows.try_emplace(ref._TexData, nullptr);
                if (inserted) {
                    Texture texture = transfer_atlas(source, *ref._TexData, *owner, renderer_has_textures);
                    it->second = texture.get();
                    captured->atlas_textures.push_back(std::move(texture));
                }
                ref = it->second->GetTexRef();
            } else if (!ref._TexData && ref._TexID != ImTextureID_Invalid) {
                for (const FrameTextures* leases : {private_leases, destination_leases}) {
                    if (!leases)
                        continue;
                    const auto lease = leases->find(ref._TexID);
                    if (lease != leases->end())
                        captured->textures.insert(*lease);
                }
            }
        }
    }
    for (const auto& [index, list] : colors) {
        const ColorRefresh refresh{source.frame, list, captured};
        owner->colors.insert_or_assign(&captured->lists[index], refresh);
    }
    data_ = std::move(captured);
    return true;
}

bool UiPieceReplay::retainable() const {
    return data_ && data_->retainable_body;
}

bool UiPieceReplay::cacheable() const {
    return retainable() && data_->has_body_commands;
}

bool UiPieceReplay::belongs_to(const ImGuiContext* context) const {
    const auto destination = data_ ? data_->destination.lock() : nullptr;
    return destination && destination->context == context;
}

bool UiPieceReplay::uploads_ready() const {
    if (!data_ || data_->destination.expired())
        return false;
    return std::all_of(data_->atlas_textures.begin(), data_->atlas_textures.end(), [](const Texture& texture) {
        return texture->Status == ImTextureStatus_OK && texture->GetTexID() != ImTextureID_Invalid;
    });
}

namespace {
bool visible_window(const ImGuiWindow* anchor) {
    for (const ImGuiWindow* window = anchor; window; window = window->ParentWindow) {
        if (!window->Active || window->Hidden) return false;
        if (!(window->Flags & ImGuiWindowFlags_ChildWindow)) break;
    }
    return anchor != nullptr;
}
}  // namespace

UiPieceReplay::Anchor UiPieceReplay::reserve(ImGuiWindow* window, ImVec2 origin, ImRect clip, ImRect surface) {
    window->DrawList->AddCallback(draw_anchor, nullptr);
    // AddCallback leaves one empty command for the next item.
    return {window, origin, clip, surface, window->DrawList->CmdBuffer.Size - 2};
}

bool UiPieceReplay::Anchor::visible() const {
    return visible_window(window) && has_area(clip);
}

bool UiPieceReplay::fits(const Anchor& anchor) const {
    if (!anchor.visible() || !belongs_to(ImGui::GetCurrentContext()) || !cacheable()) return false;
    const auto& commands = anchor.window->DrawList->CmdBuffer;
    return anchor.command >= 0 && anchor.command < commands.Size &&
           commands[anchor.command].UserCallback == draw_anchor;
}

void UiPieceReplay::install(const Anchor& anchor) const {
    const auto destination = data_->destination.lock();
    if (!data_->textures.empty())
        frame_textures().insert(data_->textures.begin(), data_->textures.end());
    destination->placements.push_back(std::make_unique<Placement>(
        Placement{data_, anchor.origin, anchor.clip, anchor.surface, popups_dismissed_, overlays_dismissed_}));
    anchor.window->DrawList->CmdBuffer[anchor.command].UserCallbackData = destination->placements.back().get();
}

bool UiPieceReplay::replay(ImGuiWindow* anchor, ImVec2 content_origin, const ImRect& body_clip,
                           const ImRect& surface_clip) const {
    if (!belongs_to(ImGui::GetCurrentContext()) || !visible_window(anchor)) return false;
    if (!data_->lists.empty()) install(reserve(anchor, content_origin, body_clip, surface_clip));
    return true;
}

void UiPieceReplay::collect_overlays(ImVec2 content_origin, const ImRect& surface_clip,
                                     std::vector<UiPieceOverlay>& out) const {
    if (!data_ || data_->destination.expired() || overlays_dismissed_)
        return;
    for (const CapturedList& list : data_->lists) {
        if (list.layer == Layer::Body || (popups_dismissed_ && list.popup_owned))
            continue;
        const ImRect bounds = translate_clip(list.bounds, content_origin, surface_clip);
        if (has_area(bounds))
            out.push_back({bounds, list.flags});
    }
}

UiPiecePopup UiPieceReplay::project_popup(const ImGuiContext& piece, ImVec2 content_origin,
                                          const ImRect& surface_clip, std::vector<UiPieceOverlay>& out) {
    if (!data_ || popups_dismissed_)
        return UiPiecePopup::None;
    if (piece.OpenPopupStack.empty() || data_->popup_id != piece.OpenPopupStack.front().PopupId ||
        data_->popup_frame != piece.OpenPopupStack.front().OpenFrameCount) {
        dismiss_popups();
        return UiPiecePopup::None;
    }
    if (data_->measuring_popup) {
        return popup_measuring(piece.OpenPopupStack.front()) ? UiPiecePopup::Measuring : UiPiecePopup::None;
    }

    return recorded_popup(content_origin, surface_clip, out);
}

UiPiecePopup UiPieceReplay::recorded_popup(ImVec2 content_origin, const ImRect& surface_clip,
                                           std::vector<UiPieceOverlay>& out) const {
    if (!data_ || popups_dismissed_ || data_->popup_frame < 0)
        return UiPiecePopup::None;
    if (data_->measuring_popup) return UiPiecePopup::Measuring;
    bool visible = false;
    for (const auto& list : data_->lists) {
        if (list.layer != Layer::Popup)
            continue;
        const ImRect bounds = translate_clip(list.bounds, content_origin, surface_clip);
        if (!has_area(bounds))
            continue;
        const bool paints = std::any_of(list.commands.begin(), list.commands.end(), [&](const Command& command) {
            return command.draw.ElemCount != 0 &&
                has_area(translate_clip(ImRect(command.draw.ClipRect), content_origin, surface_clip));
        });
        if (!paints)
            continue;
        visible = true;
        if (!(list.flags & ImGuiWindowFlags_NoMouseInputs))
            out.push_back({bounds, list.flags});
    }
    return visible ? UiPiecePopup::Visible : UiPiecePopup::Clipped;
}

}  // namespace caliper_ui
