// webgpu_backend.h: the WebGPU backend of the graphics layer (src/host/gfx/gfx.h), on the
// standard webgpu.h. In the browser it runs on Emscripten's emdawnwebgpu port; the same source is
// meant to compile against Dawn natively later (design/renderer-core.md, step 9).
//
// It borrows the device and queue of the renderer that made it (WebGpuRenderer keeps them and
// draws ImGui on them), so the layer never creates a second device. webgpu_backend.cpp opens with
// the mapping of each hook onto webgpu.h.
#pragma once

#include "gfx/gfx.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include(<webgpu/webgpu.h>)
#define CALIPER_HAVE_WEBGPU_HEADER 1
#include <webgpu/webgpu.h>
#endif
#endif

namespace caliper_gfx {

// Raw adapter or device limits read from WebGPU, kept backend-neutral so native tests can verify
// limit resolution without webgpu.h.
struct WebGpuAdapterLimits {
    uint32_t max_texture_dimension_2d = 8192;
    uint32_t max_bind_groups = 4;
    uint32_t max_dynamic_uniform_buffers = 8;
    uint32_t max_storage_buffers_per_stage = 8;
    uint32_t max_storage_buffers_in_vertex_stage = 8;
    uint64_t max_uniform_buffer_binding_size = 65536;
    uint64_t max_storage_buffer_binding_size = 134217728;
    uint64_t max_buffer_size = 268435456;
    uint32_t min_uniform_buffer_offset_alignment = 256;
    uint32_t min_storage_buffer_offset_alignment = 256;
    uint32_t max_vertex_buffers = 8;
    uint32_t max_vertex_attributes = 16;
    uint32_t max_vertex_stride = 2048;
    uint32_t max_color_attachments = 8;
};

// Maps the adapter's real WebGPU limits to caliper_gfx::Limits. Only max_bind_groups and
// max_vertex_buffers are clamped, because gfx.h stores those slots in fixed C arrays.
inline Limits resolve_webgpu_limits(const WebGpuAdapterLimits& a) {
    const Limits d;
    Limits o;
    o.max_texture_dimension_2d = a.max_texture_dimension_2d;
    o.max_bind_groups = std::min(kMaxBindGroups, a.max_bind_groups);
    o.max_dynamic_uniform_buffers = a.max_dynamic_uniform_buffers;
    o.max_storage_buffers_per_stage = a.max_storage_buffers_per_stage;
    o.max_storage_buffers_in_vertex_stage = a.max_storage_buffers_in_vertex_stage;
    o.max_uniform_buffer_binding_size = uint32_t(std::min<uint64_t>(UINT32_MAX, a.max_uniform_buffer_binding_size));
    o.max_storage_buffer_binding_size = a.max_storage_buffer_binding_size;
    o.max_buffer_size = a.max_buffer_size;
    o.min_uniform_buffer_offset_alignment =
        std::max(d.min_uniform_buffer_offset_alignment, a.min_uniform_buffer_offset_alignment);
    o.min_storage_buffer_offset_alignment =
        std::max(d.min_storage_buffer_offset_alignment, a.min_storage_buffer_offset_alignment);
    o.max_vertex_buffers = std::min(kMaxVertexBuffers, a.max_vertex_buffers);
    o.max_vertex_attributes = a.max_vertex_attributes;
    o.max_vertex_stride = a.max_vertex_stride;
    o.max_color_attachments = a.max_color_attachments;
    return o;
}

#if defined(CALIPER_HAVE_WEBGPU_HEADER)

class WebGpuBackend final : public Backend {
public:
    // The device and queue stay the caller's; the backend adds a reference to each and releases it
    // when it is destroyed. adapter is the text Caps::adapter reports. Limits are read from the
    // device and report the adapter's real limits (clamping only the layer's fixed bind-group and
    // vertex-buffer slot arrays); on a compatibility-mode device they are the compatibility limits.
    static std::unique_ptr<WebGpuBackend> create(WGPUDevice device, WGPUQueue queue, const char* adapter);
    // Queries adapter for its real limits and writes the fields this backend and compute programs
    // use into required_out, leaving all other fields undefined. Returns false on query failure.
    static bool fill_required_limits(WGPUAdapter adapter, WGPULimits* required_out);
    ~WebGpuBackend() override;

    // The texture views of textures destroyed since the last call. A destroyed texture's view is
    // kept to the end of the frame, because imgui_impl_wgpu keys its per-frame bind groups by the
    // view's address (the renderer calls this after it recorded and submitted ImGui's frame).
    void release_retired();
    size_t retired_view_count() const { return retired_views_.size(); }

    // Destroys every buffer currently held in the spare reuse pool.
    void shrink_spare_pool();

    // What the backend holds, for the module's counters: live layer buffers, and released buffers
    // kept for reuse (at most spare_pool_limit_ bytes and kSparePoolCount buffers).
    size_t live_buffer_count() const;
    size_t spare_buffer_count() const { return spare_.size(); }
    uint64_t spare_bytes() const { return spare_bytes_; }
    uint64_t spare_pool_limit() const { return spare_pool_limit_; }
    uint64_t arena_capacity() const { return arena_cap_; }

    // WebGPU reports the validation of a shader module or pipeline asynchronously, so a hook
    // cannot refuse it at once. Each such error lands here when the browser reports it.
    const std::vector<std::string>& device_errors() const { return *errors_; }
    bool compatibility() const { return compat_; }

    static constexpr uint64_t kSparePoolFloorBytes = 64ull << 20;
    static constexpr uint64_t kSparePoolBytes = kSparePoolFloorBytes;   // backward-compatible alias
    static constexpr size_t kSparePoolCount = 16;
    static constexpr uint64_t kMinCapacity = 4096;             // buffers are rounded up to a power of two

protected:
    bool on_create_buffer(uint32_t slot, const BufferDesc& d, std::string* error) override;
    bool on_create_texture(uint32_t slot, const TextureDesc& d, std::string* error) override;
    bool on_create_sampler(uint32_t slot, const SamplerDesc& d, std::string* error) override;
    bool on_create_program(uint32_t slot, const ProgramDesc& d, std::string* error) override;
    bool on_create_render_pipeline(uint32_t slot, const RenderPipelineDesc& d, std::string* error) override;
    bool on_create_compute_pipeline(uint32_t slot, const ComputePipelineDesc& d, std::string* error) override;
    bool on_create_bind_group(uint32_t slot, const BindGroupDesc& d, std::string* error) override;
    void on_destroy(uint64_t handle) override;
    void on_write_buffer(uint32_t slot, uint64_t offset, const void* data, uint64_t size, bool in_use) override;
    bool on_write_texture(uint32_t slot, const void* data, uint32_t row_pitch, bool in_use,
                          std::string* error) override;
    void* on_mapped(uint32_t slot) override;
    bool on_import_buffer(uint32_t slot, const ExternalBuffer& ext, ImportResult* r) override;
    bool on_import_texture(uint32_t slot, const ExternalTexture& ext, ImportResult* r) override;
    bool on_submit(Serial s, const Frame& frame, Stats* stats, std::string* error) override;
    bool on_wait(Serial s) override;
    bool on_read_texture(Serial s, uint32_t readback_slot, uint32_t texture_slot, uint32_t x, uint32_t y,
                         uint32_t w, uint32_t h, std::string* error) override;
    void on_take_readback(uint32_t readback_slot, std::vector<uint8_t>* out) override;
    uint64_t on_imgui_texture_id(uint32_t slot) override;

private:
    WebGpuBackend(WGPUDevice device, WGPUQueue queue, const Caps& caps, bool compat);

    struct Buf {
        WGPUBuffer buffer = nullptr;
        uint64_t size = 0;        // what the layer asked for
        uint64_t capacity = 0;    // what the GPU buffer holds
        WGPUBufferUsage usage = 0;
    };
    struct Tex {
        WGPUTexture texture = nullptr;
        WGPUTextureView view = nullptr;
        uint32_t w = 0, h = 0;
        Format format = Format::RGBA8Unorm;
    };
    struct Prog {
        WGPUShaderModule module = nullptr;
        WGPUBindGroupLayout groups[kMaxBindGroups] = {};
        WGPUPipelineLayout layout = nullptr;
        std::vector<BindingDesc> bindings;   // sorted by (group, binding)
        uint8_t group_mask = 0;              // the groups the program declares
        std::vector<EntryDesc> entries;      // names point into the caller's ProgramDesc table
    };
    struct Pipe {
        WGPURenderPipeline render = nullptr;
        WGPUComputePipeline compute = nullptr;
        // The program's groups, copied at creation: the program may be released while its
        // pipelines live, and its slot taken by another program.
        uint8_t group_mask = 0;
        uint8_t vertex_layout_count = 0;
    };
    struct Group {
        WGPUBindGroup group = nullptr;
        WGPUBindGroupLayout layout = nullptr;   // a reference of its own
        uint32_t program_slot = 0;
        uint32_t index = 0;
        // Its dynamic bindings in binding order, and which of them bind the arena: the draw's
        // dynamic offsets of those are rebased onto the pass's slice of the arena buffer.
        uint8_t dynamic_count = 0;
        bool dynamic_arena[kMaxBindingsPerGroup] = {};
        bool uses_arena = false;
        BindGroupDesc desc;       // kept to rebuild it when the arena buffer grows
    };
    struct Pending {              // a readback: its staging buffer, then its tight bytes
        WGPUBuffer staging = nullptr;
        uint32_t w = 0, h = 0, bpp = 0, row_pitch = 0;
        uint32_t x = 0, y = 0;    // the region's corner in the staging rows (a depth texture is copied whole)
        std::vector<uint8_t> bytes;
        bool ready = false;
    };

    template <class T> static T* at(std::vector<T>& v, uint32_t slot);
    template <class T> static T& grow(std::vector<T>& v, uint32_t slot);
    WGPUBuffer acquire_buffer(uint64_t size, WGPUBufferUsage usage, uint64_t* capacity, const char* label);
    void retire_buffer(Buf& b);
    bool build_group(Group& g, std::string* error);
    bool ensure_arena(uint64_t bytes);
    void push_scope();
    void pop_scope(const char* what);

    WGPUDevice device_ = nullptr;
    WGPUQueue queue_ = nullptr;
    bool compat_ = false;
    // The device's compute limits, which Limits does not carry: a workgroup above them is refused.
    uint32_t max_invocations_ = 256, max_group_[3] = {256, 256, 64};

    std::vector<Buf> buffers_;
    std::vector<Tex> textures_;
    std::vector<WGPUSampler> samplers_;
    std::vector<Prog> programs_;
    std::vector<Pipe> pipelines_;
    std::vector<Group> groups_;
    std::vector<std::shared_ptr<Pending>> readbacks_;

    struct Spare { WGPUBuffer buffer; uint64_t capacity; WGPUBufferUsage usage; };
    std::vector<Spare> spare_;
    uint64_t spare_bytes_ = 0;
    uint64_t spare_pool_limit_ = kSparePoolFloorBytes;
    std::vector<WGPUTextureView> retired_views_;

    // The uniform arena (decision 6): one GPU buffer that every kArena binding refers to. Each
    // submit writes the arenas of its passes into it once, each at a 256-byte-aligned base.
    WGPUBuffer arena_ = nullptr;
    uint64_t arena_cap_ = 0;
    std::vector<uint8_t> arena_stage_;

    std::shared_ptr<std::vector<std::string>> errors_ = std::make_shared<std::vector<std::string>>();
    // False once the backend is gone: a callback that arrives later must not touch it.
    std::shared_ptr<bool> alive_ = std::make_shared<bool>(true);
};

#endif  // defined(CALIPER_HAVE_WEBGPU_HEADER)

}  // namespace caliper_gfx
