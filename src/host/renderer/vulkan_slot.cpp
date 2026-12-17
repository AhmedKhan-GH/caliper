#include "renderer/vulkan_slot.h"

#include "gfx/colormap_keys.h"
#include "gfx/shaders/generated/programs_vulkan.h"
#include "producer/cuda_storage.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>
#include <unistd.h>

namespace caliper_host {
namespace gfx = caliper_gfx;
namespace shaders = caliper_gfx::shaders;
using caliper_live::ReadStatus;

namespace {

constexpr VkFormat kFormat = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkImageUsageFlags kUsage =
    VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

bool check(VkResult result, const char* operation, std::string& error) {
    if (result == VK_SUCCESS) return true;
    error = std::string(operation) + " returned " + std::to_string(int(result));
    return false;
}

struct Kernel {
    VkPipeline pipeline = VK_NULL_HANDLE;
    const gfx::EntryDesc* entry = nullptr;
};

}  // namespace

struct VulkanSlotRenderer::Programs {
    std::shared_ptr<gfx::VulkanDevice> device;
    int ordinal = -1;
    VkPhysicalDeviceMemoryProperties memory{};
    VkImageFormatProperties format{};
    VkDescriptorSetLayout sets[2]{};
    VkPipelineLayout layout = VK_NULL_HANDLE;
    Kernel heatmap, image;
    bool stopped = false;

    ~Programs() {
        const auto& d = *device;
        for (auto pipeline : {heatmap.pipeline, image.pipeline})
            if (pipeline) d.vk.vkDestroyPipeline(d.device, pipeline, nullptr);
        if (layout) d.vk.vkDestroyPipelineLayout(d.device, layout, nullptr);
        for (auto set : sets)
            if (set) d.vk.vkDestroyDescriptorSetLayout(d.device, set, nullptr);
    }

    bool compile(Kernel& kernel, shaders::ProgramId id, std::string& error) {
        const auto& d = *device;
        const auto& program = shaders::kVulkanPrograms[uint32_t(id)];
        kernel.entry = program.entries;
        VkShaderModuleCreateInfo module{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        module.codeSize = program.spirv_bytes;
        module.pCode = program.spirv;
        VkShaderModule shader;
        if (!check(d.vk.vkCreateShaderModule(d.device, &module, nullptr, &shader),
                   "vkCreateShaderModule", error)) return false;
        VkComputePipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pipeline.layout = layout;
        pipeline.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pipeline.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        pipeline.stage.module = shader;
        pipeline.stage.pName = kernel.entry->name;
        const auto result = d.vk.vkCreateComputePipelines(
            d.device, VK_NULL_HANDLE, 1, &pipeline, nullptr, &kernel.pipeline);
        d.vk.vkDestroyShaderModule(d.device, shader, nullptr);
        return check(result, "vkCreateComputePipelines", error);
    }

    bool init(std::string& error) {
        const auto& d = *device;
        // Resolve queries on this instance. Another device can load its own volk table.
        const auto get_memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceMemoryProperties"));
        const auto get_format = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(
            vkGetInstanceProcAddr(d.instance, "vkGetPhysicalDeviceImageFormatProperties"));
        get_memory(d.physical, &memory);
        if (!check(get_format(d.physical, kFormat, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                              kUsage, 0, &format), "RGBA8 storage image query", error)) return false;

        // Both generated programs use the same set 0. Only colormap_texture reads set 1.
        constexpr VkDescriptorSetLayoutBinding texture[] = {
            {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        constexpr VkDescriptorSetLayoutBinding colors =
            {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        set.bindingCount = std::size(texture);
        set.pBindings = texture;
        if (!check(d.vk.vkCreateDescriptorSetLayout(d.device, &set, nullptr, &sets[0]),
                   "vkCreateDescriptorSetLayout", error)) return false;
        set.bindingCount = 1;
        set.pBindings = &colors;
        if (!check(d.vk.vkCreateDescriptorSetLayout(d.device, &set, nullptr, &sets[1]),
                   "vkCreateDescriptorSetLayout", error)) return false;
        VkPipelineLayoutCreateInfo desc{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        desc.setLayoutCount = std::size(sets);
        desc.pSetLayouts = sets;
        return check(d.vk.vkCreatePipelineLayout(d.device, &desc, nullptr, &layout),
                     "vkCreatePipelineLayout", error) &&
               compile(heatmap, shaders::ProgramId::colormap_texture, error) &&
               compile(image, shaders::ProgramId::fill_texture, error);
    }
};

struct VulkanSlotFrame::State {
    std::shared_ptr<VulkanSlotRenderer::Programs> programs;
    // View IDs restart for every session. A frame retains the claim but must
    // not keep a detached reader alive or supply a sequence to a new reader.
    std::weak_ptr<caliper_live::Source> source;
    std::shared_ptr<caliper_live::CudaRead> claim;
    caliper_live::CudaSlot slot;
    gfx::cmap::Range range;
    bool readback = false;
    bool submitted = false;
    ReadStatus status = ReadStatus::Pending;
    std::string failure;
    gfx::VulkanBuffer input, params, colors, output;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    ~State() {
        const auto& d = *programs->device;
        if (fence) d.vk.vkDestroyFence(d.device, fence, nullptr);
        if (pool) d.vk.vkDestroyCommandPool(d.device, pool, nullptr);
        if (descriptors) d.vk.vkDestroyDescriptorPool(d.device, descriptors, nullptr);
        if (view) d.vk.vkDestroyImageView(d.device, view, nullptr);
        if (image) d.vk.vkDestroyImage(d.device, image, nullptr);
        if (memory) d.vk.vkFreeMemory(d.device, memory, nullptr);
    }

    bool import() {
        const auto& s = slot.snapshot;
        auto& d = *programs->device;
        const bool heatmap = s.kind == CALIPER_LIVE_KIND_HEATMAP;
        const bool valid = heatmap ? s.ndim == 2 && s.dtype == CALIPER_DT_F32
            : s.kind == CALIPER_LIVE_KIND_IMAGE && s.ndim == 3 && s.shape[2] == 4 &&
              s.dtype == CALIPER_DT_U8;
        if (!valid || s.shape[0] <= 0 || s.shape[1] <= 0 ||
            s.shape[0] > programs->format.maxExtent.height ||
            s.shape[1] > programs->format.maxExtent.width ||
            slot.device != programs->ordinal || !s.host_base || s.copied_bytes ||
            s.byte_offset > slot.segment_bytes || !slot.payload.bytes ||
            slot.payload.bytes > slot.segment_bytes - s.byte_offset ||
            slot.payload.bytes > d.properties.limits.maxStorageBufferRange ||
            uint64_t(s.shape[0]) * s.shape[1] != slot.payload.bytes / sizeof(uint32_t) ||
            slot.payload.bytes % sizeof(uint32_t) ||
            slot.payload.data != static_cast<uint8_t*>(s.host_base) + s.byte_offset) {
            failure = "The live slot does not describe a supported texture on this device.";
            return false;
        }

        // A5 validates the mapping and page-aligned payload starts. Read-only
        // import padding can include another slot's statistics. The storage
        // descriptor exposes only the exact payload bytes to the shader.
        const size_t bytes = slot.payload.bytes;
        const auto padding = (d.host_alignment - bytes % d.host_alignment) % d.host_alignment;
        if (d.host_alignment > uint64_t(getpagesize()) || padding > slot.segment_bytes - s.byte_offset - bytes) {
            failure = "The Vulkan import would exceed the claimed pages.";
            return false;
        }
        gfx::ExternalBuffer ext;
        ext.handle = static_cast<uint8_t*>(s.host_base) + s.byte_offset;
        ext.size = bytes + padding;
        ext.usage = gfx::kStorage;
        ext.read_only = true;
        ext.allow_copy = false;
        ext.owner = claim;
        if (!d.import_host(input, ext, &failure)) return false;

        const shaders::TexParams size{uint32_t(s.shape[1]), uint32_t(s.shape[0]), 0, uint32_t(s.shape[1])};
        static_assert(sizeof(size) == sizeof(shaders::FillParams));
        if (!d.allocate(params, sizeof(size), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &failure)) return false;
        std::memcpy(params.mapped, &size, sizeof(size));
        if (heatmap) {
            // Match live_core.cpp::resolve_range, including the last finite range.
            gfx::cmap::Range next;
            if (!gfx::cmap::resolve_range({s.colormap, s.vmin, s.vmax, s.flags},
                                         s.stats, s.stats_count, &next)) {
                failure = "Missing live heatmap statistics.";
                return false;
            }
            if (std::isfinite(next.vmin) && std::isfinite(next.vmax)) {
                if (next.vmin == next.vmax) { next.vmin -= 0.5f; next.vmax += 0.5f; }
                range = next;
            }
            shaders::Cmap block{};
            if (!gfx::cmap::derive_block(s.colormap, range.vmin, range.vmax, &block)) {
                failure = "Unknown live heatmap colormap.";
                return false;
            }
            if (!d.allocate(colors, sizeof(block), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &failure)) return false;
            std::memcpy(colors.mapped, &block, sizeof(block));
        }
        return !readback || d.allocate(output, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &failure);
    }

    bool make_image(VkExtent3D extent) {
        const auto& d = *programs->device;
        VkImageCreateInfo desc{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        desc.imageType = VK_IMAGE_TYPE_2D;
        desc.format = kFormat;
        desc.extent = extent;
        desc.mipLevels = desc.arrayLayers = 1;
        desc.samples = VK_SAMPLE_COUNT_1_BIT;
        desc.tiling = VK_IMAGE_TILING_OPTIMAL;
        desc.usage = kUsage;
        if (!check(d.vk.vkCreateImage(d.device, &desc, nullptr, &image), "vkCreateImage", failure)) return false;
        VkMemoryRequirements req;
        d.vk.vkGetImageMemoryRequirements(d.device, image, &req);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = image;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.pNext = &dedicated;
        alloc.allocationSize = req.size;
        const auto& mem = programs->memory;
        while (alloc.memoryTypeIndex < mem.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << alloc.memoryTypeIndex)) ||
                !(mem.memoryTypes[alloc.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++alloc.memoryTypeIndex;
        if (alloc.memoryTypeIndex == mem.memoryTypeCount) {
            failure = "No device-local memory fits the live texture.";
            return false;
        }
        if (!check(d.vk.vkAllocateMemory(d.device, &alloc, nullptr, &memory), "vkAllocateMemory", failure) ||
            !check(d.vk.vkBindImageMemory(d.device, image, memory, 0), "vkBindImageMemory", failure)) return false;
        VkImageViewCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        info.image = image;
        info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        info.format = kFormat;
        info.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        return check(d.vk.vkCreateImageView(d.device, &info, nullptr, &view), "vkCreateImageView", failure);
    }

    bool bind(VkCommandBuffer command) {
        const auto& d = *programs->device;
        const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2},
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
        };
        VkDescriptorPoolCreateInfo desc{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        desc.maxSets = std::size(programs->sets);
        desc.poolSizeCount = std::size(sizes);
        desc.pPoolSizes = sizes;
        if (!check(d.vk.vkCreateDescriptorPool(d.device, &desc, nullptr, &descriptors),
                   "vkCreateDescriptorPool", failure)) return false;
        VkDescriptorSetAllocateInfo alloc{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        alloc.descriptorPool = descriptors;
        alloc.descriptorSetCount = colors.buffer ? 2 : 1;
        alloc.pSetLayouts = programs->sets;
        VkDescriptorSet sets[2]{};
        if (!check(d.vk.vkAllocateDescriptorSets(d.device, &alloc, sets),
                   "vkAllocateDescriptorSets", failure)) return false;
        const VkDescriptorBufferInfo dims{params.buffer, 0, params.size};
        const VkDescriptorBufferInfo source{input.buffer, 0, slot.payload.bytes};
        const VkDescriptorBufferInfo cmap{colors.buffer, 0, colors.size};
        const VkDescriptorImageInfo target{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
        const VkWriteDescriptorSet writes[] = {
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[0], 0, 0, 1,
             VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &dims, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[0], 1, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &source, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[0], 2, 0, 1,
             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &target, nullptr, nullptr},
            {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, sets[1], 1, 0, 1,
             VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, nullptr, &cmap, nullptr},
        };
        d.vk.vkUpdateDescriptorSets(d.device, colors.buffer ? 4 : 3, writes, 0, nullptr);
        d.vk.vkCmdBindDescriptorSets(command, VK_PIPELINE_BIND_POINT_COMPUTE, programs->layout,
                                     0, alloc.descriptorSetCount, sets, 0, nullptr);
        return true;
    }

    bool start_commands(VkCommandBuffer* command) {
        const auto& d = *programs->device;
        VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        alloc.commandPool = pool;
        alloc.commandBufferCount = 1;
        alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        if (!check(d.vk.vkAllocateCommandBuffers(d.device, &alloc, command),
                   "vkAllocateCommandBuffers", failure)) return false;
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        return check(d.vk.vkBeginCommandBuffer(*command, &begin), "vkBeginCommandBuffer", failure);
    }

    bool submit() {
        const auto& d = *programs->device;
        if (!import()) return false;
        const auto& s = slot.snapshot;
        const VkExtent3D extent{uint32_t(s.shape[1]), uint32_t(s.shape[0]), 1};
        const auto& kernel = colors.buffer ? programs->heatmap : programs->image;
        const auto* group = kernel.entry->workgroup_size;
        const uint32_t nx = (extent.width - 1) / group[0] + 1;
        const uint32_t ny = (extent.height - 1) / group[1] + 1;
        if (nx > d.properties.limits.maxComputeWorkGroupCount[0] ||
            ny > d.properties.limits.maxComputeWorkGroupCount[1]) {
            failure = "The live texture exceeds the device dispatch limit.";
            return false;
        }
        if (!make_image(extent)) return false;

        VkCommandPoolCreateInfo create{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        create.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        create.queueFamilyIndex = d.family;
        if (!check(d.vk.vkCreateCommandPool(d.device, &create, nullptr, &pool),
                   "vkCreateCommandPool", failure)) return false;
        VkCommandBuffer command;
        if (!start_commands(&command) || !bind(command)) return false;

        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        barrier.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        d.vk.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
        d.vk.vkCmdBindPipeline(command, VK_PIPELINE_BIND_POINT_COMPUTE, kernel.pipeline);
        d.vk.vkCmdDispatch(command, nx, ny, 1);

        return finish_commands(command, extent, false);
    }

    bool finish_commands(VkCommandBuffer command, VkExtent3D extent, bool sampled) {
        const auto& d = *programs->device;
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = image;
        barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        barrier.oldLayout = sampled ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL;
        barrier.srcAccessMask = sampled ? VK_ACCESS_SHADER_READ_BIT : VK_ACCESS_SHADER_WRITE_BIT;
        if (readback || sampled) {
            barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            d.vk.vkCmdPipelineBarrier(command, sampled ? VK_PIPELINE_STAGE_ALL_COMMANDS_BIT :
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                0, 0, nullptr, 0, nullptr, 1, &barrier);
            VkBufferImageCopy region{};
            region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            region.imageExtent = extent;
            d.vk.vkCmdCopyImageToBuffer(command, image, barrier.newLayout, output.buffer, 1, &region);
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
            d.vk.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                       0, 1, &host, 0, nullptr, 0, nullptr);
            barrier.oldLayout = barrier.newLayout;
            barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        }
        barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        d.vk.vkCmdPipelineBarrier(command, (readback || sampled) ? VK_PIPELINE_STAGE_TRANSFER_BIT :
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
            0, nullptr, 0, nullptr, 1, &barrier);
        if (!check(d.vk.vkEndCommandBuffer(command), "vkEndCommandBuffer", failure)) return false;
        VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (sampled) {
            if (!check(d.vk.vkResetFences(d.device, 1, &fence), "vkResetFences", failure)) return false;
        } else if (!check(d.vk.vkCreateFence(d.device, &fence_info, nullptr, &fence),
                          "vkCreateFence", failure)) return false;
        VkSubmitInfo work{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        work.commandBufferCount = 1;
        work.pCommandBuffers = &command;
        const auto result = d.vk.vkQueueSubmit(d.queue, 1, &work, fence);
        if (result == VK_ERROR_DEVICE_LOST) programs->stopped = true;
        // Vulkan's Lost Device rule treats a lost submit as pending for
        // object lifetime, even though its result cannot be displayed.
        submitted = result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST;
        return check(result, "vkQueueSubmit", failure);
    }

    ReadStatus advance(bool block) {
        if (status != ReadStatus::Pending) return status;
        if (programs->stopped) {
            failure = "The Vulkan slot renderer stopped after a device error.";
            return status = ReadStatus::Failed;
        }
        if (!submitted) {
            const auto ready = block ? (claim->wait() ? ReadStatus::Complete : ReadStatus::Failed)
                                     : claim->poll();
            if (ready == ReadStatus::Pending) return ready;
            if (ready == ReadStatus::Failed) {
                failure = "CUDA did not complete the live slot read.";
                return status = ReadStatus::Failed;
            }
            if (!submit()) return status = ReadStatus::Failed;
        }
        const auto& d = *programs->device;
        const auto result = block ? d.vk.vkWaitForFences(d.device, 1, &fence, VK_TRUE, UINT64_MAX)
                                  : d.vk.vkGetFenceStatus(d.device, fence);
        if (result == VK_NOT_READY) return ReadStatus::Pending;
        if (!check(result, block ? "vkWaitForFences" : "vkGetFenceStatus", failure)) {
            programs->stopped = true;
            return status = ReadStatus::Failed;
        }
        submitted = false;
        return status = ReadStatus::Complete;
    }
};

VulkanSlotRenderer::VulkanSlotRenderer(std::shared_ptr<Programs> programs)
    : programs_(std::move(programs)) {}

std::unique_ptr<VulkanSlotRenderer> VulkanSlotRenderer::create(
    std::shared_ptr<gfx::VulkanDevice> device, const caliper_producer_linux::CudaStorage& cuda,
    std::string& error) {
    if (!device || device->uuid != cuda.uuid()) {
        error = "The Vulkan slot renderer and CUDA reader need the same device.";
        return {};
    }
    auto programs = std::make_shared<Programs>();
    programs->device = std::move(device);
    programs->ordinal = cuda.device_ordinal();
    if (!programs->init(error)) return {};
    return std::unique_ptr<VulkanSlotRenderer>(new VulkanSlotRenderer(std::move(programs)));
}

std::unique_ptr<VulkanSlotFrame> VulkanSlotRenderer::read(
    const std::shared_ptr<caliper_live::Source>& source,
    uint64_t key, void* stream, const VulkanSlotFrame* previous, bool readback, std::string& error) {
    error.clear();
    if (!source || !stream || programs_->stopped) {
        error = "The Vulkan slot renderer needs an active source, CUDA stream and device.";
        return {};
    }
    if (previous && (previous->state_->programs != programs_ ||
        previous->state_->source.lock() != source || previous->state_->status != ReadStatus::Complete ||
        previous->slot().key != key)) {
        error = "The previous frame does not belong to this live view.";
        return {};
    }
    auto state = std::make_unique<VulkanSlotFrame::State>();
    state->programs = programs_;
    state->source = source;
    state->readback = readback;
    if (previous) state->range = previous->state_->range;
    const uint64_t seq = previous ? previous->slot().snapshot.seq : 0;
    // A5 owns the claim. The callback takes only metadata. No device touches
    // the payload here. Publication already awaited the producer's CUDA writes.
    state->claim = caliper_live::read_cuda(*source, key, seq, stream,
        [&](const caliper_live::CudaSlot& slot, void*) {
            state->slot = slot;
            state->slot.snapshot.map = nullptr;  // borrowed only until the next take
            return true;
        }, &error);
    if (!state->claim) return {};
    return std::unique_ptr<VulkanSlotFrame>(new VulkanSlotFrame(std::move(state)));
}

VulkanSlotFrame::VulkanSlotFrame(std::unique_ptr<State> state) : state_(std::move(state)) {}

VulkanSlotFrame::~VulkanSlotFrame() {
    if (!state_->submitted) return;
    const auto& d = *state_->programs->device;
    // A failed submit can leave the fence unsignaled. Drain the device in
    // that case, as well as when an ordinary fence wait fails.
    if (!state_->programs->stopped &&
        d.vk.vkWaitForFences(d.device, 1, &state_->fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS) return;
    state_->programs->stopped = true;
    const auto result = d.vk.vkDeviceWaitIdle(d.device);
    if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
        // As in the Programs backend, an unconfirmed read must pin the entire
        // submission, including the A5 claim and the device, until process exit.
        std::fprintf(stderr, "[vulkan] Cannot confirm live slot retirement (%d)\n", int(result));
        state_.release();
    }
}

ReadStatus VulkanSlotFrame::poll(std::string& error) {
    const auto status = state_->advance(false);
    error = state_->failure;
    return status;
}

bool VulkanSlotFrame::wait(std::string& error) {
    const auto status = state_->advance(true);
    error = state_->failure;
    return status == ReadStatus::Complete;
}

bool VulkanSlotFrame::read_pixels(std::string& error) {
    error.clear();
    if (pixels()) return true;
    auto& s = *state_;
    if (!texture() || s.programs->stopped) {
        error = "The Vulkan frame is unavailable for readback.";
        return false;
    }
    const auto& snap = s.slot.snapshot;
    const VkExtent3D extent{uint32_t(snap.shape[1]), uint32_t(snap.shape[0]), 1};
    VkCommandBuffer command;
    if (!s.programs->device->allocate(s.output, s.slot.payload.bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, &s.failure) ||
        !s.start_commands(&command) || !s.finish_commands(command, extent, true)) {
        // A rejected transfer leaves the previously displayed frame intact.
        if (s.submitted) {
            s.status = ReadStatus::Failed;
            error = s.failure;
        } else {
            s.output = {};
            error = std::exchange(s.failure, {});
        }
        return false;
    }
    s.status = ReadStatus::Pending;
    return wait(error);
}

const caliper_live::CudaSlot& VulkanSlotFrame::slot() const { return state_->slot; }
VkImageView VulkanSlotFrame::texture() const {
    return state_->status == ReadStatus::Complete ? state_->view : VK_NULL_HANDLE;
}
const void* VulkanSlotFrame::payload() const {
    return state_->status == ReadStatus::Complete ? state_->input.mapped : nullptr;
}
const uint8_t* VulkanSlotFrame::pixels() const {
    return state_->status == ReadStatus::Complete ? static_cast<const uint8_t*>(state_->output.mapped) : nullptr;
}

}  // namespace caliper_host
