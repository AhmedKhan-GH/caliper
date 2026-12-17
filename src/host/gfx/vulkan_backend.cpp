// Vulkan compute and optional graphics on one ordered queue. The core validates handles and ranges.
#include "gfx/vulkan_backend.h"
#include "gfx/backend_impl.h"
#include "gfx/vulkan_graphics.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <deque>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <tuple>
#include <utility>

namespace caliper_gfx {
namespace {

template <class V> void grow(V& v, uint32_t slot) {
    if (v.size() <= slot) v.resize(size_t(slot) + 1);
}

std::string result_message(const char* operation, VkResult result) {
    return std::string(operation) + " returned " + std::to_string(int(result));
}

VkDescriptorType descriptor_type(const BindingDesc& binding) {
    switch (binding.type) {
        case BindingType::Uniform:
            return binding.dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        case BindingType::Storage:
        case BindingType::StorageReadWrite: return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        case BindingType::Texture:
        case BindingType::UintTexture: return VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        case BindingType::Sampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
        case BindingType::StorageTexture: return VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    return VK_DESCRIPTOR_TYPE_MAX_ENUM;
}

VkShaderStageFlags shader_stages(uint8_t stages) {
    VkShaderStageFlags flags = 0;
    if (stages & kStageVertex) flags |= VK_SHADER_STAGE_VERTEX_BIT;
    if (stages & kStageFragment) flags |= VK_SHADER_STAGE_FRAGMENT_BIT;
    if (stages & kStageCompute) flags |= VK_SHADER_STAGE_COMPUTE_BIT;
    return flags;
}

bool descriptor_limits(const ProgramDesc& desc, const VkPhysicalDeviceLimits& limits) {
    // The set limits cover the pipeline layout. A shared binding counts once in each visible stage.
    constexpr uint8_t stages[] = {0, kStageVertex, kStageFragment, kStageCompute};
    for (uint8_t stage : stages) {
        uint32_t uniforms = 0, storage = 0, textures = 0, samplers = 0, images = 0;
        for (uint32_t i = 0; i < desc.binding_count; ++i) {
            const auto& b = desc.bindings[i];
            if (stage && !(b.stages & stage)) continue;
            switch (b.type) {
                case BindingType::Uniform: if (stage || !b.dynamic) ++uniforms; break;
                case BindingType::Storage:
                case BindingType::StorageReadWrite: ++storage; break;
                case BindingType::Texture:
                case BindingType::UintTexture: ++textures; break;
                case BindingType::Sampler: ++samplers; break;
                case BindingType::StorageTexture: ++images; break;
                default: return false;
            }
        }
        if (stage) {
            if (uniforms > limits.maxPerStageDescriptorUniformBuffers ||
                storage > limits.maxPerStageDescriptorStorageBuffers ||
                textures > limits.maxPerStageDescriptorSampledImages ||
                samplers > limits.maxPerStageDescriptorSamplers ||
                images > limits.maxPerStageDescriptorStorageImages ||
                uniforms + storage + textures + images > limits.maxPerStageResources) return false;
        } else if (uniforms > limits.maxDescriptorSetUniformBuffers ||
                   storage > limits.maxDescriptorSetStorageBuffers ||
                   textures > limits.maxDescriptorSetSampledImages ||
                   samplers > limits.maxDescriptorSetSamplers ||
                   images > limits.maxDescriptorSetStorageImages) return false;
    }
    return true;
}

VkBufferUsageFlags buffer_usage(uint32_t usage) {
    VkBufferUsageFlags out = 0;
    if (usage & kUniform) out |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (usage & kStorage) out |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (usage & kCopySrc) out |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (usage & kCopyDst) out |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    if (usage & kVertex) out |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    if (usage & kIndex) out |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    return out;
}

Caps device_caps(const VulkanDevice& device, const VkQueueFamilyProperties* graphics) {
    const VkPhysicalDeviceLimits& limits = device.properties.limits;
    Caps out;
    out.backend = "vulkan";
    out.adapter = device.properties.deviceName;
    out.bits = kCapBlockingWait | kCapPersistentMap;
    if (device.host_alignment) out.bits |= kCapImportHostMemory;
    out.limits.max_bind_groups = std::min(kMaxBindGroups, limits.maxBoundDescriptorSets);
    out.limits.max_dynamic_uniform_buffers = std::min(kMaxDynamicOffsets, limits.maxDescriptorSetUniformBuffersDynamic);
    out.limits.max_storage_buffers_per_stage = std::min(limits.maxPerStageDescriptorStorageBuffers,
                                                       limits.maxDescriptorSetStorageBuffers);
    out.limits.max_storage_buffers_in_vertex_stage = 0;
    out.limits.max_uniform_buffer_binding_size = limits.maxUniformBufferRange;
    out.limits.max_storage_buffer_binding_size = limits.maxStorageBufferRange;
    out.limits.max_buffer_size = std::max<uint64_t>(limits.maxStorageBufferRange, limits.maxUniformBufferRange);
    out.limits.min_uniform_buffer_offset_alignment = uint32_t(std::max<VkDeviceSize>(1, limits.minUniformBufferOffsetAlignment));
    out.limits.min_storage_buffer_offset_alignment = uint32_t(std::max<VkDeviceSize>(1, limits.minStorageBufferOffsetAlignment));
    out.limits.max_texture_dimension_2d = 0;
    out.limits.max_vertex_buffers = 0;
    out.limits.max_vertex_attributes = 0;
    out.limits.max_color_attachments = 0;
    if (graphics) {
        out.limits.max_texture_dimension_2d = limits.maxImageDimension2D;
        out.limits.max_vertex_buffers = std::min(kMaxVertexBuffers, limits.maxVertexInputBindings);
        out.limits.max_vertex_attributes = std::min(kMaxVertexBuffers * kMaxAttributesPerBuffer,
                                                    limits.maxVertexInputAttributes);
        out.limits.max_vertex_stride = limits.maxVertexInputBindingStride;
        out.limits.max_color_attachments = limits.maxColorAttachments;
        out.limits.max_storage_buffers_in_vertex_stage = out.limits.max_storage_buffers_per_stage;
        if (out.limits.max_storage_buffers_in_vertex_stage) out.bits |= kCapVertexStorage;
        if (graphics->timestampValidBits) out.bits |= kCapTimestamps;
    }
    return out;
}

struct ProgramObjects {
    std::shared_ptr<VulkanDevice> device;
    VkShaderModule shader = VK_NULL_HANDLE;
    std::map<std::pair<uint8_t, std::string>, VkShaderModule> entries;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::array<VkDescriptorSetLayout, kMaxBindGroups> groups{};

    VkShaderModule module(uint8_t stage, const char* name) const {
        const auto it = entries.find({stage, name});
        return it == entries.end() ? shader : it->second;
    }

    bool compile(const uint32_t* words, uint32_t bytes, VkShaderModule& out, std::string* error) {
        if (!words || bytes < 5 * sizeof(uint32_t) || bytes % sizeof(uint32_t) || words[0] != 0x07230203u) {
            *error = "a Vulkan program requires SPIR-V words";
            return false;
        }
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = bytes;
        info.pCode = words;
        VkResult result = device->vk.vkCreateShaderModule(device->device, &info, nullptr, &out);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateShaderModule", result); return false; }
        return true;
    }

    ~ProgramObjects() {
        if (layout) device->vk.vkDestroyPipelineLayout(device->device, layout, nullptr);
        for (VkDescriptorSetLayout group : groups)
            if (group) device->vk.vkDestroyDescriptorSetLayout(device->device, group, nullptr);
        if (shader) device->vk.vkDestroyShaderModule(device->device, shader, nullptr);
        for (const auto& entry : entries)
            if (entry.second) device->vk.vkDestroyShaderModule(device->device, entry.second, nullptr);
    }
};

struct PipelineObjects {
    std::shared_ptr<ProgramObjects> program;
    VkPipeline pipeline = VK_NULL_HANDLE;

    ~PipelineObjects() {
        if (pipeline) program->device->vk.vkDestroyPipeline(program->device->device, pipeline, nullptr);
    }
};

#include "vulkan_render.inc"

struct Submission {
    std::shared_ptr<VulkanDevice> device;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool timestamps = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> framebuffers;
    // Record layout changes locally. A refused frame must leave the queue's layouts intact.
    std::map<Image*, VkImageLayout> layouts;
    std::map<std::pair<uint64_t, VkDeviceSize>, VkDescriptorSet> sets;
    VulkanBuffer arena;
    VulkanBuffer staging;
    std::shared_ptr<Image> upload;
    Serial serial = 0;  // texture uploads have a fence but no core serial
    bool reported = false;

    void transition(Image& image, VkImageLayout next) {
        auto& previous = layouts.try_emplace(&image, image.layout).first->second;
        if (next == previous) return;
        VkImageMemoryBarrier change{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        change.image = image.image;
        change.subresourceRange = {image.aspect, 0, 1, 0, 1};
        change.srcQueueFamilyIndex = change.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        change.oldLayout = previous;
        change.newLayout = next;
        if (previous != VK_IMAGE_LAYOUT_UNDEFINED) change.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        change.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        device->vk.vkCmdPipelineBarrier(command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        0, 0, nullptr, 0, nullptr, 1, &change);
        previous = next;
    }

    void prepare_sample(Image& texture, VkImageLayout layout) {
        // The tensor bridge requests its ID before the first upload. An unbound draw input
        // can also sample its initial one-texel image. Clear only on a first read.
        if ((texture.usage & kCopyDstTex) && texture.layout == VK_IMAGE_LAYOUT_UNDEFINED && !layouts.count(&texture)) {
            transition(texture, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            const VkClearColorValue black{};
            const VkImageSubresourceRange range{texture.aspect, 0, 1, 0, 1};
            device->vk.vkCmdClearColorImage(command, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                            &black, 1, &range);
        }
        transition(texture, layout);
    }

    void copy_to_image(VkBuffer buffer, VkDeviceSize offset, uint32_t row_length, Image& dst) {
        transition(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.bufferOffset = offset;
        copy.bufferRowLength = row_length;
        copy.imageSubresource = {dst.aspect, 0, 0, 1};
        copy.imageExtent = dst.extent;
        device->vk.vkCmdCopyBufferToImage(command, buffer, dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }

    ~Submission() {
        if (fence) device->vk.vkDestroyFence(device->device, fence, nullptr);
        if (timestamps) device->vk.vkDestroyQueryPool(device->device, timestamps, nullptr);
        for (VkFramebuffer fb : framebuffers) device->vk.vkDestroyFramebuffer(device->device, fb, nullptr);
        if (descriptors) device->vk.vkDestroyDescriptorPool(device->device, descriptors, nullptr);
        if (command) device->vk.vkFreeCommandBuffers(device->device, command_pool, 1, &command);
    }
};

struct BackendObjects {
    std::shared_ptr<VulkanDevice> device;
    std::unique_ptr<Graphics> graphics;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    std::vector<VulkanBuffer> buffers;
    std::vector<std::shared_ptr<ProgramObjects>> programs;
    std::vector<std::shared_ptr<PipelineObjects>> pipelines;
    std::deque<std::unique_ptr<Submission>> submissions;
    ~BackendObjects() {
        submissions.clear();
        pipelines.clear();
        programs.clear();
        buffers.clear();
        if (pipeline_cache) device->vk.vkDestroyPipelineCache(device->device, pipeline_cache, nullptr);
        if (command_pool) device->vk.vkDestroyCommandPool(device->device, command_pool, nullptr);
    }
};

// An uncertain driver error cannot authorize release of memory that the GPU may still use.
// These owners stay alive if both the fence wait and the shutdown wait fail to confirm retirement.
void retain_unconfirmed(std::unique_ptr<BackendObjects> objects) {
    static auto* mutex = new std::mutex;
    static auto* retained = new std::vector<std::unique_ptr<BackendObjects>>;
    std::lock_guard<std::mutex> lock(*mutex);
    retained->push_back(std::move(objects));
}

class VulkanBackend final : public Backend {
public:
    explicit VulkanBackend(std::shared_ptr<VulkanDevice> device, std::unique_ptr<Graphics> graphics = {})
        : Backend(device_caps(*device, graphics ? &graphics->family : nullptr)), objects_(new BackendObjects) {
        objects_->device = std::move(device);
        objects_->graphics = std::move(graphics);
    }

    bool initialize(std::string* error) {
        const auto& d = *objects_->device;
        VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        pool.queueFamilyIndex = d.family;
        VkResult result = d.vk.vkCreateCommandPool(d.device, &pool, nullptr, &objects_->command_pool);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateCommandPool", result); return false; }
        VkPipelineCacheCreateInfo cache{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        result = d.vk.vkCreatePipelineCache(d.device, &cache, nullptr, &objects_->pipeline_cache);
        if (result != VK_SUCCESS) { *error = result_message("vkCreatePipelineCache", result); return false; }
        return true;
    }

    ~VulkanBackend() override {
        const auto& d = *objects_->device;
        const VkResult result = d.vk.vkDeviceWaitIdle(d.device);
        if (result == VK_SUCCESS || result == VK_ERROR_DEVICE_LOST) {
            if (result == VK_ERROR_DEVICE_LOST) record_failure(result, "vkDeviceWaitIdle");
            while (!objects_->submissions.empty()) {
                const auto& submission = *objects_->submissions.front();
                finish(submission);
                objects_->submissions.pop_front();
            }
        } else {
            std::fprintf(stderr, "[vulkan] %s; GPU resources remain retained\n",
                         result_message("vkDeviceWaitIdle", result).c_str());
            retain_unconfirmed(std::move(objects_));
        }
    }

    bool device_lost() const { return failure_ == VK_ERROR_DEVICE_LOST; }
    bool uploads_pending() const override {
        if (!objects_->graphics) return false;
        const_cast<VulkanBackend*>(this)->on_poll();
        return std::any_of(objects_->submissions.begin(), objects_->submissions.end(),
                           [](const auto& s) { return bool(s->upload); });
    }

protected:
    bool on_create_buffer(uint32_t slot, const BufferDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        VulkanBuffer buffer;
        if (!objects_->device->allocate(buffer, desc.size, buffer_usage(desc.usage), error)) return false;
        grow(objects_->buffers, slot);
        objects_->buffers[slot] = std::move(buffer);
        return true;
    }

    bool on_create_texture(uint32_t slot, const TextureDesc& desc, std::string* error) override {
        if (!graphics_ready(error)) return false;
        auto& g = *objects_->graphics;
        auto image = std::make_shared<Image>();
        image->device = objects_->device;
        if (!g.create_image(*image, desc, error)) return false;
        grow(g.images, slot);
        g.images[slot] = std::move(image);
        return true;
    }

    bool on_create_sampler(uint32_t slot, const SamplerDesc& desc, std::string* error) override {
        if (!graphics_ready(error)) return false;
        auto& samplers = objects_->graphics->samplers;
        const auto& d = *objects_->device;
        grow(samplers, slot);
        VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        info.magFilter = info.minFilter = desc.linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        info.addressModeU = info.addressModeV = info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        VkSampler sampler = VK_NULL_HANDLE;
        VkResult result = d.vk.vkCreateSampler(d.device, &info, nullptr, &sampler);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateSampler", result); return false; }
        samplers[slot] = sampler;
        return true;
    }

    bool on_create_render_pipeline(uint32_t slot, const RenderPipelineDesc& desc, std::string* error) override {
        if (!graphics_ready(error)) return false;
        uint32_t outputs = desc.id_target ? 2 : 1;
        for (const auto& b : program_info(desc.program).bindings) {
            if (!(b.stages & kStageFragment)) continue;
            if (b.type == BindingType::Storage || b.type == BindingType::StorageReadWrite ||
                b.type == BindingType::StorageTexture) ++outputs;
        }
        if (outputs > objects_->device->properties.limits.maxFragmentCombinedOutputResources) {
            *error = "the pipeline exceeds the device limit for fragment resources and color attachments";
            return false;
        }
        auto pipeline = std::make_shared<PipelineObjects>();
        pipeline->program = objects_->programs[handle_slot(desc.program.id)];
        if (!objects_->graphics->create_pipeline(*pipeline, desc, objects_->pipeline_cache, error)) return false;
        grow(objects_->pipelines, slot);
        objects_->pipelines[slot] = std::move(pipeline);
        return true;
    }

    bool on_create_program(uint32_t slot, const ProgramDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        const auto& d = *objects_->device;
        auto program = std::make_shared<ProgramObjects>();
        program->device = objects_->device;
        for (uint32_t i = 0; i < desc.entry_count; ++i) {
            const auto& entry = desc.entries[i];
            if (!objects_->graphics && entry.stage != kStageCompute) {
                *error = "the headless Vulkan backend accepts compute entries";
                return false;
            }
            if (entry.spirv || entry.spirv_bytes) {
                auto& module = program->entries[{entry.stage, entry.name}];
                if (!program->compile(entry.spirv, entry.spirv_bytes, module, error)) return false;
            } else if (!program->shader && !program->compile(desc.spirv, desc.spirv_bytes, program->shader, error)) {
                return false;
            }
        }
        if (!descriptor_limits(desc, d.properties.limits)) {
            *error = "the program exceeds the device descriptor limits";
            return false;
        }
        std::array<std::vector<VkDescriptorSetLayoutBinding>, kMaxBindGroups> bindings;
        uint32_t group_count = 0;
        for (uint32_t i = 0; i < desc.binding_count; ++i) {
            const BindingDesc& b = desc.bindings[i];
            if (!objects_->graphics && (!is_buffer_binding(b.type) || b.stages != kStageCompute)) {
                *error = "the headless Vulkan backend accepts compute buffer bindings";
                return false;
            }
            if ((b.stages & kStageFragment) &&
                (b.type == BindingType::StorageReadWrite || b.type == BindingType::StorageTexture) &&
                !objects_->graphics->features.fragmentStoresAndAtomics) {
                *error = "writable fragment resources require fragmentStoresAndAtomics";
                return false;
            }
            if (b.type == BindingType::StorageTexture && b.storage_format == Format::RG32Uint &&
                !objects_->graphics->features.shaderStorageImageExtendedFormats) {
                *error = "RG32Uint storage requires shaderStorageImageExtendedFormats";
                return false;
            }
            bindings[b.group].push_back({b.binding, descriptor_type(b), 1, shader_stages(b.stages), nullptr});
            group_count = std::max(group_count, uint32_t(b.group) + 1);
        }
        VkResult result;
        for (uint32_t group = 0; group < group_count; ++group) {
            auto& entries = bindings[group];
            std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
                return a.binding < b.binding;
            });
            // Include empty sets for holes in the WGSL group indices.
            VkDescriptorSetLayoutCreateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            set.bindingCount = uint32_t(entries.size());
            set.pBindings = entries.data();
            result = d.vk.vkCreateDescriptorSetLayout(d.device, &set, nullptr, &program->groups[group]);
            if (result != VK_SUCCESS) { *error = result_message("vkCreateDescriptorSetLayout", result); return false; }
        }
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = group_count;
        layout.pSetLayouts = program->groups.data();
        result = d.vk.vkCreatePipelineLayout(d.device, &layout, nullptr, &program->layout);
        if (result != VK_SUCCESS) { *error = result_message("vkCreatePipelineLayout", result); return false; }
        grow(objects_->programs, slot);
        objects_->programs[slot] = std::move(program);
        return true;
    }

    bool on_create_compute_pipeline(uint32_t slot, const ComputePipelineDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        const auto& d = *objects_->device;
        const EntryInfo* entry = program_info(desc.program).entry(desc.entry, kStageCompute);
        uint64_t invocations = 1;
        for (uint32_t axis = 0; axis < 3; ++axis) {
            if (!entry->workgroup_size[axis] || entry->workgroup_size[axis] > d.properties.limits.maxComputeWorkGroupSize[axis]) {
                *error = "the workgroup size exceeds the device limits";
                return false;
            }
            invocations *= entry->workgroup_size[axis];
        }
        if (invocations > d.properties.limits.maxComputeWorkGroupInvocations) {
            *error = "the workgroup invocation count exceeds the device limit";
            return false;
        }
        auto pipeline = std::make_shared<PipelineObjects>();
        pipeline->program = objects_->programs[handle_slot(desc.program.id)];
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = pipeline->program->module(kStageCompute, desc.entry);
        info.stage.pName = desc.entry;
        info.layout = pipeline->program->layout;
        VkResult result = d.vk.vkCreateComputePipelines(d.device, objects_->pipeline_cache, 1, &info,
                                                      nullptr, &pipeline->pipeline);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateComputePipelines", result); return false; }
        grow(objects_->pipelines, slot);
        objects_->pipelines[slot] = std::move(pipeline);
        return true;
    }

    bool on_create_bind_group(uint32_t, const BindGroupDesc&, std::string* error) override {
        // The core keeps the sorted entries and resolved ranges. The arena belongs to the submission.
        return healthy(error);
    }

    void on_destroy(uint64_t handle) override {
        // The stopped backend cannot reuse slots. Keep every native object and owner
        // until its shutdown wait confirms retirement or device loss.
        if (failure_ != VK_SUCCESS) return;
        const uint32_t slot = handle_slot(handle);
        switch (handle_kind(handle)) {
            case HandleKind::Buffer:
                if (slot < objects_->buffers.size()) objects_->buffers[slot] = VulkanBuffer{};
                break;
            case HandleKind::Program:
                if (slot < objects_->programs.size()) objects_->programs[slot].reset();
                break;
            case HandleKind::Pipeline:
                if (slot < objects_->pipelines.size()) objects_->pipelines[slot].reset();
                break;
            case HandleKind::Texture:
                objects_->graphics->images[slot].reset();
                break;
            case HandleKind::Sampler: {
                auto& sampler = objects_->graphics->samplers[slot];
                const auto& d = *objects_->device;
                d.vk.vkDestroySampler(d.device, sampler, nullptr);
                sampler = VK_NULL_HANDLE;
                break;
            }
            case HandleKind::Readback:
                objects_->graphics->readbacks[slot] = VulkanBuffer{};
                break;
            default: break;
        }
    }

    bool on_prepare_buffer_write(Serial last, std::string* error) override {
        if (!healthy(error)) return false;
        if (!completed(last)) on_wait(last);
        return healthy(error);
    }
    void on_write_buffer(uint32_t slot, uint64_t offset, const void* data, uint64_t size, bool) override {
        std::memcpy(static_cast<uint8_t*>(objects_->buffers[slot].mapped) + offset, data, size_t(size));
    }

    bool on_write_texture(uint32_t slot, const void* data, uint32_t row_pitch, bool, std::string* reason) override {
        on_poll();
        auto& image = objects_->graphics->images[slot];
        // Refuse use of the image until the caller retries the failed upload.
        auto& error = image->upload_error;
        error.clear();
        auto failed = [&] { *reason = error; return false; };
        auto submission = begin_submission(0, &error);
        if (!submission) return failed();
        submission->upload = image;
        const size_t row = size_t(image->extent.width) * format_bytes(image->format);
        if (!objects_->device->allocate(submission->staging, row * image->extent.height,
                                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &error)) return failed();
        auto* dst = static_cast<uint8_t*>(submission->staging.mapped);
        const auto* src = static_cast<const uint8_t*>(data);
        for (size_t y = 0; y < image->extent.height; ++y)
            std::memcpy(dst + y * row, src + y * row_pitch, row);
        submission->copy_to_image(submission->staging.buffer, 0, 0, *image);
        if (!queue_submission(std::move(submission), &error)) return failed();
        return true;
    }

    void* on_mapped(uint32_t slot) override { return objects_->buffers[slot].mapped; }

    bool on_import_buffer(uint32_t slot, const ExternalBuffer& ext, ImportResult* result) override {
        if (!healthy(&result->reason)) return false;
        VulkanBuffer buffer;
        result->route = Route::InPlace;
        if (ext.kind == ExternalKind::VulkanBuffer) {
            if (!objects_->device->retain_buffer(buffer, ext, &result->reason)) return false;
        } else if (!objects_->device->host_alignment ||
                   !objects_->device->import_host(buffer, ext, &result->reason)) {
            if (result->reason.empty()) result->reason = "the device cannot import host memory";
            if (!objects_->graphics || !ext.allow_copy || ext.kind != ExternalKind::HostMemory) return false;
            if (!objects_->device->allocate(buffer, ext.size, buffer_usage(ext.usage), &result->reason)) return false;
            std::memcpy(buffer.mapped, ext.handle, size_t(ext.size));
            result->route = Route::CopiedFromHost;
            result->bytes_copied = ext.size;
        }
        grow(objects_->buffers, slot);
        objects_->buffers[slot] = std::move(buffer);
        return true;
    }
    bool on_import_texture(uint32_t, const ExternalTexture&, ImportResult* result) override {
        result->reason = "the Vulkan backend imports buffers";
        return false;
    }

    void on_poll() override {
        if (failure_ != VK_SUCCESS) return;
        const auto& d = *objects_->device;
        while (!objects_->submissions.empty()) {
            const auto& submission = *objects_->submissions.front();
            VkResult result = d.vk.vkGetFenceStatus(d.device, submission.fence);
            if (result == VK_NOT_READY) return;
            if (result != VK_SUCCESS) { record_failure(result, "vkGetFenceStatus"); return; }
            finish(submission);
            objects_->submissions.pop_front();
            if (device_lost()) return;
        }
    }

    bool on_submit(Serial serial, const Frame& frame, Stats*, std::string* error) override {
        on_poll();
        auto submission = begin_submission(serial, error);
        if (!submission || !prepare_frame(*submission, frame, error)) return false;
        const auto& d = *objects_->device;
        VkDeviceSize base = frame.arena().size;
        for (const Pass& pass : frame.passes()) {
            if (const auto* dispatch = std::get_if<DispatchPass>(&pass)) {
                for (Texture texture : dispatch->writes)
                    submission->transition(image(texture), VK_IMAGE_LAYOUT_GENERAL);
                if (!prepare_groups(*submission, *dispatch, 0, error)) return false;
                bind(*submission, *dispatch, 0, VK_PIPELINE_BIND_POINT_COMPUTE);
                d.vk.vkCmdDispatch(submission->command, dispatch->x, dispatch->y, dispatch->z);
            } else if (const auto* copy = std::get_if<CopyPass>(&pass)) {
                auto& dst = image(copy->dst);
                const auto& src = objects_->buffers[handle_slot(copy->src.id)];
                submission->copy_to_image(src.buffer, copy->offset, copy->row_pitch / format_bytes(dst.format), dst);
            } else if (const auto* render = std::get_if<RenderPass>(&pass)) {
                const auto arena = render->list.arena();
                if (arena.size)
                    std::memcpy(static_cast<uint8_t*>(submission->arena.mapped) + base, arena.data, arena.size);
                if (!encode_render(*submission, render->list, base, error)) return false;
                base += arena.size;
            } else {
                continue;  // ExternalSync::Drained
            }
            // A pass can feed any later shader, vertex or index fetch, attachment load or transfer.
            barrier(submission->command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        }
        return queue_submission(std::move(submission), error);
    }

    bool on_wait(Serial serial) override {
        if (failure_ == VK_ERROR_DEVICE_LOST) return false;
        const auto& d = *objects_->device;
        while (!objects_->submissions.empty() && objects_->submissions.front()->serial <= serial) {
            const auto& submission = *objects_->submissions.front();
            VkResult result = d.vk.vkWaitForFences(d.device, 1, &submission.fence, VK_TRUE,
                                                 std::numeric_limits<uint64_t>::max());
            if (result != VK_SUCCESS) { record_failure(result, "vkWaitForFences"); return false; }
            const bool requested = submission.serial == serial;
            finish(submission);
            objects_->submissions.pop_front();
            if (requested || device_lost()) break;
        }
        return failure_ == VK_SUCCESS;
    }

    bool on_read_texture(Serial serial, uint32_t slot, uint32_t texture, uint32_t x, uint32_t y,
                         uint32_t width, uint32_t height, std::string* error) override {
        auto submission = begin_submission(serial, error);
        if (!submission) return false;
        auto& g = *objects_->graphics;
        auto& src = *g.images[texture];
        grow(g.readbacks, slot);
        auto& buffer = g.readbacks[slot];
        const VkDeviceSize bytes = VkDeviceSize(width) * height * format_bytes(src.format);
        if (!objects_->device->allocate(buffer, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, error)) return false;
        submission->transition(src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        VkBufferImageCopy copy{};
        copy.imageSubresource = {src.aspect, 0, 0, 1};
        copy.imageOffset = {int32_t(x), int32_t(y), 0};
        copy.imageExtent = {width, height, 1};
        objects_->device->vk.vkCmdCopyImageToBuffer(submission->command, src.image,
                                                    VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.buffer, 1, &copy);
        if (queue_submission(std::move(submission), error)) return true;
        if (!device_lost()) buffer = VulkanBuffer{};
        return false;
    }

    void on_take_readback(uint32_t slot, std::vector<uint8_t>* out) override {
        if (failure_ != VK_SUCCESS) { out->clear(); return; }
        const auto& buffer = objects_->graphics->readbacks[slot];
        const auto* bytes = static_cast<const uint8_t*>(buffer.mapped);
        out->assign(bytes, bytes + buffer.size);
    }

    uint64_t on_imgui_texture_id(uint32_t slot) override {
        if (failure_ != VK_SUCCESS) return 0;
        auto& g = *objects_->graphics;
        const auto& texture = g.images[slot];
        if (!(texture->usage & kSampled) || !texture->upload_error.empty()) return 0;
        if (texture->layout == VK_IMAGE_LAYOUT_UNDEFINED) {
            auto submission = begin_submission(0, &texture->upload_error);
            if (!submission) return 0;
            submission->upload = texture;
            submission->prepare_sample(*texture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            if (!queue_submission(std::move(submission), &texture->upload_error)) return 0;
        }
        return g.sink.sample(texture->view, texture->layout, texture);
    }

private:
    Image& image(Texture texture) const { return *objects_->graphics->images[handle_slot(texture.id)]; }

    bool graphics_ready(std::string* error) const {
        if (!objects_->graphics) {
            *error = "the headless Vulkan backend supports compute buffers";
            return false;
        }
        return healthy(error);
    }

    bool healthy(std::string* error) const {
        if (failure_ == VK_SUCCESS) return true;
        if (error) *error = failure_message_;
        return false;
    }

    void record_failure(VkResult result, const char* operation) {
        if (failure_ == VK_ERROR_DEVICE_LOST) return;
        failure_ = result;
        failure_message_ = result_message(operation, result);
        if (result == VK_ERROR_DEVICE_LOST)
            for (const auto& submission : objects_->submissions)
                if (submission->serial && !submission->reported) {
                    ended(submission->serial, failure_message_, true);
                    submission->reported = true;
                }
    }

    void barrier(VkCommandBuffer command, VkPipelineStageFlags source_stage, VkAccessFlags source_access,
                 VkPipelineStageFlags destination_stage, VkAccessFlags destination_access) {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = source_access;
        memory.dstAccessMask = destination_access;
        objects_->device->vk.vkCmdPipelineBarrier(command, source_stage, destination_stage, 0,
                                                1, &memory, 0, nullptr, 0, nullptr);
    }

    std::unique_ptr<Submission> begin_submission(Serial serial, std::string* error) {
        if (!healthy(error)) return {};
        const auto& d = *objects_->device;
        auto submission = std::make_unique<Submission>();
        submission->device = objects_->device;
        submission->command_pool = objects_->command_pool;
        submission->serial = serial;
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = objects_->command_pool;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        VkResult result = d.vk.vkAllocateCommandBuffers(d.device, &allocation, &submission->command);
        if (result != VK_SUCCESS) { *error = result_message("vkAllocateCommandBuffers", result); return {}; }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = d.vk.vkBeginCommandBuffer(submission->command, &begin);
        if (result != VK_SUCCESS) { *error = result_message("vkBeginCommandBuffer", result); return {}; }
        // Include earlier UI reads on this queue before an image can become a target again.
        barrier(submission->command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        if (serial && caps().has(kCapTimestamps)) {
            VkQueryPoolCreateInfo pool{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
            pool.queryType = VK_QUERY_TYPE_TIMESTAMP;
            pool.queryCount = 2;
            result = d.vk.vkCreateQueryPool(d.device, &pool, nullptr, &submission->timestamps);
            if (result != VK_SUCCESS) { *error = result_message("vkCreateQueryPool", result); return {}; }
            d.vk.vkCmdResetQueryPool(submission->command, submission->timestamps, 0, pool.queryCount);
            d.vk.vkCmdWriteTimestamp(submission->command, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, submission->timestamps, 0);
        }
        return submission;
    }

    bool queue_submission(std::unique_ptr<Submission> submission, std::string* error) {
        const auto& d = *objects_->device;
        for (const auto& [texture, layout] : submission->layouts) {
            if (!texture->upload_error.empty()) { *error = texture->upload_error; return false; }
            if ((texture->usage & kSampled) && layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                submission->transition(*texture, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        barrier(submission->command, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_ACCESS_MEMORY_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        if (submission->timestamps)
            d.vk.vkCmdWriteTimestamp(submission->command, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                     submission->timestamps, 1);
        VkResult result = d.vk.vkEndCommandBuffer(submission->command);
        if (result != VK_SUCCESS) { *error = result_message("vkEndCommandBuffer", result); return false; }
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        result = d.vk.vkCreateFence(d.device, &fence, nullptr, &submission->fence);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateFence", result); return false; }
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &submission->command;
        // Reserve queue bookkeeping before the driver can accept the command.
        objects_->submissions.push_back(std::move(submission));
        auto& queued = *objects_->submissions.back();
        result = d.vk.vkQueueSubmit(d.queue, 1, &submit, queued.fence);
        if (result != VK_SUCCESS) {
            *error = result_message("vkQueueSubmit", result);
            if (result == VK_ERROR_DEVICE_LOST) {
                // Vulkan treats this as pending for object lifetime. The core refused the serial.
                queued.serial = 0;
                record_failure(result, "vkQueueSubmit");
            } else {
                objects_->submissions.pop_back();
            }
            return false;
        }
        for (const auto& [texture, layout] : queued.layouts) texture->layout = layout;
        return true;
    }

    void finish(const Submission& submission) {
        if (!submission.serial || submission.reported) return;
        if (failure_ != VK_SUCCESS) {
            ended(submission.serial, failure_message_, device_lost());
            return;
        }
        if (!submission.timestamps) { complete(submission.serial); return; }
        const auto& d = *objects_->device;
        uint64_t ticks[2]{};
        VkResult result = d.vk.vkGetQueryPoolResults(d.device, submission.timestamps, 0, 2, sizeof(ticks),
                                                   ticks, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
        if (result == VK_ERROR_DEVICE_LOST) { record_failure(result, "vkGetQueryPoolResults"); return; }
        if (result != VK_SUCCESS) {
            ended(submission.serial, result_message("vkGetQueryPoolResults", result));
            return;
        }
        const auto bits = objects_->graphics->family.timestampValidBits;
        const uint64_t mask = UINT64_MAX >> (std::numeric_limits<uint64_t>::digits - bits);
        const uint64_t delta = (ticks[1] - ticks[0]) & mask;
        const std::chrono::duration<double, std::nano> ns(double(delta) * d.properties.limits.timestampPeriod);
        complete(submission.serial, std::chrono::duration<double, std::milli>(ns).count());
    }

    bool prepare_frame(Submission& submission, const Frame& frame, std::string* error) {
        auto& d = *objects_->device;
        std::map<VkDescriptorType, uint64_t> counts;
        // The core pads each arena to kUniformAlign. Put its base in the descriptor and keep
        // the caller's dynamic offsets relative to that arena, including on a reused group.
        auto count_groups = [&](const auto& op, VkDeviceSize base) {
            const auto& layout = *pipeline_info(op.pipeline).layout;
            for (uint32_t g = 0; g < kMaxBindGroups; ++g) {
                if (!(layout.group_mask & (1u << g))) continue;
                const BindGroup group = op.groups[g];
                if (!submission.sets.try_emplace({group.id, base}, VK_NULL_HANDLE).second) continue;
                for (const auto& binding : bind_group_info(group).layout)
                    ++counts[descriptor_type(binding)];
            }
        };
        VkDeviceSize total = frame.arena().size;
        for (const Pass& pass : frame.passes()) {
            if (const auto* dispatch = std::get_if<DispatchPass>(&pass)) {
                const uint32_t workgroups[] = {dispatch->x, dispatch->y, dispatch->z};
                for (uint32_t axis = 0; axis < std::size(workgroups); ++axis)
                    if (workgroups[axis] > d.properties.limits.maxComputeWorkGroupCount[axis]) {
                        *error = "the dispatch exceeds the device workgroup limits";
                        return false;
                    }
                count_groups(*dispatch, 0);
            } else if (const auto* wait = std::get_if<WaitPass>(&pass)) {
                if (wait->sync.kind != ExternalSync::Drained) {
                    *error = "the Vulkan backend requires completed external writes";
                    return false;
                }
            } else if (!objects_->graphics) {
                *error = "the headless Vulkan backend submits compute passes";
                return false;
            } else if (const auto* render = std::get_if<RenderPass>(&pass)) {
                for (const DrawRecord& draw : render->list.records()) count_groups(draw, total);
                total += render->list.arena().size;
            }
        }
        if (total) {
            if (!d.allocate(submission.arena, total, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, error)) return false;
            if (frame.arena().size) std::memcpy(submission.arena.mapped, frame.arena().data, frame.arena().size);
        }
        const auto sets = submission.sets.size();
        if (!sets) return true;
        if (sets > UINT32_MAX) { *error = "too many descriptor sets in one submission"; return false; }
        std::vector<VkDescriptorPoolSize> sizes;
        for (const auto& count : counts) {
            if (count.second > UINT32_MAX) { *error = "too many descriptors in one submission"; return false; }
            sizes.push_back({count.first, uint32_t(count.second)});
        }
        VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        pool.maxSets = uint32_t(sets);
        pool.poolSizeCount = uint32_t(sizes.size());
        pool.pPoolSizes = sizes.data();
        VkResult result = d.vk.vkCreateDescriptorPool(d.device, &pool, nullptr, &submission.descriptors);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateDescriptorPool", result); return false; }
        return true;
    }

    // A storage image can also have a sampled binding. GENERAL is valid for both descriptors.
    static VkImageLayout binding_layout(const Image& texture) {
        return texture.usage & kStorageTex ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    template <class Op>
    bool prepare_groups(Submission& submission, const Op& op, VkDeviceSize base, std::string* error) {
        const auto& d = *objects_->device;
        const auto& program = *objects_->pipelines[handle_slot(op.pipeline.id)]->program;
        const auto& layout = *pipeline_info(op.pipeline).layout;
        for (uint32_t g = 0; g < kMaxBindGroups; ++g) {
            if (!(layout.group_mask & (1u << g))) continue;
            const auto& group = bind_group_info(op.groups[g]);
            // Do all image transitions outside the render pass, even when the set already exists.
            for (size_t i = 0; i < group.entries.size(); ++i) {
                const auto type = group.layout[i].type;
                if (type == BindingType::StorageTexture) {
                    submission.transition(image(group.entries[i].texture), VK_IMAGE_LAYOUT_GENERAL);
                } else if (type == BindingType::Texture || type == BindingType::UintTexture) {
                    auto& texture = image(group.entries[i].texture);
                    submission.prepare_sample(texture, binding_layout(texture));
                }
            }
            auto& set = submission.sets.at({op.groups[g].id, base});
            if (set) continue;
            VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocation.descriptorPool = submission.descriptors;
            allocation.descriptorSetCount = 1;
            allocation.pSetLayouts = &program.groups[g];
            VkResult result = d.vk.vkAllocateDescriptorSets(d.device, &allocation, &set);
            if (result != VK_SUCCESS) { *error = result_message("vkAllocateDescriptorSets", result); return false; }
            VkDescriptorBufferInfo buffers[kMaxBindingsPerGroup]{};
            VkDescriptorImageInfo images[kMaxBindingsPerGroup]{};
            VkWriteDescriptorSet writes[kMaxBindingsPerGroup]{};
            for (size_t i = 0; i < group.entries.size(); ++i) {
                const auto& entry = group.entries[i];
                const auto& binding = group.layout[i];
                auto& write = writes[i];
                write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                write.dstSet = set;
                write.dstBinding = entry.binding;
                write.descriptorCount = 1;
                write.descriptorType = descriptor_type(binding);
                if (is_buffer_binding(binding.type)) {
                    const bool arena = entry.buffer == kArena;
                    buffers[i].buffer = arena ? submission.arena.buffer : objects_->buffers[handle_slot(entry.buffer.id)].buffer;
                    buffers[i].offset = arena ? base : entry.offset;
                    buffers[i].range = entry.size;
                    write.pBufferInfo = &buffers[i];
                } else {
                    if (binding.type == BindingType::Sampler) {
                        images[i].sampler = objects_->graphics->samplers[handle_slot(entry.sampler.id)];
                    } else {
                        const auto& texture = image(entry.texture);
                        images[i].imageView = texture.view;
                        images[i].imageLayout = binding_layout(texture);
                    }
                    write.pImageInfo = &images[i];
                }
            }
            d.vk.vkUpdateDescriptorSets(d.device, uint32_t(group.entries.size()), writes, 0, nullptr);
        }
        return true;
    }

    template <class Op>
    void bind(const Submission& submission, const Op& op, VkDeviceSize base, VkPipelineBindPoint point) {
        const auto& vk = objects_->device->vk;
        const auto& pipeline = *objects_->pipelines[handle_slot(op.pipeline.id)];
        const auto& layout = *pipeline_info(op.pipeline).layout;
        vk.vkCmdBindPipeline(submission.command, point, pipeline.pipeline);
        for (uint32_t g = 0; g < kMaxBindGroups; ++g) {
            if (!(layout.group_mask & (1u << g))) continue;
            const auto& set = submission.sets.at({op.groups[g].id, base});
            vk.vkCmdBindDescriptorSets(submission.command, point, pipeline.program->layout, g, 1, &set,
                                       layout.group_dynamic[g], op.dynamic_offsets + layout.dynamic_base[g]);
        }
    }

    bool encode_render(Submission& submission, const DrawList& list, VkDeviceSize base, std::string* error) {
        const auto& d = *objects_->device;
        const auto& target = list.target();
        if (target.id == target.color) {
            *error = "color and pick attachments require separate images";
            return false;
        }
        for (const auto& draw : list.records()) {
            if (!prepare_groups(submission, draw, base, error)) return false;
            if (!draw.index_buffer || !draw.count || !draw.instance_count) continue;
            if (draw.first_vertex > uint32_t(INT32_MAX)) {
                *error = "the base vertex exceeds the Vulkan signed vertex offset";
                return false;
            }
            // The core cannot derive the vertex range from GPU indices. Vulkan still requires
            // the start of each bound stream to be inside its buffer.
            const auto& desc = pipeline_info(draw.pipeline).desc;
            for (uint32_t i = 0; i < desc.vertex_layout_count; ++i) {
                if (desc.vertex_layouts[i].attribute_count &&
                    draw.vertex[i].offset >= buffer_info(draw.vertex[i].buffer).size) {
                    *error = "the vertex offset is outside the buffer";
                    return false;
                }
            }
        }
        auto& color = image(target.color);
        const uint32_t width = color.extent.width, height = color.extent.height;
        VkRenderPass pass = objects_->graphics->render_pass(color.format, bool(target.id), bool(target.depth),
                                                            target.clear, error);
        if (!pass) return false;
        VkImageView views[3]{};
        VkClearValue clears[3]{};
        uint32_t count = 0;
        auto attach = [&](Image& texture, VkImageLayout layout) {
            submission.transition(texture, layout);
            views[count++] = texture.view;
        };
        attach(color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (color.format == Format::RGBA8Unorm || color.format == Format::BGRA8Unorm || color.format == Format::R8Unorm) {
            for (uint32_t i = 0; i < 4; ++i)
                clears[0].color.float32[i] = float((target.clear_rgba >> (8 * i)) & 0xffu) / 255.0f;
        }
        if (target.id) attach(image(target.id), VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        if (target.depth) {
            clears[count].depthStencil.depth = 1.0f;
            attach(image(target.depth), VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        }
        VkFramebufferCreateInfo info{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        info.renderPass = pass;
        info.attachmentCount = count;
        info.pAttachments = views;
        info.width = width;
        info.height = height;
        info.layers = 1;
        VkFramebuffer framebuffer = VK_NULL_HANDLE;
        VkResult result = d.vk.vkCreateFramebuffer(d.device, &info, nullptr, &framebuffer);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateFramebuffer", result); return false; }
        submission.framebuffers.push_back(framebuffer);
        VkRenderPassBeginInfo begin{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
        begin.renderPass = pass;
        begin.framebuffer = framebuffer;
        begin.renderArea.extent = {width, height};
        begin.clearValueCount = count;
        begin.pClearValues = clears;
        const auto command = submission.command;
        d.vk.vkCmdBeginRenderPass(command, &begin, VK_SUBPASS_CONTENTS_INLINE);
        // Both Naga paths keep WGSL clip space. Flip Y here, with picks and scissors in top-first pixels.
        const VkViewport viewport{0, float(height), float(width), -float(height), 0, 1};
        d.vk.vkCmdSetViewport(command, 0, 1, &viewport);
        for (const auto& draw : list.records()) {
            const uint32_t x = std::min<uint32_t>(draw.scissor[0], width);
            const uint32_t y = std::min<uint32_t>(draw.scissor[1], height);
            const VkRect2D scissor{{int32_t(x), int32_t(y)},
                                   {std::min<uint32_t>(draw.scissor[2], width - x),
                                    std::min<uint32_t>(draw.scissor[3], height - y)}};
            if (!scissor.extent.width || !scissor.extent.height || !draw.count || !draw.instance_count) continue;
            d.vk.vkCmdSetScissor(command, 0, 1, &scissor);
            bind(submission, draw, base, VK_PIPELINE_BIND_POINT_GRAPHICS);
            const auto& desc = pipeline_info(draw.pipeline).desc;
            for (uint32_t i = 0; i < desc.vertex_layout_count; ++i) {
                if (!desc.vertex_layouts[i].attribute_count) continue;
                const auto& binding = draw.vertex[i];
                const auto& buffer = objects_->buffers[handle_slot(binding.buffer.id)];
                d.vk.vkCmdBindVertexBuffers(command, i, 1, &buffer.buffer, &binding.offset);
            }
            if (draw.index_buffer) {
                const auto& indices = objects_->buffers[handle_slot(draw.index_buffer.id)];
                d.vk.vkCmdBindIndexBuffer(command, indices.buffer, draw.index_offset, VK_INDEX_TYPE_UINT32);
                d.vk.vkCmdDrawIndexed(command, draw.count, draw.instance_count, 0, int32_t(draw.first_vertex),
                                      draw.first_instance);
            } else {
                d.vk.vkCmdDraw(command, draw.count, draw.instance_count, draw.first_vertex, draw.first_instance);
            }
        }
        d.vk.vkCmdEndRenderPass(command);
        return true;
    }

    std::unique_ptr<BackendObjects> objects_;
    VkResult failure_ = VK_SUCCESS;
    std::string failure_message_;
};

}  // namespace

std::unique_ptr<Backend> make_vulkan_backend(std::shared_ptr<VulkanDevice> device, std::string* error) {
    std::string ignored;
    if (!error) error = &ignored;
    if (!device || !device->device || !device->queue) {
        *error = "a Vulkan backend requires a device and queue";
        return {};
    }
    auto backend = std::make_unique<VulkanBackend>(std::move(device));
    if (!backend->initialize(error)) return {};
    return backend;
}

std::unique_ptr<Backend> make_vulkan_graphics(std::shared_ptr<VulkanDevice> device,
                                              VulkanTextureSink& textures, std::string* error) {
    std::string ignored;
    if (!error) error = &ignored;
    if (!device || !device->instance || !device->physical || !device->device || !device->queue ||
        device->properties.apiVersion < VK_API_VERSION_1_1) {
        *error = "Vulkan graphics requires a Vulkan 1.1 device and queue";
        return {};
    }
    auto graphics = std::make_unique<Graphics>(*device, textures);
    if (!graphics->initialize(error)) return {};
    auto backend = std::make_unique<VulkanBackend>(std::move(device), std::move(graphics));
    if (!backend->initialize(error)) return {};
    return backend;
}

bool vulkan_device_lost(Backend& backend) {
    auto* vulkan = dynamic_cast<VulkanBackend*>(&backend);
    return vulkan && vulkan->device_lost();
}

}  // namespace caliper_gfx
