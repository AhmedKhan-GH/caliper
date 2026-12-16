// Headless Vulkan compute on the graphics layer. The core validates handles and ranges.
#include "gfx/vulkan_backend.h"
#include "gfx/backend_impl.h"
#include "gfx/vulkan_device.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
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
    if (binding.type == BindingType::Uniform)
        return binding.dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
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

Caps device_caps(const VulkanDevice& device) {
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
    return out;
}

struct ProgramObjects {
    std::shared_ptr<VulkanDevice> device;
    VkShaderModule shader = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    std::array<VkDescriptorSetLayout, kMaxBindGroups> groups{};
    uint8_t group_mask = 0;
    std::array<uint8_t, kMaxBindGroups> dynamic_base{};
    std::array<uint8_t, kMaxBindGroups> dynamic_count{};

    ~ProgramObjects() {
        if (layout) device->vk.vkDestroyPipelineLayout(device->device, layout, nullptr);
        for (VkDescriptorSetLayout group : groups)
            if (group) device->vk.vkDestroyDescriptorSetLayout(device->device, group, nullptr);
        if (shader) device->vk.vkDestroyShaderModule(device->device, shader, nullptr);
    }
};

struct PipelineObjects {
    std::shared_ptr<ProgramObjects> program;
    VkPipeline pipeline = VK_NULL_HANDLE;

    ~PipelineObjects() {
        if (pipeline) program->device->vk.vkDestroyPipeline(program->device->device, pipeline, nullptr);
    }
};

struct GroupEntry {
    uint32_t binding = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0, size = 0;
    bool arena = false;
};

struct GroupObjects {
    std::shared_ptr<ProgramObjects> program;
    std::vector<GroupEntry> entries;
};

struct Submission {
    std::shared_ptr<VulkanDevice> device;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkDescriptorPool descriptors = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VulkanBuffer arena;
    Serial serial = 0;
    bool reported = false;

    ~Submission() {
        if (fence) device->vk.vkDestroyFence(device->device, fence, nullptr);
        if (descriptors) device->vk.vkDestroyDescriptorPool(device->device, descriptors, nullptr);
        if (command) device->vk.vkFreeCommandBuffers(device->device, command_pool, 1, &command);
    }
};

struct BackendObjects {
    std::shared_ptr<VulkanDevice> device;
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
    std::vector<VulkanBuffer> buffers;
    std::vector<std::shared_ptr<ProgramObjects>> programs;
    std::vector<std::shared_ptr<PipelineObjects>> pipelines;
    std::vector<GroupObjects> groups;
    std::deque<std::unique_ptr<Submission>> submissions;
    ~BackendObjects() {
        submissions.clear();
        groups.clear();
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
    explicit VulkanBackend(std::shared_ptr<VulkanDevice> device)
        : Backend(device_caps(*device)), objects_(new BackendObjects) {
        objects_->device = std::move(device);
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
                if (!submission.reported) {
                    if (failure_ == VK_SUCCESS) complete(submission.serial);
                    else ended(submission.serial, failure_message_, failure_ == VK_ERROR_DEVICE_LOST);
                }
                objects_->submissions.pop_front();
            }
        } else {
            std::fprintf(stderr, "[vulkan] %s; GPU resources remain retained\n",
                         result_message("vkDeviceWaitIdle", result).c_str());
            retain_unconfirmed(std::move(objects_));
        }
    }

    bool device_lost() const { return failure_ == VK_ERROR_DEVICE_LOST; }
    bool uploads_pending() const override { return false; }

protected:
    bool on_create_buffer(uint32_t slot, const BufferDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        VulkanBuffer buffer;
        if (!objects_->device->allocate(buffer, desc.size, buffer_usage(desc.usage), error)) return false;
        grow(objects_->buffers, slot);
        objects_->buffers[slot] = std::move(buffer);
        return true;
    }

    bool on_create_texture(uint32_t, const TextureDesc&, std::string* error) override {
        *error = "the headless Vulkan backend supports compute buffers";
        return false;
    }
    bool on_create_sampler(uint32_t, const SamplerDesc&, std::string* error) override {
        *error = "the headless Vulkan backend supports compute buffers";
        return false;
    }
    bool on_create_render_pipeline(uint32_t, const RenderPipelineDesc&, std::string* error) override {
        *error = "the headless Vulkan backend supports compute pipelines";
        return false;
    }

    bool on_create_program(uint32_t slot, const ProgramDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        if (!desc.spirv || desc.spirv_bytes < 5 * sizeof(uint32_t) || desc.spirv_bytes % sizeof(uint32_t) ||
            desc.spirv[0] != 0x07230203u) {
            *error = "a Vulkan program requires SPIR-V words";
            return false;
        }
        for (uint32_t i = 0; i < desc.entry_count; ++i)
            if (desc.entries[i].stage != kStageCompute) {
                *error = "the headless Vulkan backend accepts compute entries";
                return false;
            }
        const auto& d = *objects_->device;
        auto program = std::make_shared<ProgramObjects>();
        program->device = objects_->device;
        VkShaderModuleCreateInfo shader{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        shader.codeSize = desc.spirv_bytes;
        shader.pCode = desc.spirv;
        VkResult result = d.vk.vkCreateShaderModule(d.device, &shader, nullptr, &program->shader);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateShaderModule", result); return false; }
        std::array<std::vector<VkDescriptorSetLayoutBinding>, kMaxBindGroups> bindings;
        uint32_t group_count = 0, uniforms = 0, storage = 0;
        for (uint32_t i = 0; i < desc.binding_count; ++i) {
            const BindingDesc& b = desc.bindings[i];
            if (!is_buffer_binding(b.type) || b.stages != kStageCompute) {
                *error = "the headless Vulkan backend accepts compute buffer bindings";
                return false;
            }
            VkDescriptorSetLayoutBinding binding{};
            binding.binding = b.binding;
            binding.descriptorType = descriptor_type(b);
            binding.descriptorCount = 1;
            binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            bindings[b.group].push_back(binding);
            group_count = std::max(group_count, uint32_t(b.group) + 1);
            program->group_mask |= uint8_t(1u << b.group);
            if (b.dynamic) ++program->dynamic_count[b.group];
            if (b.type == BindingType::Uniform) ++uniforms;
            else ++storage;
        }
        if (uniforms > d.properties.limits.maxPerStageDescriptorUniformBuffers ||
            uniforms > d.properties.limits.maxDescriptorSetUniformBuffers ||
            uint64_t(uniforms) + storage > d.properties.limits.maxPerStageResources) {
            *error = "the program exceeds the device descriptor limits";
            return false;
        }
        uint8_t dynamic_base = 0;
        for (uint32_t group = 0; group < group_count; ++group) {
            auto& entries = bindings[group];
            std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
                return a.binding < b.binding;
            });
            program->dynamic_base[group] = dynamic_base;
            dynamic_base = uint8_t(dynamic_base + program->dynamic_count[group]);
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
        info.stage.module = pipeline->program->shader;
        info.stage.pName = desc.entry;
        info.layout = pipeline->program->layout;
        VkResult result = d.vk.vkCreateComputePipelines(d.device, objects_->pipeline_cache, 1, &info,
                                                      nullptr, &pipeline->pipeline);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateComputePipelines", result); return false; }
        grow(objects_->pipelines, slot);
        objects_->pipelines[slot] = std::move(pipeline);
        return true;
    }

    bool on_create_bind_group(uint32_t slot, const BindGroupDesc& desc, std::string* error) override {
        if (!healthy(error)) return false;
        GroupObjects group;
        group.program = objects_->programs[handle_slot(desc.program.id)];
        for (const BindingDesc& binding : program_info(desc.program).bindings) {
            if (binding.group != desc.group) continue;
            const BindEntry* entry = nullptr;
            for (uint32_t i = 0; i < desc.entry_count; ++i)
                if (desc.entries[i].binding == binding.binding) entry = &desc.entries[i];
            GroupEntry out;
            out.binding = binding.binding;
            out.type = descriptor_type(binding);
            out.arena = entry->buffer == kArena;
            out.buffer = out.arena ? VK_NULL_HANDLE : objects_->buffers[handle_slot(entry->buffer.id)].buffer;
            out.offset = entry->offset;
            out.size = entry->size;
            if (!out.size)
                out.size = binding.type == BindingType::Uniform ? binding.size : buffer_info(entry->buffer).size - entry->offset;
            group.entries.push_back(out);
        }
        grow(objects_->groups, slot);
        objects_->groups[slot] = std::move(group);
        return true;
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
            case HandleKind::BindGroup:
                if (slot < objects_->groups.size()) objects_->groups[slot] = GroupObjects{};
                break;
            default: break;
        }
    }

    bool on_prepare_buffer_write(Serial last, std::string* error) override {
        if (!healthy(error)) return false;
        if (!completed(last) && !on_wait(last)) return healthy(error);
        return true;
    }
    void on_write_buffer(uint32_t slot, uint64_t offset, const void* data, uint64_t size, bool) override {
        std::memcpy(static_cast<uint8_t*>(objects_->buffers[slot].mapped) + offset, data, size_t(size));
    }
    void on_write_texture(uint32_t, const void*, uint32_t, bool) override {}
    void* on_mapped(uint32_t slot) override { return objects_->buffers[slot].mapped; }

    bool on_import_buffer(uint32_t slot, const ExternalBuffer& ext, ImportResult* result) override {
        if (!healthy(&result->reason)) return false;
        VulkanBuffer buffer;
        if (ext.kind == ExternalKind::VulkanBuffer) {
            if (!objects_->device->retain_buffer(buffer, ext, &result->reason)) return false;
        } else if (!objects_->device->import_host(buffer, ext, &result->reason)) return false;
        grow(objects_->buffers, slot);
        objects_->buffers[slot] = std::move(buffer);
        result->route = Route::InPlace;
        result->bytes_copied = 0;
        return true;
    }
    bool on_import_texture(uint32_t, const ExternalTexture&, ImportResult* result) override {
        result->reason = "the headless Vulkan backend imports buffers";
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
            complete(submission.serial);
            objects_->submissions.pop_front();
        }
    }

    bool on_submit(Serial serial, const Frame& frame, Stats*, std::string* error) override {
        on_poll();
        if (!healthy(error)) return false;
        auto& d = *objects_->device;
        for (const Pass& pass : frame.passes()) {
            if (const auto* dispatch = std::get_if<DispatchPass>(&pass)) {
                const uint32_t counts[] = {dispatch->x, dispatch->y, dispatch->z};
                for (uint32_t axis = 0; axis < 3; ++axis)
                    if (counts[axis] > d.properties.limits.maxComputeWorkGroupCount[axis]) {
                        *error = "the dispatch exceeds the device workgroup limits";
                        return false;
                    }
            } else if (const auto* wait = std::get_if<WaitPass>(&pass)) {
                if (wait->sync.kind != ExternalSync::Drained) {
                    *error = "the headless Vulkan backend requires completed external writes";
                    return false;
                }
            } else {
                *error = "the headless Vulkan backend submits compute passes";
                return false;
            }
        }
        auto submission = std::make_unique<Submission>();
        submission->device = objects_->device;
        submission->command_pool = objects_->command_pool;
        submission->serial = serial;
        if (frame.arena().size) {
            if (!d.allocate(submission->arena, align_up(frame.arena().size, 4), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, error))
                return false;
            std::memcpy(submission->arena.mapped, frame.arena().data, frame.arena().size);
        }
        if (!create_descriptor_pool(*submission, frame, error)) return false;
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = objects_->command_pool;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        allocation.commandBufferCount = 1;
        VkResult result = d.vk.vkAllocateCommandBuffers(d.device, &allocation, &submission->command);
        if (result != VK_SUCCESS) { *error = result_message("vkAllocateCommandBuffers", result); return false; }
        VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        result = d.vk.vkBeginCommandBuffer(submission->command, &begin);
        if (result != VK_SUCCESS) { *error = result_message("vkBeginCommandBuffer", result); return false; }
        barrier(submission->command, VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        for (const Pass& pass : frame.passes()) {
            const auto* dispatch = std::get_if<DispatchPass>(&pass);
            if (!dispatch) continue;
            if (!encode_dispatch(*submission, *dispatch, error)) return false;
            barrier(submission->command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
        barrier(submission->command, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        result = d.vk.vkEndCommandBuffer(submission->command);
        if (result != VK_SUCCESS) { *error = result_message("vkEndCommandBuffer", result); return false; }
        VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        result = d.vk.vkCreateFence(d.device, &fence, nullptr, &submission->fence);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateFence", result); return false; }
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &submission->command;
        // Reserve queue bookkeeping before the driver can accept the command.
        objects_->submissions.push_back(std::move(submission));
        result = d.vk.vkQueueSubmit(d.queue, 1, &submit, objects_->submissions.back()->fence);
        if (result != VK_SUCCESS) {
            objects_->submissions.pop_back();
            *error = result_message("vkQueueSubmit", result);
            if (result == VK_ERROR_DEVICE_LOST) record_failure(result, "vkQueueSubmit");
            return false;
        }
        return true;
    }

    bool on_wait(Serial serial) override {
        if (failure_ == VK_ERROR_DEVICE_LOST) return false;
        const auto& d = *objects_->device;
        while (!objects_->submissions.empty() && objects_->submissions.front()->serial <= serial) {
            const auto& submission = *objects_->submissions.front();
            VkResult result = d.vk.vkWaitForFences(d.device, 1, &submission.fence, VK_TRUE,
                                                 std::numeric_limits<uint64_t>::max());
            if (result != VK_SUCCESS) { record_failure(result, "vkWaitForFences"); return false; }
            if (failure_ == VK_SUCCESS) complete(submission.serial);
            else ended(submission.serial, failure_message_);
            objects_->submissions.pop_front();
        }
        return failure_ == VK_SUCCESS;
    }

    bool on_read_texture(Serial, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                         std::string* error) override {
        *error = "the headless Vulkan backend reads mapped buffers";
        return false;
    }
    void on_take_readback(uint32_t, std::vector<uint8_t>*) override {}
    uint64_t on_imgui_texture_id(uint32_t) override { return 0; }

private:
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
                if (!submission->reported) {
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

    bool create_descriptor_pool(Submission& submission, const Frame& frame, std::string* error) {
        std::map<VkDescriptorType, uint64_t> counts;
        uint64_t sets = 0;
        for (const Pass& pass : frame.passes()) {
            const auto* dispatch = std::get_if<DispatchPass>(&pass);
            if (!dispatch) continue;
            const auto& pipeline = *objects_->pipelines[handle_slot(dispatch->pipeline.id)];
            for (uint32_t group = 0; group < kMaxBindGroups; ++group) {
                if (!(pipeline.program->group_mask & (1u << group))) continue;
                ++sets;
                for (const auto& entry : objects_->groups[handle_slot(dispatch->groups[group].id)].entries)
                    ++counts[entry.type];
            }
        }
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
        const auto& d = *objects_->device;
        VkResult result = d.vk.vkCreateDescriptorPool(d.device, &pool, nullptr, &submission.descriptors);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateDescriptorPool", result); return false; }
        return true;
    }

    bool encode_dispatch(Submission& submission, const DispatchPass& dispatch, std::string* error) {
        const auto& d = *objects_->device;
        const auto& pipeline = *objects_->pipelines[handle_slot(dispatch.pipeline.id)];
        const auto& program = *pipeline.program;
        d.vk.vkCmdBindPipeline(submission.command, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline.pipeline);
        for (uint32_t group = 0; group < kMaxBindGroups; ++group) {
            if (!(program.group_mask & (1u << group))) continue;
            const auto& bindings = objects_->groups[handle_slot(dispatch.groups[group].id)].entries;
            VkDescriptorSetAllocateInfo allocation{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            allocation.descriptorPool = submission.descriptors;
            allocation.descriptorSetCount = 1;
            allocation.pSetLayouts = &program.groups[group];
            VkDescriptorSet set = VK_NULL_HANDLE;
            VkResult result = d.vk.vkAllocateDescriptorSets(d.device, &allocation, &set);
            if (result != VK_SUCCESS) { *error = result_message("vkAllocateDescriptorSets", result); return false; }
            std::vector<VkDescriptorBufferInfo> buffers(bindings.size());
            std::vector<VkWriteDescriptorSet> writes(bindings.size());
            for (size_t i = 0; i < bindings.size(); ++i) {
                const GroupEntry& binding = bindings[i];
                buffers[i].buffer = binding.arena ? submission.arena.buffer : binding.buffer;
                buffers[i].offset = binding.offset;
                buffers[i].range = binding.size;
                writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                writes[i].dstSet = set;
                writes[i].dstBinding = binding.binding;
                writes[i].descriptorCount = 1;
                writes[i].descriptorType = binding.type;
                writes[i].pBufferInfo = &buffers[i];
            }
            d.vk.vkUpdateDescriptorSets(d.device, uint32_t(writes.size()), writes.data(), 0, nullptr);
            d.vk.vkCmdBindDescriptorSets(submission.command, VK_PIPELINE_BIND_POINT_COMPUTE, program.layout,
                                         group, 1, &set, program.dynamic_count[group],
                                         dispatch.dynamic_offsets + program.dynamic_base[group]);
        }
        d.vk.vkCmdDispatch(submission.command, dispatch.x, dispatch.y, dispatch.z);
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

bool vulkan_device_lost(Backend& backend) {
    auto* vulkan = dynamic_cast<VulkanBackend*>(&backend);
    return vulkan && vulkan->device_lost();
}

}  // namespace caliper_gfx
