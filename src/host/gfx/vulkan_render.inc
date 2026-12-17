// Private graphics objects for vulkan_backend.cpp. Only the renderer supplies a texture sink.

VkFormat texture_format(Format format) {
    switch (format) {
        case Format::RGBA8Unorm: return VK_FORMAT_R8G8B8A8_UNORM;
        case Format::BGRA8Unorm: return VK_FORMAT_B8G8R8A8_UNORM;
        case Format::R8Unorm: return VK_FORMAT_R8_UNORM;
        case Format::R16Uint: return VK_FORMAT_R16_UINT;
        case Format::R32Uint: return VK_FORMAT_R32_UINT;
        case Format::RG32Uint: return VK_FORMAT_R32G32_UINT;
        case Format::R32Float: return VK_FORMAT_R32_SFLOAT;
        case Format::Depth32Float: return VK_FORMAT_D32_SFLOAT;
    }
    return VK_FORMAT_UNDEFINED;
}

VkFormat vertex_format(VertexFormat format) {
    switch (format) {
        case VertexFormat::F32: return VK_FORMAT_R32_SFLOAT;
        case VertexFormat::F32x2: return VK_FORMAT_R32G32_SFLOAT;
        case VertexFormat::F32x3: return VK_FORMAT_R32G32B32_SFLOAT;
        case VertexFormat::F32x4: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case VertexFormat::Unorm8x4: return VK_FORMAT_R8G8B8A8_UNORM;
        case VertexFormat::U8: return VK_FORMAT_R8_UINT;
        case VertexFormat::U32: return VK_FORMAT_R32_UINT;
        case VertexFormat::S32: return VK_FORMAT_R32_SINT;
        case VertexFormat::U32x2: return VK_FORMAT_R32G32_UINT;
    }
    return VK_FORMAT_UNDEFINED;
}

VkPrimitiveTopology topology(Topology mode) {
    switch (mode) {
        case Topology::TriangleList: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        case Topology::TriangleStrip: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        case Topology::LineList: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
        case Topology::LineStrip: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
        case Topology::PointList: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    }
    return VK_PRIMITIVE_TOPOLOGY_MAX_ENUM;
}

struct Image {
    std::shared_ptr<VulkanDevice> device;
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkExtent3D extent{};
    Format format{};
    uint32_t usage = 0;
    std::string upload_error;

    ~Image() {
        const auto& d = *device;
        if (view) d.vk.vkDestroyImageView(d.device, view, nullptr);
        if (image) d.vk.vkDestroyImage(d.device, image, nullptr);
        if (memory) d.vk.vkFreeMemory(d.device, memory, nullptr);
    }
};

struct Graphics {
    const VulkanDevice& device;
    VulkanTextureSink& sink;
    VkQueueFamilyProperties family{};
    VkPhysicalDeviceMemoryProperties memory{};
    VkPhysicalDeviceFeatures features{};
    PFN_vkGetPhysicalDeviceImageFormatProperties image_properties = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties format_properties = nullptr;
    std::map<std::tuple<Format, bool, bool, bool>, VkRenderPass> passes;
    std::vector<std::shared_ptr<Image>> images;
    std::vector<VkSampler> samplers;
    std::vector<VulkanBuffer> readbacks;

    Graphics(const VulkanDevice& d, VulkanTextureSink& textures) : device(d), sink(textures) {}

    ~Graphics() {
        for (const auto& pass : passes)
            if (pass.second) device.vk.vkDestroyRenderPass(device.device, pass.second, nullptr);
        for (VkSampler sampler : samplers)
            if (sampler) device.vk.vkDestroySampler(device.device, sampler, nullptr);
    }

    bool initialize(std::string* error) {
        // Instance queries must still refer to this device when another canvas loads volk.
        const auto queues = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(
            vkGetInstanceProcAddr(device.instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
        const auto get_memory = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(
            vkGetInstanceProcAddr(device.instance, "vkGetPhysicalDeviceMemoryProperties"));
        const auto get_features = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures>(
            vkGetInstanceProcAddr(device.instance, "vkGetPhysicalDeviceFeatures"));
        image_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceImageFormatProperties>(
            vkGetInstanceProcAddr(device.instance, "vkGetPhysicalDeviceImageFormatProperties"));
        format_properties = reinterpret_cast<PFN_vkGetPhysicalDeviceFormatProperties>(
            vkGetInstanceProcAddr(device.instance, "vkGetPhysicalDeviceFormatProperties"));
        if (!queues || !get_memory || !get_features || !image_properties || !format_properties) {
            *error = "Vulkan could not load the physical device queries";
            return false;
        }
        uint32_t count = 0;
        queues(device.physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        queues(device.physical, &count, families.data());
        constexpr auto required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if (device.family >= count || (families[device.family].queueFlags & required) != required) {
            *error = "Vulkan graphics requires a shared graphics and compute queue";
            return false;
        }
        family = families[device.family];
        get_memory(device.physical, &memory);
        get_features(device.physical, &features);
        return true;
    }

    bool create_image(Image& out, const TextureDesc& desc, std::string* error) {
        const auto& d = device;
        const bool depth = is_depth_format(desc.format);
        out.aspect = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        out.format = desc.format;
        out.extent = {desc.width, desc.height, 1};
        out.usage = desc.usage;
        VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
        info.imageType = VK_IMAGE_TYPE_2D;
        info.format = texture_format(desc.format);
        info.extent = out.extent;
        info.mipLevels = info.arrayLayers = 1;
        info.samples = VK_SAMPLE_COUNT_1_BIT;
        info.tiling = VK_IMAGE_TILING_OPTIMAL;
        if (desc.usage & kSampled) info.usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
        if (desc.usage & kStorageTex) info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
        if (desc.usage & kCopySrcTex) info.usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (desc.usage & kCopyDstTex) info.usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        if (desc.usage & kRenderTarget) {
            info.usage |= depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
            const auto& limits = d.properties.limits;
            if (desc.width > std::min(limits.maxFramebufferWidth, limits.maxViewportDimensions[0]) ||
                desc.height > std::min(limits.maxFramebufferHeight, limits.maxViewportDimensions[1])) {
                *error = "the render target exceeds the framebuffer or viewport limits";
                return false;
            }
        }
        VkImageFormatProperties props{};
        VkResult result = image_properties(d.physical, info.format, info.imageType, info.tiling, info.usage, 0, &props);
        if (result != VK_SUCCESS) { *error = result_message("vkGetPhysicalDeviceImageFormatProperties", result); return false; }
        if (desc.width > props.maxExtent.width || desc.height > props.maxExtent.height) {
            *error = "the texture exceeds the extent for this Vulkan format and usage";
            return false;
        }
        result = d.vk.vkCreateImage(d.device, &info, nullptr, &out.image);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateImage", result); return false; }
        VkMemoryRequirements req{};
        d.vk.vkGetImageMemoryRequirements(d.device, out.image, &req);
        VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
        dedicated.image = out.image;
        VkMemoryAllocateInfo alloc{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        alloc.pNext = &dedicated;
        alloc.allocationSize = req.size;
        while (alloc.memoryTypeIndex < memory.memoryTypeCount &&
               (!(req.memoryTypeBits & (1u << alloc.memoryTypeIndex)) ||
                !(memory.memoryTypes[alloc.memoryTypeIndex].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            ++alloc.memoryTypeIndex;
        if (alloc.memoryTypeIndex == memory.memoryTypeCount) {
            *error = "no device-local memory fits the texture";
            return false;
        }
        result = d.vk.vkAllocateMemory(d.device, &alloc, nullptr, &out.memory);
        if (result != VK_SUCCESS) { *error = result_message("vkAllocateMemory", result); return false; }
        result = d.vk.vkBindImageMemory(d.device, out.image, out.memory, 0);
        if (result != VK_SUCCESS) { *error = result_message("vkBindImageMemory", result); return false; }
        // An image with only transfer usage cannot have an image view.
        if (!(desc.usage & (kSampled | kStorageTex | kRenderTarget))) return true;
        VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        view.image = out.image;
        view.viewType = VK_IMAGE_VIEW_TYPE_2D;
        view.format = info.format;
        view.subresourceRange = {out.aspect, 0, 1, 0, 1};
        result = d.vk.vkCreateImageView(d.device, &view, nullptr, &out.view);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateImageView", result); return false; }
        return true;
    }

    // Load and clear versions share pipeline compatibility. Attachment order is color, ID, depth.
    VkRenderPass render_pass(Format color, bool id, bool depth, bool clear, std::string* error) {
        auto& pass = passes[{color, id, depth, clear}];
        if (pass) return pass;
        VkAttachmentDescription attachments[3]{};
        uint32_t count = 0;
        auto add = [&](Format format) {
            VkAttachmentDescription& a = attachments[count];
            a.format = texture_format(format);
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.initialLayout = a.finalLayout = is_depth_format(format)
                ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            return VkAttachmentReference{count++, a.initialLayout};
        };
        VkAttachmentReference colors[2]{add(color)};
        if (id) colors[1] = add(Format::RG32Uint);
        VkAttachmentReference z{};
        if (depth) z = add(Format::Depth32Float);
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = id ? 2 : 1;
        subpass.pColorAttachments = colors;
        subpass.pDepthStencilAttachment = depth ? &z : nullptr;
        VkRenderPassCreateInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        info.attachmentCount = count;
        info.pAttachments = attachments;
        info.subpassCount = 1;
        info.pSubpasses = &subpass;
        VkResult result = device.vk.vkCreateRenderPass(device.device, &info, nullptr, &pass);
        if (result != VK_SUCCESS) {
            *error = result_message("vkCreateRenderPass", result);
            pass = VK_NULL_HANDLE;
        }
        return pass;
    }

    bool create_pipeline(PipelineObjects& out, const RenderPipelineDesc& desc, VkPipelineCache cache,
                         std::string* error) {
        const auto& program = *out.program;
        const auto& limits = device.properties.limits;
        if (desc.id_target && desc.blend != Blend::Opaque && !features.independentBlend) {
            *error = "a blended pipeline with a pick target requires independentBlend";
            return false;
        }
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = program.module(kStageVertex, desc.vertex_entry);
        stages[0].pName = desc.vertex_entry;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = program.module(kStageFragment, desc.fragment_entry);
        stages[1].pName = desc.fragment_entry;

        VkVertexInputBindingDescription bindings[kMaxVertexBuffers]{};
        VkVertexInputAttributeDescription attributes[kMaxVertexBuffers * kMaxAttributesPerBuffer]{};
        VkPipelineVertexInputStateCreateInfo vertex{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vertex.pVertexBindingDescriptions = bindings;
        vertex.pVertexAttributeDescriptions = attributes;
        for (uint32_t i = 0; i < desc.vertex_layout_count; ++i) {
            const auto& layout = desc.vertex_layouts[i];
            if (!layout.attribute_count) continue;
            bindings[vertex.vertexBindingDescriptionCount++] = {
                i, layout.stride, layout.step == Step::Instance ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
            for (uint32_t j = 0; j < layout.attribute_count; ++j) {
                const auto& attribute = layout.attributes[j];
                const VkFormat format = vertex_format(attribute.format);
                VkFormatProperties props{};
                format_properties(device.physical, format, &props);
                if (!(props.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) ||
                    attribute.offset > limits.maxVertexInputAttributeOffset) {
                    *error = "the device does not support this vertex attribute format or offset";
                    return false;
                }
                attributes[vertex.vertexAttributeDescriptionCount++] = {attribute.location, i, format, attribute.offset};
            }
        }
        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = topology(desc.topology);
        assembly.primitiveRestartEnable = desc.topology == Topology::TriangleStrip || desc.topology == Topology::LineStrip;
        VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        viewport.viewportCount = viewport.scissorCount = 1;
        const VkDynamicState dynamic_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = uint32_t(std::size(dynamic_states));
        dynamic.pDynamicStates = dynamic_states;
        VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        raster.polygonMode = VK_POLYGON_MODE_FILL;
        raster.cullMode = VK_CULL_MODE_NONE;
        raster.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        raster.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo depth{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        depth.depthTestEnable = desc.depth_test || desc.depth_write;
        depth.depthCompareOp = desc.depth_test ? VK_COMPARE_OP_LESS_OR_EQUAL : VK_COMPARE_OP_ALWAYS;
        depth.depthWriteEnable = desc.depth_write;

        VkPipelineColorBlendAttachmentState colors[2]{};
        colors[0].colorWriteMask = colors[1].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                                             VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        if (desc.blend != Blend::Opaque) {
            const bool alpha = desc.blend == Blend::Alpha;
            colors[0].blendEnable = VK_TRUE;
            colors[0].colorBlendOp = colors[0].alphaBlendOp = VK_BLEND_OP_ADD;
            colors[0].srcColorBlendFactor = alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
            colors[0].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            colors[0].dstColorBlendFactor = colors[0].dstAlphaBlendFactor =
                alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE;
        }
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = desc.id_target ? 2 : 1;
        blend.pAttachments = colors;
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount = uint32_t(std::size(stages));
        info.pStages = stages;
        info.pVertexInputState = &vertex;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &viewport;
        info.pRasterizationState = &raster;
        info.pMultisampleState = &samples;
        info.pDepthStencilState = desc.depth ? &depth : nullptr;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = program.layout;
        info.renderPass = render_pass(desc.color_format, desc.id_target, desc.depth, false, error);
        if (!info.renderPass) return false;
        VkResult result = device.vk.vkCreateGraphicsPipelines(device.device, cache, 1, &info, nullptr, &out.pipeline);
        if (result != VK_SUCCESS) { *error = result_message("vkCreateGraphicsPipelines", result); return false; }
        return true;
    }
};
