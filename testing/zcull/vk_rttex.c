/* vk_rttex.c - render-to-texture coherency probe.
 *
 *   vk_rttex [frames]
 *
 * Each frame: pass 1 renders a solid red value (alternating 0 / 255)
 * into a sampled texture; pass 2 samples that texture and writes the
 * sampled value to the readback buffer.  A stale texture-cache read
 * shows last frame's value.  Prints mismatches.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "vk-rttex-spv.h"

#define CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
	fprintf(stderr, "vk error %d at %s:%d\n", _r, __FILE__, __LINE__); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties props;

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want)
{
	for (uint32_t i = 0; i < props.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "no memory type\n");
	exit(1);
}

static VkDeviceMemory bind(VkImage img, VkDeviceSize *size)
{
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(dev, img, &req);
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = req.size,
		.memoryTypeIndex = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
	};
	VkDeviceMemory mem;
	CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
	CHECK(vkBindImageMemory(dev, img, mem, 0));
	*size = req.size;
	return mem;
}

static VkImage make_image(VkFormat fmt, uint32_t w, uint32_t h, VkImageUsageFlags usage)
{
	VkImageCreateInfo ci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = fmt,
		.extent = { w, h, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = usage,
	};
	VkImage img;
	CHECK(vkCreateImage(dev, &ci, NULL, &img));
	bind(img, &(VkDeviceSize){ 0 });
	return img;
}

static VkImageView view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect)
{
	VkImageViewCreateInfo ci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = img,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = fmt,
		.subresourceRange = { aspect, 0, 1, 0, 1 },
	};
	VkImageView v;
	CHECK(vkCreateImageView(dev, &ci, NULL, &v));
	return v;
}

static void barrier(VkCommandBuffer cmd, VkImage img, VkImageAspectFlags aspect,
		    VkImageLayout old, VkImageLayout new_layout)
{
	VkImageMemoryBarrier b = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
		.oldLayout = old,
		.newLayout = new_layout,
		.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
		.image = img,
		.subresourceRange = { aspect, 0, 1, 0, 1 },
		.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
		.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
	};
	vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkPipeline make_pipeline(VkShaderModule vmod, VkShaderModule fmod,
				VkPipelineLayout pl, VkFormat cfmt)
{
	VkPipelineShaderStageCreateInfo st[2] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vmod, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fmod, .pName = "main" },
	};
	VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	VkPipelineInputAssemblyStateCreateInfo ia = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		 .viewportCount = 1, .scissorCount = 1 };
	VkPipelineRasterizationStateCreateInfo rs = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.cullMode = VK_CULL_MODE_NONE,
		.lineWidth = 1.0f,
	};
	VkPipelineMultisampleStateCreateInfo ms = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xf };
	VkPipelineColorBlendStateCreateInfo cb = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 1,
		.pAttachments = &cba,
	};
	VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dy = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dyn,
	};
	VkPipelineRenderingCreateInfo ri = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.pColorAttachmentFormats = &cfmt,
		.colorAttachmentCount = 1,
	};
	VkGraphicsPipelineCreateInfo gp = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = st,
		.pVertexInputState = &vi,
		.pInputAssemblyState = &ia,
		.pViewportState = &vp,
		.pRasterizationState = &rs,
		.pMultisampleState = &ms,
		.pColorBlendState = &cb,
		.pDynamicState = &dy,
		.layout = pl,
		.pNext = &ri,
	};
	VkPipeline pipe;
	CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, NULL, &pipe));
	return pipe;
}

static VkPipeline make_depth_pipeline(VkShaderModule vmod, VkShaderModule fmod,
				      VkPipelineLayout pl, VkFormat dfmt)
{
	VkPipelineShaderStageCreateInfo st[2] = {
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vmod, .pName = "main" },
		{ .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
		  .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fmod, .pName = "main" },
	};
	VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
	VkPipelineInputAssemblyStateCreateInfo ia = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
		.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
	};
	VkPipelineViewportStateCreateInfo vp = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
		 .viewportCount = 1, .scissorCount = 1 };
	VkPipelineRasterizationStateCreateInfo rs = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
		.cullMode = VK_CULL_MODE_NONE,
		.lineWidth = 1.0f,
	};
	VkPipelineMultisampleStateCreateInfo ms = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
		.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
	};
	VkPipelineDepthStencilStateCreateInfo ds = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
		.depthTestEnable = VK_TRUE,
		.depthWriteEnable = VK_TRUE,
		.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
	};
	VkPipelineColorBlendStateCreateInfo cb = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
		.attachmentCount = 0,
	};
	VkDynamicState dyn[] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
	VkPipelineDynamicStateCreateInfo dy = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
		.dynamicStateCount = 2,
		.pDynamicStates = dyn,
	};
	VkPipelineRenderingCreateInfo ri = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
		.depthAttachmentFormat = dfmt,
		.stencilAttachmentFormat = dfmt,
	};
	VkGraphicsPipelineCreateInfo gp = {
		.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
		.stageCount = 2,
		.pStages = st,
		.pVertexInputState = &vi,
		.pInputAssemblyState = &ia,
		.pViewportState = &vp,
		.pRasterizationState = &rs,
		.pMultisampleState = &ms,
		.pDepthStencilState = &ds,
		.pColorBlendState = &cb,
		.pDynamicState = &dy,
		.layout = pl,
		.pNext = &ri,
	};
	VkPipeline pipe;
	CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gp, NULL, &pipe));
	return pipe;
}

int main(int argc, char **argv)
{
	const uint32_t frames = argc > 1 ? strtoul(argv[1], NULL, 0) : 120;
	const uint32_t mode = argc > 2 ? strtoul(argv[2], NULL, 0) : 0;
	const int depth_mode = (mode >= 2 && mode <= 4);
	const uint32_t W = 64, H = 64;

	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "vk_rttex",
		.apiVersion = VK_API_VERSION_1_3,
	};
	VkInstanceCreateInfo ici = {
		.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
		.pApplicationInfo = &app,
	};
	VkInstance inst;
	CHECK(vkCreateInstance(&ici, NULL, &inst));
	uint32_t n = 0;
	CHECK(vkEnumeratePhysicalDevices(inst, &n, NULL));
	CHECK(n >= 1 ? VK_SUCCESS : VK_ERROR_INITIALIZATION_FAILED);
	VkPhysicalDevice *pds = calloc(n, sizeof(*pds));
	CHECK(vkEnumeratePhysicalDevices(inst, &n, pds));
	VkPhysicalDevice pd = pds[0];
	for (uint32_t i = 0; i < n; i++) {
		VkPhysicalDeviceProperties pr;
		vkGetPhysicalDeviceProperties(pds[i], &pr);
		fprintf(stderr, "device %u: %s (vendor 0x%x)\n", i, pr.deviceName, pr.vendorID);
		if (pr.vendorID == 0x10de)
			pd = pds[i];
	}
	free(pds);

	uint32_t qf = 0, qn = 0;
	vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, NULL);
	VkQueueFamilyProperties *qps = calloc(qn, sizeof(*qps));
	vkGetPhysicalDeviceQueueFamilyProperties(pd, &qn, qps);
	for (uint32_t i = 0; i < qn; i++)
		if (qps[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { qf = i; break; }
	float prio = 0;
	VkDeviceQueueCreateInfo qi = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
		.queueFamilyIndex = qf,
		.queueCount = 1,
		.pQueuePriorities = &prio,
	};
	VkPhysicalDeviceDynamicRenderingFeatures dynFeat = {
		.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES,
		.dynamicRendering = VK_TRUE,
	};
	VkDeviceCreateInfo dc = {
		.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
		.pNext = &dynFeat,
		.queueCreateInfoCount = 1,
		.pQueueCreateInfos = &qi,
	};
	CHECK(vkCreateDevice(pd, &dc, NULL, &dev));
	vkGetPhysicalDeviceMemoryProperties(pd, &props);
	VkQueue queue;
	vkGetDeviceQueue(dev, qf, 0, &queue);

	VkFormat texfmt = depth_mode ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
	VkImage tex = make_image(texfmt, W, H,
				 depth_mode ? (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) : (mode == 6 ? (VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT)));
	VkImage out = make_image(VK_FORMAT_R8G8B8A8_UNORM, W, H,
				 VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
	VkImageView tv = view(tex, texfmt, depth_mode ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT);
	VkImageView ov = view(out, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);

	/* sampler + descriptor */
	VkSamplerCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.compareEnable = (mode == 4),
		.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	VkSampler samp;
	CHECK(vkCreateSampler(dev, &sci, NULL, &samp));
	VkDescriptorSetLayoutBinding bind = {
		.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutCreateInfo dli = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1, .pBindings = &bind,
	};
	VkDescriptorSetLayout dsl;
	CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl));
	VkDescriptorPoolSize psz = { .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1 };
	VkDescriptorPoolCreateInfo dpi = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
		.maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &psz,
	};
	VkDescriptorPool pool;
	CHECK(vkCreateDescriptorPool(dev, &dpi, NULL, &pool));
	VkDescriptorSetAllocateInfo dai = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
		.descriptorPool = pool, .descriptorSetCount = 1, .pSetLayouts = &dsl,
	};
	VkDescriptorSet dset;
	CHECK(vkAllocateDescriptorSets(dev, &dai, &dset));
	VkDescriptorImageInfo dii = {
		.sampler = samp, .imageView = tv,
		.imageLayout = depth_mode ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &dii,
	};
	vkUpdateDescriptorSets(dev, 1, &wr, 0, NULL);

	VkPushConstantRange pc = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16 };
	VkPipelineLayoutCreateInfo pli = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &dsl,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pc,
	};
	VkPipelineLayout pl;
	CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));

	VkShaderModuleCreateInfo vci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = vk_rttex_vert_spv_len,
		.pCode = (const uint32_t *)vk_rttex_vert_spv,
	};
	VkShaderModule vmod;
	CHECK(vkCreateShaderModule(dev, &vci, NULL, &vmod));
	VkShaderModuleCreateInfo fci1 = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = vk_rttex_frag_fill_spv_len,
		.pCode = (const uint32_t *)vk_rttex_frag_fill_spv,
	};
	const uint32_t gather_mode = (mode == 1 || mode == 3);
	const uint32_t shadow_mode = (mode == 4);
	VkShaderModuleCreateInfo fci2 = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = shadow_mode ? vk_rttex_frag_shadow_spv_len : gather_mode ? vk_rttex_frag_gather_spv_len : vk_rttex_frag_sample_spv_len,
		.pCode = (const uint32_t *)(shadow_mode ? vk_rttex_frag_shadow_spv : gather_mode ? vk_rttex_frag_gather_spv : vk_rttex_frag_sample_spv),
	};
	VkShaderModule ffill, fsample;
	CHECK(vkCreateShaderModule(dev, &fci1, NULL, &ffill));
	CHECK(vkCreateShaderModule(dev, &fci2, NULL, &fsample));
	VkPipeline pfill = make_pipeline(vmod, ffill, pl, VK_FORMAT_R8G8B8A8_UNORM);
	VkPipeline psample = make_pipeline(vmod, fsample, pl, VK_FORMAT_R8G8B8A8_UNORM);
	VkPipeline pfilldepth = VK_NULL_HANDLE;
	if (depth_mode) {
		VkShaderModuleCreateInfo fci3 = {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = vk_rttex_frag_filldepth_spv_len,
			.pCode = (const uint32_t *)vk_rttex_frag_filldepth_spv,
		};
		VkShaderModule fdepth;
		CHECK(vkCreateShaderModule(dev, &fci3, NULL, &fdepth));
		pfilldepth = make_depth_pipeline(vmod, fdepth, pl, VK_FORMAT_D32_SFLOAT);
	}

	VkCommandPoolCreateInfo pci = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
		.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
		.queueFamilyIndex = qf,
	};
	VkCommandPool cpool;
	VkCommandBufferAllocateInfo cai = {
		.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
		.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
		.commandBufferCount = 1,
	};
	VkCommandBuffer cmd;
	VkFenceCreateInfo fc = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	VkFence fence;
	CHECK(vkCreateCommandPool(dev, &pci, NULL, &cpool));
	cai.commandPool = cpool;
	CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
	CHECK(vkCreateFence(dev, &fc, NULL, &fence));

	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = W * H * 4 * 2,
		.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer rb;
	VkDeviceMemory rmem;
	VkMemoryRequirements req;
	VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
	CHECK(vkCreateBuffer(dev, &bci, NULL, &rb));
	vkGetBufferMemoryRequirements(dev, rb, &req);
	mai.allocationSize = req.size;
	mai.memoryTypeIndex = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	CHECK(vkAllocateMemory(dev, &mai, NULL, &rmem));
	CHECK(vkBindBufferMemory(dev, rb, rmem, 0));
	uint8_t *rmap;
	CHECK(vkMapMemory(dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&rmap));

	VkBuffer srcbufs[2];
	if (mode == 6) {
		for (int b = 0; b < 2; b++) {
			VkBufferCreateInfo sbci = {
				.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
				.size = W * H * 4,
				.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
			};
			VkDeviceMemory smem;
			CHECK(vkCreateBuffer(dev, &sbci, NULL, &srcbufs[b]));
			vkGetBufferMemoryRequirements(dev, srcbufs[b], &req);
			mai.allocationSize = req.size;
			mai.memoryTypeIndex = mem_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
			CHECK(vkAllocateMemory(dev, &mai, NULL, &smem));
			CHECK(vkBindBufferMemory(dev, srcbufs[b], smem, 0));
			uint8_t *smap;
			CHECK(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, (void **)&smap));
			memset(smap, b ? 0xff : 0x00, W * H * 4);
			for (uint32_t i = 0; i < W * H; i++)
				smap[i * 4 + 3] = 0xff;
			vkUnmapMemory(dev, smem);
		}
	}

	VkViewport vpd = { 0, 0, (float)W, (float)H, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { W, H } };
	VkClearValue clr0 = { .color.float32 = { 0, 0, 0, 1 } };
	VkRenderingAttachmentInfo catt_tex = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = tv,
		.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = clr0,
	};
	VkRenderingAttachmentInfo catt_out = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = ov,
		.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = clr0,
	};
	VkRenderingInfo rtex = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = sc,
		.layerCount = 1,
		.pColorAttachments = &catt_tex,
		.colorAttachmentCount = 1,
	};
	VkRenderingInfo rout = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = sc,
		.layerCount = 1,
		.pColorAttachments = &catt_out,
		.colorAttachmentCount = 1,
	};
	VkRenderingAttachmentInfo datt_tex = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = tv,
		.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = { .depthStencil = { 1.0f, 0 } },
	};
	VkRenderingInfo rtexdepth = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = sc,
		.layerCount = 1,
		.pDepthAttachment = &datt_tex,
	};
	const VkImageAspectFlags texAspect = depth_mode ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
	const VkImageLayout texAttachLayout = depth_mode ? VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL : (mode == 6 ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
	const VkImageLayout texSampleLayout = depth_mode ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	VkBufferImageCopy cpy = {
		.bufferRowLength = W, .bufferImageHeight = H,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { W, H, 1 },
	};
	VkSubmitInfo sub = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
	};
	VkCommandBufferBeginInfo cbb = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };

	unsigned mismatches = 0;
	for (uint32_t f = 0; f < frames; f++) {
		CHECK(vkBeginCommandBuffer(cmd, &cbb));
		barrier(cmd, tex, texAspect, VK_IMAGE_LAYOUT_UNDEFINED, texAttachLayout);
		barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
		float v = (f & 1) ? 1.0f : 0.0f;
		/* pass 1: fill texture with v */
		if (mode == 6) {
			VkBufferImageCopy xc = {
				.bufferRowLength = W, .bufferImageHeight = H,
				.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
				.imageExtent = { W, H, 1 },
			};
			vkCmdCopyBufferToImage(cmd, srcbufs[f & 1], tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &xc);
		} else if (depth_mode) {
			datt_tex.clearValue.depthStencil.depth = v;
			vkCmdBeginRendering(cmd, &rtexdepth);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pfilldepth);
		} else {
			vkCmdBeginRendering(cmd, &rtex);
			vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pfill);
		}
		if (mode != 6) {
			vkCmdSetViewport(cmd, 0, 1, &vpd);
			vkCmdSetScissor(cmd, 0, 1, &sc);
			vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
					   (const float[]){ v, v, v, 1.0f });
			vkCmdDraw(cmd, 3, 1, 0, 0);
			vkCmdEndRendering(cmd);
		}
		/* render-to-texture transition, like a shadow map pass */
		barrier(cmd, tex, texAspect, texAttachLayout, texSampleLayout);
		/* pass 2: sample it to the output image */
		vkCmdBeginRendering(cmd, &rout);
		vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, psample);
		vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
		vkCmdSetViewport(cmd, 0, 1, &vpd);
		vkCmdSetScissor(cmd, 0, 1, &sc);
		vkCmdDraw(cmd, 3, 1, 0, 0);
		vkCmdEndRendering(cmd);
		barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
		VkBufferImageCopy c = cpy;
		c.bufferOffset = (f & 1) * (W * H * 4);
		vkCmdCopyImageToBuffer(cmd, out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &c);
		CHECK(vkEndCommandBuffer(cmd));
		CHECK(vkQueueSubmit(queue, 1, &sub, fence));
		CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
		CHECK(vkResetFences(dev, 1, &fence));
		CHECK(vkResetCommandBuffer(cmd, 0));

		const uint8_t expect = (f & 1) ? 255 : 0;
		const uint8_t *row = rmap + (f & 1) * (W * H * 4);
		unsigned bad = 0;
		for (uint32_t i = 0; i < W * H; i++)
			if (row[i * 4] != expect)
				bad++;
		if (bad) {
			mismatches++;
			if (mismatches <= 3)
				printf("frame %u: %u/%u px stale (got %u expect %u)\n",
				       f, bad, W * H, row[0], expect);
		}
	}
	printf("frames=%u mismatched_frames=%u %s\n", frames, mismatches,
	       mismatches ? "STALE" : "ok");
	return mismatches ? 2 : 0;
}
