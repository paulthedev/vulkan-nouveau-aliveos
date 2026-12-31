/* vk_texfmt.c - texture format decode probes.
 *
 *   vk_texfmt
 *
 * Subtests (each uploads via CopyBufferToImage, samples nearest into an
 * RGBA8 render target, reads back and compares on the CPU):
 *   BC1    BC1_RGB_UNORM_BLOCK, endpoints red/blue, indices cycling 0..3
 *   SRGB   RGBA8_SRGB texel 128 -> linear ~55/255 in a UNORM8 target
 *   NPOT   100x100 RGBA8 gradient R=x sampled at texel centres
 *
 * Prints one line per subtest, exit code = number of failures.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "vk-rttex-spv.h"

#define CHECK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
	fprintf(stderr, "vk error %d at %s:%d\n", _r, __FILE__, __LINE__); exit(1); } } while (0)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties props;
static VkQueue queue;
static VkCommandBuffer cmd;
static VkFence fence;
static VkPipelineLayout pl;
static VkPipeline sample_pipe;
static VkShaderModule vmod;

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want)
{
	for (uint32_t i = 0; i < props.memoryTypeCount; i++)
		if ((bits & (1u << i)) && (props.memoryTypes[i].propertyFlags & want) == want)
			return i;
	fprintf(stderr, "no memory type\n");
	exit(1);
}

static VkDeviceMemory alloc_mem(VkMemoryRequirements req, VkMemoryPropertyFlags want)
{
	VkMemoryAllocateInfo ai = {
		.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
		.allocationSize = req.size,
		.memoryTypeIndex = mem_type(req.memoryTypeBits, want),
	};
	VkDeviceMemory mem;
	CHECK(vkAllocateMemory(dev, &ai, NULL, &mem));
	return mem;
}

static void barrier(VkCommandBuffer c, VkImage img, VkImageAspectFlags aspect,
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
	vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
			     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, NULL, 0, NULL, 1, &b);
}

static VkPipeline make_sample_pipeline(VkFormat cfmt, VkShaderModule fmod_in)
{
	VkShaderModule fmod = fmod_in;
	if (!fmod) {
		VkShaderModuleCreateInfo fci = {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = vk_rttex_frag_sample_spv_len,
			.pCode = (const uint32_t *)vk_rttex_frag_sample_spv,
		};
		CHECK(vkCreateShaderModule(dev, &fci, NULL, &fmod));
	}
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

/* Upload data[] (tightly packed w*h as given) into a fresh sampled texture
 * of fmt, sample it into out (RGBA8, same w/h), read back and return the
 * mapped readback buffer in *rb_out (caller unmaps). */
static uint8_t *run_case(VkFormat fmt, uint32_t w, uint32_t h,
			 const void *data, size_t data_size,
			 VkDeviceMemory *tex_mem_out, VkSampler samp)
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
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	VkImage tex;
	CHECK(vkCreateImage(dev, &ci, NULL, &tex));
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(dev, tex, &req);
	VkDeviceMemory texmem = alloc_mem(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(dev, tex, texmem, 0));
	*tex_mem_out = texmem;

	VkImageCreateInfo oci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = { w, h, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	};
	VkImage out;
	CHECK(vkCreateImage(dev, &oci, NULL, &out));
	vkGetImageMemoryRequirements(dev, out, &req);
	VkDeviceMemory outmem = alloc_mem(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(dev, out, outmem, 0));

	VkImageViewCreateInfo tvi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = tex,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = fmt,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};
	VkImageView tv;
	CHECK(vkCreateImageView(dev, &tvi, NULL, &tv));
	VkImageViewCreateInfo ovi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};
	VkImageView ov;
	CHECK(vkCreateImageView(dev, &ovi, NULL, &ov));

	/* staging buffer */
	VkBufferCreateInfo bci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = data_size,
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	};
	VkBuffer sb;
	CHECK(vkCreateBuffer(dev, &bci, NULL, &sb));
	vkGetBufferMemoryRequirements(dev, sb, &req);
	VkDeviceMemory smem = alloc_mem(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	CHECK(vkBindBufferMemory(dev, sb, smem, 0));
	uint8_t *smap;
	CHECK(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, (void **)&smap));
	memcpy(smap, data, data_size);
	vkUnmapMemory(dev, smem);

	/* readback buffer */
	VkBufferCreateInfo rbci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = (size_t)w * h * 4,
		.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer rb;
	CHECK(vkCreateBuffer(dev, &rbci, NULL, &rb));
	vkGetBufferMemoryRequirements(dev, rb, &req);
	VkDeviceMemory rmem = alloc_mem(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	CHECK(vkBindBufferMemory(dev, rb, rmem, 0));

	/* descriptor set for tv+samp */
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
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &dii,
	};
	vkUpdateDescriptorSets(dev, 1, &wr, 0, NULL);
	VkPipelineLayout pl2 = pl;

	VkCommandBufferBeginInfo cbb = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	CHECK(vkBeginCommandBuffer(cmd, &cbb));
	barrier(cmd, tex, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkBufferImageCopy xc = {
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { w, h, 1 },
	};
	vkCmdCopyBufferToImage(cmd, sb, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &xc);
	barrier(cmd, tex, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

	VkClearValue clr = { .color.float32 = { 0, 0, 0, 1 } };
	VkRenderingAttachmentInfo catt = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = ov,
		.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = clr,
	};
	VkRenderingInfo ri = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { { 0, 0 }, { w, h } },
		.layerCount = 1,
		.pColorAttachments = &catt,
		.colorAttachmentCount = 1,
	};
	VkViewport vpd = { 0, 0, (float)w, (float)h, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { w, h } };
	vkCmdBeginRendering(cmd, &ri);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sample_pipe);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl2, 0, 1, &dset, 0, NULL);
	vkCmdSetViewport(cmd, 0, 1, &vpd);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRendering(cmd);
	barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	VkBufferImageCopy rc = {
		.bufferRowLength = w, .bufferImageHeight = h,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { w, h, 1 },
	};
	vkCmdCopyImageToBuffer(cmd, out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rc);
	CHECK(vkEndCommandBuffer(cmd));
	VkSubmitInfo sub = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
	};
	CHECK(vkQueueSubmit(queue, 1, &sub, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkResetCommandBuffer(cmd, 0));

	uint8_t *rmap;
	CHECK(vkMapMemory(dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&rmap));
	return rmap;
}


static uint8_t *run_mip_case(VkSampler samp, VkPipeline lod_pipe)
{
	/* 4x4 level0 (R=x*60, G=y*60) + 2x2 level1 (2x2 averages) */
	uint8_t data[64 + 16];
	for (uint32_t y = 0; y < 4; y++)
		for (uint32_t x = 0; x < 4; x++) {
			uint8_t *px = data + (y * 4 + x) * 4;
			px[0] = (uint8_t)(x * 60);
			px[1] = (uint8_t)(y * 60);
			px[2] = 0;
			px[3] = 255;
		}
	static const uint8_t l1[4][2] = { {30,30}, {150,30}, {90,150}, {150,150} };
	for (int i = 0; i < 4; i++) {
		uint8_t *px = data + 64 + i * 4;
		px[0] = l1[i][0];
		px[1] = l1[i][1];
		px[2] = 0;
		px[3] = 255;
	}

	VkImageCreateInfo ci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = { 4, 4, 1 },
		.mipLevels = 2,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
	};
	VkImage tex;
	CHECK(vkCreateImage(dev, &ci, NULL, &tex));
	VkMemoryRequirements req;
	vkGetImageMemoryRequirements(dev, tex, &req);
	VkDeviceMemory texmem = alloc_mem(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(dev, tex, texmem, 0));

	VkImageCreateInfo oci = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
		.imageType = VK_IMAGE_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.extent = { 4, 4, 1 },
		.mipLevels = 1,
		.arrayLayers = 1,
		.samples = VK_SAMPLE_COUNT_1_BIT,
		.tiling = VK_IMAGE_TILING_OPTIMAL,
		.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
	};
	VkImage out;
	CHECK(vkCreateImage(dev, &oci, NULL, &out));
	vkGetImageMemoryRequirements(dev, out, &req);
	VkDeviceMemory outmem = alloc_mem(req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
	CHECK(vkBindImageMemory(dev, out, outmem, 0));

	VkImageViewCreateInfo tvi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = tex,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 0, 1 },
	};
	VkImageView tv;
	CHECK(vkCreateImageView(dev, &tvi, NULL, &tv));
	VkImageViewCreateInfo ovi = {
		.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
		.image = out,
		.viewType = VK_IMAGE_VIEW_TYPE_2D,
		.format = VK_FORMAT_R8G8B8A8_UNORM,
		.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
	};
	VkImageView ov;
	CHECK(vkCreateImageView(dev, &ovi, NULL, &ov));

	VkBufferCreateInfo sbci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = sizeof(data),
		.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
	};
	VkBuffer sb;
	CHECK(vkCreateBuffer(dev, &sbci, NULL, &sb));
	vkGetBufferMemoryRequirements(dev, sb, &req);
	VkDeviceMemory smem = alloc_mem(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	CHECK(vkBindBufferMemory(dev, sb, smem, 0));
	uint8_t *smap;
	CHECK(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, (void **)&smap));
	memcpy(smap, data, sizeof(data));
	vkUnmapMemory(dev, smem);

	VkBufferCreateInfo rbci = {
		.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
		.size = 4 * 4 * 4,
		.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
	};
	VkBuffer rb;
	CHECK(vkCreateBuffer(dev, &rbci, NULL, &rb));
	vkGetBufferMemoryRequirements(dev, rb, &req);
	VkDeviceMemory rmem = alloc_mem(req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
	CHECK(vkBindBufferMemory(dev, rb, rmem, 0));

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
		.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
	};
	VkWriteDescriptorSet wr = {
		.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
		.dstSet = dset, .dstBinding = 0, .descriptorCount = 1,
		.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.pImageInfo = &dii,
	};
	vkUpdateDescriptorSets(dev, 1, &wr, 0, NULL);

	VkCommandBufferBeginInfo cbb = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
	CHECK(vkBeginCommandBuffer(cmd, &cbb));
	barrier(cmd, tex, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
	VkBufferImageCopy xc[2] = {
		{ .bufferRowLength = 4, .bufferImageHeight = 4,
		  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		  .imageExtent = { 4, 4, 1 } },
		{ .bufferRowLength = 2, .bufferImageHeight = 2, .bufferOffset = 64,
		  .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 1, 0, 1 },
		  .imageExtent = { 2, 2, 1 } },
	};
	vkCmdCopyBufferToImage(cmd, sb, tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, xc);
	barrier(cmd, tex, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
	barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

	VkClearValue clr = { .color.float32 = { 0, 0, 0, 1 } };
	VkRenderingAttachmentInfo catt = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
		.imageView = ov,
		.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
		.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
		.storeOp = VK_ATTACHMENT_STORE_OP_STORE,
		.clearValue = clr,
	};
	VkRenderingInfo ri = {
		.sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
		.renderArea = { { 0, 0 }, { 4, 4 } },
		.layerCount = 1,
		.pColorAttachments = &catt,
		.colorAttachmentCount = 1,
	};
	VkViewport vpd = { 0, 0, 4.0f, 4.0f, 0, 1 };
	VkRect2D sc = { { 0, 0 }, { 4, 4 } };
	vkCmdBeginRendering(cmd, &ri);
	vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, lod_pipe);
	vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &dset, 0, NULL);
	vkCmdSetViewport(cmd, 0, 1, &vpd);
	vkCmdSetScissor(cmd, 0, 1, &sc);
	vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16,
			   (const float[]){ 2.0f, 0, 0, 1.0f });
	vkCmdDraw(cmd, 3, 1, 0, 0);
	vkCmdEndRendering(cmd);
	barrier(cmd, out, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
	VkBufferImageCopy rc = {
		.bufferRowLength = 4, .bufferImageHeight = 4,
		.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
		.imageExtent = { 4, 4, 1 },
	};
	vkCmdCopyImageToBuffer(cmd, out, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &rc);
	CHECK(vkEndCommandBuffer(cmd));
	VkSubmitInfo sub = {
		.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd,
	};
	CHECK(vkQueueSubmit(queue, 1, &sub, fence));
	CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
	CHECK(vkResetFences(dev, 1, &fence));
	CHECK(vkResetCommandBuffer(cmd, 0));

	uint8_t *rmap;
	CHECK(vkMapMemory(dev, rmem, 0, VK_WHOLE_SIZE, 0, (void **)&rmap));
	return rmap;
}

int main(void)
{
	VkApplicationInfo app = {
		.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
		.pApplicationName = "vk_texfmt",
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
	vkGetDeviceQueue(dev, qf, 0, &queue);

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
	CHECK(vkCreateCommandPool(dev, &pci, NULL, &cpool));
	cai.commandPool = cpool;
	CHECK(vkAllocateCommandBuffers(dev, &cai, &cmd));
	VkFenceCreateInfo fc = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
	CHECK(vkCreateFence(dev, &fc, NULL, &fence));

	VkSamplerCreateInfo sci = {
		.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
		.maxLod = 8.0f,
		.magFilter = VK_FILTER_NEAREST,
		.minFilter = VK_FILTER_NEAREST,
		.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
	};
	VkSampler samp;
	CHECK(vkCreateSampler(dev, &sci, NULL, &samp));

	/* pipeline layout with one combined sampler set (matches rttex) */
	VkDescriptorSetLayoutBinding bind = {
		.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
		.descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
	};
	VkDescriptorSetLayoutCreateInfo dli = {
		.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		.bindingCount = 1, .pBindings = &bind,
	};
	VkDescriptorSetLayout dsl0;
	CHECK(vkCreateDescriptorSetLayout(dev, &dli, NULL, &dsl0));
	VkPushConstantRange pc = { VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 16 };
	VkPipelineLayoutCreateInfo pli = {
		.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
		.setLayoutCount = 1,
		.pSetLayouts = &dsl0,
		.pushConstantRangeCount = 1,
		.pPushConstantRanges = &pc,
	};
	CHECK(vkCreatePipelineLayout(dev, &pli, NULL, &pl));

	VkShaderModuleCreateInfo vci = {
		.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
		.codeSize = vk_rttex_vert_spv_len,
		.pCode = (const uint32_t *)vk_rttex_vert_spv,
	};
	CHECK(vkCreateShaderModule(dev, &vci, NULL, &vmod));
	sample_pipe = make_sample_pipeline(VK_FORMAT_R8G8B8A8_UNORM, VK_NULL_HANDLE);

	int fails = 0;
	VkDeviceMemory tmem;

	/* BC1: c0=red f800, c1=blue 001f, indices cycle 0,1,2,3 per row */
	{
		uint8_t block[8];
		uint16_t c0 = 0xf800, c1 = 0x001f;
		uint32_t idx = 0;
		memcpy(block, &c0, 2);
		memcpy(block + 2, &c1, 2);
		for (int i = 0; i < 16; i++)
			idx |= (uint32_t)(i & 3) << (2 * i);
		memcpy(block + 4, &idx, 4);
		uint8_t *rb = run_case(VK_FORMAT_BC1_RGB_UNORM_BLOCK, 4, 4, block, 8, &tmem, samp);
		/* expected: idx0 red 255,0,0 ; idx1 blue 0,0,255 ;
		 * idx2 (2*red+blue)/3 in 565 space; idx3 black */
		static const uint8_t expv[4][3] = { {255,0,0}, {0,0,255}, {170,0,85}, {85,0,170} };
		unsigned bad = 0;
		for (uint32_t y = 0; y < 4; y++)
			for (uint32_t x = 0; x < 4; x++) {
				const uint8_t *px = rb + (y * 4 + x) * 4;
				const uint8_t *e = expv[x & 3];
				for (int c = 0; c < 3; c++)
					if (abs((int)px[c] - (int)e[c]) > 2)
						bad++;
			}
		printf("BC1: %s (bad channels=%u, row0:", bad ? "FAIL" : "ok", bad);
		for (int x = 0; x < 4; x++)
			printf(" (%u,%u,%u)", rb[x * 4], rb[x * 4 + 1], rb[x * 4 + 2]);
		printf(")\n");
		fails += bad != 0;
	}

	/* sRGB: 128 gray -> linear ~55 */
	{
		uint8_t texels[4] = { 128, 128, 128, 255 };
		uint8_t *rb = run_case(VK_FORMAT_R8G8B8A8_SRGB, 1, 1, texels, 4, &tmem, samp);
		printf("SRGB: %s (got %u expect ~55)\n",
		       abs((int)rb[0] - 55) <= 1 ? "ok" : "FAIL", rb[0]);
		fails += abs((int)rb[0] - 55) > 1;
	}

	/* NPOT gradient 100x100 R=x */
	{
		uint8_t *data = malloc(100 * 100 * 4);
		for (uint32_t y = 0; y < 100; y++)
			for (uint32_t x = 0; x < 100; x++) {
				uint8_t *p = data + (y * 100 + x) * 4;
				p[0] = (uint8_t)x;
				p[1] = (uint8_t)y;
				p[2] = 0;
				p[3] = 255;
			}
		uint8_t *rb = run_case(VK_FORMAT_R8G8B8A8_UNORM, 100, 100, data, 100 * 100 * 4, &tmem, samp);
		unsigned bad = 0;
		for (uint32_t y = 0; y < 100; y++)
			for (uint32_t x = 0; x < 100; x++) {
				const uint8_t *px = rb + (y * 100 + x) * 4;
				if (px[0] != (uint8_t)x || px[1] != (uint8_t)y)
					bad++;
			}
		printf("NPOT: %s (bad px=%u/10000, first=%u,%u)\n",
		       bad ? "FAIL" : "ok", bad, rb[0], rb[1]);
		fails += bad != 0;
		free(data);
	}

	/* BC5: two BC4 blocks.  R: a0=255 > a1=0 (8-value ramp);
	 * G: a0=0 < a1=255 (6-value ramp + 0/255/128 specials).
	 * Texel i uses index i%8 in both channels. */
	{
		uint8_t blk[16] = { 0 };
		blk[0] = 255; blk[1] = 0;    /* R endpoints */
		blk[8] = 0;   blk[9] = 255;  /* G endpoints */
		for (int i = 0; i < 16; i++) {
			uint64_t idx = (uint64_t)(i & 7);
			for (int b = 0; b < 2; b++) {
				uint64_t *w = (uint64_t *)(blk + b * 8) + 0;
				uint64_t cur;
				memcpy(&cur, blk + b * 8 + 2, 6);
				(void)w;
				cur &= ~(7ull << (3 * i));
				cur |= idx << (3 * i);
				memcpy(blk + b * 8 + 2, &cur, 6);
			}
		}
		/* NVIDIA BC4 decode (ryg blog): a0>a1 -> 6-interp /7 ramp
		 * (factor 36 on expanded 16-bit endpoints), a0<=a1 ->
		 * 4-interp /5 (factor 48) + indices 6=0, 7=255. */
		uint8_t expr[8], expg[8];
		{
			int diff = 0 - 255;
			int ae = 255 * 257, be = 0;
			int col[8] = { ae, be, ae + 36 * diff, ae + 72 * diff,
				       be - 36 * (diff << 2), ae + 36 * (diff << 2),
				       be - 72 * diff, be - 36 * diff };
			for (int i = 0; i < 8; i++)
				expr[i] = (uint8_t)((col[i] + 128) / 257);
			diff = 255 - 0;
			ae = 0; be = 255 * 257;
			int colg[8] = { ae, be, ae + 48 * diff, ae + 96 * diff,
					be - 96 * diff, be - 48 * diff, 0, 65535 };
			for (int i = 0; i < 8; i++)
				expg[i] = (uint8_t)((colg[i] + 128) / 257);
		}
		uint8_t *rb = run_case(VK_FORMAT_BC5_UNORM_BLOCK, 4, 4, blk, 16, &tmem, samp);
		unsigned bad = 0;
		for (uint32_t i = 0; i < 16; i++) {
			const uint8_t *px = rb + i * 4;
			if (abs((int)px[0] - expr[i & 7]) > 2 || abs((int)px[1] - expg[i & 7]) > 2)
				bad++;
		}
		printf("BC5: %s (bad px=%u/16)\n", bad ? "FAIL" : "ok", bad);
		for (uint32_t i = 0; i < 16; i++)
			printf("  px%u idx%u: R=%u G=%u (exp %u,%u)\n", i, i & 7,
			       rb[i * 4], rb[i * 4 + 1], expr[i & 7], expg[i & 7]);
		fails += bad != 0;
	}

	/* BC3: BC4 alpha block (255->0 ramp, indices = x) + BC1 color
	 * block (red/blue endpoints, indices cycle 0..3). */
	{
		uint8_t blk[16] = { 0 };
		blk[0] = 255; blk[1] = 0;
		for (int i = 0; i < 16; i++) {
			uint64_t cur;
			memcpy(&cur, blk + 2, 6);
			cur &= ~(7ull << (3 * i));
			cur |= (uint64_t)(i & 7) << (3 * i);
			memcpy(blk + 2, &cur, 6);
		}
		uint16_t c0 = 0xf800, c1 = 0x001f;
		uint32_t idx = 0;
		memcpy(blk + 8, &c0, 2);
		memcpy(blk + 10, &c1, 2);
		for (int i = 0; i < 16; i++)
			idx |= (uint32_t)(i & 3) << (2 * i);
		memcpy(blk + 12, &idx, 4);
		uint8_t expa[8];
		{
			/* BC3 alpha, a0=255 > a1=0: 6-interp mode,
			 * scale_and_round(k,d)=((k*d + (d>>3) + 128) >> 8) with k=36 */
			int diff = 0 - 255;
			int sar[8];
			/* col2..col7 per blog formulas (a=255, b=0) */
			sar[0] = 255;
			sar[1] = 0;
			sar[2] = 255 + ((36 * diff + (diff >> 3) + 128) >> 8);
			sar[3] = 255 + ((72 * diff + ((2 * diff) >> 3) + 128) >> 8);
			sar[4] = 0 + ((36 * (-4 * diff) + ((-4 * diff) >> 3) + 128) >> 8);
			sar[5] = 255 + ((36 * (4 * diff) + ((4 * diff) >> 3) + 128) >> 8);
			sar[6] = 0 + ((36 * (-2 * diff) + ((-2 * diff) >> 3) + 128) >> 8);
			sar[7] = 0 + ((36 * (-diff) + ((-diff) >> 3) + 128) >> 8);
			for (int i = 0; i < 8; i++)
				expa[i] = (uint8_t)sar[i];
		}
		static const uint8_t exprgb[4][3] = { {255,0,0}, {0,0,255}, {170,0,85}, {85,0,170} };
		uint8_t *rb = run_case(VK_FORMAT_BC3_UNORM_BLOCK, 4, 4, blk, 16, &tmem, samp);
		unsigned bad = 0;
		for (uint32_t i = 0; i < 16; i++) {
			const uint8_t *px = rb + i * 4;
			const uint8_t *e = exprgb[i & 3];
			if (abs((int)px[3] - expa[i & 7]) > 2 ||
			    abs((int)px[0] - e[0]) > 2 || abs((int)px[2] - e[2]) > 2)
				bad++;
		}
		printf("BC3: %s (bad px=%u/16)\n", bad ? "FAIL" : "ok", bad);
		for (uint32_t i = 0; i < 16; i++)
			printf("  px%u idx%u: RGBA=%u,%u,%u,%u (exp A=%u)\n", i, i & 7,
			       rb[i * 4], rb[i * 4 + 1], rb[i * 4 + 2], rb[i * 4 + 3], expa[i & 7]);
		fails += bad != 0;
	}

	/* LINEAR filtering at texel centres must return exact texels */
	{
		VkSamplerCreateInfo lsci = {
			.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
			.magFilter = VK_FILTER_LINEAR,
			.minFilter = VK_FILTER_LINEAR,
			.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
			.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
		};
		VkSampler samp_lin;
		CHECK(vkCreateSampler(dev, &lsci, NULL, &samp_lin));
		uint8_t data[64];
		for (uint32_t y = 0; y < 4; y++)
			for (uint32_t x = 0; x < 4; x++) {
				uint8_t *px = data + (y * 4 + x) * 4;
				px[0] = (uint8_t)(x * 60);
				px[1] = (uint8_t)(y * 60);
				px[2] = 0;
				px[3] = 255;
			}
		uint8_t *rb = run_case(VK_FORMAT_R8G8B8A8_UNORM, 4, 4, data, 64, &tmem, samp_lin);
		unsigned bad = 0;
		for (uint32_t y = 0; y < 4; y++)
			for (uint32_t x = 0; x < 4; x++) {
				const uint8_t *px = rb + (y * 4 + x) * 4;
				if (px[0] != (uint8_t)(x * 60) || px[1] != (uint8_t)(y * 60))
					bad++;
			}
		printf("LINEAR: %s (bad px=%u/16, px(1,0)=%u,%u)\n",
		       bad ? "FAIL" : "ok", bad, rb[4], rb[5]);
		fails += bad != 0;
	}

	/* Mip level 1 via textureLod, NEAREST */
	{
		VkShaderModuleCreateInfo fci = {
			.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
			.codeSize = vk_rttex_frag_lod_spv_len,
			.pCode = (const uint32_t *)vk_rttex_frag_lod_spv,
		};
		VkShaderModule lodmod;
		CHECK(vkCreateShaderModule(dev, &fci, NULL, &lodmod));
		VkPipeline lod_pipe = make_sample_pipeline(VK_FORMAT_R8G8B8A8_UNORM, lodmod);
		uint8_t *rb = run_mip_case(samp, lod_pipe);
		static const uint8_t l1[4][2] = { {30,30}, {150,30}, {90,150}, {150,150} };
		static const uint32_t probe[4] = { 0, 2, 8, 10 };
		unsigned bad = 0;
		for (int i = 0; i < 4; i++) {
			const uint8_t *px = rb + probe[i] * 4;
			if (px[0] != l1[i][0] || px[1] != l1[i][1])
				bad++;
		}
		printf("MIP1: %s (bad=%u/4)\n", bad ? "FAIL" : "ok", bad);
		for (uint32_t i = 0; i < 16; i++)
			printf("  px%u: R=%u G=%u\n", i, rb[i * 4], rb[i * 4 + 1]);
		fails += bad != 0;
	}

	printf("total failures: %d\n", fails);
	return fails ? 2 : 0;
}
