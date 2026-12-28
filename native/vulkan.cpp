#include "api.h"
#include "vk.h"
#include <cstring>
#include <vulkan/vulkan.hpp>

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  Buffer(vk::Device d, vk::PhysicalDevice gpu, size_t bytes) {
    buffer = d.createBufferUnique(
        {{}, bytes, vk::BufferUsageFlagBits::eStorageBuffer});
    auto req = d.getBufferMemoryRequirements(*buffer);
    auto props = gpu.getMemoryProperties();
    auto flags = vk::MemoryPropertyFlagBits::eHostVisible |
                 vk::MemoryPropertyFlagBits::eHostCoherent;
    for (uint i = 0; i < props.memoryTypeCount; i++) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags) {
        memory = d.allocateMemoryUnique({req.size, i});
        d.bindBufferMemory(*buffer, *memory, 0);
        return;
      }
    }
    throw std::runtime_error("No coherent host-visible storage memory");
  }
};

EXPORT int kiriscope_v1_vulkan(ARGS) try {
  auto instance = vk::createInstanceUnique({});
  for (auto gpu : instance->enumeratePhysicalDevices()) {
    auto limits = gpu.getProperties().limits;
    if (limits.maxComputeWorkGroupInvocations < 256)
      continue;
    auto queues = gpu.getQueueFamilyProperties();
    uint q = 0;
    while (q < queues.size() &&
           !(queues[q].queueFlags & vk::QueueFlagBits::eCompute))
      ++q;
    if (q == queues.size())
      continue;
    float priority = 1;
    vk::DeviceQueueCreateInfo queueInfo({}, q, 1, &priority);
    auto d = gpu.createDeviceUnique({{}, queueInfo});
    size_t bytes = size_t(w) * h * 4;
    Buffer src(*d, gpu, bytes), dst(*d, gpu, bytes);
    memcpy(d->mapMemory(*src.memory, 0, bytes), input, bytes);
    d->unmapMemory(*src.memory);

    constexpr auto storage = vk::DescriptorType::eStorageBuffer;
    constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
    vk::DescriptorSetLayoutBinding bindings[] = {{0, storage, 1, compute},
                                                 {1, storage, 1, compute}};
    auto setLayout = d->createDescriptorSetLayoutUnique({{}, 2, bindings});
    vk::DescriptorPoolSize sizes(storage, 2);
    auto pool = d->createDescriptorPoolUnique({{}, 1, sizes});
    auto set = d->allocateDescriptorSets({*pool, 1, &*setLayout})[0];
    vk::DescriptorBufferInfo a(*src.buffer, 0, bytes), b(*dst.buffer, 0, bytes);
    d->updateDescriptorSets({{set, 0, 0, 1, storage, nullptr, &a},
                             {set, 1, 0, 1, storage, nullptr, &b}},
                            {});
    uint params[] = {w, h, sobel, level};
    vk::PushConstantRange range(compute, 0, sizeof(params));
    auto layout =
        d->createPipelineLayoutUnique({{}, 1, &*setLayout, 1, &range});
    auto module = d->createShaderModuleUnique({{}, sizeof(shader), shader});
    auto pipeline = d->createComputePipelineUnique(
                         {}, {{}, {{}, compute, *module, "main"}, *layout})
                        .value;
    auto commands = d->createCommandPoolUnique({{}, q});
    auto cmd = d->allocateCommandBuffers(
        {*commands, vk::CommandBufferLevel::ePrimary, 1})[0];
    cmd.begin(vk::CommandBufferBeginInfo{});
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set,
                           {});
    cmd.pushConstants(*layout, compute, 0, sizeof(params), params);
    cmd.dispatch((w + 15) / 16, (h + 15) / 16, 1);
    vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite,
                              vk::AccessFlagBits::eHostRead);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                        vk::PipelineStageFlagBits::eHost, {}, barrier, {}, {});
    cmd.end();
    auto queue = d->getQueue(q, 0);
    vk::SubmitInfo submit;
    submit.setCommandBuffers(cmd);
    queue.submit(submit);
    queue.waitIdle();
    memcpy(output, d->mapMemory(*dst.memory, 0, bytes), bytes);
    d->unmapMemory(*dst.memory);
    return 0;
  }
  throw std::runtime_error("No compatible Vulkan compute queue");
}
FAIL_HANDLER
