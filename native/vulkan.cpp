#include "api.h"
#include "vk.h"
#include <cstring>
#include <memory>
#include <vulkan/vulkan.hpp>

struct Buffer {
  vk::UniqueDeviceMemory memory;
  vk::UniqueBuffer buffer;
  Buffer(vk::Device d, vk::PhysicalDevice gpu, size_t bytes,
         bool host = false) {
    buffer = d.createBufferUnique({{},
                                   bytes,
                                   vk::BufferUsageFlagBits::eStorageBuffer |
                                       vk::BufferUsageFlagBits::eTransferSrc |
                                       vk::BufferUsageFlagBits::eTransferDst});
    auto req = d.getBufferMemoryRequirements(*buffer);
    auto props = gpu.getMemoryProperties();
    vk::MemoryPropertyFlags flags =
        host
            ? (vk::MemoryPropertyFlagBits::eHostVisible |
               vk::MemoryPropertyFlagBits::eHostCoherent)
            : vk::MemoryPropertyFlags(vk::MemoryPropertyFlagBits::eDeviceLocal);
    for (uint i = 0; i < props.memoryTypeCount; i++) {
      if ((req.memoryTypeBits & (1u << i)) &&
          (props.memoryTypes[i].propertyFlags & flags) == flags) {
        memory = d.allocateMemoryUnique({req.size, i});
        d.bindBufferMemory(*buffer, *memory, 0);
        return;
      }
    }
    throw std::runtime_error("No suitable memory type");
  }
};

struct Device {
  using Storage = Buffer;
  vk::UniqueInstance instance;
  vk::PhysicalDevice gpu;
  vk::UniqueDevice d;
  vk::Queue queue;
  vk::UniqueDescriptorSetLayout setLayout;
  vk::UniqueDescriptorPool pool;
  vk::DescriptorSet set;
  vk::UniquePipelineLayout layout;
  vk::UniquePipeline pipeline;
  vk::UniqueCommandPool commands;
  vk::CommandBuffer cmd;
  std::unique_ptr<Buffer> staging;
  size_t capacity = 0;
  static constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
  static constexpr auto storage = vk::DescriptorType::eStorageBuffer;
  Device() {
    instance = vk::createInstanceUnique({});
    for (auto candidate : instance->enumeratePhysicalDevices()) {
      gpu = candidate;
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
      d = gpu.createDeviceUnique({{}, queueInfo});
      vk::DescriptorSetLayoutBinding bindings[] = {{0, storage, 1, compute},
                                                   {1, storage, 1, compute}};
      setLayout = d->createDescriptorSetLayoutUnique({{}, 2, bindings});
      vk::DescriptorPoolSize sizes(storage, 2);
      pool = d->createDescriptorPoolUnique({{}, 1, sizes});
      set = d->allocateDescriptorSets({*pool, 1, &*setLayout})[0];
      vk::PushConstantRange range(compute, 0, 16);
      layout = d->createPipelineLayoutUnique({{}, 1, &*setLayout, 1, &range});
      auto module = d->createShaderModuleUnique({{}, sizeof(shader), shader});
      pipeline = d->createComputePipelineUnique(
                      {}, {{}, {{}, compute, *module, "main"}, *layout})
                     .value;
      commands = d->createCommandPoolUnique({{}, q});
      cmd = d->allocateCommandBuffers(
          {*commands, vk::CommandBufferLevel::ePrimary, 1})[0];

      queue = d->getQueue(q, 0);
      return;
    }
    throw std::runtime_error("No compatible Vulkan compute queue");
  }
  Buffer *allocate(size_t bytes) {
    if (bytes > capacity) {
      staging = std::make_unique<Buffer>(*d, gpu, bytes, true);
      capacity = bytes;
    }
    return new Buffer(*d, gpu, bytes);
  }
  void begin() {
    d->resetCommandPool(*commands);
    cmd.begin(vk::CommandBufferBeginInfo{});
  }
  void end() {
    vk::MemoryBarrier barrier(vk::AccessFlagBits::eMemoryWrite,
                              vk::AccessFlagBits::eMemoryRead |
                                  vk::AccessFlagBits::eHostRead);
    cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                        vk::PipelineStageFlagBits::eAllCommands |
                            vk::PipelineStageFlagBits::eHost,
                        {}, barrier, {}, {});
    cmd.end();
    vk::SubmitInfo submit;
    submit.setCommandBuffers(cmd);
    queue.submit(submit);
    queue.waitIdle();
  }
  void upload(Buffer &dst, Request &r) {
    memcpy(d->mapMemory(*staging->memory, 0, r.bytes()), r.host, r.bytes());
    d->unmapMemory(*staging->memory);
    begin();
    cmd.copyBuffer(*staging->buffer, *dst.buffer,
                   vk::BufferCopy(0, 0, r.bytes()));
    end();
  }
  void download(Buffer &src, Request &r) {
    begin();
    cmd.copyBuffer(*src.buffer, *staging->buffer,
                   vk::BufferCopy(0, 0, r.bytes()));
    end();
    memcpy(r.host, d->mapMemory(*staging->memory, 0, r.bytes()), r.bytes());
    d->unmapMemory(*staging->memory);
  }
  void dispatch(Buffer &src, Buffer &dst, Request &r) {
    auto bytes = r.bytes();
    uint w = r.w, h = r.h, sobel = r.sobel, level = r.level;
    begin();
    vk::DescriptorBufferInfo a(*src.buffer, 0, bytes), b(*dst.buffer, 0, bytes);
    d->updateDescriptorSets({{set, 0, 0, 1, storage, nullptr, &a},
                             {set, 1, 0, 1, storage, nullptr, &b}},
                            {});
    uint params[] = {w, h, sobel, level};
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set,
                           {});
    cmd.pushConstants(*layout, compute, 0, sizeof(params), params);
    cmd.dispatch((w + 15) / 16, (h + 15) / 16, 1);

    end();
  }
};
EXPORT int kiriscope_v2_vulkan(void **state, Request *r) {
  return invoke<Device>(state, r);
}
