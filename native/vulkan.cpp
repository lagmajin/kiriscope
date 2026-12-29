#define KIRI_PATCH_SEARCH
#include "api.h"
#include "video.h"
#include "vk.h"
#include "vkvideo.h"
#include <algorithm>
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
    // Reading back from uncached upload memory can dominate the whole pipeline.
    for (int preferCached = host ? 1 : 0; preferCached >= 0; --preferCached)
      for (uint i = 0; i < props.memoryTypeCount; i++) {
        if (preferCached && !(props.memoryTypes[i].propertyFlags &
                              vk::MemoryPropertyFlagBits::eHostCached))
          continue;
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
  vk::UniquePipeline pipeline, videoPipeline;
  std::unique_ptr<Buffer> params, dummy;

  vk::UniqueCommandPool commands;
  vk::CommandBuffer cmd;
  std::unique_ptr<Buffer> staging;
  size_t capacity = 0;
  static constexpr auto compute = vk::ShaderStageFlagBits::eCompute;
  static constexpr auto storage = vk::DescriptorType::eStorageBuffer;
  Device() {
    instance = vk::createInstanceUnique({});
    auto devices = instance->enumeratePhysicalDevices();
    std::stable_partition(devices.begin(), devices.end(),
                          [](vk::PhysicalDevice dev) {
                            return dev.getProperties().deviceType ==
                                   vk::PhysicalDeviceType::eDiscreteGpu;
                          });
    for (auto candidate : devices) {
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
                                                   {1, storage, 1, compute},
                                                   {2, storage, 1, compute},
                                                   {3, storage, 1, compute}};
      setLayout = d->createDescriptorSetLayoutUnique({{}, 4, bindings});
      vk::DescriptorPoolSize sizes(storage, 4);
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
  void upload(Buffer &dst, Request &r, VideoJob *videoJob = nullptr) {
    void *mapped = d->mapMemory(*staging->memory, 0, r.bytes());
    if (videoJob)
      transfer(*videoJob, mapped);
    else
      memcpy(mapped, r.host, r.bytes());
    d->unmapMemory(*staging->memory);
    begin();
    cmd.copyBuffer(*staging->buffer, *dst.buffer,
                   vk::BufferCopy(0, !videoJob && r.op==10 ? size_t(r.level)*4 : 0, r.bytes()));
    end();
  }
  void download(Buffer &src, Request &r, VideoJob *videoJob = nullptr) {
    begin();
    cmd.copyBuffer(*src.buffer, *staging->buffer,
                   vk::BufferCopy(0, 0, r.bytes()));
    end();
    void *mapped = d->mapMemory(*staging->memory, 0, r.bytes());
    if (videoJob)
      transfer(*videoJob, mapped);
    else
      memcpy(r.host, mapped, r.bytes());
    d->unmapMemory(*staging->memory);
  }
  void video(VideoJob &j) {
    if (!videoPipeline) {
      auto module =
          d->createShaderModuleUnique({{}, sizeof(videoShader), videoShader});
      auto built = d->createComputePipelineUnique(
                        {}, {{}, {{}, compute, *module, "main"}, *layout})
                       .value;
      params = std::make_unique<Buffer>(*d, gpu, paramBytes, true);
      dummy = std::make_unique<Buffer>(*d, gpu, 16);
      videoPipeline = std::move(built);
    }
    size_t bytes = size_t(j.w) * j.h * 4;
    bool blur = j.op == 3 || j.op == 5, mix = j.op == 4 || j.op == 5;
    if ((blur ? 4 : 1) * bytes >
            gpu.getProperties().limits.maxStorageBufferRange ||
        (j.w + 31) / 32 > 65535)
      throw std::runtime_error(
          "Video exceeds Vulkan dispatch or storage limits");
    memcpy(d->mapMemory(*params->memory, 0, paramBytes), &j.lut, paramBytes);
    d->unmapMemory(*params->memory);
    auto frame = static_cast<Buffer *>(j.frame);
    auto tmp = blur ? static_cast<Buffer *>(j.scratch) : dummy.get();
    auto old = mix ? static_cast<Buffer *>(j.history) : dummy.get();
    vk::DescriptorBufferInfo a(*frame->buffer, 0, bytes),
        b(*tmp->buffer, 0, blur ? 4 * bytes : 16),
        c(*old->buffer, 0, mix ? bytes : 16), p(*params->buffer, 0, paramBytes);
    d->updateDescriptorSets({{set, 0, 0, 1, storage, nullptr, &a},
                             {set, 1, 0, 1, storage, nullptr, &b},
                             {set, 2, 0, 1, storage, nullptr, &c},
                             {set, 3, 0, 1, storage, nullptr, &p}},
                            {});
    begin();
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *videoPipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set,
                           {});
    for (int pass = 0; pass < (blur ? 2 : 1); ++pass) {
      if (pass) {
        vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite,
                                  vk::AccessFlagBits::eShaderRead);
        cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
                            vk::PipelineStageFlagBits::eComputeShader, {},
                            barrier, {}, {});
      }
      int config[] = {j.w, j.h, j.op, pass};
      cmd.pushConstants(*layout, compute, 0, sizeof(config), config);
      cmd.dispatch((j.w + 31) / 32, (j.h + 7) / 8, 1);
    }
    end();
  }
  void streamPatch(Buffer &src, Buffer &dst, Request &r) {
    auto size=r.bytes(), result=size_t(r.level)*8;
    auto ptr=d->mapMemory(*staging->memory,0,size);
    memcpy(ptr,r.host,size);
    d->unmapMemory(*staging->memory);
    begin();
    cmd.copyBuffer(*staging->buffer,*src.buffer,vk::BufferCopy(0,size*r.sobel,size));
    auto sync=[&](){
      vk::MemoryBarrier b(vk::AccessFlagBits::eMemoryWrite|vk::AccessFlagBits::eMemoryRead,
                          vk::AccessFlagBits::eMemoryRead|vk::AccessFlagBits::eMemoryWrite);
      cmd.pipelineBarrier(vk::PipelineStageFlagBits::eAllCommands,
                          vk::PipelineStageFlagBits::eAllCommands,{},b,{},{});
    };
    sync();
    r.w*=2;r.sobel=4;
    dispatch(src,dst,r);
    sync();
    cmd.copyBuffer(*dst.buffer,*staging->buffer,vk::BufferCopy(0,0,result));
    end();
    ptr=d->mapMemory(*staging->memory,0,result);
    memcpy(r.host,ptr,result);
    d->unmapMemory(*staging->memory);
  }

  void dispatch(Buffer &src, Buffer &dst, Request &r) {
    auto bytes = r.op==13 ? VK_WHOLE_SIZE : r.bytes();
    uint w = r.w, h = r.h, sobel = r.sobel, level = r.level;
    if(r.op!=11)begin();
    vk::DescriptorBufferInfo a(*src.buffer, 0, bytes), b(*dst.buffer, 0, bytes);
    d->updateDescriptorSets({{set, 0, 0, 1, storage, nullptr, &a},
                             {set, 1, 0, 1, storage, nullptr, &b}},
                            {});
    uint params[] = {w, h, sobel, level};
    cmd.bindPipeline(vk::PipelineBindPoint::eCompute, *pipeline);
    cmd.bindDescriptorSets(vk::PipelineBindPoint::eCompute, *layout, 0, set,
                           {});
    // Keep identical bindings throughout one pyramid level or mutual match.
    uint last=r.op==13 && (sobel==39 || sobel==42 || sobel==43) ? 35 :
              r.op==13 && sobel==40 ? 37 : sobel;
    if(last!=sobel)r.sobel=last==35?29:36;
    for(;;){
      if((sobel==42 || sobel==43) && r.sobel==35)r.sobel=last=42;
      params[2]=r.shaderOp(sobel);
      cmd.pushConstants(*layout,compute,0,sizeof(params),params);
      cmd.dispatch(r.groupsX(),r.groupsY(),1);
      if(r.sobel==last)break;
      ++r.sobel;
      vk::MemoryBarrier barrier(vk::AccessFlagBits::eShaderWrite,
        vk::AccessFlagBits::eShaderRead|vk::AccessFlagBits::eShaderWrite);
      cmd.pipelineBarrier(vk::PipelineStageFlagBits::eComputeShader,
        vk::PipelineStageFlagBits::eComputeShader,{},barrier,{},{});
    }
    r.sobel=sobel;
    if(r.op!=11)end();
  }
};
EXPORT int kiriscope_v2_vulkan(void **state, Request *r) {
  return invoke<Device>(state, r);
}

EXPORT int kiriscope_video_v1(void *state, VideoJob *job) {
  return submitVideo<Device>(state, job);
}
