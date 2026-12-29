#define KIRI_PATCH_SEARCH
#include "api.h"
#include "dx.h"
#include "dxvideo.h"
#include "video.h"
#include <d3d12.h>
#include <windows.h>
#include <wrl/client.h>
using Microsoft::WRL::ComPtr;

static void check(HRESULT result) {
  if (FAILED(result)) {
    char text[80];
    std::snprintf(text, sizeof(text), "DirectX 12 failed: HRESULT 0x%08x",
                  unsigned(result));
    throw std::runtime_error(text);
  }
}

struct Device {
  using Storage = ComPtr<ID3D12Resource>;
  ComPtr<ID3D12Device> device;
  ComPtr<ID3D12CommandQueue> queue;
  ComPtr<ID3D12RootSignature> root;
  ComPtr<ID3D12PipelineState> pipeline;
  ComPtr<ID3D12CommandAllocator> allocator;
  ComPtr<ID3D12GraphicsCommandList> cmd;
  ComPtr<ID3D12Fence> fence;
  UINT64 serial = 0;
  Storage staging, readback;
  size_t capacity = 0;
  Device() {
    check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0,
                            IID_PPV_ARGS(&device)));
    D3D12_COMMAND_QUEUE_DESC desc{};
    desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;

    check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)));
    D3D12_ROOT_PARAMETER params[3]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    params[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[2].Constants.Num32BitValues = 4;
    D3D12_ROOT_SIGNATURE_DESC rootDesc{3, params};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1,
                                      &blob, nullptr));

    check(device->CreateRootSignature(0, blob->GetBufferPointer(),
                                      blob->GetBufferSize(),
                                      IID_PPV_ARGS(&root)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root.Get();
    pd.CS = {shader, sizeof(shader)};

    check(device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline)));

    check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)));

    check(device->CreateCommandList(0, desc.Type, allocator.Get(),
                                    pipeline.Get(), IID_PPV_ARGS(&cmd)));

    check(cmd->Close());
    check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  }
  Storage buffer(size_t bytes, D3D12_HEAP_TYPE type,
                 D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{type};
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = bytes;
    rd.Height = rd.DepthOrArraySize = rd.MipLevels = rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (type == D3D12_HEAP_TYPE_DEFAULT)
      rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    ComPtr<ID3D12Resource> resource;
    check(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd,
                                          state, nullptr,
                                          IID_PPV_ARGS(&resource)));
    return resource;
  }
  Storage *allocate(size_t n) {
    if (n > capacity) {
      staging =
          buffer(n, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
      readback =
          buffer(n, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
      capacity = n;
    }
    return new Storage(
        buffer(n, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON));
  }
  // Buffers promote from COMMON on use and decay at completion of
  // ExecuteCommandLists.
  void begin() {
    check(allocator->Reset());
    check(cmd->Reset(allocator.Get(), pipeline.Get()));
  }
  void end() {
    check(cmd->Close());
    ID3D12CommandList *lists[] = {cmd.Get()};
    queue->ExecuteCommandLists(1, lists);
    check(queue->Signal(fence.Get(), ++serial));
    check(fence->SetEventOnCompletion(serial, nullptr));
    check(device->GetDeviceRemovedReason());
  }
  void upload(Storage &dst, Request &r, VideoJob *videoJob = nullptr) {
    void *mapped;
    D3D12_RANGE empty{};
    check(staging->Map(0, &empty, &mapped));
    if (videoJob)
      transfer(*videoJob, mapped);
    else
      memcpy(mapped, r.host, r.bytes());
    staging->Unmap(0, nullptr);
    begin();
    cmd->CopyBufferRegion(dst.Get(), !videoJob && r.op==10 ? size_t(r.level)*4 : 0, staging.Get(), 0, r.bytes());
    end();
  }
  void download(Storage &src, Request &r, VideoJob *videoJob = nullptr) {
    begin();
    cmd->CopyBufferRegion(readback.Get(), 0, src.Get(), 0, r.bytes());
    end();
    void *mapped;
    D3D12_RANGE empty{};
    check(readback->Map(0, nullptr, &mapped));
    if (videoJob)
      transfer(*videoJob, mapped);
    else
      memcpy(r.host, mapped, r.bytes());
    readback->Unmap(0, &empty);
  }
  ComPtr<ID3D12RootSignature> videoRoot;
  ComPtr<ID3D12PipelineState> videoPipeline;
  Storage params, dummy;

  void initVideo() {
    D3D12_ROOT_PARAMETER slots[5]{};
    for (int i = 0; i < 3; ++i) {
      slots[i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
      slots[i].Descriptor.ShaderRegister = i;
    }
    slots[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    slots[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    slots[4].Constants.Num32BitValues = 4;
    D3D12_ROOT_SIGNATURE_DESC desc{5, slots};
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1,
                                      &blob, nullptr));
    check(device->CreateRootSignature(0, blob->GetBufferPointer(),
                                      blob->GetBufferSize(),
                                      IID_PPV_ARGS(&videoRoot)));
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = videoRoot.Get();
    pd.CS = {videoShader, sizeof(videoShader)};
    params = buffer(paramBytes, D3D12_HEAP_TYPE_UPLOAD,
                    D3D12_RESOURCE_STATE_GENERIC_READ);
    dummy = buffer(16, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
    check(
        device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&videoPipeline)));
  }
  void video(VideoJob &j) {
    if ((j.w + 31) / 32 > 65535)
      throw std::runtime_error("Video too wide for DX12");
    if (!videoPipeline)
      initVideo();
    void *mapped;
    D3D12_RANGE empty{};
    check(params->Map(0, &empty, &mapped));
    memcpy(mapped, j.lut, paramBytes);
    params->Unmap(0, nullptr);
    bool blur = j.op == 3 || j.op == 5, mix = j.op == 4 || j.op == 5;
    begin();
    cmd->SetPipelineState(videoPipeline.Get());
    cmd->SetComputeRootSignature(videoRoot.Get());
    ID3D12Resource *resources[] = {
        static_cast<Storage *>(j.frame)->Get(),
        blur ? static_cast<Storage *>(j.scratch)->Get() : dummy.Get(),
        mix ? static_cast<Storage *>(j.history)->Get() : dummy.Get()};
    for (int i = 0; i < 3; ++i)
      cmd->SetComputeRootUnorderedAccessView(
          i, resources[i]->GetGPUVirtualAddress());
    cmd->SetComputeRootShaderResourceView(3, params->GetGPUVirtualAddress());
    for (int pass = 0; pass < (blur ? 2 : 1); ++pass) {
      if (pass) {
        D3D12_RESOURCE_BARRIER barrier{};
        barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
        cmd->ResourceBarrier(1, &barrier);
      }
      int config[] = {j.w, j.h, j.op, pass};
      cmd->SetComputeRoot32BitConstants(4, 4, config, 0);
      cmd->Dispatch((j.w + 31) / 32, (j.h + 7) / 8, 1);
    }
    end();
  }
  void streamPatch(Storage &src, Storage &dst, Request &r) {
    auto size=r.bytes(), result=size_t(r.level)*8;
    void* ptr;
    D3D12_RANGE empty{};
    check(staging->Map(0,&empty,&ptr));
    memcpy(ptr,r.host,size);
    staging->Unmap(0,nullptr);
    begin();
    cmd->CopyBufferRegion(src.Get(),size*r.sobel,staging.Get(),0,size);
    auto transition=[&](Storage &buffer,D3D12_RESOURCE_STATES from,D3D12_RESOURCE_STATES to){
      D3D12_RESOURCE_BARRIER barrier{};
      barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      barrier.Transition={buffer.Get(),0,from,to};
      cmd->ResourceBarrier(1,&barrier);
    };
    transition(src,D3D12_RESOURCE_STATE_COPY_DEST,D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    r.w*=2;r.sobel=4;
    dispatch(src,dst,r);
    transition(dst,D3D12_RESOURCE_STATE_UNORDERED_ACCESS,D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyBufferRegion(readback.Get(),0,dst.Get(),0,result);
    end();
    D3D12_RANGE range{0,result};
    check(readback->Map(0,&range,&ptr));
    memcpy(r.host,ptr,result);
    readback->Unmap(0,&empty);
  }
  void dispatch(Storage &src, Storage &dst, Request &r) {
    if(r.op!=11)begin();
    auto w = r.w, h = r.h, sobel = r.sobel, level = r.level;
    cmd->SetComputeRootSignature(root.Get());
    cmd->SetComputeRootShaderResourceView(0, src->GetGPUVirtualAddress());
    cmd->SetComputeRootUnorderedAccessView(1, dst->GetGPUVirtualAddress());
    // Keep identical bindings throughout one pyramid level or mutual match.
    uint last=r.op==13 && (sobel==39 || sobel==42 || sobel==43) ? 35 :
              r.op==13 && sobel==40 ? 37 : sobel;
    if(last!=sobel)r.sobel=last==35?29:36;
    for(;;){
      if((sobel==42 || sobel==43) && r.sobel==35)r.sobel=last=42;
      uint constants[]={w,h,r.shaderOp(sobel),level};
      cmd->SetComputeRoot32BitConstants(2,4,constants,0);
      cmd->Dispatch(r.groupsX(),r.groupsY(),1);
      if(r.sobel==last)break;
      ++r.sobel;
      D3D12_RESOURCE_BARRIER barrier{};
      barrier.Type=D3D12_RESOURCE_BARRIER_TYPE_UAV;
      cmd->ResourceBarrier(1,&barrier);
    }
    r.sobel=sobel;
    if(r.op!=11)end();
  }
};
EXPORT int kiriscope_v2_dx12(void **state, Request *r) {
  return invoke<Device>(state, r);
}

EXPORT int kiriscope_video_v1(void *state, VideoJob *job) {
  return submitVideo<Device>(state, job);
}
