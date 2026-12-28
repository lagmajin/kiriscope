#include "api.h"
#include "dx.h"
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

EXPORT int kiriscope_v1_dx12(ARGS) try {
  ComPtr<ID3D12Device> device;
  check(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0,
                          IID_PPV_ARGS(&device)));
  D3D12_COMMAND_QUEUE_DESC desc{};
  desc.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  ComPtr<ID3D12CommandQueue> queue;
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
  ComPtr<ID3D12RootSignature> root;
  check(device->CreateRootSignature(
      0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
  D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = root.Get();
  pd.CS = {shader, sizeof(shader)};
  ComPtr<ID3D12PipelineState> pipeline;
  check(device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pipeline)));

  size_t bytes = size_t(w) * h * 4;
  auto buffer = [&](D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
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
  };
  auto src = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
  auto dst =
      buffer(D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  auto readback =
      buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
  void *mapped;
  D3D12_RANGE empty{};
  check(src->Map(0, &empty, &mapped));
  memcpy(mapped, input, bytes);
  src->Unmap(0, nullptr);
  ComPtr<ID3D12CommandAllocator> allocator;
  check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)));
  ComPtr<ID3D12GraphicsCommandList> cmd;
  check(device->CreateCommandList(0, desc.Type, allocator.Get(), pipeline.Get(),
                                  IID_PPV_ARGS(&cmd)));
  cmd->SetComputeRootSignature(root.Get());
  cmd->SetComputeRootShaderResourceView(0, src->GetGPUVirtualAddress());
  cmd->SetComputeRootUnorderedAccessView(1, dst->GetGPUVirtualAddress());
  uint constants[] = {w, h, sobel, level};
  cmd->SetComputeRoot32BitConstants(2, 4, constants, 0);
  cmd->Dispatch((w + 15) / 16, (h + 15) / 16, 1);
  D3D12_RESOURCE_BARRIER barrier{};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition = {dst.Get(), 0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE};
  cmd->ResourceBarrier(1, &barrier);
  cmd->CopyResource(readback.Get(), dst.Get());
  check(cmd->Close());
  ComPtr<ID3D12Fence> fence;
  check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
  ID3D12CommandList *lists[] = {cmd.Get()};
  queue->ExecuteCommandLists(1, lists);
  check(queue->Signal(fence.Get(), 1));
  check(fence->SetEventOnCompletion(1, nullptr));
  check(device->GetDeviceRemovedReason());
  check(readback->Map(0, nullptr, &mapped));
  memcpy(output, mapped, bytes);
  readback->Unmap(0, &empty);
  return 0;
}
FAIL_HANDLER
