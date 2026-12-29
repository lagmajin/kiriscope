// D3D12 owns the committed texture. CUDA imports that allocation once.
// Caller must finish using the borrowed COMMON resource before the next frame.
struct Shared12 {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12Resource> texture;
    cudaExternalMemory_t memory=nullptr;
    cudaMipmappedArray_t levels=nullptr;
    cudaSurfaceObject_t surface=0;
    ~Shared12(){
        if(surface)cudaDestroySurfaceObject(surface);
        if(levels)cudaFreeMipmappedArray(levels);
        if(memory)cudaDestroyExternalMemory(memory);
    }
    void init(IDXGIAdapter* adapter,int w,int h){
        require(SUCCEEDED(D3D12CreateDevice(adapter,D3D_FEATURE_LEVEL_11_0,IID_PPV_ARGS(&device))),"D3D12 device creation");
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_DEFAULT};
        heap.CreationNodeMask=heap.VisibleNodeMask=1;
        D3D12_RESOURCE_DESC d{};
        d.Dimension=D3D12_RESOURCE_DIMENSION_TEXTURE2D;d.Width=w;d.Height=h;
        d.DepthOrArraySize=d.MipLevels=d.SampleDesc.Count=1;
        d.Format=DXGI_FORMAT_R32G32B32A32_FLOAT;
        d.Flags=D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        require(SUCCEEDED(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_SHARED,&d,
            D3D12_RESOURCE_STATE_COMMON,nullptr,IID_PPV_ARGS(&texture))),"D3D12 texture creation");
        HANDLE handle=nullptr;
        require(SUCCEEDED(device->CreateSharedHandle(texture.Get(),nullptr,GENERIC_ALL,nullptr,&handle)),"D3D12 shared handle");
        cudaExternalMemoryHandleDesc mem{};
        mem.type=cudaExternalMemoryHandleTypeD3D12Resource;
        mem.handle.win32.handle=handle;
        mem.size=device->GetResourceAllocationInfo(0,1,&d).SizeInBytes;
        mem.flags=cudaExternalMemoryDedicated;
        auto err=cudaImportExternalMemory(&memory,&mem);
        CloseHandle(handle);check(err);
        cudaExternalMemoryMipmappedArrayDesc a{};
        a.formatDesc=cudaCreateChannelDesc<float4>();
        a.extent=make_cudaExtent(w,h,0);a.numLevels=1;
        a.flags=cudaArraySurfaceLoadStore;
        check(cudaExternalMemoryGetMappedMipmappedArray(&levels,memory,&a));
        cudaResourceDesc r{};r.resType=cudaResourceTypeArray;
        check(cudaGetMipmappedArrayLevel(&r.res.array.array,levels,0));
        check(cudaCreateSurfaceObject(&surface,&r));
    }
    void read(float* dst){
        auto d=texture->GetDesc();
        D3D12_PLACED_SUBRESOURCE_FOOTPRINT layout{};
        UINT64 size=0;
        device->GetCopyableFootprints(&d,0,1,0,&layout,nullptr,nullptr,&size);
        ComPtr<ID3D12Resource> host;
        D3D12_HEAP_PROPERTIES heap{D3D12_HEAP_TYPE_READBACK};
        heap.CreationNodeMask=heap.VisibleNodeMask=1;
        D3D12_RESOURCE_DESC buf{};
        buf.Dimension=D3D12_RESOURCE_DIMENSION_BUFFER;buf.Width=size;buf.Height=1;
        buf.DepthOrArraySize=buf.MipLevels=buf.SampleDesc.Count=1;
        buf.Layout=D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        require(SUCCEEDED(device->CreateCommittedResource(&heap,D3D12_HEAP_FLAG_NONE,&buf,
            D3D12_RESOURCE_STATE_COPY_DEST,nullptr,IID_PPV_ARGS(&host))),"D3D12 readback buffer");
        ComPtr<ID3D12CommandQueue> queue;
        ComPtr<ID3D12CommandAllocator> allocator;
        ComPtr<ID3D12GraphicsCommandList> cmd;
        ComPtr<ID3D12Fence> fence;
        D3D12_COMMAND_QUEUE_DESC q{};
        require(SUCCEEDED(device->CreateCommandQueue(&q,IID_PPV_ARGS(&queue))) &&
            SUCCEEDED(device->CreateCommandAllocator(q.Type,IID_PPV_ARGS(&allocator))) &&
            SUCCEEDED(device->CreateCommandList(0,q.Type,allocator.Get(),nullptr,IID_PPV_ARGS(&cmd))) &&
            SUCCEEDED(device->CreateFence(0,D3D12_FENCE_FLAG_NONE,IID_PPV_ARGS(&fence))),"D3D12 readback queue");
        D3D12_TEXTURE_COPY_LOCATION src{},target{};
        src.pResource=texture.Get();src.Type=D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        target.pResource=host.Get();target.Type=D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        target.PlacedFootprint=layout;
        cmd->CopyTextureRegion(&target,0,0,0,&src,nullptr);
        require(SUCCEEDED(cmd->Close()),"D3D12 command list");
        ID3D12CommandList* lists[]={cmd.Get()};
        queue->ExecuteCommandLists(1,lists);
        require(SUCCEEDED(queue->Signal(fence.Get(),1))&&SUCCEEDED(fence->SetEventOnCompletion(1,nullptr))
            &&SUCCEEDED(device->GetDeviceRemovedReason()),"D3D12 synchronization");
        void* p=nullptr;
        require(SUCCEEDED(host->Map(0,nullptr,&p)),"D3D12 host mapping");
        for(UINT y=0;y<d.Height;y++)memcpy(dst+y*d.Width*4,(char*)p+y*layout.Footprint.RowPitch,d.Width*16);
        host->Unmap(0,nullptr);
    }
};
