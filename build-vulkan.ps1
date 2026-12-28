$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force build | Out-Null
function Build-Spirv($name,$offset,$symbol,$header) {
    dxc -spirv -T cs_6_0 -E main @offset shaders/$name.hlsl -Fo build/$name.spv
    if($LASTEXITCODE){throw "DXC failed"}
    spirv-val build/$name.spv
    if($LASTEXITCODE){throw "Invalid SPIR-V"}
    $data=[IO.File]::ReadAllBytes("$PWD/build/$name.spv")
    $words=[uint32[]]::new($data.Length/4)
    [Buffer]::BlockCopy($data,0,$words,0,$data.Length)
    "static const uint $symbol[] = {" + ($words -join ",") + "};" | Set-Content -Encoding ascii build/$header
}
Build-Spirv filter @("-fvk-u-shift","1","0") shader vk.h
Build-Spirv video @() videoShader vkvideo.h
$inc="$env:VULKAN_SDK/Include"; $lib="$env:VULKAN_SDK/Lib/vulkan-1.lib"; clang++ -std=c++17 -O2 -shared -D_DLL -D_MT -Xclang --dependent-lib=msvcrt -Ibuild "-I$inc" native/vulkan.cpp "$lib" -o build/kiri_vk.dll
if($LASTEXITCODE){throw "Vulkan DLL build failed"}
