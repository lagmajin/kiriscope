# x64 Native Tools PowerShell 7, already built CUDA-enabled OpenCV 4.13.0
param([string]$Prefix="C:/vcpkg/installed/x64-windows",
      [string]$InputRgb="build/portrait.rgb",
      [string[]]$Backends=@("vulkan","directX12","cuda"))
$ErrorActionPreference="Stop"
$PSNativeCommandUseErrorActionPreference=$true
$env:PATH="$PWD/build/cvgpu/bin;$env:CUDA_PATH/bin/x64;$env:CUDA_PATH/bin;$Prefix/bin;$env:PATH"
if ((Get-Item $InputRgb).Length -ne 373248000) { throw "Expected 60 RGB frames of 1080x1920" }
cl /nologo /std:c++17 /EHsc /MD /O2 /LD /Ibuild/cvgpu /Ibuild/cvsrc/modules/core/include /Ibuild/cvsrc/modules/imgproc/include /Ibuild/extra/modules/cudaarithm/include /Ibuild/extra/modules/cudafilters/include benchmarks/cuda_reference.cpp /Fobuild/cuda_reference.obj /link /LIBPATH:build/cvgpu/lib opencv_core4130.lib opencv_cudaarithm4130.lib opencv_cudafilters4130.lib /OUT:build/cuda_ref.dll /IMPLIB:build/cuda_ref.lib
if($LASTEXITCODE){throw "OpenCV CUDA adapter build failed"}
ldc2 -O -Isource --d-version=CVcuda benchmarks/video.d build/cuda_ref.lib source/kiriscope/package.d source/kiriscope/tracking.d source/kiriscope/compute.d "$Prefix/lib/libpng16.lib" --of=build/compare-cuda.exe
if($LASTEXITCODE){throw "Benchmark build failed"}
$names=@{vulkan='vk';directX12='dx12';cuda='cuda'}
foreach ($backend in $Backends) {
    $library="build/kiri_$($names[$backend]).dll"
    ./build/test-video.exe $library $backend
    ./build/test-compute.exe $backend $library
    $rows=./build/compare-cuda.exe $InputRgb $library $backend
    if($LASTEXITCODE -or $rows.Count -ne 7){throw "Comparison failed for $backend"}
    $rows | Set-Content -Encoding ascii "build/compare-$backend.csv"
    $rows
}
