# x64 Native Tools shell. Use a CUDA-compatible MSVC toolset (tested with 14.40).
param([Parameter(Mandatory)][string]$Clips,[string]$Prefix='C:/vcpkg/installed/x64-windows',
      [string]$NvHeaders='build/nvheaders/include',[switch]$SkipBuild)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
New-Item -ItemType Directory -Force build | Out-Null
$env:PATH="$PWD/build/cvgpu/bin;$env:CUDA_PATH/bin/x64;$env:CUDA_PATH/bin;$Prefix/bin;$env:PATH"
if(!$SkipBuild){
    $env:PATH="$env:VULKAN_SDK/Bin;$env:PATH"
    ./build-dx12.cmd
    ./build-vulkan.ps1
    nvcc --use-local-env -Xcompiler=/Zc:preprocessor -arch=native -std=c++17 -O3 --fmad=false -shared native/accelerate.cu -lcufft -o build/kiri_accel.dll
    nvcc --use-local-env -arch=native -std=c++17 -O3 -shared "-I$NvHeaders" "-I$Prefix/include" "-L$Prefix/lib" native/nvbridge.cu -lavcodec -lavformat -lavutil -ldxgi -ld3d11 -ld3d12 -lcuda -o build/kiri_nv.dll
    cl /nologo /std:c++17 /EHsc /MD /O2 /LD /Ibuild/cvgpu /Ibuild/extra/modules/cudafilters/include /Ibuild/extra/modules/cudaimgproc/include /Ibuild/cvsrc/modules/core/include /Ibuild/cvsrc/modules/imgproc/include /Ibuild/cvsrc/modules/features2d/include /Ibuild/cvsrc/modules/flann/include /Ibuild/extra/modules/cudaarithm/include /Ibuild/extra/modules/cudafeatures2d/include /Ibuild/extra/modules/cudawarping/include benchmarks/device_reference.cpp /Fobuild/device_reference.obj /link /LIBPATH:build/cvgpu/lib opencv_core4130.lib opencv_imgproc4130.lib opencv_features2d4130.lib opencv_cudafeatures2d4130.lib opencv_cudaarithm4130.lib opencv_cudawarping4130.lib /OUT:build/device_ref.dll /IMPLIB:build/device_ref.lib
    ldc2 -O3 -release -fp-contract=off -Isource benchmarks/device.d build/device_ref.lib (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" --of=build/devbench.exe
    foreach($name in 'tone','stream','uhd','resident_fft'){
        ldc2 -O3 -release -fp-contract=off -Isource "benchmarks/$name.d" build/device_ref.lib (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" "--of=build/$name.exe"
    }
    foreach($name in 'nvbridge','accelerate','portable'){
        ldc2 -Isource "tests/$name.d" (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" "--of=build/test-current-$name.exe"
    }
}
./benchmarks/hdr-fixtures.ps1
foreach($file in 'bear','backpack','paragliding-launch'){
    ffmpeg -loglevel error -y -i "$Clips/$file.mp4" -vf "select='eq(n,4)+eq(n,6)+eq(n,12)+eq(n,14)+eq(n,20)+eq(n,22)',scale=640:360" -fps_mode passthrough -pix_fmt gray -f rawvideo "build/$file.gray"
}
./build/test-current-accelerate.exe
./build/test-current-portable.exe
./build/test-current-nvbridge.exe "$Clips/bear.mp4"
for($i=1;$i -le 3;$i++){
    ./build/devbench.exe
    foreach($name in 'device','device_orb'){Copy-Item "build/$name.csv" "build/$name-$i.csv"}
}
foreach($name in 'device','device_orb'){
    $rows=foreach($i in 1..3){Import-Csv "build/$name-$i.csv"|Select-Object @{Name='trial';Expression={$i}},*}
    $rows|ConvertTo-Csv -UseQuotes AsNeeded|Set-Content "build/$name-all.csv"
}
