# After device.ps1 in an x64 MSVC + LDC shell. Uses the same OpenCV source tree.
param([string]$Prefix='C:/vcpkg/installed/x64-windows',[switch]$ReusePyrLK,[string]$Clips)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:PATH="$PWD/build/cvgpu/bin;$env:CUDA_PATH/bin/x64;$env:CUDA_PATH/bin;$Prefix/bin;$env:PATH"
$lk='build/extra/modules/cudaoptflow/src'
$headers=@('-Ibuild/cvgpu',
    '-Ibuild/extra/modules/cudafilters/include',
    '-Ibuild/extra/modules/cudaimgproc/include',
    '-Ibuild/cvsrc/modules/core/include',
    '-Ibuild/cvsrc/modules/imgproc/include',
    '-Ibuild/cvsrc/modules/features2d/include',
    '-Ibuild/cvsrc/modules/flann/include',
    '-Ibuild/extra/modules/cudaarithm/include',
    '-Ibuild/extra/modules/cudafeatures2d/include',
    '-Ibuild/extra/modules/cudawarping/include',
    '-Ibuild/extra/modules/cudaoptflow/include',
    '-Ibuild/cvsrc/modules/video/include',
    '-Ibuild/extra/modules/cudev/include',
    '-Ibuild/cvsrc/include',
    '-Ibuild/cvsrc/modules/calib3d/include',
    '-Ibuild/cvsrc/modules/dnn/include',
    '-Ibuild/extra/modules/optflow/include',
    '-Ibuild/cvsrc/modules/core/src',
    '-Ibuild/cvgpu/opencv2')
if(!$ReusePyrLK){
    nvcc --use-local-env -std=c++17 -arch=native "-Xcompiler=/MD,/Zc:preprocessor" -O3 @headers -D__OPENCV_BUILD -DCVAPI_EXPORTS -c "$lk/cuda/pyrlk.cu" -o build/lkdev.obj
    cl /nologo /std:c++17 /MD /EHsc /O2 @headers -D__OPENCV_BUILD "/I$env:CUDA_PATH/include" "/I$env:CUDA_PATH/include/cccl" /c "$lk/pyrlk.cpp" /Fobuild/lkhost.obj
}
cl /nologo /std:c++17 /EHsc /MD /O2 /LD /Ibuild/cvgpu /Ibuild/extra/modules/cudafilters/include /Ibuild/extra/modules/cudaimgproc/include /Ibuild/cvsrc/modules/core/include /Ibuild/cvsrc/modules/imgproc/include /Ibuild/cvsrc/modules/features2d/include /Ibuild/cvsrc/modules/flann/include /Ibuild/extra/modules/cudaarithm/include /Ibuild/extra/modules/cudafeatures2d/include /Ibuild/extra/modules/cudawarping/include /Ibuild/extra/modules/cudaoptflow/include /Ibuild/cvsrc/modules/video/include benchmarks/graph_reference.cpp build/lkdev.obj build/lkhost.obj /Fobuild/graph_reference.obj /link /LIBPATH:build/cvgpu/lib opencv_core4130.lib opencv_imgproc4130.lib opencv_features2d4130.lib opencv_cudafeatures2d4130.lib opencv_cudaarithm4130.lib opencv_cudawarping4130.lib opencv_cudaimgproc4130.lib opencv_cudafilters4130.lib "/LIBPATH:$env:CUDA_PATH/lib/x64" cudart.lib /OUT:build/graph_ref.dll /IMPLIB:build/graph_ref.lib
ldc2 -O3 -release -fp-contract=off -Isource benchmarks/graph.d build/graph_ref.lib (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" --of=build/graph.exe
./build/graph.exe
./build/graph.exe paired
ldc2 -O3 -release -fp-contract=off -Isource benchmarks/continuity.d build/graph_ref.lib (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" --of=build/continuity.exe
./build/continuity.exe
if($Clips){
    foreach($file in 'bear','backpack','paragliding-launch'){
        ffmpeg -loglevel error -y -i "$Clips/$file.mp4" -vf scale=640:360 -fps_mode passthrough -pix_fmt gray -f rawvideo "build/$file.full.gray"
    }
    ./build/continuity.exe live
    ./build/continuity.exe probe
}
