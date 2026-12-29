param([string]$Clips,[string]$Prefix='C:/vcpkg/installed/x64-windows',[switch]$Previous)
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force build | Out-Null
$env:PATH="$Prefix/bin;$env:CUDA_PATH/bin/x64;$env:CUDA_PATH/bin;$env:PATH"
if($Clips){
    foreach($file in 'bear','backpack','paragliding-launch'){
        ffmpeg -loglevel error -y -i "$Clips/$file.mp4" -vf "select='eq(n,4)+eq(n,6)+eq(n,12)+eq(n,14)+eq(n,20)+eq(n,22)',scale=640:360" -fps_mode passthrough -pix_fmt gray -f rawvideo "build/$file.gray"
        if($LASTEXITCODE){throw 'clip preparation'}
    }
}
cl /nologo /O2 /MD /EHsc /std:c++17 /LD "/I$Prefix/include/opencv4" benchmarks/vision_gpu.cpp /Fobuild/visionref.obj /Febuild/visionref.dll /link "/LIBPATH:$Prefix/lib" opencv_core4.lib opencv_imgproc4.lib opencv_features2d4.lib opencv_flann4.lib opencv_video4.lib
if($LASTEXITCODE){throw 'opencv'}
$root='source'
$flags=@()
if($Previous){
    git archive --format=zip -o build/prior.zip eb75c0c -- source
    if($LASTEXITCODE){throw 'baseline'}
    Expand-Archive build/prior.zip build/prior -Force
    $root='build/prior/source'
    $flags=@('--d-version=Previous')
}
ldc2 -O3 -release -fp-contract=off "-I$root" @flags benchmarks/vision_gpu.d (Get-ChildItem "$root/kiriscope/*.d").FullName build/visionref.lib "$Prefix/lib/libpng16.lib" --of=build/visionbench.exe
if($LASTEXITCODE){throw 'D benchmark'}
./build/visionbench.exe
if($LASTEXITCODE){throw 'validation'}
