# Run in x64 Native Tools PowerShell from the repository root.
param([string]$Data, [string]$Video, [string]$Prefix='C:/vcpkg/installed/x64-windows',
      [string]$Arch='native')
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:PATH+=";$Prefix/bin"
New-Item -ItemType Directory -Force build | Out-Null
nvcc "-arch=$Arch" -std=c++17 -O3 -shared native/cuda.cu -o build/kiri_cuda.dll
if($LASTEXITCODE){throw "CUDA build failed"}
function Build-KiriTest($program,$src,$extra=@()){
    ldc2 -O -Isource $src @extra source/kiriscope/package.d source/kiriscope/tracking.d source/kiriscope/compute.d "$Prefix/lib/libpng16.lib" "--of=build/$program.exe"
    if($LASTEXITCODE){throw "$program build failed"}
}
Build-KiriTest test-track tests/tracking.d
Build-KiriTest test-compute tests/compute.d @("source/kiriscope/sequence.d")
Build-KiriTest effects benchmarks/effects.d
Build-KiriTest test-video tests/video.d
./build/test-video.exe build/kiri_cuda.dll
./build/test-track.exe build/kiri_cuda.dll
./build/test-compute.exe cuda build/kiri_cuda.dll
./build/test-compute.exe cpu
./build/effects.exe build/kiri_cuda.dll
if($Data){
    clang++ -std=c++17 -O3 -shared -D_DLL -D_MT -Xclang --dependent-lib=msvcrt "-I$Prefix/include/opencv4" benchmarks/opencv.cpp "$Prefix/lib/opencv_core4.lib" "$Prefix/lib/opencv_imgproc4.lib" "$Prefix/lib/opencv_video4.lib" -o build/reference.dll
    if($LASTEXITCODE){throw 'OpenCV reference build failed'}
    Build-KiriTest compare benchmarks/tracking.d @('build/reference.lib')
    ./build/compare.exe "$Data/" build/kiri_cuda.dll
}
if($Video){
    ffmpeg -v error -y -i $Video -vf scale=1080:1920 -frames:v 60 -pix_fmt rgb24 -f rawvideo build/portrait.rgb
    if($LASTEXITCODE){throw 'Video decode failed'}
    clang++ -std=c++17 -O3 -shared -D_DLL -D_MT -Xclang --dependent-lib=msvcrt "-I$Prefix/include/opencv4" benchmarks/video.cpp "$Prefix/lib/opencv_core4.lib" "$Prefix/lib/opencv_imgproc4.lib" -o build/video_ref.dll
    if($LASTEXITCODE){throw 'Video reference build failed'}
    Build-KiriTest compare-video benchmarks/video.d @('build/video_ref.lib')
    ./build/compare-video.exe build/portrait.rgb build/kiri_cuda.dll
}
