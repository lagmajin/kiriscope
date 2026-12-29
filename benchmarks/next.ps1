# From an x64 MSVC developer shell with ldc2 on PATH.
param([string]$Prefix='C:/vcpkg/installed/x64-windows',[switch]$BuildFilters)
$ErrorActionPreference='Stop'
$env:PATH="$Prefix/bin;$env:PATH"
New-Item -ItemType Directory -Force build | Out-Null
if($BuildFilters){
    nvcc --use-local-env -arch=native -std=c++17 -O3 --fmad=false -shared native/filters.cu -o build/kiri_filters.dll
    if($LASTEXITCODE){throw 'CUDA filters'}
}
cl /nologo /O2 /MD /EHsc /std:c++17 /LD "/I$Prefix/include/opencv4" benchmarks/next.cpp /Fobuild/nextref.obj /Febuild/nextref.dll /link "/LIBPATH:$Prefix/lib" opencv_core4.lib opencv_imgproc4.lib opencv_features2d4.lib opencv_flann4.lib
if($LASTEXITCODE){throw 'OpenCV nextref'}
ldc2 -O3 -release -fp-contract=off -Isource benchmarks/next.d (Get-ChildItem source/kiriscope/*.d).FullName build/nextref.lib "$Prefix/lib/libpng16.lib" --of=build/next.exe
if($LASTEXITCODE){throw 'D benchmark'}
./build/next.exe
if($LASTEXITCODE){throw 'Parity failure'}
