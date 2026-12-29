param([Parameter(Mandatory)][string]$Video,[string]$Prefix='C:/vcpkg/installed/x64-windows')
$ErrorActionPreference='Stop'
$env:PATH="$Prefix/bin;$env:PATH"
New-Item -ItemType Directory -Force build | Out-Null
cl /nologo /O2 /MD /EHsc /std:c++17 /LD "/I$Prefix/include" native/decode.cpp /Fobuild/decode.obj /Febuild/kiri_decode.dll /link "/LIBPATH:$Prefix/lib" avcodec.lib avformat.lib avutil.lib d3d11.lib d3dcompiler.lib
if($LASTEXITCODE){throw 'D3D11VA'}
cl /nologo /O2 /MD /EHsc /std:c++17 /LD "/I$Prefix/include" "/I$Prefix/include/opencv4" benchmarks/decode.cpp /Fobuild/decoderef.obj /Febuild/decoderef.dll /link "/LIBPATH:$Prefix/lib" avcodec.lib avformat.lib avutil.lib opencv_core4.lib opencv_imgproc4.lib
if($LASTEXITCODE){throw 'OpenCV'}
ldc2 -O3 -release -fp-contract=off -Isource benchmarks/decode.d (Get-ChildItem source/kiriscope/*.d).FullName build/decoderef.lib "$Prefix/lib/libpng16.lib" --of=build/decodetest.exe
if($LASTEXITCODE){throw 'benchmark'}
./build/decodetest.exe $Video
if($LASTEXITCODE){throw 'decode comparison'}
