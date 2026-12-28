# From an x64 MSVC developer shell with ldc2 on PATH.
param([string]$Prefix='C:/vcpkg/installed/x64-windows')
$ErrorActionPreference='Stop'
$env:PATH="$Prefix/bin;$env:PATH"
New-Item -ItemType Directory -Force build | Out-Null
cl /nologo /O2 /MD /EHsc /std:c++17 /LD "/I$Prefix/include/opencv4" benchmarks/foundation.cpp /Fobuild/oracle.obj /Febuild/oracle.dll /link "/LIBPATH:$Prefix/lib" opencv_core4.lib opencv_imgproc4.lib
if($LASTEXITCODE){throw 'OpenCV oracle'}
ldc2 -O3 -mcpu=native -release -fp-contract=off -Isource benchmarks/foundation.d (Get-ChildItem source/kiriscope/*.d).FullName build/oracle.lib "$Prefix/lib/libpng16.lib" --of=build/foundation.exe
if($LASTEXITCODE){throw 'D benchmark'}
./build/foundation.exe
if($LASTEXITCODE){throw 'Parity failure'}
