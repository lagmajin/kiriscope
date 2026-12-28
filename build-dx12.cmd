@echo off
if not exist build mkdir build
dxc -T cs_6_0 -E main shaders\filter.hlsl -Fh build\dx.h -Vn shader || exit /b 1
dxc -T cs_6_0 -E main shaders\video.hlsl -Fh build\dxvideo.h -Vn videoShader || exit /b 1
cl /nologo /std:c++17 /EHsc /O2 /LD /Ibuild native\dx12.cpp /Fobuild\dx12.obj /link d3d12.lib /IMPLIB:build\kiri_dx12.lib /OUT:build\kiri_dx12.dll
