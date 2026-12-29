# After device.ps1 in the same MSVC + LDC shell, with OpenColorIO in Prefix.
param([Parameter(Mandatory)][string]$InputPQ,
      [Parameter(Mandatory)][string]$DisplayP3,
      [string]$Prefix='C:/vcpkg/installed/x64-windows',
      [int]$FpsNum=60000,[int]$FpsDen=1001)
$ErrorActionPreference='Stop'
$PSNativeCommandUseErrorActionPreference=$true
$env:PATH="$PWD/build/cvgpu/bin;$env:CUDA_PATH/bin/x64;$env:CUDA_PATH/bin;$Prefix/bin;$env:PATH"
cl /nologo /std:c++17 /EHsc /MD /O2 /LD "/I$Prefix/include" native/profiles.cpp /Fobuild/profiles.obj /link "/LIBPATH:$Prefix/lib" OpenColorIO.lib mscms.lib /OUT:build/kiri_profiles.dll /IMPLIB:build/kiri_profiles.lib
ldc2 -O3 -release -fp-contract=off -Isource tests/profiles.d (Get-ChildItem source/kiriscope/*.d).FullName "$Prefix/lib/libpng16.lib" --of=build/profiles.exe
./build/profiles.exe "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $InputPQ $DisplayP3
./build/profiles.exe "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $InputPQ $DisplayP3 de00
./build/tone.exe $InputPQ aces
./build/tone.exe $InputPQ icc "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $DisplayP3
./build/tone.exe $InputPQ adaptive "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $DisplayP3
./build/tone.exe $InputPQ auto "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $DisplayP3
./build/tone.exe $InputPQ lab "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $DisplayP3
./build/tone.exe $InputPQ de00 "$env:windir/System32/spool/drivers/color/sRGB Color Space Profile.icm" $DisplayP3 | Tee-Object build/de00_cuda.csv
./build/uhd.exe
./build/resident_fft.exe
$hashes=@{}
foreach($mode in 'sync','async','double','triple','event','direct'){
    $options=@($InputPQ,$FpsNum,$FpsDen,3)
    if($mode -ne 'sync'){$options+=$mode}
    ./build/stream.exe @options
    foreach($name in 'sourceLinear','rec709'){
        $hash=(Get-FileHash "build/$name.hevc").Hash
        if($mode -eq 'sync'){$hashes[$name]=$hash}
        elseif($hashes[$name] -ne $hash){throw "Encoded data differs for $name"}
    }
}
