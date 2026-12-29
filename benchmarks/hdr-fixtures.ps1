# Deterministic 4K ten-bit staggered bars, code values in limited range.
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force build | Out-Null
foreach($transfer in 'smpte2084','arib-std-b67'){
    $trc=if($transfer -eq 'smpte2084'){16}else{18}
    $filter="nullsrc=s=3840x2160:r=24,format=yuv420p10le,geq=lum='64+mod(floor(X/240)+N,16)*58':cb='512+64*(floor(Y/360)-1)':cr='512-48*(floor(Y/360)-1)',setparams=range=limited:color_primaries=bt2020:color_trc=${transfer}:colorspace=bt2020nc"
    ffmpeg -loglevel error -y -f lavfi -i $filter -frames:v 8 -c:v libx265 -preset ultrafast -x265-params "lossless=1:log-level=error:pools=4:bframes=2:colorprim=9:transfer=${trc}:colormatrix=9:range=limited" -pix_fmt yuv420p10le -colorspace bt2020nc -color_primaries bt2020 -color_trc $transfer -color_range tv "build/$transfer.mp4"
    if($LASTEXITCODE){throw 'HEVC encode failed'}
}
