# GPU常駐ORB、共有メモリFFTと4K HDR動画出力

このページは初期版の計測記録。[共有メモリの4K対応、非同期出力とICC・OCIOの追加](gpu-overlap.md)も参照。

[ビルド・入力準備](device.md)に従い benchmarks/device.ps1 でDLLとシェーダーを一緒に更新する。nv-codec-headers は nvEncodeAPI.h も必要。実測は Windows、RTX 4070 Ti、CUDA 13.2、OpenCV CUDA 4.13。数値は環境に依存する。

## Vulkan・DirectX 12

PortableVision.stageOrb に同じ寸法の8ビット単色画像をスロット0と1へ渡す。入力画像とパターンはCPUから転送する。縮小、平滑化、検出、非極大抑制、順位付け、向きと記述子、pairOrb の双方向ハミング距離と相互チェックはGPU内で完結する。最大4096点ずつ。CPUは各段の送信と同期を担当し、readMatches / readPoints で明示した時に読み戻す。スロット1の点の取得は先頭からの転送を含む。片方を固定して他方だけ更新できる。サイズ変更で両スロットが無効になる。

FFT・直交DCTは軸ごとに1024点以下で素因数が2・3・5・7だけなら256スレッドで1行または1列を処理し、16 KiBの共有メモリを交互に使う。他の軸または sharedMemory=false では従来の段別方式を使う。CUDA側はcuFFTを継続使用。

### 時間と精度

640×360、単位ms。ウォームアップ後7回の中央値を3試行で再度中央値集計。ORBは3動画から9組の既知移動を使い、各試行内で9組の中央値を取った。画像入力と点・照合結果の取得を含む。変換の型と転送範囲は[従来測定](device.md)と同じ。

|処理|Vulkan|DirectX 12|Kiri CUDA|OpenCV CUDA|
|---|---:|---:|---:|---:|
|ORB 2枚と照合|7.341|8.278|1.389|2.213|
|FFT|2.110|2.149|0.704 (FP32)|0.423|
|FFT 段別|2.965|3.092|—|—|
|DCT|1.849|2.140|0.905 (FP64)|1.262 (GEMM 2回)|
|DCT 段別|2.955|3.059|—|—|

右7・下4画素の移動で誤差2画素以内の割合はVulkan・DX12とも3679/3720、CUDA 3678/3720、OpenCV CUDA 3404/3505〜3419/3520。自然動画の組は正解なしのため正答率から除外。D版との単体試験では両APIで500記述子中1件に差があり、同じ記述子の照合結果は一致した。

倍精度D版との最大絶対差は FFT で Vulkan 0.02074、DX12 0.01389以下、CUDA FP32とOpenCV CUDAは0.00568以下。DCTは同順で6.70e-5、3.85e-5、3.09e-14、5.31e-5以下。実測値には試行間の変動がある。[変換CSV](../benchmarks/resident_device.csv)・[ORB CSV](../benchmarks/resident_device_orb.csv)

## NVDEC → CUDA・DirectX 12 → NVENC

```d
import kiriscope;
import std.stdio;
void export709(string path){
    auto b=new NvBridge("build/kiri_nv.dll",path,NvTarget.directX12);
    scope(exit)b.close();
    b.setDisplay(DisplaySettings(DisplayMode.rec709,203,1000,0));
    auto file=File("build/out.hevc","wb");
    NvFrame f;
    if(!b.next(f))return;
    b.beginEncode(60000,1001,18);
    do {file.rawWrite(b.encodeFrame());} while(b.next(f));
    b.finishEncode();
}
```

同じスレッドで使用する。sourceLinear は既定の変換でBT.2020 PQ/HLGを再符号化可能。linear709、rec709、sRGB はBT.2020またはP3-D65から線形709原色に変換し、色域外の彩度を輝度一定で圧縮。他の原色は709扱い。白基準・ピークはnit、露出は段数。PQは10000 nit基準、HLGはピーク依存ガンマで輝度を推定し、拡張Reinhard曲線でSDR化する。ICC・動的HDRメタデータ・マスタリング情報の継承は未対応。

エンコードはsourceLinearのHDRまたはrec709で開始し、終了まで設定を固定。共有RGBA32FからCUDAでP010へ変換し、登録済みのNVENC入力を再利用する。CPUに戻すのは圧縮パケット。Main10、固定QP、Bフレームなし、同期式で1フレーム1パケット。音声、可変時刻、コンテナは扱わない。

### 実写検証

[Netflix Open Content](https://opencontent.netflix.com/) の Meridian © 2016 Netflix, Inc.（[利用条件](https://s3.amazonaws.com/download.opencontent.netflix.com/TechblogAssets/Meridian/meridian_license.txt)）。[映像MXF](https://s3.amazonaws.com/download.opencontent.netflix.com/TechblogAssets/Meridian/MERIDIAN_SHR_C_EN-XX_US-NR_51_LTRT_UHD_ML7_SL4_20160915_OV/MER_SHR_C_EN-XX_US-NR_51_LTRT_UHD_ML7_SL4_20160915_OV_00.mxf) のバイト範囲 24159191040–24662507519 から完全なJPEG2000フレームを先頭から144枚取り出し、P3-D65・PQ・フルレンジと仮定。zscaleでBT.2020非定輝度・限定レンジへ変換し、HEVC Main10 CQ12、3840×2160、60000/1001 fpsで入力を作成。映像は同梱しない。

```powershell
./build/tone.exe build/live.mp4
./build/stream.exe build/live.mp4 60000 1001 3
ffprobe -v error -count_frames -show_streams build/sourceLinear.hevc
ffmpeg -i build/live.mp4 -i build/sourceLinear.hevc -filter_complex "[0:v]settb=1/60,setpts=N,split[a][b];[1:v]settb=1/60,setpts=N,split[c][d];[a][c]psnr[p];[b][d]ssim[s]" -map "[p]" -map "[s]" -f null -
ffmpeg -stream_loop 29 -i build/live.mp4 -c copy build/loop.mp4
./build/stream.exe build/loop.mp4 60000 1001 1
```

[144枚×3試行](../benchmarks/stream.csv)の中央値はHDR維持146.505 fps、709変換143.220 fps。ファイルとデコーダーのオープン後から初回デコード、エンコーダー初期化、書き込みと終了まで。両出力は再デコードで144枚、10bit、PQ/BT.2020とBT.709を確認。入力HEVCに対するHDR出力の10bit YUV全成分PSNR 54.218 dB、SSIM 0.996879。原版との差や知覚品質は測っていない。

[同一区間30反復](../benchmarks/loop.csv)では4320パケットずつ。HDRは181.684 fps、フレーム時間p95 5.950 ms、709は183.043 fps、5.883 ms。実時間約24秒ずつで、熱平衡や多様なシーンでの長時間試験は未実施。

[0・72・143枚目](../benchmarks/tone.csv)のNVDECマッピングから709符号値までを比較。各7回の中央値の代表値はKiri 0.410 ms、OpenCV CUDAの個別演算を組み合わせた同一式 26.931 ms。RGB平均絶対差は各画像1.10e-6以下、最大差2.19e-4以下。Kiriは共有テクスチャへ、OpenCVはGpuMatへ書き込む。デコード、読み戻し、NVENCは比較外。OpenCV側は多数の一時配列と同期を伴い、専用融合実装との比較ではない。
