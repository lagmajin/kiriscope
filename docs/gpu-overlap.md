# ORBの一括送信、4K FFT、非同期動画出力とカラー管理

このページは初期実装の記録。[候補選別の並列化、列FFT、複数枚の保持とICCの精度改善](gpu-ranking.md)も参照。Windows、RTX 4070 Ti、CUDA 13.2、OpenCV CUDA 4.13。[入力・環境とベースライン](pipeline.md)と同じ素材を使用。DとDLLとシェーダーは一緒に更新する。

## ORB

PortableVision の batchOrb は既定で有効。各ピラミッド階層の7段を同一コマンドバッファで実行する。段間はVulkanのメモリバリアまたはDirectX 12のUAVバリアで順序を保証する。照合と相互チェックもまとめる。2画像×4階層と照合で、計算部分の送信・CPU待機は58回から9回になる。画像のアップロード、結果のダウンロードは別。batchOrb=false で旧方式に切り替わる。

640×360の画像2枚、最大500点ずつ、既知移動9組。入力・照合・点と結果の読み戻し込み。各組7回の中央値、9組の中央値、3試行の中央値の順で集計。

| 実装 | 従来の個別送信 ms | 今回 ms | 2画素以内の正答数 / 採用数 |
|---|---:|---:|---:|
| Vulkan | 7.717 | 3.688 | 3679 / 3720 |
| DirectX 12 | 8.467 | 4.760 | 3679 / 3720 |
| Kiri CUDA | — | 1.377 | 3678 / 3720 |
| OpenCV CUDA | — | 2.319 | 3398 / 3500、3408 / 3507、3406 / 3506 |

[全組の計測値](../benchmarks/batched_device_orb.csv)。単体試験ではD版と500点中1点の記述子が異なる。自然動画の組は正解なし。実行環境の差を抑えるため個別送信も同じ試行で測定した。

## 4K FFT

`g.fft32InPlace(samples,3840,2160)` は実部・虚部を交互に並べた float[] を直接受け取る。末尾に true を渡すと逆変換。従来の SpectrumValue[] からの変換・配列確保を省く。sharedMemory が有効で、軸長が1025〜4096かつ素因数が2・3・5・7に限られる場合、1024点以内の部分FFTに分け、最後の1段を全体で結合する。3840点は4本の960点、2160点は3本の720点になる。DCTも内部のFFTでこの経路を通る。

[3840×2160の複素FP32 FFT](../benchmarks/uhd.csv)。入力は固定シード、実部0〜1、虚部0。入出力転送込みで5回の中央値を3試行。各試行の先頭で1回ウォームアップ。OpenCV CUDAはプラン作成を除外。RMSEは実部と虚部を別成分としてOpenCV CUDAの順変換と比較した。

| 実装 | 段別 ms | 共有メモリ ms | 順変換RMSE | 往復最大絶対差 |
|---|---:|---:|---:|---:|
| Vulkan | 27.599 | 22.514 | 0.0013465 | 2.03e-6 |
| DirectX 12 | 29.709 | 22.850 | 0.00047684 | 1.54e-6 |
| OpenCV CUDA | 12.957 | — | 基準 | 未測定 |

順変換は正規化していない。共有メモリ版の順変換最大絶対差はVulkan 0.740、DirectX 12 0.210。往復誤差とはスケールが異なる。[小さい画像と変換精度](../benchmarks/batched_device.csv)

## 動画の非同期処理

[実行例](../benchmarks/stream.d)。最初の next と beginEncode のあと、以下の順で処理する。

```d
do {
    bridge.queueEncode();
    bool more=bridge.next(frame);
    file.rawWrite(bridge.collectEncode());
    if(!more)break;
} while(true);
bridge.finishEncode();
```

queueEncode で共有テクスチャをP010に詰め終えてからワーカーを開始する。ワーカーは同じCUDAコンテキストでNVENCの投入と圧縮パケットの取得を行う。呼び出し元は次のNVDECフレームを読み、色変換まで進められる。未回収は1件。次の投入や終了の前に必ず回収する。close は未回収の結果を破棄して解放する。フレームごとのワーカー起動やパック時の同期は残る。

[実写144枚、3試行](../benchmarks/overlap.csv)でHDR維持の中央値は129.394→154.470 fps、709変換は135.137→152.370 fps。両方式で最終試行のHEVCファイルのSHA-256が一致。計測はデコーダーを開いた後から最終書き込みとエンコーダー終了まで。非同期のp95はループ1回の時間で、最後のパケット回収は総時間のみに含む。NVENCを含む動画全体はKiriの同期版と比較した。

[144枚を30回つないだ4320枚の単発計測](../benchmarks/overlap_loop.csv)でも両ファイルのSHA-256は同期・非同期で一致。HDRは186.762→203.069 fps、709は182.910→200.988 fps。処理時間は各21〜24秒で、長時間の熱負荷やシーンの多様性は評価していない。

## ICCとOpenColorIO

カラー管理用DLLだけがOpenColorIOとWindows ICMを必要とする。D側でRGB配列に直接適用するか、RGB格子を事前変換しNvBridgeに1回転送する。各フレームはCUDAで表示変換直後に四面体補間する。

```d
auto p=new ColorProfiles("build/kiri_profiles.dll");
scope(exit)p.close();
auto lut=ColorCube.identity(33);
p.ocio(lut.rgb,"ocio://default","Linear Rec.709 (sRGB)","ACEScg");
bridge.setDisplay(DisplaySettings(DisplayMode.linear709));
bridge.setCube(lut);
// 別の例。sRGB符号値をモニターのRGBへ変換する。
auto monitor=ColorCube.identity(65);
p.icc(monitor.rgb,srgbPath,monitorPath,RenderingIntent.relative);
bridge.setDisplay(DisplaySettings(DisplayMode.sRGB));
bridge.setCube(monitor);
bridge.setCube(); // 解除
```

OCIOは設定ファイルのパスと入出力の色空間名を指定できる。再現性が必要なら組み込み既定値の代わりに固定の設定を指定する。ICCはRGBプロファイル間の変換。Windows ICMは入力を0〜1に制限して16bit整数に量子化する。同一パスの検証済みプロファイルは変換を省く。GPU格子の入力域も0〜1で、負値や1を超えるシーンリニア値を保持する用途には直接のOCIO処理を使う。表示用LUTによる出力色空間の変更はHEVCのタグに反映されない。保存時は選択した符号化と一致する変換のみ使う。

[実写4Kの先頭フレームの97画素おきの比較](../tests/profiles.d)で、OCIO 2.5のLinear Rec.709→ACEScgは33³格子とCPU直接変換の最大差1.79e-7。WindowsのsRGBからBlender 5.0付属のsrgb_p3d65_display.iccへの変換は65³格子とICM直接変換の最大差0.004892、平均絶対差0.0003234。これらは色差ΔEではなくRGB数値の差。

[実写3枚のPQ→SDR線形709→ACEScg](../benchmarks/aces.csv)は各7回の中央値を集計しKiri 0.497 ms、OpenCV CUDA 35.459 ms。RGB最大絶対差0.000344以下。OpenCV側はOCIOで単位ベクトルを変換して得た3×3行列を使う。線形変換のケースだけを比較した。個別のCUDA演算と中間配列の多い参照実装であり、汎用ICC処理やOCIO本体の速度比較には使えない。両者ともNVDECマッピングからの処理のみで、設定読込や格子生成、デコード、出力転送は除外。

## 再現

[従来の準備](device.md)のあと、同じMSVCシェルで実行する。OpenColorIO 2.5の開発ファイルとDLLをPrefixに用意し、入力には144枚以上の4K PQ映像を指定する。出力先 build/sourceLinear.hevc と build/rec709.hevc は上書きされる。

```powershell
./benchmarks/device.ps1 -Clips $Clips
./benchmarks/profiles.ps1 -InputPQ build/live.mp4 -DisplayP3 $DisplayP3
```
