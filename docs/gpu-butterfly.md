# ORB記述子、FFTの回転計算、CUDAイベントと適応型ICC

RTX 4070 Ti、Windows、CUDA 13.2、OpenCV CUDA 4.13。[前回の計測条件](gpu-ranking.md)と同じ実写素材を使った。DとネイティブDLL、シェーダーをまとめて更新する。

## ORBの記述子

PortableVision の batchOrb と cooperativeDescriptors が有効なら、1点を256スレッドで処理する。円内の一次モーメントを分割集計し、方向を一度計算して共有する。各スレッドが1ビットを求め、最後に8個の32bit整数へまとめる。cooperativeDescriptors=false なら従来の1点1スレッドを使う。

640×360の2枚、最大500点、既知移動9組。各組7回、9組、3試行の順に中央値を取った。入力と点・対応の読み戻しも含む全体時間。正解は右7・下4画素に対して2画素以内。

[最終版3試行](../benchmarks/cooperative_device_orb.csv)と追加試行の実測値。個別の計測で環境の負荷は変動する。

| 実装 | 1点1スレッド ms | 変更後 ms | 正答数 / 採用数 |
|---|---:|---:|---:|
| Vulkan | 3.392 | 2.563 | 3679 / 3720 |
| DirectX 12 | 4.429 | 3.106 | 3679 / 3720 |
| Kiri CUDA | — | 2.138 | 3678 / 3720 |
| OpenCV CUDA | — | 8.765 | 3415 / 3509、3401 / 3497、3410 / 3510 |

[追加3試行](../benchmarks/repeat_device_orb.csv)ではVulkan 3.461→2.665 ms、DirectX 12 4.388→3.087 ms、CUDA 2.063 ms、OpenCV CUDA 6.855 ms。OpenCV CUDAは[以前の計測](gpu-ranking.md)の1.670 msより大きく、原因を特定できていない。Kiriの変更による他ライブラリへの優位性は断定しない。[同時に記録した小サイズの変換](../benchmarks/repeat_device.csv)。

[初期試作のORB](../benchmarks/descriptor_device_orb.csv)と小サイズの変換も[試作](../benchmarks/descriptor_device.csv)・[最終版](../benchmarks/cooperative_device.csv)で記録した。

17、500、4096点を上限とする単体試験で従来GPU版と点・記述子が一致。CPUのD版との差は従来と同じく500点中1点。自然動画は正解なしのため正答率の集計から除外。

## GPU FFT

PortableVision.pairedButterflies が有効なら共有メモリFFTで基数2の2段を基数4の1段にまとめる。4出力で1回の位相計算を共有し、残りの基数2でも和と差を同時に出す。3840×2160の部分FFTは960点と720点。2の因子を処理する段は行6＋列4から行3＋列2になった。位相の累乗を求める乗算が増えるため、段数の比と時間の比は異なる。

[複素FP32の4K順変換](../benchmarks/radix4.csv)、5回の中央値を3試行。転送込み。RMSEはOpenCV CUDAと比較した実部・虚部ごとの値。

| 実装 | 従来 ms | 改良 ms | 改良後RMSE | 往復最大絶対差 |
|---|---:|---:|---:|---:|
| Vulkan | 21.488 | 20.549 | 0.001015 | 1.99e-6 |
| DirectX 12 | 22.418 | 21.599 | 0.0004953 | 1.54e-6 |
| OpenCV CUDA | 11.736 | — | 基準 | 未測定 |

DirectX 12では従来のRMSE 0.0004768からわずかに増えた。順変換の最大絶対差はVulkan 0.740、DirectX 12 0.216以下。時間の差は小さく、試行によっては従来方式が速い。[基数2の和差だけを共有した試作](../benchmarks/butterfly.csv)も記録した。

## NVDECからNVENCへの同期

[前回の3枚バッファの例](gpu-ranking.md)で `bridge.queueEncode(true)` を使う。P010変換の直後にCUDAイベントを記録し、NVENCワーカー側で対応するスロットだけ待つ。次のテクスチャ書き込みは同じCUDAストリームで順序を保つ。呼び出し側で共有テクスチャを外部から書き換えないこと。NVDECマッピングを解放する前の色変換完了待ちとNVENCのパケット待ちは残る。既定の queueEncode() は従来どおり呼び出し元でパック完了を待つ。

[4K実写144枚を3試行](../benchmarks/event.csv)。HDR出力の中央値は160.359→163.845 fps、709出力は161.954→164.131 fps。最終試行のHEVCファイルはどちらも変更前とSHA-256一致。デコード後の色変換とエンコードを含み、比較対象は同じKiriの3枚バッファ。

[同じ144枚を30回反復した4320枚の単発計測](../benchmarks/event_loop.csv)ではHDR 223.213→227.602 fps、709は221.553→228.542 fps。両モードともHEVC出力のSHA-256は一致した。試験は約19秒ずつで、前半は回帰試験と一部時間が重なるため、この数値だけで持続的な高速化は判断できない。

## ICC格子をプロファイルに合わせる

```d
auto profiles=new ColorProfiles("build/kiri_profiles.dll");
scope(exit)profiles.close();
auto cube=profiles.adaptiveICC(srgbPath,displayP3Path,65);
bridge.setDisplay(DisplaySettings(DisplayMode.sRGB));
bridge.setCube(cube);
```

RGB各軸129位置を、他の2軸の9×9通りの組み合わせでWindows ICMに通す。区間の中央で線形補間の最大誤差が大きい順に各軸を二分する。決定した格子点でプロファイル変換を再評価し、GPUには格子と387個のFP32座標だけを置く。動画ごとに1回生成し、入力プロファイルや表示先が変わったら作り直す。0〜1のRGBが対象。画像の画素分布や知覚色差に対する最適化は行っていない。

[Windows sRGBからBlender付属Display P3への変換](../benchmarks/adaptive.csv)。実写の0、72、143番目で97画素ごとにWindows ICM直接変換と比較。メモリはデバイス上の格子と座標の論理サイズ。誤差はRGB符号値で3枚の平均絶対差と全体の最大絶対差。

| 格子 | MiB | 平均絶対差 | 最大差 |
|---|---:|---:|---:|
| 均等65³ | 3.14 | 0.0003305 | 0.004892 |
| 適応65³ | 3.14 | 0.0001357 | 0.002497 |
| 均等81³ | 6.08 | 0.0001175 | 0.003727 |
| 適応97³ | 10.45 | 0.0001233 | 0.002497 |
| 均等129³ | 24.57 | 0.0001198 | 0.002431 |

適応65³は均等129³より87.2%小さい。均等81³のように平均差が適応版より小さい条件もあり、プロファイルごとに確認が必要。

[OpenCV CUDAで同じ適応65³格子を使用](../benchmarks/adaptive_cuda.csv)。NVDECのPQ入力からトーンマッピング、sRGB化、表示先への格子変換まで。各7回の中央値を3枚で集計してKiri 0.781 ms、OpenCV CUDA 54.016 ms。RGB最大差0.000605以下。Kiriは四面体補間を融合し、比較側はremapによる3軸の座標変換と隣接する青2面の三線形補間を個別に行う。格子作成・転送、デコード・エンコードを除く。専用のICCエンジン同士の比較ではない。

## 再現方法

[ビルドと素材](gpu-overlap.md#再現)に従い benchmarks/device.ps1 と benchmarks/profiles.ps1 を順に実行する。後者はICCの格子別結果を build/icc.csv に保存する。単独で同期を比較する場合は build/stream.exe build/live.mp4 60000 1001 3 の末尾に triple または event を指定する。
