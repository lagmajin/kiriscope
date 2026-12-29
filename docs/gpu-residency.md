# ORBの平滑化、常駐FFT、直接書き出し、ICCの格子選択

[前回の測定](gpu-butterfly.md)と同じWindows、RTX 4070 Ti、OpenCV CUDA 4.13。ネイティブDLL、シェーダー、Dを一緒に更新する。以下の時間は実行環境に依存する。

## ORBの縮小と平滑化

PortableVision の fusedPyramid、batchOrb、cooperativeDescriptors が有効な場合、16×16出力に対して周囲3画素を含めた22×22の縮小画像を共有メモリに作る。7タップの横・縦フィルタを同じ起動で適用する。未平滑の縮小画像はFASTと向き、平滑化した画像は記述子に使う。水平中間画像の全画面書き込みは不要だが、タイル境界では縮小画素を再計算する。既存の作業バッファの確保量は変わらない。fusedPyramid=false で従来方式。

[640×360、500点、4階層の実測](../benchmarks/tiles_device_orb.csv)。2枚の入力から照合結果と点の読み戻しまで。右7・下4画素の既知移動で2画素以内を正答とし、各7回、9組、3試行の順で中央値を計算。自然動画の組は正解率から除外した。

| 実装 | 分離 ms | 融合 ms | 正答数 / 採用数 |
|---|---:|---:|---:|
| Vulkan | 1.768 | 1.744 | 3679 / 3720 |
| DirectX 12 | 2.223 | 2.223 | 3679 / 3720 |
| Kiri CUDA | — | 1.358 | 3678 / 3720 |
| OpenCV CUDA | — | 1.951 | 3403 / 3503、3410 / 3511、3414 / 3507 |

このサイズでは速度差が小さく、試行によって逆転した。単体試験で上限17・500・4096の点と記述子は分離版と一致。[平滑化後のコピーを残した試作](../benchmarks/pyramid_device_orb.csv)、同じ実行での小画像の変換結果も[試作](../benchmarks/pyramid_device.csv)と[最終版](../benchmarks/tiles_device.csv)で保存した。

## GPUに置いたままFFTを繰り返す

CudaVision と PortableVision で同じAPIを使う。実部・虚部の順に並べたFP32配列を渡す。常駐領域はセッションごとに1面分の入力を保持し、再ステージすると置き換わる。単発APIの作業領域とは独立している。各変換は同期式。

```d
g.stageSpectrum(data,3840,2160);
foreach(i;0..4){
    g.residentFFT();
    g.residentFFT(true);
}
g.readSpectrum(data);
```

[640×360と3840×2160の実測](../benchmarks/resident_fft.csv)。表は4Kで4往復を5回測った中央値を4で割った値。毎回転送は各変換がホスト入出力、初回・最後のみは4往復全体の前後に転送、常駐は転送時間を除外。前者から後者への変更でホストとGPUの間を通る論理量は16面から2面、1,061,683,200から132,710,400バイトになる。

| 実装 | 毎回転送 ms | 初回・最後のみ ms | 常駐 ms | 4往復後の入力との最大絶対差 |
|---|---:|---:|---:|---:|
| Kiri CUDA | 23.692 | 5.005 | 1.963 | 2.30e-6 |
| Vulkan | 51.367 | 10.834 | 5.521 | 1.04e-5 |
| DirectX 12 | 52.359 | 12.176 | 6.542 | 7.28e-6 |
| OpenCV CUDA | — | — | 2.278 | 2.39e-6 |

OpenCV CUDAは順逆プランを事前作成してGpuMat間で実行し、4往復後に同期する。Kiri CUDAはインプレースcuFFTと逆変換の正規化カーネルを使う。実行方式と同期点が異なる。順変換単体の誤差は[前回の計測](gpu-butterfly.md)も参照。

## NVDECからP010へ直接書き出す

`new NvBridge("build/kiri_nv.dll",path,NvTarget.encodeOnly)` を指定し、既存の beginEncode、queueEncode、collectEncode を使う。[処理例](../benchmarks/stream.d)。NVDECからの色変換・ICC格子適用・P010変換を2×2画素単位で実行する。DirectXの中間RGBA32Fテクスチャは作らない。4Kで1枚126.56 MiB、読み書き合計で1フレーム253.13 MiBの論理アクセスを省く。デコード面とNVENC入力面は必要。マッピングの解放前には完了待ちが残る。

このモードでは NvFrame.texture はnullで、refresh と download は使えない。プレビューが必要なら directX12 を使う。出力タグと格子の色空間を合わせる。既定のターゲットは変更していない。

[実写4K PQ 144枚×3試行](../benchmarks/direct.csv)の中央値で、3枚バッファの従来版→直接版はHDR 165.910→214.381 fps、709変換172.848→216.307 fps。[同一区間を30回反復した4320枚](../benchmarks/direct_loop.csv)ではHDR 229.096→229.249、709変換226.800→223.848 fps。長い方は単発で、一部が別の検証と重なった。短い区間は初期化の影響を含み、持続的な高速化は確認できない。[単独で再計測](../benchmarks/direct_repeat.csv)するとHDR 236.023→231.735 fps、709変換229.715→236.810 fps。4320枚の両モードで両経路のHEVC出力のSHA-256が一致した。動画全体の基準はKiriのDirectX 12経路。

## 許容誤差でICC格子を選ぶ

```d
auto choice=profiles.selectICC(srcPath,dstPath,0.00015,0.003,
    129,RenderingIntent.relative,sampleRGB);
if(choice.accepted)bridge.setCube(choice.cube);
```

sampleRGB は任意で、入力プロファイルに対応する0〜1のRGB配列。入力の色空間に合わせてsetDisplayを設定する。17、33、49、65、81、97、129の順に均等・適応格子を調べる。同じサイズなら追加座標が不要な均等格子を先に試す。上限が中間ならそのサイズも最後に試す。CPUでGPUと同じ四面体補間式を評価する。8192色の固定プローブと、指定があれば素材の色の両方でRGB平均絶対差と最大絶対差を判定する。全色に対する保証ではない。失敗時は accepted=false、空の格子を返す。現在の格子は自動解除されないので、直接変換を使うか条件を再検討する。

[Windows sRGBからDisplay P3への自動選択](../benchmarks/choices.csv)と[実写GPU検証](../benchmarks/choice_validation.csv)。先頭フレームから211画素ごとに採取し、未使用の72・143番目を97画素ごとにWindows ICMと照合した。

| 平均上限 | 最大上限 | 選択した適応格子 | 未使用2枚の平均絶対差の大きい方 | 最大差 |
|---:|---:|---:|---:|---:|
| 0.001 | 0.02 | 17³ | 0.000329以下 | 0.00267以下 |
| 0.0003 | 0.005 | 33³ | 0.000202以下 | 0.00267以下 |
| 0.00015 | 0.003 | 65³ | 0.000138以下 | 0.00250以下 |
| 0.00001 | 0.0001 | 該当なし | — | — |

3行目で素材を渡さない場合は49³を選び、未使用フレームで平均差が0.000158に達した。代表色を含めると選択に約48 msを要したが、65³で条件を満たした。生成した格子は同じ映像とプロファイルで使い回す。

[同一の選択格子を使った比較](../benchmarks/choice_cuda.csv)はPQ入力から表示色までKiri 0.959 ms、OpenCV CUDA 72.082 ms、RGB最大絶対差0.000605以下。実写3枚、各7回の中央値。格子選択・デコード・読み戻しは除外した。OpenCVは個別の演算とremapによる三線形補間、Kiriは融合した四面体補間。別の動画試験と時間が重なったため、[単独で再計測](../benchmarks/choice_cuda_repeat.csv)したところ、同じ誤差でKiri 0.572 ms、OpenCV CUDA 59.450 msだった。ICC単体の速度比ではない。

[素材と実行手順](gpu-overlap.md#再現)に従い benchmarks/device.ps1 と benchmarks/profiles.ps1 を実行する。追加の実行例は build/resident_fft.exe、build/stream.exe build/live.mp4 60000 1001 3 direct。
