# 遮蔽明けの位置検査、FFTの転置、固定メモリ動画、CUDA色差評価

Windows、RTX 4070 Ti、OpenCV 4.13 CUDA。[前回の環境と素材](continuity.md)を使用。時間の単位はms。実行中に大きな負荷変動があったため、方式を交互に切り替えた比較を優先した。

## 直後の1枚で何点戻るか

`new CudaAnchorFlow(ctx, "build/kiri_accel.dll", first, 500, 30)` で初回のGray8画像を1枚保持する。最後にfalseを追加すると前回の判定になる。点の移動量が中央値から1.5画素以内に候補の2/3以上集まり、最低支持数（通常の1/3、最低8点）を満たすと小さな集団も使う。初回のORB記述子との一致で移動を確認できたら、欠落点の初期位置に移動量の中央値を整数に丸めて加える。9×9領域の輝度幅が24以上、平均絶対差が6以下の点だけを復元する。この検査はCPU側。回転・拡大、色変化、反復模様には限界がある。

[直後の位置に正解がある試験](../benchmarks/recovery_reentry.csv)はbear、backpack、paragliding-launchの各500点。640×360の実写を順再生、逆再生し、末尾の20フレームを別素材で隠す。次の1枚を初回画像の左11・下7画素移動に置き換え、元のIDに対する2画素以内の復帰を数えた。位置が既知の人工的な復帰であり、自然遮蔽の成功率には一般化できない。OpenCV側も共通のD判定を使用。検出点はそれぞれの実装で選んだ。時間は復帰処理も含む全区間のフレーム平均を素材間で中央値にした。

|方式|正解 / 1500|誤採用|欠落|ms/フレーム|
|---|---:|---:|---:|---:|
|Kiri 旧判定|1218|6|276|0.672|
|Kiri 新判定|1494|6|0|0.663|
|OpenCV CUDA＋新判定|1493|7|0|2.343|

全方式で遮蔽中の報告は0/30000。[実写の途中で解除した試験](../benchmarks/recovery_roundtrip.csv)では折り返し付近を20フレーム隠し、実際の動画フレームに戻した。直後の正解座標は不明。Kiriの報告点は92、53、0で前回と同じ。paragliding-launchの即時復帰が未解決。初期画像に戻った時点の正解は前回598点から601点となった。[実写画像の平行移動を各300フレーム繰り返す別試験](../benchmarks/recovery_continuity.csv)では直後の正解が3770から4437/4500へ増えた。

## VulkanとDirectX 12のFFT

PortableVisionのgroupedRadicesで共有メモリ内の基数3と行の最終基数4をまとめて計算する。foldTransposeは最終基数4で出す4区画を個別にタイル転置する。どちらも既定で有効。4Kの複素FP32では順逆合わせて独立転置2回分、論理読み書き253.125 MiBを削減する。初期化と転送を除き、フィルタなしの順変換と逆変換を計時した。

[4Kの交互計測](../benchmarks/paired_fft.csv)は各APIで旧版、新版、OpenCVの順序を反転しながら2回暖機し、続く18回の中央値。両APIで新版が18回とも旧版を上回った。OpenCVの列には各APIと同じ組で測った時間を記載。

|方式|旧版|新版|OpenCV CUDA|新版とOpenCVとの最大絶対差|
|---|---:|---:|---:|---:|
|Vulkan|4.776|3.674|3.085|2.21×10⁻⁶|
|DirectX 12|7.034|4.829|2.860|1.79×10⁻⁶|

精度は別途、同じ乱数入力の往復後の実部・虚部で検査した。3500×1080のインパルスの順変換も解析解と比較。方式を固定して7回ずつ連続計測した試験は数倍の変動があり、速度順位も入れ替わった。[基数変更時](../benchmarks/fft_radix.csv)・[転置統合1](../benchmarks/fft_fold1.csv)・[2](../benchmarks/fft_fold2.csv)・[3](../benchmarks/fft_fold3.csv)・[4](../benchmarks/fft_fold4.csv)・[5](../benchmarks/fft_fold5.csv)

## 非同期動画の直接転送

```d
auto q = new CudaVideoQueue("build/kiri_cuda.dll", w, h, 4, 1.0);
scope(exit) q.close();
auto batch = new CudaPinnedBatch("build/kiri_cuda.dll", size_t(w)*h*4, 12);
scope(exit) batch.close();
fillFrames(batch.input);
q.process(batch, 64, true);
consumeFrames(batch.output);
```

入力と出力をページ固定メモリへ直接配置する。内部のGPUフレーム2面をイベントで使い回し、ホストは最後に1回待つ。process自体は完了まで戻らない。キューを空にしてから呼び、連続区間ではcutをfalseにする。入力と出力のスライスはclose以後無効。通常の配列にコピーする必要がある場合は既存のsubmitとreceiveも使える。

[12枚連続の計測](../benchmarks/pinned_video.csv)は1280×720 RGBA8、σ=1、履歴25%。初回を除く5回の中央値を12で割った。通常の非同期経路はKiri 0.628、OpenCV 0.634。直接転送はKiri 0.535、OpenCV 0.532。両実装で同期版と全画素一致。実装間は最大1階調、平均絶対差0.1904階調。直接転送では両者とも固定領域の確保・入力生成・出力の利用時間を除く。入出力12枚ずつで約84.4 MiBの固定領域を別途使う。デコーダーとエンコーダーは計時外。

## CIEDE2000のGPU評価

```d
auto gpu = new CudaCubeEvaluator("build/kiri_accel.dll");
scope(exit) gpu.close();
auto result = profiles.selectICC(src, dst, .05, .6, 129,
    RenderingIntent.relative, samples, CubeMetric.de00DisplayP3, true, gpu);
if (result.accepted) bridge.setCube(result.cube);
```

de00SRGBとde00DisplayP3に対応。Windows ICMでの基準色と候補格子生成はCPU。CUDAがFP32四面体補間、FP64のLab変換・ΔE00・256点ごとの合計と最大を計算する。CPUが部分結果を集計し、いずれかの許容値から10⁻⁶以内ならCPUで再評価する。GPU経路は候補内の全標本を並列評価する。既定はCPUの早期棄却。ワークスペースは再利用できる。

[初回](../benchmarks/de00_gpu.csv)と[反復](../benchmarks/de00_gpu_repeat.csv)で各5回の中央値。平均0.05、最大0.6では適応65³を選択。CPU早期棄却122.735 / 113.307、GPU評価138.345 / 62.747。転送と候補作成を含む。許容値3組で採否、格子、座標表、RGB表が一致。平均差は2.8×10⁻¹⁵未満、最大値の差はゼロ。全色での精度保証はない。

[選択後の4K変換](../benchmarks/de00_gpu_apply.csv)はKiri CUDA 0.966、OpenCV CUDA 59.825。3フレームの中央値で最大RGB差0.000605以下。Kiriは融合四面体補間、OpenCVはremap等で構成した三線形補間を使う。OpenCV側は同じ格子を適用し、ICC格子の自動選択そのものは比較していない。

## 再実行

[前回の手順](continuity.md)で全DLLを再ビルドする。graph.ps1に-Clipsを指定するとlive、probeも実行する。FFTだけならbuild/graph.exe fft、交互計測はbuild/graph.exe paired。固定領域の計測はbuild/continuity.exe video。profiles.ps1のde00でCUDA評価を比較する。
