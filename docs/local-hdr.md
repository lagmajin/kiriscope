# 遮蔽前の追跡維持とGPU処理の比較

[前回の環境と準備](recovery-gpu.md)に従い、最新のDLLとシェーダーで次を実行する。PreviousNV は 610960d の kiri_nv.dll で、省略すると旧版以外を比較する。

```powershell
./benchmarks/device.ps1 -Clips $Clips
./benchmarks/graph.ps1 -Clips $Clips -InputPQ build/live.mp4 -PreviousNV $PreviousNV
```

## 復帰直後の同じID

640×360 Gray8の実写を往復し、折り返し付近の20フレームを別画像に置換した。初期500点のうち遮蔽直前と復帰初回に共通する点数を数えた。OpenCV CUDAも同じD側の判定を使うが、初期特徴点は異なる。

|素材|旧版|現行|OpenCV CUDA|
|---|---:|---:|---:|
|bear|92|113|120|
|backpack|53|71|110|
|paragliding-launch|0|65|76|

最後の素材は遮蔽前から追跡を失っていた。CudaAnchorFlow の similarityRecovery を既定で有効にし、近傍2点以上と動きが一致するLK点群を利用する。並進で説明できないORB対応には相似変換を試し、実際に照合した内点だけを戻す。末尾引数を false にすると従来方式になる。

現行の249点すべてが遮蔽なしの同じ追跡器の座標と2px以内で一致した。遮蔽中の報告は0/30000点フレーム。自然遮蔽や人手の正解座標での評価は残る。最後の素材の158フレーム平均は旧版1.063、現行0.480、OpenCV CUDA 1.145 ms。初期化と採点は除外した。
[共通点数](../benchmarks/local_gap_live.csv)の -2、1、2 が順に旧版、現行、OpenCV CUDA。[往復](../benchmarks/local_roundtrip.csv)と[既知変位での再登場](../benchmarks/local_reentry.csv)は別の評価で、後者の正解数は現行1494、OpenCV CUDA 1493 / 1500。

## 4K FFT

3840×2160複素FP32往復、転送除外。2回予熱後に5方式の順番を変えて20回測定した中央値（ms）。列の最終段で3出力をまとめ、3入力を共有する。

|API|旧版|基数5のみ|転置変更のみ（既定）|両方|同時測定のOpenCV CUDA|既定とCUDAの最大絶対差|
|---|---:|---:|---:|---:|---:|---:|
|Vulkan|3.579|3.379|3.210|3.491|1.961|2.27e-6|
|DirectX 12|4.145|3.814|3.464|3.479|2.508|1.82e-6|

tripleTranspose は既定で有効、radixFive は任意。旧版より短かった回数は12/20と16/20。[時間](../benchmarks/fft_five.csv)と[誤差](../benchmarks/fft_triple_final.csv)を分けて記録した。fft_triple.csv と fft_triple_pairs.csv は両変更を併用した試作時の結果。

## 4K HDR 非同期処理

Meridian 144枚、60000/1001 fps、PQ、BT.2020 NCL limited、HEVC Main10 QP18、3バッファ。NVDECからNVENCの排出とファイル書き込みまでを測り、オープンは除外。予熱後4回の中央値。[測定値](../benchmarks/hdr_queue.csv)のp95はループ単位で、排出込みの平均とは異なる。

出力を待つ前に複数枚を投入し、同期までに次の入力を読み込む。queueEncode は214.91から236.43 fpsに改善し、旧版とHEVCがバイト一致。同期を含む6方式で sourceLinear と rec709 の出力をそれぞれ照合した。

色変換不要の encodeOnly では [使用例](../benchmarks/hdr_queue.d)の queueSourceP010 を選べる。PQ/HLG、10bit、LUTなしでRGB往復を省く。236.93 fps、コピーだけを OpenCV CUDA GpuMat.copyTo に置換すると237.76 fpsでHEVCは一致した。通常のRGB経由とは出力が異なり、復号後の両者間PSNRは約56.81 dB。原画に対する値ではない。p010_first.csv と p010_slots.csv は途中計測。

## CIEDE2000

```d
auto scorer = new CudaCubeEvaluator("build/kiri_accel.dll", true);
scope(exit) scorer.close();
auto cube = profiles.selectICC(src, dst, .05, .6, 129, RenderingIntent.relative,
    samples, CubeMetric.de00DisplayP3, true, scorer);
```

評価器を省略するとCPU。自動時は格子サイズ、サンプル数、許容値などの条件別に初回は転送込みで両方を測り、CPUの結果を返す。判定が一致し、しきい値に近すぎず、GPUが5%以上速い場合にGPUを選ぶ。32回ごとに再評価し、resetTimings で破棄できる。DLL不足時はCPUに戻る。

[5回の中央値](../benchmarks/de00_auto.csv)で平均/最大許容値0.05/0.6の65³はCPU 118.73、GPU 60.77、自動初回127.26、定常60.88 ms。0.2/2の適応17³は自動11.08 ms。棄却を含む全条件で採否、格子サイズ、LUT内容が一致した。平均色差のCPU/GPU差は最大2.72e-15。
OpenCV CUDAとの比較は[選択後のPQ→SDR変換](../benchmarks/de00_auto_apply.csv)のみ。3枚の中央値は融合四面体補間0.474 ms、CUDA remap等の三線形補間39.400 ms、最大RGB差0.000605以内。補間方式と処理構成が異なるため、選択処理の速度比には使えない。
