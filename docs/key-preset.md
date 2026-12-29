# 参照フレーム、FFT最終段、NVENCと格子選択の比較

[前回の準備と指標](partial-pq.md)を使用。旧版は c6f63ad。

## DAVISの自然遮蔽

フレーム0を起点にした libby の対象上の点は9枚目（0始まり）を最後に失われていた。そこで CudaAnchorFlow.reanchor(tracker, ctx, accelerator, frame) で新しい特徴点群を作り、origins に合わせて出力配列を確保し直す。成功時は旧セッションを閉じる。点番号は新しい参照内でのみ有効で、最初のIDを引き継がない。初期点数の上限と全体照合間隔は省略時500と30。partialInterval と localRestart、verifySupport の設定を引き継ぐ。

[参照を変えた実験](../benchmarks/libby_keys.csv)は ./build/continuity.exe keys ../ArtifactVisionLab/.tools で再現できる。事前に natural と同じ画像とマスクを用意する。条件9は partialInterval=3、localRestart=true、verifySupport(true)。10は同じ設定で間隔4。3と4はそれぞれ支持点の検査なし。初期化、参照更新、採点を除いた各フレームの平均時間。

|26を参照した方式|35〜42で対象上に復帰|対象外に復帰|ms/枚|
|---|---:|---:|---:|
|従来の全体照合とLK（1）|0|0|0.334|
|間隔3（3）|2|0|0.599|
|間隔3、支持点検査（9）|2|0|0.592|
|OpenCV CUDA（2）|0|0|0.948|

参照20、24、28、30、32では条件9で区間内の復帰なし。条件10は20と28で計3回の対象外復帰あり。2点の復帰だけから頑健なID復元を結論できない。遮蔽区間は面積変化からの近似で、2枚以上見失った後の初回報告を正解マスク内外で数えた。点座標の真値はない。OpenCVは初期特徴点が異なる。

支持点が生きている場合、照合位置とLK位置が3 px超離れた支持を除外する。[中断後の再開あり](../benchmarks/support_lost.csv)で bmx-trees 全編の条件3→9は対象上39→39、外7→6。ただし対象外の全点フレームは251→260に増えた。libby は起点0のままでは35〜42に復帰なし。[再開なし](../benchmarks/support.csv)も収録した。

## FFT

最終基数5の出力を共有メモリに戻す処理と直後の同期を省く。3840×2160では基数5の出力対の演算共有も既定で使用。旧設定の再現は optimizeUHD=false、directFinalFive=false、radixFive=false。転送を除く複素FP32往復で順番を交代し、予熱後20回の中央値を比較。

|方式|従来 ms|直接書き込み＋基数5 ms|OpenCV CUDA ms|最大絶対差|
|---|---:|---:|---:|---:|
|Vulkan|3.468|3.306|2.379|2.56e-6|
|DirectX 12|3.807|3.449|2.029|2.25e-6|

[再測定](../benchmarks/direct_five.csv)の direct_five_us と[誤差](../benchmarks/direct_five_error.csv)の _both が新設定。[初回](../benchmarks/direct_five_first.csv)ではVulkanが3.980→4.025 msで小幅に悪化し、速度向上は毎回一定ではない。[先頭段との組み合わせ](../benchmarks/direct_five_trial.csv)も別途測定。

## 4K HDR

NvBridge.beginEncode(60000,1001,18,3,true) で高速なHEVC P1を選ぶ。既定はP3。graph.ps1 に -InputPQ build/live.mp4 -PreviousNV build/nvc6.dll -FastPreset を渡した。Meridian 144枚、Main10 QP18、ファイル出力と排出を含む4回中央値。開始時の動画オープンは除外。

|設定|fps|next ms/枚|回収と書き込み ms/枚|出力バイト|PSNR dB|
|---|---:|---:|---:|---:|---:|
|P3|234.81|0.354|2.874|11591223|54.218|
|P1|383.85|0.431|1.111|12638542|54.033|
|P1 P010コピー|361.29|0.606|1.568|12641031|54.033|
|P1 OpenCV CUDAコピー|363.08|0.584|1.575|12641031|54.033|

[時間とサイズ](../benchmarks/preset_fast.csv)。回収時間はエンコード完了待ちを含み、エンコーダ単独時間ではない。PSNRはFFmpegで入力と再復号結果の両方に settb=1/60000,setpts=N*1001 を適用し、10bit YUVで144枚を比較した平均。知覚品質や線形光での比較は未実施。末尾2方式はコピーだけを変更しHEVCバイト一致。NVDEC/NVENCは共通。[投入と回収を別ワーカーにする試作](../benchmarks/dual_workers.csv)は旧版より遅く不採用。

## CIEDE2000

ColorProfiles.sparseScreen を既定で有効にした。早期棄却あり、格子辺81以上、実画像標本65,536色以下で、8,192検査色と実画像標本の四面体補間に使う頂点だけを先にICC変換する。重複を含む全座標を先に集めてから書き戻す。適応格子の部分評価は再マップの丸めをそろえるためCPUを使う。通過時は格子全体を再生成して通常検査する。格子配列自体は確保し、一時領域も増える。

[比較](../benchmarks/reject.csv)は profiles.ps1 で再現可能。sRGB→Display P3、平均0.03・最大0.4、辺129まで全棄却。CPU/GPU自動選択で順番を交代した6回中央値は295.60→153.11 ms。最終平均0.04194982、最大0.52495450。全件CPU版とも採否と誤差が一致。[他のしきい値](../benchmarks/screen.csv)でも格子と配列を照合した。OpenCV CUDAで同じICC格子選択は未計測。
