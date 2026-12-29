# 部分遮蔽、FFT入力融合、PQ変換、色差評価の初回費用

[前回の実行手順](local-hdr.md)を使用。旧DLLの比較対象は 9ee0efa。

## FFT

PortableVision.fuseFirstStage は既定で有効。共有メモリFFTで行方向の小変換長が4の倍数かつ pairedButterflies 有効時に、初段の4入力をレジスタに読み、初段の出力から共有メモリを使う。最初の同期を1回省く。

[3840×2160複素FP32往復の20回中央値](../benchmarks/fft_load.csv)。転送なし、順番を交代、単位ms。radixFive は丸め差と過去の速度変動を考慮して任意のまま。

|API|旧版|初段融合|初段融合＋基数5|OpenCV CUDA|初段融合の最大絶対差|
|---|---:|---:|---:|---:|---:|
|Vulkan|3.339|3.180|3.165|2.053|2.27e-6|
|DirectX 12|3.479|3.416|3.295|1.921|1.82e-6|

[誤差測定](../benchmarks/fft_load_error.csv)の無印が既定値。時間比較の基準は paired の previous_us を使う。誤差表の previous は転置変更も無効にした構成。

## GPU常駐の4K HDR

encodeOnly の queueEncode で10bit limited BT.2020 NCL PQの色変換なし、LUTなしに専用カーネルを自動適用。転送関数と変換係数を固定し、32×8スレッドで2×2画素ずつ処理する。

[単体](../benchmarks/pack_pq.csv)は Meridian の先頭24枚。各20回のCUDAイベント平均の中央値は 539.94 → 488.73 µs。全P010バイト一致。benchmarks/pack_pq.cu は nvbridge.cu と同じ nvcc オプションから -shared を外して実行ファイルにし、動画パスを渡す。

[動画全体](../benchmarks/pq_queue.csv)は144枚、QP18、排出とファイル書き込み込みの4回中央値。233.20 → 232.37 fps で全体の改善は確認できず、HEVCは一致。変換を省く別経路 queueSourceP010 は233.96 fps、同じNVDEC/NVENCでコピーのみOpenCV CUDAに置換すると234.66 fps。この2経路同士もHEVC一致。OpenCVによるPQ変換の速度ではない。

## CIEDE2000

自動選択の CudaCubeEvaluator で2048標本以上なら初回のCPU所要時間を先頭512標本から推定する。calibrationSamples=0 で従来の全件較正。標本で採用を決めず、GPU側は全件評価する。限界付近はCPUで再評価する。CPU早期棄却が効く場合には推定が過大になるので定期的な全件較正を残した。

[初回比較](../benchmarks/de00_cold.csv)はDLL初期化済みで毎回 resetTimings、順序交代6回の中央値。許容平均/最大が0.2/2では30.50 → 7.77 ms、0.05/0.6では98.00 → 48.72 ms、0.03/0.4の全棄却は307.16 → 293.08 ms。採否、格子、配列が一致。[定常時の比較](../benchmarks/de00_prefix.csv)の呼出回数には初回比較も含む。OpenCV CUDAの同等の自動選択は未比較。

## 自然な部分遮蔽での追跡

CudaAnchorFlow の partialInterval を指定すると、通常の全体照合の間にも、失った点だけを初期ORB記述子で探す。初期位置が6〜40 px離れた対応同士で移動量の差が3 px以内なら候補を戻す。localRestart を有効にするとLK中断時にも6点以上の支持で再開できる。いずれも既定は無効。

DAVIS の bmx-trees と libby を無加工の時系列で使用。フレーム0の正解領域内にある点が2枚以上消えて再度報告された時、正解マスク内なら対象上、外なら対象外とした。同じIDの複数回の復帰を含む。面積が局所的に小さくなった後の8枚（0始まりで18〜25、69〜76、libby は35〜42）も別に集計。これは遮蔽の近似区間で、点単位の可視性や座標の正解はない。全編の消失には追跡器自身の失敗も含まれる。

[部分再照合](../benchmarks/natural.csv)と[中断後の再開あり](../benchmarks/natural_lost.csv)の method 1 は従来、2 は OpenCV CUDA のORB・LKと共通のD判定、3〜8 は間隔。OpenCVは初期特徴点が異なる。測定は各動画の初期化と採点を除く平均。間隔は同じ動画で探索したため汎化性能は未検証。

|方式|全編の対象上 / 外|近似区間の対象上 / 外|bmx-trees / libby の ms毎フレーム|
|---|---:|---:|---:|
|従来|10 / 3|7 / 0|0.762 / 0.786|
|間隔5、再開なし|28 / 2|5 / 0|0.809 / 0.874|
|間隔3、再開あり|44 / 7|9 / 0|0.863 / 0.893|
|OpenCV CUDA|0 / 0|0 / 0|1.996 / 1.430|

近似区間の復帰はすべて bmx-trees。libby の当該区間は未解決。復帰報告がゼロの方式は復帰の適合率を計算できない。

graph.ps1 実行後、ArtifactVisionLab の既存DAVISデータを使う例。各 .multi は512×288の1バイト正解マスク（最近傍縮小、非ゼロが対象）と同サイズの予測マスクが交互に並ぶ。採点では予測側を読み飛ばす。

```powershell
$root='../ArtifactVisionLab/.tools'
foreach($n in 'bmx-trees','libby'){
    ffmpeg -loglevel error -y -i "$root/DAVIS/JPEGImages/480p/$n/%05d.jpg" -vf scale=512:288 -pix_fmt gray -f rawvideo "build/$n.gray"
}
./build/continuity.exe natural $root
```
