# 遮蔽後の点対応、FFTのバンク配置、HEVC直接出力、小規模ICC

比較元は a3087eb。環境と素材の準備は[前回](id-schedule.md)を参照。

## 同じ点に戻ったか

[TAP-Vid DAVIS](https://github.com/google-deepmind/tapnet/blob/main/tapnet/tapvid/README.md) の追跡点アノテーションを使用。出典は Doersch ほか、TAP-Vid（[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)）。正解座標を512×288の画素中心座標に換算し、座標と可視フラグから再出現イベントと誤差を集計した。画像、座標配列は収録しない。

[従来の評価](id-schedule.md)は初期ORB点を物体マスクで採点した。今回は初期フレームで可視の正解点だけを全方式に同じ順序で渡した。点集合が異なるため、以前の5 IDが正しかったかを個別に断定できない。フレーム0以降のラベルは採点専用。画素値はDAVISのGray8で、対象マスクや色選別は使わない。初期点は libby が5、bmx-trees が24。正規化された座標に幅・高さを掛けて0.5を引いた。TAP-Vid公式スコアとは異なる。

非可視から可視に変わった最初のフレームで、同じIDの位置が正解から4 px以内なら成功とした。未報告と4 px超を別々に数え、追跡器が遮蔽中も出力を続けた場合も評価した。非可視には画面外も含まれる。時刻ごとの同一IDの評価なので、成功回数は異なるID数とは異なる。

|素材・方式|4 px以内|4 px超|未報告|非可視中の報告|ms/枚|
|---|---:|---:|---:|---:|---:|
|libby OpenCV CUDA LK|0|9|13|34/79|2.302|
|libby Kiri CUDA LK|0|9|13|36/79|0.505|
|libby 旧パッチ|0|11|11|36/79|0.291|
|libby 縮小あり 0.60|3|2|17|3/79|0.580|
|libby 縮小あり 0.55|4|2|16|25/79|0.576|
|bmx-trees OpenCV CUDA LK|0|39|42|293/709|2.691|
|bmx-trees 旧パッチ|11|35|35|286/709|0.660|
|bmx-trees 初期テンプレート 0.72|13|17|51|78/709|1.206|
|bmx-trees 縮小あり 0.60|7|31|43|221/709|2.717|

[集計](../benchmarks/point_return.csv)と[各復帰誤差](../benchmarks/point_errors.csv)。-1は未報告。libby の0.60ではID 15が11・19枚目、16が11枚目で成功した。35〜42枚目には4 px以内の復帰なし。しきい値は同じ素材で比較した。素材横断の既定値は変更していない。

方式0・1はOpenCV CUDAとKiri CUDAの往復LK。どちらも専用の遮蔽復帰機能はない。2以降はDのCPU探索で、2が旧方式、3・4が初期パッチの正規化相関（0.72、0.55）。5〜7は近傍3点までの移動量の整合を加味する試作。8〜10は直近の高信頼パッチも使い、11〜13はさらに縮小候補も試す。後者2組のしきい値は順に0.55、0.60、0.65。時間は初期化・採点を除き、GPU転送を含む全編平均の予熱後3回中央値。少数点なのでGPU呼び出しの固定費に影響される。

```d
auto bank = new PatchMemory(firstGray, mask, seeds);
bank.contextCheck = true;
bank.adaptContext = true;
bank.compactContext = true;
bank.minCorrelation = 0.60;
bank.advance(frame, flow);
```

初期画像の31×31領域を11×11点で標本化する。縮小時は21×21領域を使い、相関から0.03を引く。更新は通常サイズで信頼度0.67超かつ初期パッチとの相関0.4超に制限する。初期テンプレートは常に保持する。

再現には [配布ZIP](https://storage.googleapis.com/dm-tapnet/tapvid_davis.zip) 内の 2,481,403,560 バイト版を使用。point_return.d はこの版の既知の位置から数値配列だけを読む。汎用のpickle読込処理は実行しない。graph.ps1 の追加引数は次の通り。

```powershell
./benchmarks/graph.ps1 -TapFile build/tapvid_davis/tapvid_davis.pkl -DavisFrames ../ArtifactVisionLab/.tools/DAVIS/JPEGImages/480p
```

## 4K FFT

初段の共有メモリ添字を i XOR ((i >> 4) AND 3) とし、次段の読み出しにも同じ置換を適用。PortableVision の scatterRows と scatterColumns を両方falseで従来配置。両方trueが既定。[転送を除く複素FP32往復20回中央値](../benchmarks/bank.csv)と[最大絶対差](../benchmarks/bank_error.csv)を測定した。

|API|従来 ms|両軸変更 ms|OpenCV CUDA ms|最大絶対差|
|---|---:|---:|---:|---:|
|Vulkan|3.301|3.060|1.985|2.45e-6|
|DirectX 12|3.336|3.272|1.947|2.25e-6|

従来より短かったのはそれぞれ12回、11回。行だけ、列だけの構成もCSVに収録した。小差を他GPUでも保証できない。

## 4K HDRのHEVC出力

Windowsで beginEncode の直後に directOutput(file) を指定すると出力先ハンドルを複製し、NVENCのロック中にワーカーが直接書く。空のバイナリファイルを使い、終了まで別のアクセスを行わない。queueEncode(true) ごとに待ち行列の上限に達する前に waitWritten() で最古の完了を回収し、最後に残りを全件回収して finishEncode() する。[使用例](../benchmarks/hdr_queue.d)。通常の writeEncode は引き続き使用可能。

Meridian PQ 144枚、60000/1001、Main10 P3 QP18、3バッファ。graph.ps1 に -InputPQ build/live.mp4 -PreviousNV build/nva30.dll を指定。オープンを除き、排出・書き込み込み。[4回](../benchmarks/deferred_sink0.csv)を[3組](../benchmarks/deferred_sink1.csv)実行した[計12回](../benchmarks/deferred_sink2.csv)の中央値は232.495 → 232.590 fps。通常経路と同一の11,591,223バイトでSHA-256一致。ネイティブ側の同量のパケット複製は省けたが、全体の速度差は計測のばらつきの範囲だった。直接出力は任意。P010直接転送は232.42 fps、コピーだけOpenCV CUDAに置換した場合は231.54 fpsで、両者の出力も一致。こちらは通常経路とは別の変換。

[2枚の投入を待つ試作](../benchmarks/queue_trial.csv)は不採用。パック完了を呼出側で待つ直接出力の試験は [1](../benchmarks/sink.csv)、[2](../benchmarks/sink1.csv)、[3](../benchmarks/sink2.csv) の中央値で231.83 fps、従来231.90 fps。

## 17³のLUT選択

ColorProfiles.batchFirst は既定で有効。CIEDE2000で実画像標本が65,536色以下の場合、基準色8,192点、実画像標本、最初の均一格子4,913点を1回のWindows ICM呼び出しで変換する。格子の判定順は同じ。適応格子が必要なら後から計算する。

[profiles.ps1 で順番を交代した12回中央値](../benchmarks/small_icc.csv)。sRGB→Display P3、自動選択。平均/最大許容値1/10で均一格子は4.322 → 2.984 ms、0.2/2で適応格子は7.271 → 6.096 ms。CPU全評価と採否、格子配列、座標表が一致し、色差の差は1e-6未満。[大きな候補も含む比較](../benchmarks/small_auto.csv)。同等のOpenCV CUDA格子選択は未計測。
