# 初期点の再探索、4K FFTの段構成、HEVC出力、ICC試験色の共有

[前回の環境と手順](key-preset.md)に従う。比較元は497e64f。単体時間と全経路の時間を区別した。

## 初期点の探索

フレーム0だけ対象のマスクを渡す。この実験ではDAVIS正解マスクを初回の選択に使い、以降のマスクは採点だけに使用した。追跡中に参照を切り替えない。PatchMemory は対象の初期点に対応する出力スロットだけを書き換える。元のLK内部状態は変更しない。各点は初期7×7輝度パッチを保持し、最後に見つけた位置を中心に±40 pxを2 px刻みで検索してから1 px刻みで詰める。RGBを指定した場合は各成分上位4ビットの色分布を対象内外で比較し、候補の周囲9サンプル中7以上が対象らしいことを要求する。採用済みの同一画素は重複利用しない。

```d
auto bank = new PatchMemory(firstGray, firstMask, tracker.origins, firstRGB);
tracker.advance(nextGray, flow);
bank.advance(nextGray, flow, 20, nextRGB);
```

RGBはパディングなしRGB8。利得や見た目が大きく変化した場合や背景が同色のときに誤る。20は距離のペナルティを含む平均輝度差の上限で、下記2素材で調べた例。未使用素材に対する推奨値ではない。

[実測](../benchmarks/id_memory.csv)は libby の35〜42枚目（0起点）で、2枚以上未報告だった初期IDの復帰を採点。対象内に戻った異なるID数、対象外への復帰回数、対象内復帰のうち次のフレームも対象内だった回数を数えた。末列は全編の平均で初期化、画像読み込み、採点を除く。

|方式|対象内ID|対象外復帰|翌フレームも対象内|ms/枚|
|---|---:|---:|---:|---:|
|従来のKiri（9）|0|0|0|0.832|
|Kiri＋初期点メモリ（20）|5|0|2|1.828|
|OpenCV CUDA（2）|0|0|0|1.249|
|OpenCV CUDA＋同じD処理（120）|6|0|2|2.451|

OpenCVはORBとLK等を置換し、初期対象点は121点、Kiriは117点。対象内判定は物体への帰属を調べる代替指標。対応する物理点の一致や完全遮蔽を示すものではない。上限22では8 IDに増えた一方、全編で対象外への復帰が2回あった。bmx-trees では20で区間内10 ID・対象外8回、従来の8 ID・対象外0回より誤復帰が増えるため自動適用しない。[輝度のみ](../benchmarks/gray_memory.csv)と[色判定を緩めた試作](../benchmarks/color_trial.csv)も記録した。

[従来のグレー画像とマスク](partial-pq.md)に加えて次を実行する。

```powershell
foreach($n in 'bmx-trees','libby'){
    ffmpeg -loglevel error -y -i "$root/DAVIS/JPEGImages/480p/$n/%05d.jpg" -vf scale=512:288 -pix_fmt rgb24 -f rawvideo "build/$n.rgb"
}
./build/continuity.exe memory $root
```

## 4K FFT

3840×2160の行を960点、転置後の列を720点に分け、基数をそれぞれ4・4・4・3・5と4・4・3・3・5に固定。PortableVision.fixedRows と fixedColumns を共にfalseにすると従来の動的計算。graph.exe paired で[複素FP32往復20回の中央値](../benchmarks/schedule.csv)を測定し、graph.exe fft で[誤差](../benchmarks/schedule_error.csv)を確認した。転送は含まない。

|API|従来 ms|両軸固定 ms|OpenCV CUDA ms|最大絶対差|
|---|---:|---:|---:|---:|
|Vulkan|3.153|2.982|1.971|2.45e-6|
|DirectX 12|3.071|3.047|1.922|2.25e-6|

[共通関数化前](../benchmarks/schedule_trial.csv)ではVulkanが遅くなった。特にDirectX 12の差は小さく、他のGPUで同じ効果を期待できるかは未確認。

## 4K HDR

従来の file.rawWrite(bridge.collectEncode()) を bridge.writeEncode(file) にすると、NVENCから取得したパケットをDの配列へ複製せず、ネイティブ側の領域が有効な間に書き込む。保存用配列を受け取る従来APIも維持。

Meridian、144枚、P3 Main10 QP18、3バッファ、60000/1001 fps。graph.ps1 に -InputPQ build/live.mp4 -PreviousNV build/nv497.dll を指定。動画オープンを除き排出・書き込みまでを含む。[4回](../benchmarks/borrowed.csv)ずつ[3組](../benchmarks/borrowed1.csv)の[合計12回](../benchmarks/borrowed2.csv)の中央値は222.20 → 227.25 fps。初回4回は227.67 → 227.29 fpsでばらつきがある。11,591,223バイトの出力はSHA-256が一致し、同量のD側複製を省いた。P010直接経路226.84 fpsとコピーだけOpenCV CUDAに置換した225.56 fpsも相互にバイト一致。P010経路と通常のRGB経由では結果が異なる。

[完了イベントを使う試作](../benchmarks/event_trial.csv)は改善せず、[60枚目で分割する並列試作](../benchmarks/gop_trial.csv)は先頭からの重複デコードを含み、通常経路で11,593,354バイトに変化した。後者のmode 0/1は通常、2/3はP010、4/5はOpenCVコピーで奇数が分割。両試作とも不採用。

## CIEDE2000

ColorProfiles.reuseProbes は既定で有効。1回の選択内で軸応答を共有し、大きな格子の棄却判定では同じ頂点を1回だけ色変換する。129³の既訪問表は約2.05 MiB。プロファイルや動画が変わる次の呼び出しには持ち越さない。

[profiles.ps1 で順番を交代した6回中央値](../benchmarks/probe_reuse.csv)。sRGBからDisplay P3、CPU/GPU自動選択で、平均/最大の許容値0.2/2（17³）は10.05 → 10.39 ms、0.05/0.6（65³）は66.34 → 63.20 ms、0.03/0.4（全棄却）は150.46 → 103.88 ms。採否、採用した配列と座標表は一致し、[CPU全評価に対する平均色差の差](../benchmarks/probe_auto.csv)は2.72e-15以下。OpenCV CUDAによる同じ格子選択は未比較。
