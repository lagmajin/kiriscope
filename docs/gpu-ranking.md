# ORB候補選別、列FFT、動画バッファとICCの比較

Windows、RTX 4070 Ti、OpenCV CUDA 4.13、CUDA 13.2。[前回の比較条件と環境](gpu-overlap.md)を引き継ぎ、D、DLL、シェーダーを同時に更新する。計測は個別の処理ごとに行った。

## ORB候補選別

PortableVision.parallelSelection は既定で有効。従来は256スレッドがそれぞれ担当区間の全画素を順に走査していた。改良版は区間ごとに1グループを割り当て、256画素を並列に読む。スコア別の区間先頭順位に、同一ブロック内で先行する同点数を加える。ブロックを処理した後で共有ヒストグラムを更新するので、アトミック演算の到着順に依存しない。高密度の同点群では先行数の計算が負担になる。false で従来経路に切り替えられる。

640×360、各500点、4階層、2画像の入力・検出・相互照合・点と結果の読み戻し込み。既知移動9組で各7回、試行ごとに組の中央値を計算し、3試行の中央値を採用。正解は右7・下4画素、許容半径2画素。自然動画の組は正解率に含めない。

| 実装 | 従来の選別 ms | 改良後 ms | 正答数 / 採用数 |
|---|---:|---:|---:|
| Vulkan | 3.188 | 2.168 | 3679 / 3720 |
| DirectX 12 | 4.142 | 3.308 | 3679 / 3720 |
| Kiri CUDA | — | 1.308 | 3678 / 3720 |
| OpenCV CUDA | — | 1.670 | 3395 / 3491、3406 / 3506、3389 / 3487 |

表は[最終シェーダーでの再計測](../benchmarks/final_device_orb.csv)。[初回](../benchmarks/selection_device_orb.csv)はVulkan 4.570→3.520 ms、DirectX 12 5.549→4.476 ms、OpenCV CUDA 7.508 msと変動が大きい。試行をまたいでバックエンドの優劣を断定できない。小さな画像の変換も[初回](../benchmarks/selection_device.csv)と[再計測](../benchmarks/final_device.csv)を保存した。

単体試験で上限17、500、4096点の順位と記述子を従来経路と完全一致で照合した。DのCPU実装と比較すると、以前と同じく500点中1点で記述子が異なる。

## 4K FFTの列アクセス

PortableVision.transposeColumns は既定で有効。幅256以上、高さ1025〜4096、軸長の素因数が2・3・5・7に限られ、共有メモリが有効な列変換で使用。16×16のタイルを共有メモリに17要素間隔で置いて転置する。部分FFTを横向きに計算し、最終段の結合で逆転置も行う。単独の逆転置と比べて4K複素FP32の論理読み書きを約133 MB省く。転置なしに比べると往路1パスは増える。

[3840×2160のFP32計測](../benchmarks/fused_transpose.csv)。入出力転送を含む順変換。5回の中央値を3試行。RMSEは実部・虚部を別成分としてOpenCV CUDAと比較した。

| 実装 | 通常の列処理 ms | 転置と結合 ms | 順変換RMSE | 往復最大絶対差 |
|---|---:|---:|---:|---:|
| Vulkan | 23.790 | 22.913 | 0.0013465 | 2.03e-6 |
| DirectX 12 | 25.956 | 22.915 | 0.00047684 | 1.54e-6 |
| OpenCV CUDA | 13.431 | — | 基準 | 未測定 |

通常版と転置版で上記誤差指標は同じ。[逆転置を独立パスにした試作](../benchmarks/transpose.csv)も記録した。試行間の変動があり、融合だけによる時間差の断定は避ける。257×1080の端数タイルでも往復を検証した。

## NVDECとNVENCの間の多重バッファ

NvBridge.beginEncode の第4引数に1〜3を指定する。既定は1。CUDAで確保してNVENCに登録したP010入力と圧縮結果をスロットごとに保持する。4Kでは1枚あたり約24.9 MBにピッチの余白が加わる。ワーカーはセッション単位で再利用し、順序維持のため1セッションのNVENC処理は直列。次のデコードや色変換と並行できる。共有テクスチャからのパック完了は毎回待つ。

```d
// 最初の bridge.next(frame) が成功した後
enum buffers=3;
bridge.beginEncode(60000,1001,18,buffers);
int queued;
do {
    if(queued==buffers){
        file.rawWrite(bridge.collectEncode());
        --queued;
    }
    bridge.queueEncode();
    ++queued;
} while(bridge.next(frame));
foreach(i;0..queued)file.rawWrite(bridge.collectEncode());
bridge.finishEncode();
```

[実写4K 144枚×3試行](../benchmarks/ring.csv)。デコーダーを開いた後からエンコーダー初期化とファイル書き込み、最終パケットの回収まで。単位はfps。

| 出力 | 同期 | 非同期1枚 | 2枚 | 3枚 |
|---|---:|---:|---:|---:|
| BT.2020 PQ | 130.310 | 150.953 | 147.629 | 151.830 |
| BT.709 | 131.178 | 149.303 | 154.949 | 151.229 |

4方式で最終試行の出力SHA-256がモードごとに一致した。バッファの増加に伴う一貫した高速化は見られない。NVENC全体の比較対象はKiriの同期処理。

[144枚の区間を30回反復した4320枚の単発試験](../benchmarks/ring_loop.csv)では、非同期1枚→3枚でHDRが185.133→209.132 fps、709が188.356→227.121 fps。出力のSHA-256もモードごとに一致した。実際の処理時間は約19〜23秒。p95はループ各回の所要時間で、キューに入れてから出力を回収するまでの遅延とは異なる。

## ICCの格子精度

ColorCube.identity(129) で129³の格子を作り、ColorProfiles.icc でRGBプロファイル変換を適用し、NvBridge.setCube に渡す。既定の格子サイズは33。129³はRGB FP32で約24.6 MiB、65³は約3.14 MiB。生成とアップロードは初期化時に1回行えばよい。

[Windows ICMとの比較](../benchmarks/icc.csv)。WindowsのsRGBからBlender 5.0付属のsrgb_p3d65_display.iccに変換。4K実写の0、72、143番目で97画素ごとに採取したRGBを同じプロファイルでCPU直接変換し、CUDA四面体補間と比較した。3枚の平均絶対差の平均は65³で0.0003305、129³で0.0001198。最大差は0.004892から0.002431へ減少。RGB符号値の差で、知覚色差ではない。

[OpenCV CUDAとの比較](../benchmarks/icc_cuda.csv)。同一の129³格子を用い、NVDECマッピングからPQの線形化、トーンマッピング、sRGB符号化、ICC格子適用までを計測。各画像7回の中央値を3枚で集計し、Kiri 0.554 ms、OpenCV CUDA 54.823 ms。全画素のRGB最大絶対差0.000383以下。OpenCV側は青の隣接2面をremapし、その間を線形補間する三線形方式。Kiriは単一カーネルで四面体補間する。参照側には多数の演算と一時配列を含み、ICCのみの速度差や専用カーネル間の差ではない。格子構築・デコード・読み戻しを除く。

## 再現

[入力の準備](pipeline.md)の後に benchmarks/device.ps1 と benchmarks/profiles.ps1 を実行する。後者は実写PQ入力とDisplay P3プロファイルを指定する。[起動例](gpu-overlap.md#再現)。動画の単独実行は build/stream.exe build/live.mp4 60000 1001 3 triple。末尾を省略すると同期、async、double、triple が順に非同期1〜3枚を指定する。
