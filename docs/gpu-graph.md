# 常駐FFTフィルタ、ORBからLKへの受け渡し、動画の一時領域とICCの選択

Windows、RTX 4070 Ti、OpenCV 4.13 CUDA。単位は ms。ウォームアップ後7回の中央値を、初回と再実行の順に並べた。実行間の変動が大きく、固定の高速化倍率には使えない。

|処理|Kiri CUDA|Kiri Vulkan|Kiri DX12|OpenCV CUDA|
|---|---:|---:|---:|---:|
|4K 低域|3.158 / 2.140|5.199 / 4.571|7.357 / 5.532|3.906 / 3.004|
|4K 高域|3.185 / 2.105|5.306 / 4.738|7.567 / 5.910|3.569 / 2.462|
|ORB + 往復LK|未対応|3.811 / 2.266|3.976 / 2.516|9.815 / 2.672|
|同じKiriで座標をCPU経由|—|3.778 / 2.436|3.801 / 7.542|—|
|動画3系統、専用領域|2.463 / 2.767|3.740 / 12.944|4.941 / 3.410|2.765 / 9.768|
|同じ動画、一時領域を共有|2.541 / 2.833|4.011 / 13.139|4.990 / 4.384|—|

## 周波数領域

```d
g.stageSpectrum(samples,w,h);
g.residentFFT();
g.frequencyFilter(.08f,false);
g.residentFFT(true);
g.readSpectrum(samples);
```

実部・虚部を交互に並べたFP32、原点は左上。各軸の周波数を折り返し、半径 r に対して exp(−r²/(2σ²)) を掛ける。第2引数を true にするとその補数。σ は 1e−6～1 cycles/pixel。境界は周期的なので端の回り込みを避けたい場合は事前に余白を取る。

乱数実画像、虚部ゼロ。順変換、フィルタ、逆変換を計時し、転送とプラン準備を除外。OpenCVは事前計算したマスクと mulSpectrums、KiriはGPUで係数を算出。3840×2160でOpenCVとの差は実部・虚部の最大絶対値でCUDA 2.39e−7以下、全方式で1.73e−6以下。[初回](../benchmarks/frequency.csv)・[再実行](../benchmarks/frequency_repeat.csv)

## ORBを追跡の初期点に使う

```d
auto track = g.trackOrb(first);
if (track !is null) {
    scope(exit) track.close();
    track.advance(next.pixels);
    auto result = new FlowResult[track.length];
    track.download(result);
}
```

PortableVisionで点数だけを読み、座標と初期画像をGPU上でLKへ渡す。点がなければnull。同サイズの連続したGray8を順次渡す。サイズ変更前に閉じる。記述子を使う再検出は含まない。

bear、backpack、paragliding-launchの各3枚（CSVの0～2は元の4、12、20）を640×360で右7、下4画素ずらした。各500点、窓11×11、4段、30反復、往復誤差1.5画素以内、正解は移動誤差2画素以内。9組の中央値。Kiriは初回・再実行とも4348/4500、OpenCVは4353、4357/4500。各実装が点を選ぶため同じ座標での比較ではない。Kiri内ではCPU経由と全結果が一致し、速度の優劣は実行ごとに逆転した。OpenCVは判定用の初期点・往復点の取得を含み、Kiriは点数と結果の取得を含む。自然遮蔽や長期追跡は未評価。[初回](../benchmarks/orb_flow.csv)・[再実行](../benchmarks/orb_flow_repeat.csv)

## 処理グラフ

生成前に `ctx.recycleIntermediates = true;` を指定する。グレースケールの遅延評価では入力と分岐を保持し、単一の後続処理が読み終えた中間面をプールへ返す。過去のハンドルを読むと再計算が生じる。動画はフレームと履歴を個別に保持し、ぼかしの作業面を共有する。終了時に各パイプラインの `close()`、未使用領域の解放に `ctx.trim()` を使う。独立したコーデックやFFTの内部領域は対象外。

1280×720 RGBA8を3系統順に転送し、7×7の端複製ガウスぼかし（σ=1）、履歴約25%の合成、読み戻しまで。履歴初期化を除外。Kiriの予約量は9面66,355,200 Bから7面36,864,000 Bへ44.4%減。ドライバや転送用領域は含まない。最終出力は共有前後で一致し、OpenCVとの差は最大1階調、平均絶対差0.1253。両計測で共有に時間がかかったので既定は無効。[初回](../benchmarks/reuse.csv)・[再実行](../benchmarks/reuse_repeat.csv)

## 知覚色差を使ったICC選択

```d
auto choice = profiles.selectICC(srcPath,dstPath,.05,.6,129,
    RenderingIntent.relative,sampleRGB,CubeMetric.labDisplayP3);
if (choice.accepted) useCube(choice.cube);
```

出力がsRGBなら labSRGB、Display P3なら labDisplayP3。sRGB伝達関数と各原色からD65基準のLabへ変換し、ΔE76の平均・最大の両方を検査する。任意のICCの色特性を自動判定する機能はない。既定はRGB誤差。均等・適応格子を容量順に試し、上限まで不合格なら採用しない。

4K PQのMeridianをSDR化しWindows ICMのsRGB→Display P3を基準に評価。合成8192点と先頭フレーム211画素おきで選択。平均/最大を0.2/2にすると適応17³、0.05/0.6で適応49³（選択56.345 ms）、0.03/0.4では129³まで不合格。49³を97画素おきに再検査し、選択外の72、143フレームで平均0.04803、0.04794、最大0.43804、0.43162。全色での保証はない。

同じ49³を使ったPQ→SDR→ICCのGPU処理は3フレームの中央値でKiri CUDA 0.782 ms、OpenCV CUDA 56.445 ms。選択・入出力転送・エンコードを除外。Kiriは四面体補間を融合、比較側はremapなどで三線形補間を構成したため実装と補間法が異なる。相互の最大RGB絶対差は0.000605以下。OpenCVのICC選択自体の速度ではない。[選択](../benchmarks/perceptual.csv)・[検査](../benchmarks/perceptual_check.csv)・[GPU](../benchmarks/perceptual_cuda.csv)

## 再現

[前回の準備](gpu-residency.md)に従って各バックエンドをビルドし、x64 MSVC、CUDA、LDCの環境で実行する。graph.ps1 はOpenCV contribのcudaoptflowからSparsePyrLKを追加ビルドする。再実行時に限り -ReusePyrLK でそのオブジェクトを再利用できる。

```powershell
./benchmarks/device.ps1 -Clips $Clips
./benchmarks/graph.ps1
./benchmarks/profiles.ps1 -InputPQ $InputPQ -DisplayP3 $DisplayP3
```
