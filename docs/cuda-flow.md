# CUDAのORB追跡、帯域通過、動画の読み戻し、CIEDE2000

[比較環境と素材の準備](gpu-graph.md)と同じWindows、RTX 4070 Ti、OpenCV 4.13 CUDA。CUDA本体と拡張DLL、Vulkan・DX12のシェーダーを更新してから benchmarks/graph.ps1 と benchmarks/profiles.ps1 を実行する。CSVの時間は指定のない限り µs。各条件を一度暖機し7回の中央値を採用。GPU占有率が100%に達する時間帯があり、同じ実装でも大きく変動した。異なる実行をまたいだ高速化率の推定には使えない。

## CUDAでORB座標を渡す

```d
import kiriscope;
import kiriscope.compute : Context, Backend;

auto ctx = Context.open(Backend.cuda, "build/kiri_cuda.dll");
scope(exit) ctx.close();
auto gpu = new CudaVision("build/kiri_accel.dll");
scope(exit) gpu.close();
auto t = gpu.trackOrb(first, ctx);
if (t !is null) {
    scope(exit) t.close();
    auto output = new FlowResult[t.length];
    foreach (frame; following) {
        t.advance(frame.pixels);
        t.download(output);
    }
}
```

同じCUDAデバイスで使用。Gray8の先頭画像はROI可。次フレーム以降は同寸法の連続配列。上限4096点、初期点ゼロならnull。ORBのスロット0を使い、GPU上で倍精度座標をLKの単精度座標に詰め替える。初期画像はデバイス内コピー。500点・640×360では座標取得用の500×64 B、座標再送4000 B、画像再送230400 Bを省く。点数の取得とヘッダ、追跡結果の転送は残る。再検出や遮蔽後の再捕捉は含まない。

実写3素材の計9枚を右7・下4画素動かし、ORB検出から往復LK、結果取得までを計時。往復1.5画素以内かつ正解移動との差2画素以内を成功とした。KiriはCPU経由とGPU経由の全結果が一致。OpenCVは独自の検出点で初期・往復座標とステータスを取得するので負荷の内訳が違う。自然な動きの長期評価ではない。

## 常駐フィルタ

```d
gpu.stageSpectrum(samples, w, h);
gpu.residentFFT();
gpu.frequencyBand(.03f, .08f);
gpu.residentFFT(true);
gpu.readSpectrum(samples);
```

σはcycles/pixelで 1e−6 ≤ lower < upper ≤ 1。G(s)=exp(−r²/(2s²)) とすると帯域通過は (1−G(lower))G(upper)。CUDAは1パス、VulkanとDX12は2パス。代わりに `gpu.frequencySharpen(.08f)` で利得 2−G(σ) のシャープ化。後者の出力は入力範囲を超え得る。周期境界、FP32複素配列。順FFTから逆FFTまでを計時し、OpenCV側は事前生成マスクと mulSpectrums を使用。CSVのmodeは0低域、1高域、2シャープ化、3帯域、4比較用CUDA帯域2パス。単独で再計測するには `./build/graph.exe spectrum` を使う。

## 作業面の共有と読み戻し

```d
ctx.recycleIntermediates = true;
auto p = ctx.video(w, h, 4);
scope(exit) p.close();
p.upload(input).blur(1).temporalDownload(output, 64, cut);
```

CUDAでは縦ぼかしと履歴合成の後に同じストリームで読み戻し、最後に同期する。呼び出しから戻るまで作業面は占有する。他のバックエンドやぼかしのない場合は従来経路。1280×720 RGBA8を3系統、履歴25%、入出力込み。mode 0は専用、1は共有、2は共有とtemporalDownload。共有時は9面から7面、63.28から35.16 MiB。最終出力は全モード一致し、OpenCVと最大1階調、平均絶対差0.1253階調。

## CIEDE2000

```d
auto choice = profiles.selectICC(srcPath, dstPath, .05, .6, 129,
    RenderingIntent.relative, sampleRGB, CubeMetric.de00DisplayP3);
if (choice.accepted) bridge.setCube(choice.cube);
```

出力がsRGBなら de00SRGB。D65基準のLabで係数はすべて1。Lab値を直接渡す関数は deltaE2000Lab。[Sharmaらの補足テストデータ](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/)から無彩色、青、色相差180度付近を検査。任意のICCプロファイルから原色や白色点を推定する機能はない。

Meridian 4K PQからSDRに変換しWindows ICMのsRGB→Display P3を基準に評価。平均0.05、最大0.6では適応65³を選択（143.536 ms）。前回のΔE76で選んだ49³とは許容値の意味が違う。平均0.03、最大0.4では129³まで不合格。選択外の72、143フレームで97画素おきに測ると平均ΔE00は0.04805、0.04817、最大はともに0.52495。全画素での保証はない。

[選択](../benchmarks/de00.csv)・[検証](../benchmarks/de00_check.csv)・[GPU](../benchmarks/de00_cuda.csv)・[再計測](../benchmarks/de00_repeat.csv)。選択後のPQ→SDR→ICCの3フレーム中央値はKiri CUDA 2.460 / 2.463 ms、OpenCV CUDA 193.534 / 324.425 ms。前者は融合した四面体補間、後者はremap等で構成した三線形補間。両出力の最大RGB絶対差は0.000605以下。CPUでの格子選択と転送・エンコードは除く。OpenCV自体のCIEDE2000処理の計測ではない。

## 計測結果

各欄はms。Aは帯域のみCUDA 2パスの初期版、BとCは1パス実装後の2回、Dは周波数だけを再実行。Bは特に変動が大きい。ORBでは9組の中央値を表示する。

|処理|A|B|C|D|
|---|---:|---:|---:|---:|
|ORB CUDA 座標CPU経由|2.577|2.559|2.496|—|
|ORB CUDA 直接|2.618|2.584|2.131|—|
|ORB OpenCV CUDA|8.451|188.743|10.636|—|
|動画 CUDA 専用|2.423|8.997|2.305|—|
|動画 CUDA 共有|5.005|14.692|2.492|—|
|動画 CUDA 共有＋同期待ち削減|2.046|10.334|2.365|—|
|動画 OpenCV CUDA|2.918|34.444|2.816|—|
|4K シャープ化 CUDA|3.310|26.236|22.940|9.113|
|同 OpenCV CUDA|3.567|24.757|24.652|10.911|
|4K 帯域 CUDA 2パス|4.026|—|—|9.640|
|同 CUDA 1パス|—|14.505|26.898|8.595|
|同 OpenCV CUDA|3.564|10.122|26.277|9.872|

追跡成功はKiri 4348/4500、OpenCV 4355～4358/4500。直接受け渡しがCPU経由を上回ったのはC。共有時の同期待ち削減は3回とも共有のみより短時間だった。4KのOpenCVとの差はCUDAのシャープ化で最大5.97×10⁻⁷、1パス帯域で4.48×10⁻⁸以下（複素数の成分ごと）。処理時間の順位は安定していない。

|実行|周波数|ORB|動画|
|---|---|---|---|
|A|[CSV](../benchmarks/frequency_twopass.csv)|[CSV](../benchmarks/orb_flow_twopass.csv)|[CSV](../benchmarks/reuse_twopass.csv)|
|B|[CSV](../benchmarks/frequency_band.csv)|[CSV](../benchmarks/orb_flow_band.csv)|[CSV](../benchmarks/reuse_band.csv)|
|C|[CSV](../benchmarks/frequency_band_repeat.csv)|[CSV](../benchmarks/orb_flow_band_repeat.csv)|[CSV](../benchmarks/reuse_band_repeat.csv)|
|D|[CSV](../benchmarks/frequency_compare.csv)|—|—|
