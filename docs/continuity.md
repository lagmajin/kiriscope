# 遮蔽後の追跡とGPU処理の継続

Windows、RTX 4070 Ti、OpenCV 4.13 CUDA。時間はms。システム負荷の影響があるため、固定の速度比を示すものではない。

## CUDAでの連続追跡

```d
import kiriscope;
import kiriscope.anchorflow : CudaAnchorFlow;
import kiriscope.compute : Context, Backend;

auto ctx = Context.open(Backend.cuda, "build/kiri_cuda.dll");
scope(exit) ctx.close();
auto tracker = new CudaAnchorFlow(ctx, "build/kiri_accel.dll", first, 500, 30);
scope(exit) tracker.close();
auto flow = new FlowResult[tracker.origins.length];
foreach (frame; frames) {
    tracker.advance(frame, flow);
    foreach (id, point; flow)
        if (point.found) draw(id, point.position);
}
```

対象は平行移動が支配的な1領域。開始時に8点以上のORB特徴点が必要。後続は同寸法の連続Gray8画像。添字を初回のIDとして扱い、foundが偽の座標は使わない。初回記述子から再設定した点の往復誤差は未測定なのでNaN。CUDA上の検出、相互照合、往復LKに加え、ホストで点群を検査する。

- 往復誤差1.5画素以内の点から移動量の中央値を求め、半径3画素に候補の半数以上かつ初期点数の1割以上（最低8点）が集まると採用する。
- 不成立なら初回とのORB相互最近傍（Hamming距離48以下）を同じ幾何条件で検査する。両方失敗したらピラミッドの参照先を戻し、最後に採用した座標を再設定する。遮蔽画像への追跡を続けず、直前の画像から再試行できる。
- 既定は30フレームごと、半数を失った後は10フレームごと、復帰直後にも初回記述子で確認する。現状より支持点の少ない候補に置き換えない。独立した複数物体、回転、強い視差では画面全体でなく対象の領域を切り出しても限界がある。

比較はbear、backpack、paragliding-launchの640×360、各500点。通常のLKは初回だけORBを使う。OpenCV側はCUDA ORB・往復SparsePyrLK・相互BFMatcherと共通のD言語の判定を使い、点の更新にCPU経由の転送を含む。各実装で初期点が違う。時間は初期化、入力の生成、採点を除いた継続処理で、画像のアップロード、点の取得、復帰判定を含む。

### 平行移動の正解が分かる試験

[3素材×300フレーム](../benchmarks/continuity.csv)。実写の静止画を整数画素で往復させ、100フレームごとに20フレームずつ別素材で全画面を覆った。画面内かつ遮蔽外の全点に対する2画素以内の正解率を算出。未検出は不正解。復帰直後は9回×500点を分母とする。時間は各素材の1フレーム平均の中央値。

|処理|ms/フレーム|正解率|遮蔽中の誤採用 / 90000|復帰直後の正解 / 4500|
|---|---:|---:|---:|---:|
|Kiri LKのみ|0.561|22.49%|81698|1|
|Kiri 再捕捉あり|0.941|87.00%|0|3770|
|OpenCV CUDA＋共通判定|3.882|91.65%|0|3967|

[初回画像だけを基準にした試行](../benchmarks/continuity_initial.csv)と比べ、Kiriの復帰直後の正解は3702から3770に増えた。OpenCVより取りこぼしが多い。遮蔽素材が初期画像に酷似する場合は未検証。

### 実写動画を往復させた試験

[実写3素材](../benchmarks/roundtrip.csv)の全フレームを順方向と逆方向にたどる。折り返し付近の20フレームを別素材で置換。中間フレームの正解は不明なので、最初と同じ画像に戻った時点だけを2画素以内で採点した。遮蔽は人工的に追加したもので、自然遮蔽の正解付きデータではない。

|処理|最終正解 / 1500|最終誤採用|最終欠落|遮蔽明け最初の報告点数（素材順）|
|---|---:|---:|---:|---|
|Kiri LKのみ|148|1267|85|7 / 5 / 1|
|Kiri 再捕捉あり|598|17|885|92 / 53 / 0|
|OpenCV CUDA＋共通判定|550|6|944|88 / 75 / 0|

[直前画像を保持しない試行](../benchmarks/roundtrip_initial.csv)でKiriの最終正解は535、遮蔽直後の報告は全素材ゼロ。変更後もparagliding-launchでは即時復帰できなかった。実写計測中に処理時間が大幅に変動したため、速度の比較には上の制御試験を使った。

## 帯域通過

`g.frequencyBand(.03f, .08f)` の使い方は[前回](cuda-flow.md)と同じ。Vulkan・DX12の寸法上限16384を利用し、幅と高さの上位16ビットずつに片方の係数を格納。2個のFP32係数を保ち、1回のシェーダーで利得を掛ける。4K複素FP32のフィルタ部分で論理読み書きを126.56 MiB削減する。

|3840×2160|2パス|1パス|OpenCVとの差の最大絶対値（1パス）|
|---|---:|---:|---:|
|CUDA|3.537|3.008|4.48×10⁻⁸|
|Vulkan|5.877|5.499|4.48×10⁻⁷|
|DX12|10.997|7.355|2.69×10⁻⁷|
|OpenCV CUDA|—|3.591|基準|

[生データ](../benchmarks/band_portable.csv)のmode 3と4。順FFTと逆FFTを含む7回の中央値。転送を除外し、OpenCVは事前生成した係数を使用。実部・虚部の差を比較。積の丸め方が変わるためビット一致は要求しない。

## 動画の非同期処理

```d
auto q = new CudaVideoQueue("build/kiri_cuda.dll", width, height, 4, 1.0);
scope(exit) q.close();
foreach (i, frame; inputs) {
    q.submit(frame, 64, i == 0);
    if (q.pending == 2) q.receive(outputs[i-1]);
}
if (q.pending) q.receive(outputs[$-1]);
```

RGB8またはRGBA8でガウスぼかしと履歴合成を行う。第2引数の履歴重みは256分率。カット時は第3引数をtrueにする。最大2枚、投入順に回収し、`receive(dst,false)` は未完了ならfalse。submitはページ固定領域へコピーするので入力をすぐ再利用できる。closeは処理完了を待ち未回収の結果を破棄する。

入力・演算・出力を3ストリームに分け、イベントで依存関係を結ぶ。履歴と作業面は共用し、演算を順番に実行する。追加費用はフレーム1面のGPUメモリと入出力各2面のページ固定ホストメモリ。個々のフレームの遅延と連続処理のスループットは異なる。対象はホスト画像とCUDAの往復で、デコードとエンコードを含まない。

[測定](../benchmarks/async_video.csv)は1280×720 RGBA8の合成12フレーム、σ=1、履歴25%。アップロードから最後の出力回収までを含み、初回を除く5回の中央値をフレーム数で割った。Kiri同期0.893 ms、非同期0.716 ms、OpenCV CUDA同期1.198 ms。Kiriの所要時間は19.8%減った。[初回試行](../benchmarks/async_video_initial.csv)でも同傾向。全12枚でKiriの出力は同期版と一致し、OpenCVとの差は最大1階調、平均絶対差0.1904階調。OpenCV側は通常の同期転送とGaussianFilter、addWeightedを使用し、ループ内で初めて確保する作業面も含む。
[両方を非同期化した再計測](../benchmarks/async_pair.csv)では、Kiri同期1.131 ms、非同期0.746 ms、OpenCV CUDA同期1.228 ms、非同期0.728 ms。両者とも入出力2組のページ固定メモリ、3ストリーム、イベント依存、ホスト上のコピーと最終回収を含む。OpenCVでは履歴を各出力面にコピーしてから読み戻す。どちらも非同期化の前後で全画素一致。両非同期実装の差は0.018 msで試行間の変動より小さい。

## CIEDE2000の候補評価

`selectICC` のde00SRGB、de00DisplayP3では、最大色差か、色差の累積値を全標本数で割った下限が許容値を超えた候補を棄却する。採用する候補と、全滅した場合の最後の候補は最後まで検査する。末尾の引数earlyRejectをfalseにすると従来の全件評価になる。

|平均上限 / 最大上限|全件評価|早期棄却|結果|
|---|---:|---:|---|
|0.2 / 2|30.935|28.607|適応17³|
|0.05 / 0.6|120.053|91.944|適応65³|
|0.03 / 0.4|340.061|273.449|不合格|

[比較](../benchmarks/de00_speed.csv)は前回と同じPQ素材、sRGB→Display P3。順序を交互に変えて暖機後5回の中央値。採否、格子、RGB表、座標表、平均・最大誤差の一致を検査。選択はCPUで行う。[選択後の4K変換](../benchmarks/de00_early_cuda.csv)は3フレームの中央値でKiri CUDA 0.792 ms、OpenCV CUDA 63.992 ms、最大RGB差0.000605以下。融合四面体補間とremap等による三線形補間の比較で、OpenCV側の自動選択時間は含まない。

## 再現

[前回の準備](gpu-graph.md)の後、CUDA・Vulkan・DX12を再ビルドし、x64 MSVC、LDC、FFmpegのある環境で実行する。出力はbuild直下。

```powershell
./benchmarks/device.ps1 -Clips $Clips
./benchmarks/graph.ps1 -Clips $Clips
./benchmarks/profiles.ps1 -InputPQ $InputPQ -DisplayP3 $DisplayP3
```
