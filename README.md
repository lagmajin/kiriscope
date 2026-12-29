# Kiriscope

D言語の画像・動画処理ライブラリです。CPUの画像処理はDで実装し、PNG入出力にはlibpng 1.6を使います。OpenCVは比較用で、本体へのリンクは不要です。

[正解座標による復帰判定・FFTの配置・HEVC直接出力・17³ LUT](docs/point-return.md)

[初期点の再探索・4K FFTの段構成・HEVC書き込み・ICC試験色の共有](docs/id-schedule.md)

[Libbyの参照更新・FFTの最終段・NVENCの設定・LUTの棄却](docs/key-preset.md)

[部分遮蔽・FFT入力融合・4K PQ・色差評価初回費用](docs/partial-pq.md)

[局所追跡・FFT・非同期4K HDR・色差評価の自動選択](docs/local-hdr.md)

[遮蔽明けの位置検査・FFTの転置・固定メモリ動画・CUDA色差評価](docs/recovery-gpu.md)

[遮蔽後の追跡復帰・GPU帯域フィルタ・非同期動画・LUT選択の高速化](docs/continuity.md)

[CUDAのORB追跡・帯域通過・動画読み戻し・CIEDE2000](docs/cuda-flow.md)

[常駐周波数フィルタ・ORB追跡・動画メモリ再利用・知覚色差](docs/gpu-graph.md)

[ORB縮小と平滑化の融合、GPU常駐FFT、直接書き出しとICC自動選択](docs/gpu-residency.md)

[ORB記述子・基数4 FFT・動画の同期削減・適応型ICC](docs/gpu-butterfly.md)

[ORB候補選別・列FFT・動画の多重バッファ・ICC精度](docs/gpu-ranking.md)

[ORB一括送信、4K FFT、非同期動画出力とICC・OCIO](docs/gpu-overlap.md)

[Vulkan・DX12常駐ORBと共有メモリFFT、4K HDR動画出力](docs/pipeline.md)

[GPU常駐ORB・Vulkan・DirectX 12・4K HDRとOpenCV CUDA比較](docs/device.md)

[混合基数FFT・CUDA版ORB・GPUデコードと実写比較](docs/acceleration.md)

[GPU自動選択と非同期RGB・RGBA](docs/dispatch.md) ・ [SIMD・FFT・ORB・動画処理とOpenCV比較](docs/vision.md) ・ [サンプル](examples/vision.d)

[CPU並列ぼかしとSIMDの実測](docs/cpu.md) ・ [画像処理基盤とAPI](docs/foundation.md) ・ [領域解析のサンプル](examples/regions.d) ・ [OpenCVとの実測比較](benchmarks/foundation.csv)

```d
import kiriscope;

auto rgba = readPNG("input.png");
auto gray = rgba.cvtColor(ColorConversion.rgbToGray);
auto edges = gray.gaussianBlur(3, 1.0).canny(50, 120);
edges.writePNG("edges.png");
```

## クイックスタート

LinuxでLDC、DUB、libpngの開発用ファイルを用意します。Debian / Ubuntuでは次の手順でサンプルを実行できます。

```sh
sudo apt install ldc dub libpng-dev
git clone https://github.com/lagmajin/kiriscope.git
cd kiriscope
dub test --compiler=ldc2
dub build --compiler=ldc2 --build=release
ldc2 -Isource examples/edges.d libkiriscope.a -L-lpng16 -of=edges
./edges input.png output.png
```

サンプルはグレースケール変換と平滑化の後、Sobelフィルタで明暗の境界を検出し、大津の方法で求めたしきい値で白黒に分けます。

```d
import kiriscope;

void main() {
    auto image = loadPNG("input.png");
    auto magnitude = image.gray().blur(1.2).edges();
    magnitude.threshold(magnitude.otsuLevel()).savePNG("output.png");
}
```

別のDUBプロジェクトからは、dub.json の dependencies に `"kiriscope": {"path": "../kiriscope"}` を追加します。パスは配置に合わせて変更してください。

## データとAPI

- `Image(width, height, channels = 1)` は1または3チャンネルの8ビット画像を作成します。左上から行ごとに並び、カラーは **RGB順** です。OpenCVのBGR配列を渡す場合は赤と青を入れ替えてください。
- `image.pixels` は画素を直接編集できるスライスです。構造体の代入では画素を共有します。各画像処理メソッドは新しい画像を返します。
- `loadPNG(path)` はRGBで読み込み、透明部分には黒背景を使います。`image.savePNG(path)` は同名ファイルを上書きします。入出力の失敗時は例外を送出します。
- `resize(width, height)` は画素中心を基準にバイリニア補間します。
- `gray()` はRGBに0.299、0.587、0.114の重みを使います。
- `blur(sigma = 1)` は半径ceil(3σ)のガウシアンぼかしです。0 < σ ≤ 100。画像の外側には端の画素を複製します。
- `edges()` はグレースケールのSobel勾配の大きさを255で打ち切ります。
- `otsuLevel()` はクラス間分散を最大にするしきい値を返します。単色では0です。`threshold(level)` は明るさがlevelを超える画素を255、それ以外を0にします。

## フレーム間の点追跡

`import kiriscope;` で次のCPU用APIを利用できます。座標は左上の画素中心が (0,0)、右向きがx、下向きがyです。RGB画像は濃淡に変換します。

- `Kalman2D(Point(x,y))` は等速モデルの2次元フィルタです。1フレームにつき1回 `predict()` を呼び、観測できたときだけ `correct(point)` で更新します。時間刻み1、加速度と観測の分散は各1です。`searchRadius` は位置の標準偏差σから ceil(12+3σ) を求め、16〜64 pxに制限します。
- `matchTemplate(previous, current, anchor, center, radius = 48, half = 10, threshold = 0.8, margin = 0.08)` は前画像のanchor周辺を現画像のcenterから各軸±radiusで探します。中心は整数に丸め、既定の窓は21×21です。平均を引いた正規化相関の最大値と、ピーク近傍を除いた次点との差で判定します。窓が欠ける位置は除外し、参照窓の標準偏差が4未満なら棄却します。採用には `found` を確認してください。
- `opticalFlow(previous, current, points, radius = 7, levels = 2, maxError = 1)` は同じ寸法の画像を使う疎なLucas–Kanade法です。既定は15×15の窓、原寸と最大2段の縮小画像、往復誤差1 px以下です。戻り値は入力点順で、窓が境界をまたぐ場合、勾配不足、非収束、往復不一致では `found` がfalseになり元の座標を返します。往復計算が完了しなかったときの `roundTripError` はNaNです。複数点はまとめて渡すと画像ピラミッドを共有できます。

[連番PNGの例](examples/track.d) は点が見つからない間、最後に採用した参照画像を保持します。再捕捉は単一テンプレートで、反復模様や遮蔽で誤ることがあります。Linuxでは先に上記のライブラリをビルドしてください。

~~~sh
mkdir -p build
ldc2 -Isource examples/track.d libkiriscope.a -L-lpng16 -of=build/track
build/track 120 80 frame000.png frame001.png frame002.png
~~~

動画のデコード、カメラ入力、特徴点検出、OpenCV API互換は対象外です。追跡機能はD APIのみで利用できます。

## CUDAでの点追跡とエフェクトの融合

[CUDA版のビルドと比較結果](benchmarks/README.md)。通常のDUBビルドではCUDAやOpenCVを必要としません。以下は `import kiriscope;` と `import kiriscope.compute;` を使い、同じ寸法の2枚のImageを渡す例です。

~~~d
auto ctx = Context.open(Backend.cuda, "build/kiri_cuda.dll");
scope(exit) ctx.close();
Point[] points = [Point(80,64), Point(96,76)];
auto states = [Kalman2D(points[0]), Kalman2D(points[1])];
auto tracks = ctx.opticalFlow(previous, current, points);
auto matches = ctx.matchTemplates(previous, current, points, points, 16);
auto observations = points.dup;
foreach (i, ref p; observations)
    p = tracks[i].found ? tracks[i].position :
        matches[i].found ? matches[i].position : Point(double.nan,double.nan);
ctx.kalmanStep(states, observations);

ubyte[256] invert;
foreach (i, ref v; invert) v = cast(ubyte)(255-i);
auto mask = ctx.upload(current).edges().curve(invert).threshold(80).download();
ctx.reset();
~~~

`kalmanStep` は状態配列を1フレーム進めます。観測配列を省略すると全点を予測し、非有限の観測は点別にスキップします。画像の処理は点を配列でまとめ、呼び出しごとに転送して同期します。CPUの単点APIと同じ判定基準です。CUDAの制限は[GPU設計](docs/gpu-design.md)に記載しています。

`curve` はCPUとCUDAで使える輝度の変換表です。入力0〜255に対応する256バイトを渡します。連続する表を合成し、途中で分岐やexecuteがなければ上のエフェクトはCUDAで1回のディスパッチになります。

## RGB・RGBA動画のGPU処理

Vulkan、DirectX 12、CUDAで同じAPIを使用できます。Windowsでは `Context.open(Backend.vulkan, "build/kiri_vk.dll")` または `Context.open(Backend.directX12, "build/kiri_dx12.dll")` で実行先を選びます。[OpenCV CUDA版との速度と精度の比較](benchmarks/gpu/README.md)。

`kiriscope.compute` の `Context.video` はRGB8またはRGBA8を扱います。入力は行間に余白のない左上始まりのバイト列です。連番では同じパイプラインを使い続けると、作業領域と前回の出力がGPUに残ります。

~~~d
import kiriscope.compute;

void process(Context ctx, uint width, uint height, ubyte[][] frames) {
    auto video = ctx.video(width, height, 4);
    auto curve = ColorCurve.identity();
    foreach (i, ref value; curve.map[0]) value = cast(ubyte)(255-i);
    foreach (i, pixels; frames) {
        video.upload(pixels).curve(curve).blur(1.5).temporal(64, i==0).download(pixels);
    }
}
~~~

`ColorCurve.map` の順は赤、緑、青、αです。`blur(sigma, true)` はストレートRGBAを一時的に乗算済みにして透明部の色混入を抑えます。既定は成分別です。`temporal` の第1引数は前回出力の重みを256分率で指定し、第2引数をtrueにすると履歴をリセットします。時間平滑化は任意です。[使い方と制限](docs/gpu-design.md#rgbとrgbaの動画処理)・[OpenCVとの比較](benchmarks/README.md#rgbrgbaのgpu常駐処理)

## GPUでの実行（実験的）

Vulkan Compute（GLSL / HLSL）、DirectX 12（HLSL）、オプションのCUDAに対応する共通APIです。[ビルド手順と検証状況](docs/gpu-design.md)を参照してください。

```d
import kiriscope;
import kiriscope.compute;

void main() {
    auto ctx = Context.open(Backend.vulkan, "build/libkiri_vk.so");
    scope(exit) ctx.close();
    auto result = ctx.upload(loadPNG("input.png"))
                     .gray().edges().threshold(95).download();
    result.savePNG("mask.png");
}
```

CPUのみで試す場合は `Context.open(Backend.cpu)` を使えます。GPU版では上記3演算を1回のカーネルで処理します。ぼかし、リサイズ、大津の二値化は現在CPUのImage APIで利用できます。

### GPUのメモリ再利用と分岐

```d
auto common = ctx.upload(image).gray().edges();
auto low = common.threshold(30);
auto high = common.threshold(150);
low.execute();                       // 共通部分とlowをデバイスに保存
auto mask = high.download();         // 共通部分を再利用
auto other = low.download();         // 再計算せずに取得
ctx.reset();                         // 次フレーム用に全バッファを返却
```

Contextはフレーム間で使い回してください。reset後の古いノードは無効です。空き領域を解放するには `ctx.trim()` を呼びます。GPUプラグインは内部ABI v2に更新したため再ビルドが必要です。

### C / C++から使う（Linux）

[公開ヘッダー](include/kiriscope.h) と [呼び出し例](tests/capi.c) はC11とC++17で共通です。LDCの共有ランタイムとlibpng16を利用します。

```sh
./build-c.sh
cc -Iinclude tests/capi.c -Lbuild -lkiriscope -o build/demo
LD_LIBRARY_PATH="$PWD/build:$LD_LIBRARY_PATH" build/demo
./tests/check-c.sh                     # CPUでCとC++をテスト
./build-vulkan.sh glsl
./tests/check-c.sh build/libkiri_vk.so # Vulkanで両方をテスト
```

同じスレッドで最初にks_init、最後にks_shutdownを1回ずつ呼びます。ks_openで取得したContextはks_closeで解放してください。ノードIDは作成元のContextでのみ有効です。入出力は行末の余白なしの8ビット配列で、呼び出し側が管理します。失敗時は戻り値が非ゼロとなり、ks_errorで直近の例外メッセージを参照できます。

## 動画処理

[特徴量照合、マットの内部解像度、視差生成、マスク履歴の保存](docs/sequence.md) は D API から利用できます。
