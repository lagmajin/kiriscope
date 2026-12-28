# Kiriscope

D言語でPNG画像を処理する小さなライブラリです。OpenCVに依存せず、画素処理はDで実装しています。PNGの入出力にはlibpng 1.6を使います。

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

初版は静止画の基本処理が対象です。OpenCVのAPI互換、動画、カメラ、特徴点マッチングには対応していません。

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
