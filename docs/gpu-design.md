# Computeバックエンド

## 対応状況

| 実行先 | 入力言語 | ビルド | 検証範囲 |
|---|---|---|---|
| CPU | D | DUB | Linuxで実行 |
| Vulkan Compute | GLSL または HLSL → SPIR-V | Linux / Windows、Vulkan-Hpp | 基本処理はMesa lavapipe、動画はWindowsのRTX 4070 Tiで実測 |
| DirectX 12 Compute | HLSL → DXIL | Windows SDK、DXC | WindowsのRTX 4070 Tiで基本処理と動画を実測 |
| CUDA（任意） | CUDA C++ | NVIDIA CUDA Toolkit | Linuxでnvcc 13.1によるビルドとドライバエラーの伝達を確認。WindowsでRTX 4070 Tiにより追跡とカーブを実測 |

Dの公開APIは全実行先で共通です。標準のDUBビルドにはGPU用SDKは不要です。ネイティブ部分はC++17の共有ライブラリで、D側が指定したファイルをプロセス内で実行します。信頼できるライブラリだけを指定してください。読み込み失敗やデバイスエラーは例外になります。実行先を自動で切り替えることはありません。

## ビルドとテスト

LinuxでREADMEの依存関係に加えて次を実行します。物理GPUのない環境ではMesaのlavapipeも使用できます。

```sh
sudo apt install g++ libvulkan-dev mesa-vulkan-drivers glslang-tools spirv-tools
./tests/check.sh glsl
# DXCがPATHにある場合。上と同じ .so を置き換える
./tests/check.sh hlsl
```

テストは1×1、17×19、256×19のグレーとRGBで、gray、threshold、edges、gray→edges→thresholdとthreshold→edgesの5通りをCPU版と比較します。ビルドのみなら `./build-vulkan.sh glsl` または `./build-vulkan.sh hlsl` を実行します。生成物は `build/libkiri_vk.so` です。Vulkan版は16×16スレッドのグループとデバイスローカルなストレージバッファ、転送用のホスト可視バッファを使用します。

Windowsではx64 Native Tools Command PromptでDXCをPATHに追加して `build-dx12.cmd` を実行します。生成物は `build/kiri_dx12.dll` です。Shader Model 6.0対応デバイスを使用してください。D側のテストはLDCとlibpng16のインポートライブラリが利用できる状態で実行します。

```bat
ldc2 -oq -Isource tests\compute.d source\kiriscope\package.d source\kiriscope\tracking.d source\kiriscope\compute.d png16.lib -of=build\check.exe
build\check.exe directX12 build\kiri_dx12.dll
```

LinuxでCUDAを追加する場合のみ次を実行します。実行には対応するNVIDIA GPUとドライバが必要です。

```sh
./tests/check.sh
nvcc -std=c++17 -shared -Xcompiler -fPIC native/cuda.cu -o build/libkiri_cuda.so
build/check cuda build/libkiri_cuda.so
```

## グラフの実行と寿命

内部ABIはv2です。旧版のGPUライブラリは再ビルドしてください。Contextは単一スレッドで使用し、必ずcloseしてください。VulkanとDirectX 12ではデバイス・キュー・計算パイプラインを、CUDAではストリームをContextごとに保持します。

1. uploadは入力をデバイスへコピーします。元のImageを後から書き換えても処理結果は変わりません。
2. gray、edges、thresholdは新しいノードを返します。任意の順で繰り返せます。複数の出力を同じノードから作る場合、実行前に分岐を組み立てると共通部分を再利用できます。
3. executeはまだ計算していない部分だけを実行します。gray→edges→thresholdなど融合可能な区間を1回のカーネルで処理し、分岐点と実行対象を保存します。融合で省略した中間結果を後で要求すると、その部分は再計算します。
4. downloadは必要ならexecuteを行い、指定した演算結果だけを独立したグレースケールのImageにコピーします。各転送・カーネルは同期的です。非同期の一括投入には未対応です。
5. フレーム終了時のresetは全ノードを無効にし、全画像バッファをプールに戻します。次回は十分な容量を持つ最小の空きバッファを選びます。resetまで保持するので、長時間のループでは毎フレーム呼んでください。D側で古いPipelineを保持しているとCPUメモリは参照が切れるまで残ります。
6. trimは空き画像バッファを解放します。転送用バッファは最大サイズで保持し、closeでデバイスとともに解放します。

ctx.statsはContext作成からの画像バッファ確保回数、再利用回数、アップロード、ディスパッチ、ダウンロードの累計と、現在の画像バッファ容量（reservedBytes）を返します。ドライバのアライメントや転送用領域は含みません。tests/compute.dでは50フレームの2分岐で、初回に4本確保し、その後は再利用することを確認します。

## 画素の契約

デバイスではRGBを0x00BBGGRRに格納し、グレーは3成分に同じ値を複製します。1画素4バイト、各辺の上限は1,048,560画素、総画素数の上限は33,554,432です。ハードウェアによってはさらに制限があります。shaders/filter.incでGPUの画素計算を共有します。Sobelは画像端を複製し、勾配の大きさを四捨五入して255で飽和させます。しきい値と同じ値は黒です。

## CUDA追跡の作業領域とカーブ

CUDA側の追加エントリは kiriscope_tracking_v1 と kiriscope_curve_v1。従来のv2フィルタと独立して検出し、未対応時は例外とする。Windows x64で実行確認。[実測とビルド](../benchmarks/README.md)。

- 追跡は同期バッチ処理。画像は両側の寸法が等しく最大2^25画素。RGBはCPUで濃淡に変換してから送る。1〜2^20点、各座標は絶対値1億未満の有限値。画像外の点は窓の条件で棄却する。
- matchTemplates は参照位置と探索中心を同じ個数で渡す。探索半径0〜64、窓の半径1〜63。全点分の探索候補は合計2^26以下。スコアマップは候補あたり8バイト。境界では完全な窓のみを評価する。
- opticalFlow は窓半径1〜7、縮小段数0〜15。画像サイズに従い縮小を打ち切る。1点を1ワープで処理し、入力とピラミッドを往復で共有する。
- 追跡の作業領域はグラフの空きスロットから借り、同期後に返す。statsの確保・再利用・予約バイトに含まれる。uploads、downloads、dispatchesは画像グラフ専用で、追跡内部の処理を含まない。
- curve はノード作成時に表をコピーし、実行時に連続区間をDで合成する。分岐点や次のSobelの手前で区切る。CUDAでは合成表をカーネル引数で渡し、端数処理済みの8ビット輝度を添字にする。この輝度グラフ用APIと追跡はCUDA限定。下記VideoPipelineのcurveは3バックエンド共通。

## RGBとRGBAの動画処理

追加エントリは kiriscope_video_v1。使用するVulkan、DirectX 12、CUDAのライブラリを再ビルドする。従来のImageや輝度グラフとは独立した可変のVideoPipelineを使う。生成時にチャンネル数3または4を選ぶ。総画素数は2^25、高さは524,280まで。デコードとエンコードは呼び出し側で行う。

1. uploadで現在のフレームを置き換える。未実行の操作は破棄され、履歴は残る。前のフレームの処理は次のupload前にexecute、temporalまたはdownloadで確定する。
2. curveはチャンネル別の表を順序どおり合成する。RGBで4番目の表は無視する。blurは正のσ、半径ceil(3σ)が32以下。端を複製し、水平の共有メモリに左右の重複画素を読み込む。直前のカーブをここで実行し、縦パスにfloat4の画像を渡す。半径5で1成分のカーネル項数は直接畳み込み121から水平11＋垂直11へ減る。速度比は別途実測する。
3. blurの後にcurveや別のblurを置くと、順序を保つため先行のぼかしを確定する。ストレートα指定時は水平パスの前でRGBにαを乗じ、垂直和をαで割る。αが8ビットで0に丸まる場合はRGBも0とする。自動の線形光変換はない。
4. temporalは直前のぼかしがあればその垂直パスで量子化した後、各成分を (現在×(256−重み)＋履歴×重み＋128) >> 8 で合成する。重みは0〜256。初回とカット時は現在値を使う。履歴は直近のtemporal出力であり、それ以降の演算は含まない。透過色の平滑化も各成分独立のため、必要なら乗算済み入力で処理する。
5. downloadは保留中の処理を同期しホストへコピーする。中間画像や履歴のホスト転送は不要。動画全体を一括常駐させる必要もない。1画素あたりフレーム4 B、必要になった時点で作業領域16 Bと履歴4 Bをプールから確保する。全機能使用時の要求量は1080×1920で49,766,400 B。再利用するスロットの容量が大きい場合は予約量がこれを上回る。Context.resetは履歴を含む全ハンドルを無効にするため、クリップ終了時に呼ぶ。

### VulkanとDirectX 12の動画用シェーダー

Windows x64ではVulkan SDK、DXC、clang++、MSVCを利用する。x64 Native ToolsのPowerShellで ./build-vulkan.ps1 と ./build-dx12.cmd を実行する。出力は build/kiri_vk.dll と build/kiri_dx12.dll。Linuxのbuild-vulkan.shは通常のフィルタの言語にかかわらず、動画用HLSLをglslangValidatorでSPIR-Vに変換する。今回の実機テストはWindowsのみ。

両APIでshaders/video.hlslを共有し、DXCでSPIR-VとDXILに変換する。1グループは32×8スレッド、横パスの重複領域は共有メモリに格納する。縦パスの前にVulkanのcomputeバリアまたはDirectX 12のUAVバリアを挿入し、1回のコマンド送信で完了を待つ。GPUではRGBも4バイトに展開する。CPUの転送用メモリへの変換と読み戻しを含めた速度は[実測表](../benchmarks/gpu/README.md)を参照。

VulkanはディスクリートGPUを優先し、CPU用にはホスト可視かつコヒーレントなメモリのうちキャッシュ可能なものを優先する。DirectX 12は既定デバイスを使う。幅は両APIとも32×65535以下、Vulkanの中間画像はデバイスのmaxStorageBufferRange以下。外部テクスチャの直接共有、動画の復号とエンコードは含まない。
