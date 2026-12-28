# Computeバックエンド

## 対応状況

| 実行先 | 入力言語 | ビルド | 検証範囲 |
|---|---|---|---|
| CPU | D | DUB | Linuxで実行 |
| Vulkan Compute | GLSL または HLSL → SPIR-V | Linux、Vulkan-Hpp | Mesa lavapipeで両言語を実行 |
| DirectX 12 Compute | HLSL → DXIL | Windows SDK、DXC | DXIL生成、MinGWでDLLまでクロスビルド。Windows実行未確認 |
| CUDA（任意） | CUDA C++ | NVIDIA CUDA Toolkit | Linuxでnvcc 13.1によるビルドとドライバエラーの伝達を確認。GPU実行未確認 |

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
