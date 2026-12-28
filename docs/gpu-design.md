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

テストは1×1、17×19、256×19のグレーとRGBで、gray、threshold、edges、gray→edges→thresholdの4通りをCPU版と比較します。ビルドのみなら `./build-vulkan.sh glsl` または `./build-vulkan.sh hlsl` を実行します。生成物は `build/libkiri_vk.so` です。Vulkan版は16×16スレッドのグループとホスト可視かつコヒーレントなストレージバッファを使用します。

Windowsではx64 Native Tools Command PromptでDXCをPATHに追加して `build-dx12.cmd` を実行します。生成物は `build/kiri_dx12.dll` です。Shader Model 6.0対応デバイスを使用してください。D側のテストはLDCとlibpng16のインポートライブラリが利用できる状態で実行します。

```bat
ldc2 -oq -Isource tests\compute.d source\kiriscope\package.d source\kiriscope\compute.d png16.lib -of=build\check.exe
build\check.exe directX12 build\kiri_dx12.dll
```

LinuxでCUDAを追加する場合のみ次を実行します。実行には対応するNVIDIA GPUとドライバが必要です。

```sh
./tests/check.sh
nvcc -std=c++17 -shared -Xcompiler -fPIC native/cuda.cu -o build/libkiri_cuda.so
build/check cuda build/libkiri_cuda.so
```

## データと実行契約

- Contextは単一スレッド用です。close後の実行は禁止します。uploadは入力画像をホスト上で複製します。downloadのたびに処理を実行し、独立したグレースケールのImageを返します。処理列は分岐・再実行できます。
- gray、edges、thresholdの順で、各演算は省略可能です。最低1演算を指定してください。edgesとthresholdは暗黙にグレースケール化します。二値化後のSobelや同じフィルタの重複など、融合できない処理は例外になります。
- GPU版は1画素1個のuint32を用い、RGBを0x00BBGGRRに格納します。グレーは3成分に同じ値を入れます。出力は下位8ビットです。各辺の上限は1,048,560画素、総画素数は33,554,432までです。デバイスのメモリ制限も適用されます。
- shaders/filter.incで全GPU版の画素計算を共有します。Sobelは画像端を複製し、勾配の大きさを四捨五入して255で飽和させます。しきい値と同じ値は黒です。256は二値化なしを示す内部値です。
- 各GPU版は1回のカーネル起動で処理列を実行します。VulkanとDirectX 12は現在、downloadごとにデバイスとパイプラインを作成します。フレーム間のバッファ再利用やGPU常駐は未実装です。小さな画像や繰り返し実行では初期化・転送コストに注意してください。

## 次の拡張

デバイスとパイプラインをContext単位で再利用できるようにし、複数パス間の同期と一時バッファ管理を追加します。次にガウシアンぼかし、リサイズ、大津の二値化をGPU対応させます。実機で転送込みの時間とカーネル時間を分けて測定するまでは、高速化の程度は未確定です。
