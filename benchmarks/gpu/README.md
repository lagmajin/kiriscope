# RGB・RGBA動画をOpenCV CUDAと比較する

Windows x64、RTX 4070 Ti、CUDA 13.2、OpenCV 4.13.0 + opencv_contrib、LDC 1.43。GPUは共有状態。各行は同じプロセス内でOpenCV CUDAを先に、Kiriscopeを次に実行したペアの比較。転送とカーネルの完了を待つホスト経過時間を測った。GPU専有時や他機種の性能は保証しない。

## RGBA8の処理時間

実写60フレームの中央値、単位ms。表の範囲は2回の測定の最小〜最大。常駐はアップロード後からダウンロード前まで、往復込みはホスト配列からホスト配列まで。OpenCV側も各バックエンドの測定ごとに取り直した。

|処理|Kiri|Kiri常駐|OpenCV常駐|Kiri往復込み|OpenCV往復込み|
|---|---|---:|---:|---:|---:|
|カーブ|Vulkan|0.554–0.555|0.810–0.942|4.419–4.786|2.665–2.941|
|カーブ|DirectX 12|0.555–0.556|0.899–0.953|4.617–4.963|2.836–3.093|
|カーブ|CUDA|0.345–0.392|0.772–0.775|2.004–2.215|2.476–2.689|
|ぼかし|Vulkan|0.626–0.627|0.425–0.438|4.587–4.944|2.379–2.568|
|ぼかし|DirectX 12|0.670–0.685|0.400–0.427|4.826–5.534|2.363–2.761|
|ぼかし|CUDA|0.388–0.442|0.445–0.459|2.258–2.271|2.271–2.366|
|動画処理|Vulkan|0.694–0.695|0.943–1.026|4.761–4.823|2.956–2.991|
|動画処理|DirectX 12|0.735–0.738|0.819–1.068|4.845–5.107|2.759–3.189|
|動画処理|CUDA|0.589–0.593|0.994–1.083|2.511–2.599|3.033–3.202|

RGB8の動画処理はKiriの常駐 / 往復込みで、Vulkan 0.692–0.700 / 4.920–5.378、DirectX 12 0.737 / 5.063–5.069、CUDA 0.496–0.560 / 1.958–1.977 ms。下記CSVに全条件と95百分位を記録。

- Vulkan [1回目](vulkan-1.csv)・[2回目](vulkan-2.csv)
- DirectX 12 [1回目](directX12-1.csv)・[2回目](directX12-2.csv)
- CUDA [1回目](cuda-1.csv)・[2回目](cuda-2.csv)

## 精度と比較条件

3バックエンド、2回とも下記の集計が一致。各画素の8ビット各成分の絶対差を平均した値と最大値。

|処理|RGB平均 / 最大|RGBA平均 / 最大|α単独平均 / 最大|
|---|---:|---:|---:|
|カーブ|0 / 0|0 / 0|0 / 0|
|ぼかし|0.0000059 / 1|0.0000044 / 1|0 / 0|
|動画処理|0.1164635 / 2|0.0937597 / 2|0.0256481 / 1|

[前回と同じ入力](../README.md#rgbrgbaのgpu常駐処理)を1080×1920に拡大し、RGBAは動くα勾配を合成。先頭フレームで5回予熱。デコード、α生成、フィルタ作成、採点を除く。カーブはRGB別の加算・反転・コントラスト、αは恒等。OpenCVは事前に表を合成し、RGBでは3成分LUTを使う。CUDAのLUTは4成分を直接扱えないため、RGBAではGPU内で分割、RGB各表の適用、αを含めた再結合までを測る。Kiriは毎フレーム表の合成を含む。VulkanとDirectX 12ではCPU転送時にRGBを4バイト化し、読み戻しで3バイトに戻す。

Gaussian Blurは11×11、σ=1.5、端を複製、成分独立。動画処理はカーブ→ぼかし→前回出力を25%混ぜる時間平滑化。Kiriは2パス、OpenCVはcreateLookUpTable、createGaussianFilter、addWeightedと履歴のバッファ交換。両者とも履歴はGPU内で保持する。時間平滑化は丸め方の違いが履歴に残り得る。ストレートαのぼかしは合成画像で別途検査し、速度表には含めない。

## 再現

x64 Native Tools PowerShell 7.3以降。MSVC 14.40、Vulkan SDK、DXC、clang++、LDC、FFmpeg、CUDA Toolkit 13.2、CMake、Ninja、vcpkgのlibpng16を使用。リポジトリ直下で[入力素材](../README.md#rgbrgbaのgpu常駐処理)をorbit.mp4として準備する。

~~~powershell
./build-vulkan.ps1
./build-dx12.cmd
./benchmarks/windows.ps1 -Arch sm_89
ffmpeg -v error -y -i orbit.mp4 -vf scale=1080:1920 -frames:v 60 -pix_fmt rgb24 -f rawvideo build/portrait.rgb
./benchmarks/prepare-opencv-cuda.ps1
./benchmarks/compare-cuda.ps1
~~~

準備スクリプトは初回だけ実行する。OpenCV 4.13.0のままではCUDA 13.2で名前空間マクロのコンパイルに失敗したため、contribの[公式4.xのzip.hpp](https://github.com/opencv/opencv_contrib/blob/08f346f8c1e5a867c19c558b9544a45067346442/modules/cudev/include/opencv2/cudev/ptr2d/zip.hpp)を適用。OpenCVは比較用で、Kiriscope本体にリンクしない。
