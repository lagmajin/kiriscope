# GPU常駐ORBと4K HDR

公開APIはD言語。CUDA拡張はcuFFT、CUB、NVDEC、DirectX相互運用を使い、VulkanとDirectX 12は共通のHLSLを使う。OpenCVは比較用DLLでのみ使用する。既存のDLLから更新する場合はネイティブ側も再ビルドする。

## 2枚の特徴点をGPUに置く

```d
import kiriscope;
BinaryMatch[] locate(Mat8 a, Mat8 b){
    auto session = new CudaVision("build/kiri_accel.dll");
    scope(exit) session.close();
    session.stageOrb(0, a);
    session.stageOrb(1, b);
    session.pairOrb(64);
    return session.readMatches();
}
```

stageOrb は単色8ビット画像を1枚ずつ転送する。slot 0を固定してslot 1だけ更新することもできる。FAST-9、非極大抑制、スコアと画素位置の基数ソート、階層ごとの採用数、向き、回転BRIEF、双方向のハミング距離、相互最近傍の確認と採用リストの圧縮をGPUで処理する。階層の起動はホストが制御する。ソート用領域は画素数に比例する。点数や中間配列をCPUに転送せず、readMatches で初めて採用件数と採用組を読み戻す。座標と記述子も必要なら readPoints(0) と readPoints(1) を呼ぶ。detectOrb はslot 0を上書きする。

stageDeviceOrb は同じCUDAデバイスの8ビット輝度面を直接読める。ピッチはバイト数で指定する。呼び出し前に入力への書き込みを完了させる。処理が終わるまで有効なポインタが必要で、デバイス入力では関数内で完了を待つ。10ビットのP016をそのまま渡すことはできない。

## Vulkan と DirectX 12

```d
import kiriscope;
import kiriscope.compute : Backend;
void runPortable(Mat8 a, Mat8 b, Mat64f plane, SpectrumValue[] z){
    auto g = new PortableVision(Backend.vulkan, "build/kiri_vk.dll");
    scope(exit) g.close();
    g.fft2InPlace(z, plane.width, plane.height);
    g.fft2InPlace(z, plane.width, plane.height, true);
    auto restored = g.dct2(g.dct2(plane), true);
    g.stageOrb(0,a);
    g.stageOrb(1,b);
    g.pairOrb(64);
    auto pairs = g.readMatches();
}
```

DirectX 12では Backend.directX12 と build/kiri_dx12.dll を指定する。FFTと直交DCTは順逆対応。内部は単精度。FFTは因子ごとにStockhamの段を実行し、2本のバッファを交互に使う。軸長は最大16,384、全体は最大2²⁴画素。大きな素数では1段の計算量が増える。短い軸は共有メモリで段をまとめる。PortableVision のORBは入力後、縮小から相互チェックまでGPUで処理する。画像は各辺16,384以下、最大8,343,548画素。[新しい計測と動画出力](pipeline.md)を参照。以下の測定表は変更前の記録。CUDA専用の fft32InPlace は実部・虚部の順に並ぶ float[] を受け取る。既存の fft2InPlace はCUDAで倍精度を維持する。

## NVDECからDirectXへの受け渡し

```d
import kiriscope;
void play(string path, void delegate(NvFrame) consume){
    auto decoder = new NvBridge("build/kiri_nv.dll", path, NvTarget.directX12);
    scope(exit) decoder.close();
    NvFrame frame;
    while(decoder.next(frame)) consume(frame);
}
```

WindowsでH.264・HEVC、プログレッシブ4:2:0、偶数寸法、8/10ビット、固定解像度が対象。対応コーデックと解像度はデバイスにも依存する。FFmpegはコンテナの読み出しとAnnex B変換を行い、NVDECからマップしたNV12またはP016をCUDAが直接読む。P016では各16ビットの上位10ビットを使う。RGBA32F出力は DirectX 11 の登録リソース、または DirectX 12 とCUDAが共有するコミット済みリソースに直接書く。DirectX 11は NvTarget.directX11 で、既定値でもある。通常の受け渡しにCPU画素配列とGPU間の中継コピーは要らない。デコーダ内部の処理、圧縮データの読み出し、同期、表示先の処理は残る。

frame.texture は借用した ID3D11Texture2D または ID3D12Resource。frame.luma は同じフレームのCUDAデバイスポインタ。両方とも次の next または close まで有効。同じスレッド、同じCUDAデバイスで使う。単一の出力テクスチャを再利用し、CUDA書き込みを同期してから返す。利用側は読み取りを終え、DirectX 12ではCOMMON状態に戻してから次へ進む。download は検算用のCPU読み戻し。refresh はデコードを進めずに色変換だけを再実行する。既存の [D3D11VA非同期キュー](acceleration.md) とは別の同期API。

入力のレンジ、色行列、伝達関数、原色を保持する。BT.601・709・2020非定輝度に対応し、メタデータ未指定時は601行列と709相当の逆伝達を仮定する。色差は最近傍で参照し、非線形RGBを0〜1にクリップする。PQの線形出力は10,000 cd/m²で正規化し、HLGは逆OETFによるシーン相対値。出力は入力原色のままで、別の色域への変換、表示用トーンマッピング、HLGの表示変換、動的HDRメタデータの適用は含まない。

## OpenCV CUDA実測

Windows x64、RTX 4070 Ti、CUDA 13.2、LDC 1.43、OpenCV 4.13.0 + opencv_contrib。共有GPUで各処理を1回準備し7回の中央値を取得。独立3試行の中央値を掲載する。時間はms、[全測定CSV](../benchmarks/device.csv) はµs。演算の初期化や初回プラン構築は除外。FFT・DCTとORBはホストからの入力と結果の読み戻しを含む。

| 処理 | Kiri CUDA | Vulkan | DirectX 12 | OpenCV CUDA |
|---|---:|---:|---:|---:|
| FFT 320×180 単精度 | 0.224 | 2.141 | 2.050 | 0.190 |
| FFT 640×360 単精度 | 0.542 | 3.599 | 3.692 | 0.461 |
| DCT 640×360 | 0.790 | 4.046 | 3.617 | 1.318 |
| ORB 実写2枚 | 2.070 | 15.998 | 16.354 | 6.320 |

FFTは0〜1の固定シード入力で比較した。Kiri単精度CUDAとOpenCV CUDAの複素出力は256×256、320×180、640×360、257×127の全要素で一致した。両者ともcuFFTを使用。640×360でDの倍精度結果との最大絶対差は単精度CUDA 0.00567、Vulkan 0.0198、DirectX 12 0.0139。倍精度CUDAは1.000 ms、最大差1.07×10⁻¹¹以下。Vulkan・DirectX 12はDの倍精度配列からの変換を含み、Kiri CUDAは入力の復元コピーも含む。

OpenCV CUDAのDCT比較には事前計算した直交基底と単精度の cuda::gemm を2回使用した。Kiri CUDAは倍精度cuFFTベースで、処理方式と精度が異なる。640×360の倍精度D版に対する最大差はKiri CUDA 3.09×10⁻¹⁴以下、Vulkan 7.00×10⁻⁵以下、DirectX 12 3.85×10⁻⁵以下、OpenCV CUDA行列積 5.31×10⁻⁵以下。

### ORBの精度

[実写全試行](../benchmarks/device_orb.csv)。bear、backpack、paragliding-launch を640×360の単色にして各4、12、20フレーム目を起点に2フレーム後と比較。9組の中央値を試行ごとに取得した。500点、4階層、FASTしきい値20、ハミング距離64以下の相互最近傍。CUDAの計測は両画像の全点情報と採用結果の読み戻しを含む。OpenCVは双方向マッチ結果を読み戻してホストで相互確認する。記述子パターンは異なる。実フレームには正解座標がなく、correct は−1。

別途、各画像を右7・下4画素ずらし誤差2画素以内を正解とした。Kiriの3バックエンドとも各試行で3678/3720組（98.87%）。OpenCV CUDAは3396/3494、3410/3507、3404/3503組（97.17〜97.23%）。自然な回転・遮蔽に対する正答率ではない。実フレームの時間はKiri CUDA 2.06〜2.23 ms、OpenCV CUDA 5.54〜11.81 msと変動した。

### 4K HDR

3840×2160 HEVC Main10のPQとHLG各8枚を色帯からロスレス生成。同一のNVDECマップ済みP016に対し、BT.2020のレンジ変換、色行列、逆伝達、RGBA32F書き込みを比較した。Kiriは1カーネルで共有テクスチャに出力。OpenCVはCUDAの分離、拡大、算術、べき乗または指数、結合を組み合わせてGpuMatに出力。計測対象は先頭フレームの変換と完了待ち。デコード、CPU読み戻し、表示は時間外。OpenCV側にDirectXへの転送は加えていない。

| 伝達関数 | Kiri → DX11 | Kiri → DX12 | OpenCV CUDA（DX12測定時） | 全8枚の最大差 |
|---|---:|---:|---:|---:|
| PQ | 0.751 | 0.475 | 9.824 | 3.37×10⁻⁵ |
| HLG | 0.740 | 0.477 | 9.392 | 4.77×10⁻⁷ |

別途、両DirectX出力を倍精度式と色帯中心で比較した最大差はPQ 1.79×10⁻⁵以下、HLG 3.37×10⁻⁷以下。合成テスト信号での検証であり、実写HDRの見え方や動画全体の遅延は未評価。

## 再現方法

x64 Native Tools PowerShell 7、MSVC 14.40、CUDA 13.2、Vulkan SDK、LDC、libpng・FFmpeg開発ファイル、libx265対応FFmpeg CLIを使用。OpenCV CUDAビルドは [準備スクリプト](../benchmarks/prepare-opencv-cuda.ps1) で cudafeatures2d まで含める。既存ビルドでは BUILD_LIST を同じ内容に変更して再構成する。必要なら NVCC_PREPEND_FLAGS に --use-local-env を指定する。

```powershell
git clone https://github.com/FFmpeg/nv-codec-headers.git build/nvheaders
git -C build/nvheaders checkout f2053071ea93137255b6dcf42e9b4c9e0965a44e
./benchmarks/device.ps1 -Clips $Clips
```

Clips は上記3本のmp4を含むローカルディレクトリ。素材とバイナリは同梱しない。build/device-all.csv と build/device_orb-all.csv に保存する。実装の利用例は [CUDA](../tests/accelerate.d)、[VulkanとDirectX 12](../tests/portable.d)、[NVDEC連携](../tests/nvbridge.d) を参照。
