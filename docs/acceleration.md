# 混合基数FFT、CUDA版画像処理とGPUデコード

CPUのD APIは従来どおり利用できる。GPU拡張は別々の共有ライブラリで、必要なものだけを指定する。OpenCVは比較用にのみ使用。呼び出し元が信頼するローカルのライブラリを渡す。

## FFT・DCT・ORB

```d
import kiriscope;
void analyze(Mat8 a, Mat8 b, Mat64f plane, SpectrumValue[] samples){
    auto gpu = new CudaVision("build/kiri_accel.dll");
    scope(exit) gpu.close();
    gpu.fft2InPlace(samples, plane.width, plane.height);
    gpu.fft2InPlace(samples, plane.width, plane.height, true);
    auto coefficients = gpu.dct2(plane);
    auto restored = gpu.dct2(coefficients, true);
    auto matches = gpu.matchOrb(gpu.detectOrb(a), gpu.detectOrb(b), true, 64);
}
```

同一スレッドで再利用し、最後に close する。CUDA側は最後に使った寸法のcuFFTプランとバッファを保持する。変換は倍精度で最大2²⁶画素。FFTの出力は行優先の全複素スペクトル。DCT-IIは偶奇の並べ替えと複素FFT、位相補正、直交正規化を用いる。逆変換は最終引数 true。GPUを明示選択するAPIで、DLLがない場合は例外になる。

ORBは単色 Mat8、最大2²⁴画素、最大65,535点。CUDAでピラミッド、FAST-9、非極大抑制、平滑化、重心・向き、256ビット記述子、双方向のハミング距離探索を処理する。現行版では [stageOrb と pairOrb](device.md) で順位付けと相互最近傍の判定までGPUに保持できる。従来の配列APIは結果をホストに返す。D版と同じサンプリングパターンを渡し、同点は走査順で処理する。OpenCVの記述子とは混用しない。CPUはスコアの度数表で順位を決め、対応CPUではPOPCNTを使う。

## df13849 時点の測定条件

最新の [OpenCV CUDA版との比較](device.md) も参照。

Windows x64、Core i7-13700KF、RTX 4070 Ti、LDC 1.43.0、CUDA 13.2、OpenCV 4.12.0 CPU版。CPUは1スレッド設定。旧D版は eb75c0c を同じベンチマークで再ビルドした。別実行のため負荷変動を含む。1回準備後7回の中央値、単位ms。CUDAにはホストとGPUの往復転送を含め、初回のプラン構築を除く。Dの2次元CPU変換は毎回プランを構築する。精度照合は時間外。CSVはµs、対象外の欄は0。

|処理|旧D|新D|CUDA|OpenCV CPU|
|---|---:|---:|---:|---:|
|FFT 256×256|1.027|1.038|0.426|0.689|
|FFT 320×180|6.204|1.316|0.375|0.370|
|DCT 320×180|7.116|2.730|0.312|0.646|
|FFT 640×360|19.274|9.567|1.407|3.565|
|DCT 640×360|26.389|11.580|1.073|3.008|
|FFT 257×127|3.440|3.815|0.319|4.731|
|単色640×360を縦横半分に縮小|0.097|0.0062|対象外|0.0115|
|単色640×360の3×3鮮鋭化|0.189|0.077|対象外|0.091|

[旧版CSV](../benchmarks/baseline.csv)・[新版CSV](../benchmarks/vision_gpu.csv)。FFT入力は固定シードの0〜1の実数列を複素化したもの。出力の実部と虚部を個別に比較した。CUDAの最大絶対差はFFTで1.46×10⁻¹¹、通常のDCTで4.27×10⁻¹⁴以下。257×127の奇数長DCTは直交基底を使うOpenCV行列積による独立検算で最大差5.04×10⁻¹³以下。標準DCTの速度比較からは除いた。

CPUの FourierPlan は2の累乗を直接基数2で処理し、それ以外は5、3、7、2の順で割り切れる因子を抽出する。残る素数などはBluestein法。効果は寸法依存で、257×127では旧版が速かった。AVX2の縮小は単色の厳密な2対1で4画素を合計し1回だけ丸める。畳み込みは32ビット整数で安全に計算できる十字形3×3が対象。いずれもOpenCVとの画素差0。ほかの縮小率や任意のカーネルへ速度を一般化できない。

## 実写3本でのORB

CoTrackerのデモ素材 bear、backpack、paragliding-launch を単色640×360に変換。各動画の0始まり4、12、20枚目を起点とした。500点、4階層、FASTしきい値20、相互最近傍かつハミング距離64以下。各組の検出2回と照合1回の時間を測り、9組の中央値を掲載する。集計は全対応点を合算した。

|条件|旧D|新D|CUDA|OpenCV CPU|
|---|---:|---:|---:|---:|
|既知移動の時間 ms|24.182|16.141|2.136|7.168|
|既知移動の正解/採用|3656/3702|3678/3720|3678/3720|3665/3731|
|実フレームの時間 ms|22.565|16.969|2.146|6.852|
|実フレームのLK一致/検証可能|2009/2252|2018/2254|2018/2254|2068/2322|

既知移動では右7・下4画素、空きは黒で埋め、誤差2画素以内を正解とした。実フレームは2フレーム後と比較。OpenCVのLKを往復させて元の位置に1画素以内で戻った点だけを検証し、順方向の位置に2画素以内なら一致とした。これは追跡法同士の一致率で、正解ラベルによる評価ではない。CUDAの採用2353組のうち99組は検証対象外。[旧版](../benchmarks/baseline_orb.csv)・[実写全結果](../benchmarks/real_orb.csv)。

## FFmpeg D3D11VA と非同期処理

```d
import kiriscope;
void process(string file, void delegate(ResidentFrame) consume){
    auto q = new ResidentDecoder("build/kiri_decode.dll", file, 3, 64);
    scope(exit) q.close();
    bool eof;
    for(;;){
        while(!eof){
            auto status = q.submit();
            if(status == DecodeStatus.full) break;
            eof = status == DecodeStatus.end;
        }
        ResidentFrame f;
        if(q.front(f, true) == QueueStatus.empty) break;
        consume(f);
        q.pop();
    }
}
```

Windows専用。FFmpegのD3D11VAでデコードしたNV12をGPU内でシェーダー用テクスチャへコピーし、色変換、7×7ガウシアン（σ=1、端複製）、時間合成を行う。履歴重みは64/256、submit(true)でそのフレームから履歴をリセット。偶数寸法、固定解像度、8ビット、リミテッドレンジBT.601用。メタデータ不明の場合もこの色設定と仮定する。明示されたフルレンジやBT.709、HDR、途中の寸法変更には非対応。

同じスレッドで使う。GPU処理は非同期で、ファイル読み込みやデコーダへの投入はブロックする場合がある。キュー容量は2〜16。fullでは次の入力を消費しない。front(f,false)で完了をポーリングできる。ready時の texture は借用した ID3D11Texture2D（RGBA8、読み取り専用として扱う）で、pop、download または close まで有効。PTSはストリーム単位、秒換算は secondsPerTick。GPUで使い終えたら pop、CPU画像が必要なら pop の代わりに download(dst) を使う。CUDAとのゼロコピー共有は行わない。

### 先頭24枚の総時間

|H.264素材|寸法|FFmpegソフトウェア＋OpenCV CPU|GPU＋全枚読み戻し|GPU常駐|RGBA平均絶対差|
|---|---|---:|---:|---:|---:|
|bear|854×480|99.91 ms|43.86 ms|32.00 ms|0.138|
|backpack|368×480|62.31 ms|38.82 ms|31.77 ms|0.143|
|paragliding-launch|854×480|94.42 ms|44.79 ms|31.68 ms|0.150|

[全試行](../benchmarks/resident.csv)。ファイルを開く処理、デバイスとシェーダーの初期化を除外。各5回の中央値を3組取り、その中央値を掲載した。bearの読み戻しには190.72 msの試行もあり遅延保証はない。CPUはI420の詰め直し、cvtColor、GaussianBlur、addWeighted、出力コピーを含む。GPU常駐は各フレームの完了を待つが出力をCPUに転送しない。精度は同じGPU処理の出力を別に読み戻し、13枚目で履歴をリセットして24枚全画素を比較した。最大差は全素材で2階調。各動画の末尾まで表示時刻と枚数を検証した。

## 再現手順

x64 MSVC開発シェルに LDC、nvcc、FFmpeg CLI、vcpkg の libpng、OpenCV（videoを含む）、FFmpeg開発ライブラリを用意する。テスト動画はリポジトリに同梱しない。以下の Clips は3本のmp4があるローカルフォルダ。

```powershell
New-Item -ItemType Directory -Force build
nvcc --use-local-env -Xcompiler=/Zc:preprocessor -arch=native -std=c++17 -O3 --fmad=false -shared native/accelerate.cu -lcufft -o build/kiri_accel.dll
./benchmarks/vision_gpu.ps1 -Clips $Clips
./benchmarks/vision_gpu.ps1 -Previous
./benchmarks/decode.ps1 "$Clips/bear.mp4"
```

今回のMSVC 14.51環境ではnvccに -allow-unsupported-compiler を追加した。対応するコンパイラの利用を推奨する。CUDA実行時はcuFFT DLLのディレクトリもPATHに加える。比較CSVは build に出力される。動画比較はファイルごとに build/decode.csv を上書きするので次の実行前に保存する。[CUDAの精度テスト](../tests/accelerate.d) も参照。
