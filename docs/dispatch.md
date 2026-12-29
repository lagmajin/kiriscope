# CPU・GPUの自動選択とカラー動画

## 適用範囲

|入口|対応範囲|
|---|---|
|AutoFilter|Mat8 の線形リサイズ、相関、矩形膨張・収縮、ボックス、単色二値化。CPUと任意のCUDAフィルタDLL|
|AutoBlur / GrayVideo|単色7×7ガウシアン。CPU・CUDA・Vulkan・DirectX 12。履歴合成はCPU|
|ColorVideo / AsyncColorVideo|RGB8・RGBA8の7×7ガウシアンと履歴合成。CPU・CUDA・Vulkan・DirectX 12|
|AutoContext!T|Context の処理や演算列をコールバックとして登録。CPUと指定デバイスに同じ入力を与える|
|AutoExecutor!T|任意の出力型に対して、呼び出し側がCPU実装、GPU候補、誤差関数を登録|

既存の関数を直接呼ぶ場合は自動選択されない。FFT・DCT・ORBは [CudaVision](acceleration.md) から明示的に呼び出せる。領域解析はCPU用。AutoContext で比較する処理はCPUでも実行できる必要がある。独自にCPUとGPUの実装を分ける場合は AutoExecutor を使う。

各候補1回の準備後、5回の中央値と校正画像での差を確認する。AutoFilterでは一致、動画のぼかしでは最大1階調差まで許容する。初回の準備費用は別途発生する。候補が使えない場合やGPU処理が例外を返した場合はCPUへ戻る。全フレームの一致は保証しない。trials で所要時間、差、失敗理由を確認できる。信頼できるライブラリだけを指定する。

```d
import kiriscope;
void run(Mat8 src, ref Mat8 dst){
    auto filter = new AutoFilter("build/kiri_filters.dll");
    scope(exit) filter.close();
    filter.process(src, dst, FilterKind.box, 3);
}
```

AutoFilter は入力形状、種類、パラメータの変化で再校正する。交互に使う演算には別インスタンスを使う。相関は reflect101、ボックスと膨張・収縮は端複製。CUDAは最大2²⁶画素、カーネル各辺63以下。AutoContext は呼び出しごとに Context.reset を行う。結果は独立したホスト配列に書き出す。再試行できない副作用や履歴を持つ処理をそのまま登録しない。形状や処理内容を変えたら invalidate を呼ぶ。[GPUの統合テストと使用例](../tests/dispatch.d) にはグレー化→エッジ→しきい値処理も含む。

## 非同期パイプライン

```d
import kiriscope;
import kiriscope.compute : Backend;
void process(Mat8[] frames, void delegate(Mat8) consume){
    auto queue = new AsyncColorVideo([DeviceLibrary(Backend.cuda,"build/kiri_cuda.dll")], 3);
    scope(exit) queue.close();
    Mat8 dst;
    foreach(i, frame; frames){
        while(!queue.submit(frame, i==0)){
            queue.receive(dst);
            consume(dst);
        }
    }
    while(queue.receive(dst)) consume(dst);
}
```

デコード済みフレームを受け取り、専用スレッドが順番に実行する。submit は入力をコピーし、未回収数が上限なら false を返す。receive は提出済みの最古の結果を待ち、対象がなければ false を返す。出力を保持する場合は clone する。close は投入済みの処理を終えてから戻る。複数のCUDAストリームによる同時推論や動画のデコード・エンコードは行わない。

各チャンネルを独立に処理し、既定の履歴重みは64/256。合成用途には乗算済みαを推奨。初回、形状変更、シーン切り替え指定時は履歴をリセットする。GPU障害からの復帰用に直前の出力をホスト側にも保持する。

## 計測

[フィルタと動画のCSV](../benchmarks/extended.csv) は [CPU比較](vision.md) と同じ環境に RTX 4070 Ti を追加。時間はµs、未計測の時間欄は0。単色640×360で相関とボックスはCUDA、リサイズ、膨張、収縮、二値化はCPUを選択。CUDAの校正結果は全6種でCPUと一致。候補の時間は転送込み、kiri_us は出力コピーも含む。単色の [ガウシアン校正](../benchmarks/devices.csv) では640×360はCPU、1920×1080はCUDAを選択した。

カラーは固定シードの独立したノイズ画像12枚、640×360。校正時間を除き、入力から全出力を受け取るまでを5回測った中央値。CPUは1スレッド設定。OpenCVはCPU版 GaussianBlur と addWeighted、Kiriは同期・非同期ともCUDAが選択された。両者の実行デバイスは異なる。履歴合成の丸め規則も異なる。

|12枚合計|同期|非同期|OpenCV CPU|最大差|平均絶対差|
|---|---:|---:|---:|---:|---:|
|RGB|3.601 ms|3.397 ms|6.129 ms|2|0.192|
|RGBA|4.603 ms|4.124 ms|7.959 ms|2|0.192|

CSVの color 行は同期、queued 行は非同期の校正と誤差を示す。両行の kiri_us と async_us はそれぞれ同期と非同期で共通。別の試行では非同期RGBAにVulkanが選ばれ、同期CUDAより遅かった。校正時の負荷と待ち行列のコピー費用で順位は変わる。

## 再現

x64 MSVC開発シェルに LDC、vcpkg のlibpngとOpenCV（features2d、imgproc、core、flann）、CUDAビルド時はnvccを用意する。既存の build/kiri_cuda.dll、build/kiri_vk.dll、build/kiri_dx12.dll を使用する。リポジトリ直下で `./benchmarks/next.ps1 -BuildFilters` を実行するとフィルタDLLも生成する。今回のローカル環境ではMSVC 14.51とnvccを組み合わせるため、フィルタDLLだけを先に `nvcc --use-local-env -allow-unsupported-compiler -arch=native -std=c++17 -O3 --fmad=false -shared native/filters.cu -o build/kiri_filters.dll` で生成し、スクリプトは引数なしで実行した。対応ツールチェーンの利用を推奨する。GPU DLLがなくてもCPUで比較できる。結果は build/next.csv、build/devices.csv、build/extended.csv に保存する。
