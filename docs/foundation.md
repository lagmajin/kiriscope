# Kiriの画像処理基盤

`import kiriscope;` で以下のCPU処理を利用できる。従来のImage、Mat、GPU動画パイプラインの境界を明示している。OpenCVのABI互換層は提供しない。

## データと所有権

```d
auto frame = Mat8(1920,1080,4);
auto tile = frame.roi(32,16,800,600);
tile[0,0,3] = 255;             // frame[16,32,3] に反映
auto snapshot = tile.clone();  // 独立した連続配列
auto linear = tile.convertTo!float(1.0/255);
```

- Mat!T の T は ubyte、ushort、short、int、float、double。Mat8、Mat16、Mat32f、Mat64f はそれぞれ符号なし8bit、符号なし16bit、float、double。浮動小数の未書き込み領域はDの初期値NaN。必要に応じて fill(0) する。
- 引数は幅、高さ、チャンネル数（1～4、既定1）。アクセスは [行,列,チャンネル]。多チャンネルはインターリーブ。チャンネル順や色空間を推定しない。
- `Mat16.wrap(buffer,w,h,c,stride)` で行間に余白を含む外部メモリを参照できる。strideは要素数で、16bitならバイト幅の半分。負のストライドは非対応。外部メモリの寿命は呼び出し側が管理する。
- 代入とroiは画素を共有する。row(y) は余白を除く1行。pixelsは連続画像に限定。createは同形状なら既存メモリを維持し、異なる場合は新規確保する。copyToは重なりを検出し、マスク付きでは非ゼロの画素だけ上書きする。新規出力の未選択部分は型の初期値。
- Image.asMatはコピーなし。Mat8.toImageはグレーまたはRGBをコピーする。readPNGは既定RGBA8で、チャンネル指定は1～4。writePNGはグレー、グレー＋α、RGB、RGBAの8bitに対応。16bitやfloatのPNG保存には事前に明示変換する。
- convertToのスケールとオフセットは値域変換のみ。整数への変換は最近接丸め（中間はゼロから遠い側）と飽和、NaNは0。色空間の線形化やαの乗算は行わない。

## API一覧

|分野|関数と挙動|
|---|---|
|配列|splitChannels、mergeChannels、convertTo、addWeighted、absDiff、copyTo|
|色|cvtColorとColorConversion。RGB/BGRからグレー、赤青交換、グレー展開、α追加・削除。追加するαは整数の最大値または浮動小数1|
|統計|statisticsはチャンネル別の最小・最大・平均・母標準偏差・対象数。空選択はcount=0。histogramは8bitの指定チャンネル|
|階調とマスク|equalizeHist、binaryMask、adaptiveMeanThreshold。8bitの局所しきい値は丸めた平均からオフセットを引く|
|フィルタ|filter2D!出力型 は奇数幅・高さの相関演算。gaussianBlur、boxBlur、medianBlur、sobel、canny|
|形態学|morphologyとMorphology.erode、dilate、open、close、gradient。矩形の横・縦半径を指定|
|幾何変換|resize、warpAffine、warpPerspective、remap。Interpolation.nearest または linear|
|領域|connectedComponents(4 または 8)、integralImage、rectSum、distanceTransform|

フィルタはROIの外側を参照しない。Border は constant、replicate、reflect、reflect101、wrap に対応する。既定は平滑化とSobelがreflect101、形態学・メディアンがreplicate、ワープがconstantのゼロ。RGBAもチャンネルごとに処理する。透明境界の色漏れを避ける場合はあらかじめ乗算済みαへ変換すること。Cannyは8bit単チャンネルで、平滑化を自動では行わない。

行列は行優先の入力→出力変換。remapは出力座標ごとの入力座標(x,y)をMat32fの2チャンネルで指定する。距離変換は最寄りのゼロ画素までのユークリッド距離で、ゼロ画素なしは正の無限大。連結成分は背景0、前景1から走査順。regionsには前景のみを収録し、面積、外接矩形、重心を返す。積分画像は左端と上端にゼロを1列・1行追加する。

## メモリの再利用

```d
FilterWorkspace workspace;
auto kernel = gaussianKernel(3,1.0);
Mat8 dst;
workspace.separableInto(gray,dst,kernel,kernel);
```

横方向の結果と縦方向の累積にはdoubleを使用。作業領域と出力を繰り返し再利用できる。同一のworkspaceを複数スレッドから同時に操作しないこと。

`import kiriscope.compute;` で既存のVideoPipeline.upload(Mat8)とdownloadTo(ref Mat8)を使える。RGB8とRGBA8で連続配列なら既存の転送経路に直接渡し、非連続のROIは再利用可能な中間画像を経由する。CPU関数は自動でGPU実行に切り替わらない。

## 検証

[領域検出の実行例](../examples/regions.d) は入力PNGと出力PNGを引数に取る。Dの単体テストは dub test --compiler=ldc2。Windowsでの比較はx64開発シェルから [benchmarks/foundation.ps1](../benchmarks/foundation.ps1) を実行する。vcpkgのOpenCVとlibpngが必要。結果はbuild/foundation.csvに出力する。

[測定CSV](../benchmarks/foundation.csv) はCore i7-13700KF、LDC 1.43.0、OpenCV 4.12.0のCPU比較。固定シードのRGB画像とそこから作ったグレー・二値画像を使用。17×13、257×191、640×360。OpenCVは1スレッド、Kiriは直列。ウォームアップ後に交互に5回実行した中央値で、出力確保を含み比較用の型変換とファイル入出力を除く。各処理の出力を全要素照合した。連結成分はSAUFのラベル画像、アフィンは小数平行移動、Sobelは横方向、CannyはL2で比較。領域の統計値は別途Dの単体テストで検証した。

各サイズとも16処理中14処理で一致。線形リサイズとガウシアンは最大1階調差。任意の入力・型での完全一致は保証しない。640×360ではリサイズ、ワープ、ボックス平滑化などでOpenCVが高速。今回の比較にGPU実行や動画デコードは含まない。
