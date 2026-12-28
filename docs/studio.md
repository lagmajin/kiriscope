# ArtifactStudio 由来の画像処理

ArtifactCore d66e511 の CPU 処理を D に移植。import kiriscope で利用できる。Qt と OpenCV は不要。作業領域はスレッドごとに確保して再利用する。

## クロマキー

```d
KeyWorkspace key;
StudioKey params;
key.apply(src, dst, width, params);
```

同じ長さの別々の float 配列に RGBA または BGRA を格納する。YCbCr 色差、輝度、マットのクリップ、細部復元、色かぶり除去、チョーク、ぼかし、ライトラップ、乗算済みαとストレートα、確認表示に対応する。

## マスク編集

RotoContour.insertAfter(0, pos) で頂点を追加し、返された ID を次の挿入位置や removeVertex に使う。channel(id, VertexChannel.position) の put、erase、sample で時刻ごとの位置を編集する。incoming と outgoing は頂点に対する相対ハンドル。時間補間の bezier は元実装と同様に線形にフォールバックする。

segmentsAt(t, segments) の戻り値を始点にして PathWorkspace.sample(start, segments, dst) で単一輪郭を等距離に再標本化する。三次曲線は各8分割。morphMask(a, b, 0.5f, dst) は短い方の点数まで補間し、閉じるかどうかを返す。描画とラスタライズは呼び出し側で行う。

## NCC 追跡

```d
auto inner = StudioBox(128, 128, 8, 8);
auto outer = StudioBox(128, 128, 20, 20);
NccWorkspace tracker;
auto m = tracker.track(prev, next, 256, inner, outer, true);
advanceBoxes(inner, outer, m);
```

幅256の float BGRA 画像を想定。矩形は中心と半幅・半高さで指定する。末尾の true はサブピクセル補間を有効にする。有効かつ信頼度が0.3を超えると両矩形を移動する。無地のテンプレートでも OpenCV 互換動作で信頼度1になり得る。遮蔽や無地の判定は別途必要。

[比較条件と結果](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/core_port.md)

## マスク・平面追跡・手ぶれ補正・色と合成

[studiofx.d](../source/kiriscope/studiofx.d) の API は import kiriscope で使える。画像は行間の余白なし。別バッファを使う場合は領域を重ねない。

```d
RotoFilter filter;
filter.apply(coverage, width, 7, -3, 0.85f);
StudioLevels(20,235,1.2,4,248).apply(rgba, corrected);
studioComposite(base, corrected, dst, StudioBlend.overlay, 0.73f);
```

- coverage は 0〜1 の float。順にフェザー半径、拡張量（負は収縮）、不透明度。0.5px を超える半径は切り上げて上限64。端を複製する縦横のボックス平均と正方形の最大・最小フィルタ。作業領域を再利用するので並列処理ではスレッドごとに用意する。
- StudioLevels は入力黒・白、ガンマ、出力黒・白。黒白点は0〜255で指定し、float RGBA の RGB のみに適用する。studioComposite はストレート RGBA。元関数に合わせ上層のαは自動乗算しない。最後の引数に上層α込みの一定の不透明度を渡す。画素ごとに異なる上層αを使うときは画素単位で渡す。
- 平面追跡だけ [OpenCVアダプター](../native/studio_plane.cpp) を使える。OpenCV core、imgproc、video、calib3d とリンクして共有ライブラリにし、kiriFlow と kiriFit をそれぞれ PlaneBackend.flow と fit に設定する。ロード例は[比較コード](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/studio_fx.d)。アダプターを使わず同じ C ABI の関数を提供してもよい。

```d
auto result = trackPlane(backend, prevGray8, nextGray8, width, corners, 3);
if (result.valid) corners = result.corners;
```

四隅は投影対象。特徴点は画像全体から最大500点選ぶ。四隅の内側だけに追跡を限定しない。インライア4点以上かつ比率15%以上で有効。無効時は行列を使用しない。

```d
motions[i] = estimateCamera(previousPoints, currentPoints);
smoothCamera(motions, smoothed, 9, false);
stabilizeRGB32(inputPixels, width, outputPixels, outputWidth, smoothed[i]);
```

対応点は MaskPoint 配列を4組以上渡す。全時刻の CameraMotion が揃った後に別配列へ平滑化し、uint の RGB32 を逆変換して画面端を複製する。smoothCamera の末尾を省略すると元の拡大率の和に1を加える挙動を再現する。静止時に等倍を保つには false を指定する。映像の読み書きと特徴点の対応付けは呼び出し側で行う。

[速度と精度の比較](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/studio_fx.md)

## カーブ・色相・ホワイトバランス・3ウェイ補正

入力は0〜1のストレート float RGBA。各補正はαを保持する。

```d
auto master = StudioCurve([MaskPoint(0,0), MaskPoint(.5,.62), MaskPoint(1,1)]);
master.apply(src, dst);
HueShift[6] bands;
bands[2] = HueShift(-10, -5, 0);
HueShift(35, 20, -5).apply(src, dst, bands);
auto white = StudioWhite.grayWorld(src);
white.tint = .1f;
white.apply(src, dst);
StudioWheels wheels;
wheels.lift[0] = .03f;
wheels.gamma[1] = .95f;
wheels.gain[2] = -.04f;
wheels.apply(src, dst);
studioComposite(src, top, dst, StudioBlend.stencilLuma, .73f);
```

- 各例は独立。カーブは x 昇順、同じ x は不可。端点の外は一定、区間は線形。第3引数に RGB 別の StudioCurve[3] を渡すとマスターより先に適用する。
- HueShift は度、彩度増減率%、明度加算%の順。マスター適用後の色相で赤・黄・緑・シアン・青・マゼンタの6帯域を選ぶ。
- grayWorld は透明画素を含めた平均を使い緑を基準にする。gain を直接指定してもよい。3ウェイは暗部の加算、全域のガンマ、明部のゲイン増分、彩度、コントラスト、明るさの順。元の計算に合わせ中間調ガンマは全域で評価する。
- StudioBlend は計34モード。追加分は divide、pinLight、vividLight、linearLight、hardMix、classicBurn、linearDodge、classicDodge、classicDifference、hue、saturation、color、luminosity、dissolve、dancingDissolve、stencilAlpha、stencilLuma、silhouetteAlpha、silhouetteLuma。元の CPU 実装に合わせ dissolve 2種は乱数なしで同じ動作。ステンシルとシルエットは下層の RGB を保ちαだけを変更する。

## Dだけで平面追跡する

```d
auto r = trackPlaneNative(previousImage, currentImage, corners, 3);
if (r.valid) corners = r.corners;
```

[plane.d](../source/kiriscope/plane.d) は同サイズの Image 2枚（グレーまたはRGB）から画像全体のコーナーを最大240点選ぶ。ピラミッドLKの往復誤差1.5px以下の点で、固定シードのRANSACと最小二乗法による再推定を行う。第4引数は射影誤差の許容値（px）。OpenCV アダプターは不要。動く前景と背景が別々の平面にあるときは異なる平面を選び得る。元の挙動が必要な場合は trackPlane と OpenCV アダプターを使う。

[比較結果](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/grade.md)

## 領域指定・複数平面・基準フレーム補正

```d
auto roi = trackPlaneNative(prev, next, quad, 1.0, true);
auto models = trackPlanes(prev, next, quad, 3, 1.0);
auto chosen = selectPlane(models, roi, 4.0);

auto anchor = PlaneAnchor(first, quad);
foreach (frame; subsequent) {
    auto step = anchor.update(frame, 8, 2.0, 8.0);
    if (step.valid) quad = step.corners;
}
```

- quad は外周順の4頂点。領域指定は特徴点の中心を内部に限定する。LKのパッチは境界外も参照し得る。単一の指定平面だけを追うなら roi をそのまま使える。
- trackPlanes は推定した平面のインライアを除いて再推定する。上限1〜16、2枚目以降は8点以上必要。結果の順序は物体IDを表さない。selectPlane は同じ quad の投影同士で平均距離を比較する。例では4pxを超えた場合は無効。領域ごとに別のアンカーを保持する。
- PlaneAnchor は初回画像を保存し、指定間隔または逐次追跡失敗時に初回からの変換を再推定する。8点以上、信頼度0.55以上、各頂点が予測位置から指定距離以内なら corrected が true になる。更新失敗時には最後の成功座標を保持する。matrix は補正時は初回、それ以外は直前成功時が基準。継続利用には corners を使う。長い遮蔽後の再識別は行わない。
- x86-64 の LK は x・y の残差積を倍精度SIMDで加算し、参照窓の補間結果を中心差分で共有する。

## ホワイトバランスと合成の融合、GPU

```d
import kiriscope.compute : Context, Backend;
auto wb = StudioWhite.grayWorld(top);
gradeComposite(base, top, dst, wb, StudioBlend.multiply, 0.73f);
auto ctx = Context.open(Backend.vulkan, "build/kiri_vk.dll");
scope(exit) ctx.close();
ctx.gradeComposite(base, top, dst, wb, StudioBlend.multiply, 0.73f);
auto plane = trackPlaneNative(prev, next, quad, 2.0, true, ctx);
```

CPUは通常・乗算・スクリーン、GPUは34モードに対応。ストレート float RGBA の上層に色補正とクランプを施して合成する。上層α込みの不透明度を渡す。LDC x86-64 は4成分の SIMD、それ以外はスカラー経路。自動ゲインの算出はCPUで別途行う。

GPU は Backend.vulkan、Backend.directX12、Backend.cuda に対応。DLL は新しい演算番号12に対応した版に再ビルドする。[ビルド例](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/build_studio_gpu.ps1)。1回の上限は16,776,960画素で、デバイスのバッファ上限にも従う。同期転送を含む。追跡では特徴点スコア、ピラミッド生成とLKの往復追跡をGPUに渡し、領域選別、RANSAC と補正判定はCPUで行う。Context は呼び出しごとに同じ作業領域を再利用するので並行共有しない。

[実写・既知変形・フルHD比較](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/planes.md)


## GPU常駐の色補正・累積合成

```d
import kiriscope.compute : Context, Backend, ResidentGrade;
import kiriscope.studio : MaskPoint;
import kiriscope.studiofx;
auto ctx = Context.open(Backend.cuda, "build/kiri_cuda.dll");
scope(exit) ctx.close();
auto layer = new ResidentGrade(ctx, width * height);
auto wb = StudioWhite.grayWorld(top);
auto curve = StudioCurve([MaskPoint(0,0), MaskPoint(.5,.6), MaskPoint(1,1)]);
StudioWheels wheels;
wheels.gamma[0] = 1.1f;
layer.configure(StudioBlend.multiply, .73f, &wb, curve, &wheels);
layer.base(background);
layer.foreground(top);
layer.apply();
layer.foreground(nextTop);
layer.apply();
layer.download(dst);
```

- 前景と背景はストレート float RGBA。apply は背景を結果で上書きする。別フレームを独立に処理する場合は base で背景を入れ直す。上層α込みの不透明度を指定する。foreground は前景を入れ替え、設定を保持する。自動ホワイトバランスの係数は必要に応じてCPUで再計算する。
- configure は設定をコピーする。前景が読み込み済みの場合は256バイトの設定だけを更新する。ホワイトバランス、マスターカーブ、3ウェイ、合成の順で1回の同期ディスパッチ。各補正は省略できる。カーブは float に変換後も横座標が厳密に昇順の最大20点。合成は StudioBlend の34モード。ctx.reset で作業領域を回収し、既存のハンドルを無効にする。
- Vulkan、DirectX 12、CUDA のDLLは新しいシェーダーとともに再ビルドする。デバイス側は2画像とヘッダーの領域を使用し、別途転送用の作業領域が必要。

## GPU版LKと複数平面ID

```d
import kiriscope.plane : PlaneIdentities, PlaneAnchor;
auto flow = ctx.planeFlow(prev, next, points, 1.5);
auto ids = new PlaneIdentities;
ids.add(100, first, quadA);
ids.add(101, first, quadB);
foreach (frame; subsequent) {
    foreach (r; ids.update(frame, ctx)) {
        if (r.visible) process(r.id, r.corners);
    }
}
```

planeFlow は 11×11、最大4階層、最大30反復。GPU上で点ごとに1グループを割り当て、順逆方向にLKを実行し、CPUで往復誤差を判定する。縦横14以上、最大65535点。planeFlow ではピラミッドをCPUで生成する。trackPlaneNative、trackPlanes、PlaneAnchor に Context を渡した場合は新しい pyramidFlow を使う。

PlaneIdentities は初期の四隅を外周順で登録する。初期領域から8×8の輝度パターンを保持し、通常時は領域内のLKと類似度で更新する。hidden と tentative の間は最後の成功座標を保持する。再探索では平行移動と射影変換を照合し、2フレーム連続で一致した時に recovered となる。類似した候補や重複した位置は保留または棄却する。無地や同じ柄、大きな回転・拡縮、部分的な画面外では復帰を保証できない。再探索はCPUで全画面を走査する。

単一平面では anchor.updateAdaptive(next, 2, 8, ctx, 12) を使える。初期8、低信頼・急移動時は2、安定時は上限まで延長。末尾は上限、既定12。attempted、corrected、nextInterval で再照合の状況を確認できる。初回画像自体は更新しない。固定8は anchor.update(next, 8) で利用可能。

[常駐処理・LK・遮蔽復帰・補正間隔の比較](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/studio_resident.md)

## 連続フレームで画像ピラミッドと追跡点を再利用する

```d
import kiriscope.compute : ResidentLK;
import kiriscope.tracking : FlowResult;
auto stream = new ResidentLK(ctx, width, height, points);
stream.start(firstGray);
foreach (gray; remainingFrames) stream.advance(gray);
auto flow = new FlowResult[points.length];
stream.download(flow);
```

- 入力は行の余白なしの8bitグレー。各辺14画素以上、最大2²⁶画素、1〜65535点。元画像を含む最大4階層。σ=1、7×7の重みで2画素おきに縮小し、各階層を8bitへ丸める。初回の画像・座標と以降の新規画像を転送する。現在と直前の2組をGPUに保持し、読み戻しは任意。ホスト上の全フレームを連結する必要はない。
- advance は往復誤差1.5px以下の位置を次の入力へ反映する。失敗時は直近の位置を保持し、次のフレーム対で再試行する。download は直近の結果を返す。found が false の位置を採用しない。中間フレームの結果が必要なときはその都度 download を呼ぶ。固定格子で調べる場合は advance(gray, false)。同じ点数で座標を指定し直すには resetPoints を使う。
- 1グループ1点が既定。コンストラクター末尾に true を渡すと2点ずつ処理し、各128スレッドで13×13の補間値を共有する。検証機では同期の増加を補う短縮が得られなかった。独立した画像対には ctx.pyramidFlow(grayImageA, grayImageB, points) が使える。平面推定では点群が入れ替わるのでこの独立ペア経路を使う。
- バックエンドは3種類ともDLLの再ビルドが必要。同期呼び出しで、reset または close 後はストリームを再作成する。

## 変形した平面の復帰と色補正の自動融合

PlaneIdentities は初期の特徴点を最大96点保存する。平行移動の類似度が0.98を下回ると、回転5段階と拡縮3段階の局所輝度パターンを照合し、RANSAC、逆写像による位置合わせ、LKによる再推定を行う。より高い類似度が得られた候補を2フレームで確認する。探索中のCPU負荷が高い場合や平行移動だけを想定する場合は allowProjective=false を指定する。

ResidentGrade の base と foreground を設定後、次の呼び出しで補正をまとめて1回で実行する。

```d
layer.compose(StudioBlend.color, .73f, &wb, curve, &wheels);
```

通常の configure と apply に分けても同じ。補正順序はホワイトバランス、マスターカーブ、3ウェイ、合成。未指定の処理と既定値のホワイトバランス・3ウェイは省く。ステンシルαとシルエットαでは色補正を使わない。同じ設定では制御データを再転送しない。入力は0〜1のストレートRGBA。各モードの丸め差は[検証資料](https://github.com/lagmajin/ArtifactVisionLab/blob/main/experiments/results/tools/rolling_lk.md)を参照。

## Local support, recovery search and mask propagation

Set `PlaneIdentities.localSupport = true` before update to add nine local LK samples with round-trip, neighbor and initial appearance checks. This favors center continuity and can keep an occluded target alive for extra frames. Leave disabled when false acceptance is more costly. Pass an open GPU context to `update(frame, ctx)` to offload descriptor scoring and coarse translation search. Descriptor extraction, geometry, final checks and ID confirmation still run on the host. Rebuild the matching native library and shaders together.

`trackSegmentedPlane(previous, current, corners, mask, observed, 2, ctx)` takes one full-size byte per pixel (0 background, 255 foreground). Use null for an unavailable current observation. The previous mask restricts feature selection. An observation also restricts flow endpoints and clips the projected coverage. Check `.plane.valid` before using the warped mask. Supply masks from the editor or a segmenter. A single homography assumes planar motion.

## Spatial pipeline

`ctx.upload(gray).gaussianBlur.edges.threshold(60).download()` uses a radius-three Gaussian at sigma 1. Keep intermediate nodes lazy for two dispatches. Explicit execution materializes intermediate results. The second pass shares a vertical blur tile including a one-pixel halo for Sobel. GPU paths retain intermediate quantization. CPU and GPU arithmetic near a rounding boundary can flip a threshold decision.

## Tracking and transfer options

- Enable both `PlaneIdentities.localSupport` and `refineSupport` to search ±8 pixels around the local prediction (or the last center on a miss). The score combines the first patch, the last accepted patch and displacement. An ambiguous second peak can veto the local proposal. This can increase false accepts during occlusion.
- Set `verifyRecovery` independently for a 13×13 appearance check before accepting a re-entry candidate. It does not guard an uninterrupted visible track. The three flags default to false.
- `new MaskPlaneStream((size_t t) => masks[t])` accepts frame-indexed binary masks, one byte per pixel, for one object. Call `next(previous, current, corners, gpu)` on consecutive pairs starting with frames 0 and 1. A null or empty mask breaks continuity. Check `.plane.valid` and call `reset()` on seek. The default geometry check rejects edge length ratios outside 0.7–1.4. SAM inference is external. See ArtifactVisionLab experiments/run_samplane.ps1.
- For grayscale IO try `ctx.uploadPackedGray(im).gaussianBlur.edges.threshold(60).downloadPackedGray()`. The host payload is rounded up to a multiple of four bytes. Two extra GPU passes use temporary device storage. Keep ordinary resident intermediates between the endpoints. Rebuild all native backends before use.

## Camera motion, live segmentation and partial video updates

Set `PlaneIdentities.bridgeGaps` before the first frame for targets fixed to the scene. One global homography advances a separate position estimate for all IDs. A camera candidate uses its own center-patch check and two consistent positions. The existing `verifyRecovery` check applies only to the general search path. When initial similarity is below 0.82, ordinary visible results are reported as tentative for the first eight updates while internal tracking continues. A moving foreground or parallax can invalidate the camera estimate. The option defaults to off.

For a live SAM producer use `auto reader=new BinaryMaskReader(pipe,w,h);` and `auto stream=new MaskPlaneStream(&reader.readFrame);`. Supply an ordered binary stream with exactly w×h bytes per mask. Use a fresh reader per clip. The producer runs separately and blocks when the pipe fills. The consumer waits for the next mask and rejects truncated input. Set `stream.useMaskBounds=true` to derive the quad from the preceding observation. The PyTorch example is in ArtifactVisionLab experiments/live_masks.py.

For fixed RGB8 or RGBA8 curves and optional Gaussian blur, create `new ChangedRowsVideo(ctx,w,h,channels,lut,sigma,straightAlpha)` once and call `process(frame)` sequentially. Copy the borrowed output if retaining it. Rows are compared automatically, including alpha. At most one band is transferred per update. This trades three host frame buffers and comparison work for fewer GPU rows. Use the regular VideoPipeline for frequent full-frame changes or temporal filters. Context reset invalidates both paths.

## Local rescue, sparse segmentation and automatic video updates

- `PlaneIdentities.rescueMotion` requires localSupport. If local support and the regular planar step both fail, search ±16 pixels using the last patch, the runner-up margin and the original descriptor. `rejectLookalikes` independently holds publication as tentative when the center 5×5 mean changes by more than 28 gray levels or leaves the image. Tracking continues internally. Both default to false. Exposure changes can veto real matches.
- `interpolateMask(left,right,w,h,t)` expects binary masks and a fraction in [0,1]. It returns 0/255 coverage after aligning centroids and blending signed grid distances. Interior results are empty if either endpoint is empty. Split on cuts or ID changes. Requires a future observation. ArtifactVisionLab run_sparse_masks.ps1 samples SAM 2.1 keyframes, including the final frame.
- `ChangedRowsVideo.processAuto(frame,0.75)` retains an immutable RGB8 or RGBA8 input. Pass a decoder-owned immutable frame whose backing memory stays alive. Never cast a recycled buffer to immutable. The default switches to a full pass at 75% of rows including blur margins. Unchanged frames reuse the output. The returned slice is borrowed until the next update. For mutable frames use process, which keeps its own copy. The cutoff is a heuristic.

## Tracking cost, exposure and device calibration

Enable `PlaneIdentities.fastMotion` alongside localSupport and bridgeGaps to refresh the ROI anchor every fourth update and on local failure. During loss, camera proposals get a ±4 pixel search and a hidden ID retries the full search every third frame. Tentative confirmations are still evaluated immediately. This may miss brief returns. `normalizeExposure` independently estimates an additive offset against the first registration image from every 31st gray sample. It requires majority agreement. Strong camera changes, clipping and spatially varying light may invalidate this assumption. Both flags default to false.

For adaptive key masks, select frame zero and call `MaskCadence.select(previousRGB,currentRGB,width,height,isLast)` for every subsequent RGB8 pair. Create a new cadence per clip. It accumulates a sampled tile change score until budget or maxGap is reached. Use the actual key indices for interpolation. The example in ArtifactVisionLab run_cadence.ps1 uses an offline planning pass.

Call `ChangedRowsVideo.calibrate(immutableSample)` outside playback on the active context. It measures full versus band processing for this format, resolution and filter. The default processAuto overload uses the chosen transfer fraction. The explicit cutoff overload overrides it. Inspect measuredCandidate, estimatedFractionSaved and fullThreshold. Gains of at most 4% on the uniform calibration grid leave the cutoff at 0.75. This is a heuristic. Calibration invalidates the borrowed result and forces the next frame to refresh all rows.

## Local exposure, per-object scheduling and persistent profiles

- Set `PlaneIdentities.localExposure` for grayscale gain and spatial offset correction against the first registration frame. This takes precedence over normalizeExposure. A percentile ratio estimates gain. Median residuals with local agreement are interpolated on a 48-pixel grid. This is a tracking proxy, not a physical exposure reconstruction. Camera motion, local occlusion and saturation can bias the estimate. Default off.
- Keep one `ObjectCadence` per ID. Infer frame zero and call select with consecutive RGB8 frames, width, height, a half-open integer detection box, and the last-frame flag. A zero box requests immediate inference. The optional smallFraction limit (e.g. 0.06) caps gaps at two frames for small boxes. Reset on cuts and ID changes. ArtifactVisionLab run_object_slots.ps1 uses cached detections, independent SAM states and mask interpolation.
- On a new ChangedRowsVideo, try `loadProfile(path,deviceId,driverVersion)`. On a miss call calibrate with a representative immutable frame, then `saveProfile(path,deviceId,driverVersion)`. Use a writable local path per configuration. A miss leaves existing settings intact. The caller supplies the actual device ID and driver. The local file contains both plus backend, dimensions, channel count, curve, sigma, alpha mode and version. Do not publish it. Saving uses a temporary sibling and rename. CRC32 checks for accidental corruption. Remeasure when workload or kernel behavior changes.
