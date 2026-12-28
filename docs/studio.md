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
