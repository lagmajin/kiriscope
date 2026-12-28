# 動画処理の D API

`import kiriscope;` で利用可能。モデルや推論ランタイム、動画のデコードは呼び出し側で用意する。

~~~d
import kiriscope;

float[] first = [1f, 0f], recent = [.9f, .1f], candidate = [.8f, .2f];
auto threshold = reidThreshold(first, recent, .08, .55, .90);
bool match = descriptorCosine(recent, candidate) >= threshold;
auto ratio = matteScale(3840, 2160, 960);
assert(ratio == .25f);

ubyte[] rgb = [255,0,0, 0,0,255];
ubyte[] depth = [255,0];
auto frame = parallaxRGB(rgb, depth, 2, 1, 0);
assert(frame.holes == 0);

auto doc = MaskArchive(2, 1, 12, 1);
MaskRevision key = MaskRevision("マスクを追加", 4, 4);
key.keys[4] = depth.idup;
doc.revisions ~= key;
auto restored = MaskArchive.decode(doc.encode());
assert(restored == doc);
~~~

- descriptorCosine は同じ次元の非ゼロ有限ベクトル用。reidThreshold は参照間のコサイン類似度から余裕を引き上下限に収める。値は例でありモデル固有の校正が必要。
- matteScale は長辺を基準に 1 以下の比率を返す。出力のサイズは呼び出し側で管理する。
- parallaxRGB は RGB8 と近いほど白い同寸法の深度を入力とし、shift × (正規化深度 − pivot) を整数画素に丸めて横移動する。衝突は手前を優先。穴は遠い側の端で補完し、行全体が空なら元の行を使う。valid は補完画素で 0、直接投影できた画素で 255。
- MaskArchive はローカル向けの試験形式 KMA1。各コマンド後の全キーを 8 bit で保存する。cursor は適用済み件数で、残りは Redo 対象。初期状態は空とし、読み込み後のキャッシュ再構築と保存基準の設定はアプリ側で行う。データ量は履歴中の総キー数に比例する。安全なファイル置換、破損検出用チェックサム、プロジェクト全体の保存は含まない。
