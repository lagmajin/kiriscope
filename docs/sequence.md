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

## 複数時点と差分の扱い

- `reidConsensus(best, second, appearance, weight)` は上位 2 時点の平均と別の特徴量のコサイン類似度を混合する。weight は別特徴の比率。確率ではなく順位付け用で、自動採用のしきい値は素材ごとに評価する。
- `MatteBanks!T` は呼び出し側が確保した 2 組の状態ハンドルを切り替える。初回は inputs(zero) で初期値を渡し、outputs() へ書き込み、同期実行の成功後だけ commit() する。シークやクリップ変更時は reset() する。解放、非同期同期処理、解像度変更時の再確保は呼び出し側が行う。
- `doc.encodeDelta()` は KMA2 を出力する。各キーは直前の同じ時刻のマスクを参照し、新規キーはゼロから始める。変更区間の開始位置・長さ・新しいバイト列を格納し、大きい場合は全画面に切り替える。キー一覧は版ごとに保存するので削除も復元できる。従来の encode() は KMA1 を出力し、decode() は両形式を受け付ける。既定の復元制限は 1 面 64 MiB、マスク新規割当分の累計 1 GiB。履歴管理用のメモリは別途必要。
- `recoverBackground` は parallaxRGB の出力と位置合わせ済みの補助 RGB・深度画像を受け取る。元の valid が 0 の画素だけを置換し、その数を返す。元画像の有効範囲を示す valid は変更しない。tolerance は手前の画素を除外する深度の許容差。maxEdgeError が非負なら、左右 32 画素までの穴の縁で平均 RGB 差が許容内となる側が必要。位置合わせと補助画像の品質は呼び出し側に依存する。
