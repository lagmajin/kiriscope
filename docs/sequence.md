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

## 遮蔽直後の判定と局所位置合わせ

- `matchLocal` は同寸法のグレー8bit画像を使う。参照点の正方形パッチを対象側の予測位置付近で整数画素探索する。既定は半径5、探索幅は各軸±4。error は平均絶対差、alternative は最良位置の周囲3×3を除いた最小値。候補がない場合は無限大。
- `confirmReturn` は次の可視点から現在へ逆向きに照合した結果と、そこから次のフレームに戻した結果を受け取る。現在と次の予測座標、次と次々フレームの可視フラグも渡す。往復の平均誤差がそれぞれ32以下、代替候補との差が3以上、現在のずれ3 px以内、次のずれ1.5 px以内で両フラグが真なら候補とする。2枚先までの情報が必要な実験用判定。孤立した可視点を除くかは呼び出し側で決める。
- `refineGaps(target, aux, width, height)` は同じ視差量と基準深度で投影した2画像を受け取る。補助画像は先に大域的に位置合わせする。穴の遠い側の縁から水平区間ごとにずれを探索し、改善が見込める場合だけ target.rgb を更新。元の投影に由来する valid と fillDepth は変更しない。画面端の穴や参照不足の区間は従来の補完を維持する。戻り値は書き込んだ画素数。

## 遮蔽をまたぐ特徴量と補完画像の履歴

- `ViewMemory.remember(frame, feature)` は時刻順に信頼できるベクトルを渡す。初回を固定し、4 枚以上離れ、既存との最大コサイン類似度が 0.98 以下のものを最大 5 件追加して巡回する。score は最大類似度、空なら −1。別対象や巻き戻し時は新しいインスタンスを作る。patchFeature はグレー 8 bit の 9×9 を平均中心化し、端や低コントラストで空を返す。
- `recoverInMask` は予測点が 8 bit マスクの 128 以上ならそのまま返し、外側なら周辺のマスク内でしきい値を満たす最も似た点を探す。found は点の同一性を保証しない。
- `stabilizeGaps` は同一静止画から生成した連続する視差フレームで使用する。前回と今回のシフトを渡すと、欠損部の深度と色が近い場合だけ前回と平均する。stationaryOnly=true なら整数投影先が不変の画素だけを対象にする。シーン変更時には履歴を捨てる。
- `applyGapRGB` は同じサイズの推論済み RGB8 を受け取り、valid が 0 の画素にだけ適用する。weight は推論結果の比率で、既定の 1 は置換、0.5 は均等混合。推論モデルとランタイムは含まない。

## 誤採用の抑制と補完元の保護

- `verifyGap` は次の可視画像との往復照合を行う。保存特徴との最高類似度が 0.6 以上、両方向のパッチ平均絶対差が 24 以下で、往復後の座標ずれの二乗が 2 以下のときに通す。requireUnique を有効にすると逆方向の次点との差も 3 以上必要。次々フレームの可視確認は呼び出し側で行う。
- `maskSupport` は周辺の前景割合を返す。既定は 5×5、画像端で窓を切る。`refineMaskPoint` は前景が 6 割未満の候補を各軸 ±3 px 探し直す。マスク内で前景割合が 6 割以上、保存特徴との類似度がしきい値以上の位置に限る。見つからなければ found は false。
- `recoverBackground` と `refineGaps` の末尾に同寸法のゼロ初期化した recovered 配列を渡すと、書き込んだ位置を 255 にする。同じ配列で複数操作の補完先を累積できる。各フレームで新しく用意し、元の valid とは別に保持する。`inpaintKeep(valid, recovered)` の戻り値を合成用の有効性マスクにすると、直接投影した色と補助画像から復元した色を保護できる。
- `clampGapFlicker` は前後の未処理 RGB と 3 枚の有効性マスクを使い、共通欠損位置の現在値だけを前後の範囲に制限する。前後の平均絶対差が tolerance を超えるとスキップ。戻り値は変更画素数。1 枚先の参照が必要で、カットをまたいで適用しない。

## キーイングと時間方向の補正

- greenKey(pixel, screen) は同じ色空間の 0〜1 RGB を受け取り、緑優勢の背景から α と乗算済み前景色を返す。合成時は前景に (1−α)×新背景を加える。黒点と白点は α に適用し、despill は残った緑の超過分を抑える。緑色の被写体には不向き。
- adaptiveDepth(current, history, localRange) は正規化深度と位置合わせ済み履歴、近傍の最大深度と最小深度の差を取る。呼び出し側で往復フローや輝度の不一致を除外する。
- projectAlpha(a, pixel, lo, low, hi, high) は近傍の α 両端とその RGB から色を線分に射影し、α の変更量を ±0.2 に制限する。局所色が不均一だと誤差が増えるため実験用。
- confirmAfterGap(gap, nextVisible, similarity, threshold) は可視に戻った観測の採否を返す。直前の連続不可視数が 5 以上で次も不可視なら類似度で判定する。次フレームがないときは呼び出しを省く。出力のみに適用し履歴は元の観測で更新する。

## 背景の照明むらと境界の扱い

- cyanGreenAlpha(pixel, low, high) は正規化RGBで緑からシアンまでを抜く。緑と赤の差、緑と青の差に0.25を加えた値の小さい方を使う。スタジオ写真での試行値は low=0.15、high=0.25。シアンの衣装にも反応するので背景と前景の両方で調整する。
- boundaryDepth(current, history, localRange) は差が0.025未満なら履歴を70%混ぜる。その他は adaptiveDepth と同じ。残像を避けたい場合は従来方式を使う。
- plateOpacity(pixel, background) は既知の背景と値域内の前景で説明可能な最小αを返す。同じ合成空間の0〜1 RGBを渡す。背景が正確に位置合わせされた場合に限り max(推定α, 下限) で補正する。量子化や露光差にも注意。
- pairedScore(memory, first, second) は2枚の特徴を同じ保存特徴と比較し、低い方のコサイン類似度を保存特徴間で最大化する。記憶や入力が空なら−1。両特徴と登録特徴の次元を揃える。追加判定は任意で、未来フレームが必要。

## 時間安定化と位置ずれ

- stableKey(alpha, previous, rgb, prior) は現在のα、前回の処理済みα、現在と前回の正規化RGBを同じ位置で比較する。α差が0.16、または色の成分差が0.06を超えたら現在値を返す。それ以外の履歴重みは0.65。先頭やカットでは履歴を使わない。
- resetDepth(current, history, localRange) は幅0.08以上の深度境界で差が0.01以上なら履歴を切り、他は boundaryDepth に従う。位置合わせと信頼度判定は呼び出し側で行う。
- robustOpacity(pixel, plates) は候補背景ごとのα下限の最小値。正しい背景を含む範囲だけを渡す。1画素のずれなら3×3を例に、max(推定α, 下限−0.02) とする。0.02は実験値。
- relativeReid(local, recent, initial, gain) は基準スコアに gain×(直近の類似度−初期の類似度) を加え、±1に収める。既定の係数は0.25。採用判断としきい値の校正は呼び出し側で行う。

## 動き補償と背景の位置合わせ

- matchPlate(current, reference, width, x, y, w, h, radius, step) は同寸の密なRGB8画像を受け取り、現在の矩形に対する参照画像の整数変位を返す。参照位置は現在位置に戻り値を加算する。矩形の四方に radius 分の余白が必要。step は矩形内の標本間隔。RGB絶対差の和が同じなら移動量の小さい方を優先する。平坦部、回転、大きな前景に注意。キーの履歴には参照位置のRGBと処理済みαを stableKey に渡す。
- balancedDepth(current, history, localRange, cutoff) は深度境界での履歴棄却しきい値を選択できる。正規化深度、位置合わせ済み履歴、3×3の最大最小差を使用。既定値0.016は実験値。呼び出し側で不整合な履歴を除外する。
- cropConsensus(local, portrait, square, weight) は局所特徴と、縦長・正方形の2領域の類似度平均を混合する。既定の領域平均の重みは0.25。モデルの推論と採用しきい値の調整は呼び出し側で行う。

## 小数座標、回転、特徴の集約

- halfPlate は matchPlate の整数変位の周囲9候補を0.5画素刻みで比較する。ブロック内の標本間隔は2画素。samplePlane は境界を端に固定する双線形補間で、密な単一平面または stride と channel を指定したRGBなどに使う。参照画像と履歴を同じ座標で読む。データは有限値で初期化する。
- PlateTransform.make(角度, 倍率) は画像中心を固定し、現在から背景への座標を map で求める。度単位で画像の下方向を正のYとする。registerPlate はRGB8画像間の絶対差が最小の候補番号を返す。候補の中心と刻みを更新して再探索できる。並進は別途扱う。
- confidentDepth は正規化した現在と履歴の深度、近傍幅、フロー往復誤差（画素）、8ビット輝度差の絶対値を受け取る。境界のみで使用し、平坦部では balancedDepth を継続する。信頼度は位置合わせの目安。
- centerTokens(tokens, side, span) は先頭の分類トークンを除いた行優先の正方形グリッドから中心の span×span を平均する。各点のチャンネルは連続配置。例として16×16から中央4×4を採り descriptorCosine に渡す。

## 変位の細分化と履歴の学習

- refinePlate は halfPlate の推定位置を中心に spacing 刻みで9点を再探索する。0.25で4分の1画素刻み。初期位置が大きく外れると回復できない。
- HistoryModel.observe は現在と位置合わせした前回の未補正深度の差、フロー往復誤差（画素）、8ビット輝度差、前景判定が一致したかを学習する。confidence は前三者から一致確率を返す。各軸を0.01、0.5、4刻みの4区間に分け、最終区間は上側をまとめる。未観測なら0.5。学習と評価の動画を分離する。
- envelopeOpacity は背景候補の各チャンネルの最小・最大の範囲で観測色に最も近いRGBを作り、α下限を返す。実在しない色も許すため下限が弱くなる。
- gapScore は推定不可視フレーム数が limit 未満なら局所特徴と意味特徴の類似度平均、それ以上なら局所特徴のみを返す。直近参照と現在のフレームは数に含めない。既定引数5は比較用で、実運用の選択は呼び出し側で行う。

## 複数解像度と動画間の学習

- halfRGB は偶数寸法の密なRGB8画像を2×2平均で半分に縮小する。両フレームの縮小画像を一度だけ作り、pyramidOffset に原寸画像と一緒に渡す。偶数座標の8×8ブロック、各辺8画素以上の余白が必要。半解像度の移動を原寸で細分化し、compareLocal が真なら原寸の狭い探索候補も chooseOffset で比較する。返す変位は原寸画素単位。
- HistoryModel.merge は別動画の観測数と一致数を加算する。confidence は集計後に事前分布を一度適用する。学習から評価動画を除く。
- cubicPlate は密なRGB8を画像端で固定して Catmull-Rom 補間し、中心4画素の各成分の範囲に収めて0〜1で返す。位置合わせ後の背景サンプリング用。
- adaptiveReid は局所特徴、意味特徴の中央・分類・全体の類似度と推定不可視枚数を受け取る。useAge と useAgreement で経過時間と特徴の不一致による中央特徴の重み低減を個別に指定できる。採用判定は別途校正する。

## 境界別の信頼度と復帰判定

- 実写の1フレーム先の位置を予測する場合、pyramidOffset の第1画像に始点のあるフレーム、第2画像に次フレームを指定する。座標に返された変位を足す。compareLocal で原寸候補との比較を切り替える。
- EdgeHistory.observe は局所深度幅、深度差、往復誤差、輝度差、判定一致の順。merge で学習動画をまとめ、probability の最後の引数に同じ学習動画で作った HistoryModel の確率を渡す。標本の少ない区間は32件分の重みで全体の推定に寄せる。
- uncertainOpacity は正規化RGBの観測、背景、各成分の誤差幅を受け取る。差から誤差幅を除いてαの下限を計算する。補間方式間の差を使う場合は経験的な目安で、保証された誤差幅ではない。
- ReturnCalibrator は4変数のロジスティック回帰。fit で学習し、predict で判定スコアを得る。adjustPrior は代表性のある学習標本で切片だけ再調整する任意の処理。入出力の尺度と採用しきい値は利用側で検証する。学習にも再調整にも評価動画を混ぜない。

## 連続追跡と誤採用の抑制

- anchorCorrection は初期の patchFeature と推定位置周囲の9×9特徴を照合し、整数の補正量を返す。各軸±2画素で距離に応じて減点し、中央の類似度より0.08超の改善と絶対しきい値の両方を要求する。初期特徴が空なら移動しない。大きなずれや遮蔽後の再探索は別途必要。
- quietDepth は現在値、位置合わせ済み履歴、既存の平滑化出力、局所深度幅を受け取る。履歴差が0.012未満なら平滑化出力と履歴を平均する。幅0.08以上の境界は includeEdges が真の場合のみ処理する。信頼できない履歴は呼び出し側で除外する。
- restoreAlpha は推定α、観測RGB、既知の背景RGB、推定前景RGBを同じ合成空間の0〜1で渡す。色の差が小さい場合や観測色を説明できない場合は推定値を優先する。
- returnCutoff は校正用の類似度と正解ラベルから Fβ 最大のしきい値を選ぶ。0.50〜1.00を0.01刻みで試し、同点なら高い方、正例を1つも採れないときは正の無限大を返す。既定のβは0.5。評価動画は除外する。

## キーフレーム補正と広域探索

- anchorCorrection の radius で探索半径を1〜32画素から選択する。既定は2。acceptKeyframe は可視スコアが0.5を超え、推定位置との差が許容値以上のときに外部の参照位置を採用する。適用間隔や外部モデルの計算は呼び出し側で管理する。
- motionDepth は位置合わせ済みの動く境界向け。現在深度、履歴、既存の平滑化出力、移動量と往復誤差（画素）、8ビット輝度差の絶対値を渡す。信頼できる場合だけ追加で履歴を45%混ぜる。残像のリスクがある。
- trimapPrior は背景と前景の既知領域までの距離から初期αを求める。両距離が0なら0.5。屈折や反射を含むガラスの透過率は推定しない。
- locateToken は分類トークンを除いた正方形の特徴グリッドを走査し、最良位置と類似度、隣接8地点を除く次点との類似度差を返す。tokenCandidates は同じ格納順の特徴から上位の候補番号を返す。グリッドは行優先、各特徴は連続配置。全画面探索の順位だけで位置を確定しない。

## 自動補正間隔と屈折

- KeyframeSchedule は点ごとに保持し、各フレームで due に推定移動量（画素）を渡す。真の場合だけ外部予測を参照し update に可視判定と更新前の位置差を渡す。不可視なら2枚、差が4画素超なら3枚、1.5超なら6枚、他は15枚後。5画素以上の動きは前回の参照から3枚以上で前倒しする。
- suppressTrail は現在深度、時間平滑化後の深度、位置合わせ済みの前回未補正深度を受け取る。未補正同士の差が0.02を超えれば現在値を返す。その他は補正量を limit 以内にする。境界抽出と位置合わせの信頼性確認は呼び出し側で行う。
- fitRefraction は同じ寸法の線形RGBの観測と背景、幅、8×8領域の左上、探索半径を取る。領域の周囲に半径分の余白を確保する。市松状の半数の画素を使い、観測座標に加算する整数変位とRGB共通の透過係数を返す。背景が既知の簡易モデルで、反射や色分散は含まない。
- tokenSupport は局所特徴と全画面最良の類似度の差が指定幅以内かを返す。guidedScore は候補の意味特徴とパッチのコサイン類似度、予測位置からの画素距離で採点する。併用効果は素材に依存するため、無条件の置き換えには使わない。

## 参照削減と復元の実験用 API

- memory の KeyframeSchedule.updateSparse(visible, error, maxWait, patience) は due(speed) と組み合わせる。不可視が patience 回を超えると再確認間隔を 2 から 1 ずつ maxWait まで延ばす。可視に戻ると失敗数をリセットする。
- sequence の jointDepth(current, history, rawWarp, filtered, width, speed, cap) は正規化深度で、位置合わせ済みの処理履歴と前回の生深度を使う。誤対応は呼び出し側で除外する。平坦部は小差の履歴を混ぜ、動体境界では生深度差が 0.02 を超えると履歴を棄却し、それ以外では現在値からの補正を制限する。既定の上限は 0.004。
- keying の reflectedLight(observed, transmitted, neutral) には上下左右の線形 RGB 観測値と透過予測値の平均を渡す。neutral で無彩色化できる。戻り値を透過成分に加え、表示範囲に制限する。反射以外の予測誤差も拾う近似。
- memory の guidedWeight(distance, confidence, cap) は候補への変位に掛ける係数。信頼度 0.6 未満または距離ゼロなら 0、ほかは min(0.5, cap / distance)。cap は距離と同じ単位で指定する。

## 復帰時と境界での選択処理

- memory.KeyframeSchedule.dueOnReturn(speed, previous, current, requireMiss) は due の代わりに各フレームで一度呼ぶ。前後の可視フラグが false → true に変わると参照する。既定では過去の参照失敗が必要。独立に可視フラグが得られる場合は false を指定して全復帰に対応できる。参照後は updateSparse を呼ぶ。
- sequence.guardedJointDepth は jointDepth の先頭6引数にフロー往復誤差(px)と生深度差の閾値(既定0.01)を続ける。幅0.08以上かつ速さ1px以上の境界で往復誤差0.5px超または深度差超過なら現在値を返す。その他の危険な対応は呼び出し側で除く。
- keying.ridgeLight(obs, trans, gain) は線形RGBの左右、上下の順に観測と透過予測を渡す。対向2点とも最大チャンネル残差が0.35超ならその方向の明るさを補う。gain は0〜1で既定0.5。透過予測に加えてクランプする。
- memory.candidateWeight(distance, score, center, local, globalScore, margin) は候補と予測中心の guidedScore 差が margin 以上で、近傍の意味類似度が広域最高値から0.1以内の場合だけ最大0.5pxの補正係数を返す。中心が無効なら NaN を渡す。棄却時は係数0で追跡位置を保持する。

## 復帰と方向判定

- memory.returnEvidence(gray, width, height, x, y, anchor) は遮蔽前の patchFeature と予測位置±3pxの最大相関を返す。無効なら −1。低相関で DINOv2 を省く場合も追跡位置は保持できる。モデル推論前の選別と復帰の確定は別の操作。
- memory.confirmReturn(seen, similarity, threshold, required) は先頭が復帰候補の窓を使う。例として3フレーム中2票なら2フレームの遅延を伴う。先頭の可視は必須。各票には可視かつ閾値以上の相関が必要。欠測は seen=false とする。
- sequence.directionalDepth(current, history, raw, filtered, width, gx, gy, vx, vy, fb, limit) には深度の空間差分、フローと往復誤差を渡す。境界法線方向の速度が limit 以下で往復誤差が小さい場合に補正上限を0.006に広げる。勾配が弱い場合は guardedJointDepth に戻す。
- keying.diagonalLight(obs, trans, threshold) に左右、上下、左上と右下、右上と左下の線形RGBを渡す。斜めの対の両端が閾値を超えた場合だけ軸方向の推定を引き上げる。fitRefraction の evenGrid=true はブロック内の偶数行かつ偶数列だけで屈折を推定する評価用指定。既定の市松サンプリングは維持。

## 実測時間に基づく制御と復帰の再試行

- memory.InferenceBudget は候補ごとに threshold(target, missing) でパッチ相関の下限を選び、処理後に observe(ms) へ推論時間の合計を渡す。省略時も0を渡す。target は候補当たりの目標ミリ秒、missing は未計算の特徴マップ数。移動平均で調整するため時間上限の保証はない。
- sequence.trustedCorrection(current, proposed, confidence, floor) は動体境界で directionalDepth の出力を現在値へ戻す強さを調整する。floor 以下は現在値、信頼度1で提案値をそのまま使う。
- keying.separateGlass は位置合わせ済み線形RGBから共通の透過率と色別の加算光を推定する。robustGlass の transmission を localReflection に画素ごとに渡すと細い反射を残せる。GlassLayer.composite に屈折位置での新背景色を渡す。背景の濃淡差が乏しいと分離できず、旧背景も残り得る。
- memory.retryReturn(seen, scores, threshold, both) は2連続可視の確認フレーム番号を窓先頭からの相対値で返す。未確定は−1。既定は先頭だけ相関を要求し、both=true で両方に要求する。保留中は遮蔽前の基準パッチを維持して窓を延ばす。

## フレーム間引きと連続追跡

- memory.sparseTrackSample(packed, points, point, frames, step, t, futureTie) の入力は時刻、点、x/y/可視の順。0から step ごとにサンプルし末尾も必ず含める。座標は線形補間、可視は最近傍。同距離では既定で過去、true で未来を使う。オフライン向け。
- sequence.dampReversal はワープ済みの前回生深度と処理履歴との差を使い、平坦部の小さな揺り戻しを減衰する。呼び出し側で不確かなワープを除外する。
- keying.glassWindow(x,y) は8×8のブロック内画素に対する三角窓。重なった合成結果を重み付き加算し、重みの合計で割る。4画素間隔では内部で重みの総和が1になる。
- memory.ReturnLatch を点ごとに保持して update(visible, evidence) を毎フレーム呼ぶ。既定は5フレーム以上の不可視後、6フレーム以内に2回連続で相関0.55以上かつ可視なら一度だけ true。遮蔽前の特徴は判定窓内で固定し、対象を変えたら状態も初期化する。

## 適応的な入力と物体対応

- memory.motionRisk は連続した同サイズのグレー画像で、対応が悪いか大きく動いたブロックの比率を返す。遮蔽以外の照明変化にも反応する。先頭を0としたフレーム別の値を motionSchedule に渡すと、通常2フレーム間隔で、閾値以上の変化の前後と両端を残す。1フレーム先を参照する。
- sequence.balancedMotionDepth(current, raw, history, filtered, width, speed, roundTrip, retain) は動きが大きい場合に既存補正を retain 倍に縮小し、安定域では反転を抑える。正規化深度と位置合わせ済みの履歴を使用。実験では retain=0.995 を比較。motionSafeDepth と selectiveDepth は履歴棄却を強める比較用。
- keying.glassAffinity は基準ブロックとの透過率および屈折変位の差から重みを返す。glassWindow に掛けて合計で正規化する。変位だけを見る場合は二つの透過率に同じ値を渡す。stableReflection は位置合わせ済み8×8で加算光がほぼ一定かを判定する。
- memory.matchPair(first, second, minimum) は二物体に属する点ごとに、現在の検出マスク番号0、1または欠測−1を渡す。返り値0なら順対応、1なら逆対応、−1なら保留し以前のIDを保持する。同一マスクの重複割当を避ける二物体用の処理。物体検出や未知の点のグループ分けは呼び出し側で行う。

## 選別、時間信頼度、屈折境界、複数物体

- memory.changeFraction はグレーの連続2枚を動き探索なしで比較し、変化したブロックの比率を返す。motionSchedule の入力に使う。間引き区間の中点で bridgeVisible を使うと前後いずれかが可視なら採用する。誤可視が増えるため任意指定とする。
- sequence.temporalTrust はワープ済みの前回信頼度、正規化深度差、フロー往復誤差、8bit濃淡差の絶対値から信頼度を更新する。初回と対応不能点は0。temporalBlend は平坦部の小差だけ信頼度に応じて履歴を追加する。
- keying.contrastOffset は8角ブロックの偶数行偶数列で局所色差を照合する。透過率0.6を仮定した変位候補なので、透過率と加算光は separateGlass で再推定する。refractionBreak は左右の変位差と、検証画素で相手の変位へ置き換えたときの誤差増加を両側で確認する。
- memory.foregroundSeeds は単色背景を仮定し、既知の1〜4物体を初期化する。1物体9点、各点は時刻0、x、yの順。初期化は最大65536画素、各辺1024以下。segmentSeeds には追跡後の x、y、可視度を物体別に連続して渡す。返り値は0が背景または保留、1以上が初期グループに対応するID。背景が画面内の最頻濃度でない場合や初期から物体が重なる場合は不向き。

## 全フレームへの復元と長時間処理

- memory.expandTracks(packed, ids, points) は先頭0、厳密に昇順のフレーム番号に対応する疎な xyv 列を最終番号まで復元する。座標は線形補間、可視は最近傍で同距離なら未来側。オフライン向け。
- sequence.backgroundOffset は固定カメラで初期RGBに近い画素の正規化深度差の中央値を返す。anchoredDepth に生深度、前回処理値、オフセット、前回とのRGB絶対差の和、履歴係数を渡す。初回は生深度で初期化する。動くカメラや露出変動には別途位置合わせや初期化が必要。
- keying.bentSupport は格子の境界候補を横または縦にたどり、隣接する平行な格子線へのずれを1ブロックまで許して数える。中心の支持が必須の場合は呼び出し側で判定する。
- keying.distinctMasks は候補ごとにロジットを3閾値で0〜3に量子化した配列を受け取る。2以上を前景とし、強い前景と弱い前景を含む面積の比で安定度を評価する。画像比の高さ、正規化した横縦比、安定度、重複率で絞った元の候補番号を返す。検出クラスを決める機能はない。

## GPU補間用の索引、カメラ移動、屈折、人物追従

- memory.gatherPairs(ids) は先頭0から厳密に増加する採用フレーム番号を受け取り、全出力フレームの左右のサンプル番号を交互に返す。末尾は両方とも最終サンプル。補間係数は末尾0、それ以外は左右の時刻から計算する。キャッシュは入力または選別条件が変わったら再生成する。
- sequence.cameraStep(prev, now, width) はグレー画像間の平行移動を推定する。現在の座標に dx と dy を加えた位置から前回履歴を読む。範囲外と cut=true の場合は現在値で初期化する。回転・ズームは扱わない。
- keying.contrastOffset の size は8、12、16。中心を揃えて変位を比較する。scaleConsensus は粗い2段が一致するときにその変位、それ以外は細かい段を採る。multiscaleEdge は中心を支持するスケール数と、いずれかが支持した格子に対する bentSupport の票数から境界を判定する。
- keying.boxSupport はフローでワープした前景マスクと人物検出枠のIoUに検出信頼度を加味する。マスクは0が背景、非0が前景。右下端は範囲外。初回は空マスクを渡すと検出信頼度がそのまま返る。

## デコード先読み・回転ズーム・映像メモリ

- memory.decodeQueue(clips, true) は2スロットの先読み計画を返す。submitAfter が−1なら開始時に投入し、他は指定クリップの推論が完了してから同じスロットを再利用する。デコーダとCUDAストリームの同期は呼び出し側で行う。false は逐次実行。
- sequence.fitCamera(prev, cur, w) はグレー画像で中心回りの回転、倍率、平行移動を粗密探索する。CameraSimilarity.sample は現在座標から前回の参照座標を返す。angle はラジアン。範囲外を除き、カットやフェードで履歴を破棄する。FadeState.update は平均と標準偏差の連続変化、DissolveState.update は前後の画素差の一致を検出する。ショット間で状態を初期化する。
- keying.recoverEdge は中心のスケール票、周辺の支持行数、スケール別の支持行数合計を入力する。glassHistory には現フレームでそれぞれ再推定した新旧の屈折候補と検証誤差を渡す。被写体が変わるときは旧候補を捨てる。
- memory.MaskContinuity.accept はマスク面積が移動平均の5%を下回った後に2枚連続の復帰を要求する任意の表示判定。モデルの記憶には戻さない。小さくなった対象や一瞬の再出現を保留する場合がある。

## Streaming and video refinement experiments

* memory.streamChunks returns half-open windows. Submit the full window to the online predictor, decode and publish only [emitFrom,end). Keep the preceding half-window for the next step. Model state may still grow with sequence length.
* sequence.refinePerspective refines a fitCamera seed on grayscale frames using clipped bilinear residuals. The centered projective map samples the previous image from the current coordinates. Reject samples outside the image. A single plane cannot explain parallax or independent foreground motion.
* keying.stabilizeGlass blends aligned linear RGB layers when refraction offsets agree and reflection and transmission differences are small. Pass offset differences in pixels. Align history before calling.
* memory.maskOwner resolves planar signed positive logits to one-based IDs per pixel. Retain raw masks for uncertain overlaps. This does not guarantee identity through occlusions.
* keying.strandOpacity projects RGB onto a local foreground and known plate segment. Default liftOnly preserves the input lower bound. Poor color separation falls back to the existing estimate. Excess opacity cannot be removed in this mode.

## Preview and temporal refinement

* memory.previewFrames converts an input wait budget to a frame count including frame zero. Prime a separate preview, then reset the model and reuse the decoded prefix in the full first window.
* sequence.parallaxMatch searches ±4 pixels around a projected integer coordinate with a clipped 7×7 patch, omitting the center. The caller must handle off-image predictions. Motion can include independent objects.
* keying.fitGlassPatch estimates transmission and reflection on the same checkerboard as fitRefraction with evenGrid disabled. Test on the complementary pixels before enabling on a new material.
* memory.assignMasks matches 1–8 signed logit planes by maximum total IoU. A fixed object count is required. Enumeration is factorial. Reject ambiguous or absent detections upstream since this always assigns all slots.
* keying.steadyStrandDetail expects a per-pixel history initialized to first-frame alpha minus the lower bound. Supply current and previous observed RGB in [0,1]. Reset at cuts. steadyStrand can smooth the full matte at the cost of greater motion lag.

## Reuse and recovery

* memory.featureSpan returns the cached suffix length and new encoder input length. Retain only real frame features, pad after independent per-frame encoding, and reset at clip boundaries. Reusing features is unsafe with temporal encoders.
* sequence.parallaxMatch(..., true) starts from the center cost and prunes rows whose partial cost already exceeds the best. Equal scores retain raster order. All penalties must be nonnegative.
* keying.preferReflection compares two fitted layers on separate validation samples. A relative improvement greater than 5% enables the additive term. Reserve independent test pixels for evaluation.
* memory.retainMaskReference signals that all planes fall below a minimum positive area. Skip reference updates until masks return. This does not handle partial disappearance or scene changes.
* keying.strandSource returns a previous matte index from a 3×3 SAD search within ±2 pixels. Read previous RGB and alpha history at this index and write to a separate current buffer. Check ROI validity separately.

## Fixed encoder batches, CUDA patch matching and confidence

* memory.encoderBatch returns the greatest common divisor of preview length, window and stride. Use the same batch width for both control and shared runs. Pad only the final incomplete group with the last real frame and trim the output. Compare to the original full-width baseline separately.
* sequence.gpuParallax accepts a ParallaxKernel resolved from the CUDA library export kiriParallax. Supply two equally sized 8-bit grayscale frames and int[4] rows (x,y,predictedX,predictedY). Last two fields are overwritten. The call includes host transfers and synchronizes on readback. Scratch storage is reused per host thread. Keep the CUDA device and context fixed throughout the thread lifetime. The 81 candidates break ties in raster order.
* keying.swapTransmission adds the difference between estimated new and old transmitted radiance, weighted by transmission. Supply linear colors and an externally estimated glass region. Output is clipped to [0,1].
* memory.matchAppearance assigns 1–8 equal-length nonzero descriptors by maximum summed cosine. Return values index the candidates in gallery order. Use only for fixed groups where all identities are present.
* keying.strandConfidence takes a previous index q from strandSource. Return zero on nonreciprocal motion or no improvement over stationary history. Blend toward warped detail by this weight. Use separate history buffers and reject indices outside the active region.

## Full-width tracking and graphics backends

* memory.encoderRead schedules a full encoder batch after the first confirmed window. Keep the surplus features for the following stride. This adds up to one stride of input delay and is intended for saved video.
* Context.parallax accepts two grayscale byte arrays, width and 1–65535 int[4] queries (x,y,u,v). It overwrites u,v with the matched location. Rebuild the Vulkan and DirectX 12 libraries together with the new HLSL. Operation 7 packs both input planes and the query list in one storage buffer. A workgroup per point resolves the minimum with raster-order ties. CUDA uses the separate sequence.gpuParallax entry point.
* keying.detectGlassRim estimates a dark upper rim on interleaved RGB8 via a quadratic curve. The model assumes one wide glass with a contrasting rim. Inspect score and reject weak fits. It does not segment arbitrary transparent objects.
* memory.reidentify matches up to eight gallery descriptors to any number of detections. Maximize summed cosine above threshold using a subset dynamic program. A returned -1 indicates no assigned detection. Descriptor dimensions and preprocessing must agree.
* keying.chooseStrand selects current, detail-only, aligned detail or full-alpha smoothing from bidirectional confidence, absolute 8-bit matte change and summed normalized RGB change. Keep independent previous-frame buffers. The two policies are experimental.

### Additional checks and temporal selection

Both GLSL and HLSL use the same parallax workgroup implementation. The compute test also checks every pixel of four small rectangular frames against the CPU reference, including odd widths and border queries.

For a stationary shot, steadyRim smooths the fitted upper rim when both scores are strong and the edge locations are close. Reinitialize the history on cuts. The parameters describe the vertex and curvature, so moving vertices may introduce geometric bias. selectStrandHistory optionally blends full-alpha history into weakly opaque areas with stable color and little motion evidence. Its floor is 95% of the lower bound. Keep it optional when boundary error matters more than temporal stability.

## Processing adjacent pairs and open tracks

* For incremental tracking, use memory.encoderBatch to encode each complete group on arrival. Store features until the next window is ready. This can reduce work after the final input arrives but adds dispatches.
* Context.residentParallax (Vulkan and DX12) and sequence.residentCuda (kiriResident export) take contiguous grayscale frames and one flat array of int[4] queries. Provide the same number of queries per adjacent pair in time order. Frames remain on the GPU within a call. Host readback is synchronous. The graphics path supports 65535 total queries and up to 128 MiB of frame data subject to device storage limits.
* keying.plateRegion returns binary foreground proposals from aligned RGB8 images. The 5x5 mean of clipped differences does not classify material or recover invisible surfaces.
* memory.PersonGallery.update accepts one frame of observations. Use normalized appearance descriptors with consistent dimensions. Set left and right to the detection region bounds to age missing tracks near lateral edges more quickly. Exits are hypotheses. Interior losses count separately. Use a fresh gallery on cuts.
* keying.StrandSelector learns a cost table for six candidates via observe. Use bucket with inferred alpha, temporal change and corrected opacity. For inference use choose with the same candidate order. Sparse bins fall back to candidate 4 by default. Keep all candidates and labels from evaluation videos out of training.

## Streaming patches, transparent scene proposals and exits

* Create Context.patchStream(width,height,points) on Vulkan or DirectX 12. push(gray,rows) returns false on the first frame, then overwrites the last two coordinates of each row with the match to the previous frame. Keep the query count fixed. Call restart at cuts and reset the context to release the two pooled slots. A context reset invalidates the stream. The uploaded header toggles a generation bit every two pushes so the shader can identify the newest slot. Calls include synchronous readback.
* For CUDA assign the exported kiriPatchStream to CudaPatchStream.kernel. Call push(gray,width,rows) and explicitly close before a new clip or library unload. Keep the CUDA device and host thread fixed. Close on errors.
* keying.glassCandidate and glassDetail are experimental CLIP margin gates. The latter uses local second differences and a summed area table without a clean plate. Fine texture can trigger false positives. Thresholds are model and scene dependent.
* Set PersonGallery.directional to require outward motion and predicted proximity to a lateral boundary before early expiry. exitsThisFrame and lossesThisFrame distinguish hypotheses. A long internal loss is not a verified departure.
* constrainedStrand restricts the learned choice to options with no worse training edge cost. strandMedianStep applies a separate symmetric correction to isolated small peaks and dips. It requires the next frame. Do not span a scene cut.

## 逐次視差と境界の補正

PatchStream.push(gray, rows, true) は Vulkan と DirectX 12 の転送、探索、読み戻しを一度に送信する。最初は false を返す。カットで restart し、次の入力に同じ照会点を使う場合は結果欄を含めて初期化する。新しい DLL が必要。CUDA の kiriWarpStream は別の実験用入口で、固定ページの確保とコピーの負担がある。既定経路は維持する。

supportedGlass の radius は強い細部から弱い候補へ広げる最大歩数。背景にも強い細部が続くと誤検出が残る。実験では12を指定した。

strandBand(older, previous, current) には直近3枚の未補正αを古い順に渡す。先頭2枚とカット直後は補正しない。0.6以上0.8未満でコントラストを微調整し、両端の0.005以内では反転や静止後の小さな変化を弱める。3素材で選んだ試験値で、光学的な制約ではない。

## 座標の転送量と再入場候補

CudaPatchStream.kernel に kiriShortStream を指定すると、呼び出し側の int[4] は維持し、転送時だけ符号付き16ビットに変換する。幅と高さは32767以下、照会座標は全成分がshortの範囲内に限る。同じストリームで入口を変更しない。往復32から16バイト/点に減るがホスト変換が増えるため明示選択とする。

contourGlass(rgb, width, scene, radius) は supportedGlass の候補のうち暗い画素が近くに3個以上あるものを残す。半径は0〜32画素。明るいガラスまで消えるため、背景の誤検出を優先して減らす試験用。

PersonGallery.directional を有効にしたとき exitMargin は身長に対する端からの距離の上限。既定0.25。ReturnBank は画面端ごとに作り、端から内側を正の x とする。退出時に leave(id, frame, observation)、新規検出が内側へ進んだら enter(frame, first, now) を呼ぶ。戻り値0は該当なし。採用した候補は一度で消費し、既定75枚で期限切れ。カットではReturnBankを作り直す。特徴量の次元はそろえる。shirtColorShare はRGB各4段階のヒストグラムで同一階調の3成分を除いた割合。無彩色の衣服や似た服の場合は再照合に限界がある。

## GPUでの座標変換と信頼度の利用

CudaPatchStream.kernel に kiriDeviceStream を指定する。幅・高さは32767以下。入力は int[4] のまま送り、カーネル内で探索後の2座標を short2 に変換する。範囲外の照会は負の印を返して元の行を保持する。CPUでは2成分を元の行に戻す。入口を切り替える前に close する。

semanticGlass(rgb, width, scene, evidence, threshold) は画素ごとの候補スコアを受け取る。しきい値以上なら連結した細部を許し、それ以外は暗い輪郭も要求する。Labでは未検出のスコアを−1とし、重複候補には最大値を用いた。

ReturnBank.minimumSimilarity は再入場で要求するコサイン類似度の下限で、既定0.8を厳密に超える候補を使う。enter 直後の acceptedSimilarity は不採用時に NaN。退出と再入場で同じモデル、次元、前処理を使う。

motionStrand(older, previous, current, change, confidence, distance) は元の3枚のα、基礎マスクの絶対変化量（0〜1）、strandConfidence、strandSource のマンハッタン距離を取る。静止時は変化量、移動時は往復一致と距離で strandBand の補正量を調節する。カット直後の2枚は呼び出し側で素通しする。素材によって悪化があるため明示的に選択する。

## 連続追跡と素材に応じた推定

CudaFollowStream.kernel に kiriFollowStream を設定する。最初の push(frame, width, rows) で各行を [x,y,x,y] として初期化し、以後は push(frame, width) だけで前の結果を次の探索中心にする。必要な時点だけ同じ行数の配列を渡して結果を取得する。最初の戻り値は false。最終フレームで結果を受け取ってから close する。画像は同一寸法の8ビット灰色。探索半径4、画像端で探索できない点はそのまま残る。過去の軌跡や遮蔽状態は保存しない。

GlassSegmenter は透明物体の画素分類器。glassVectors(rgb, width) で8ビットRGBから3スケールの特徴を作り、正解のある画素で train(vector, target, rate) を呼ぶ。学習済み weights は特徴12個と切片の順。segment(rgb, width, threshold) は0か1の配列を返す。Labの glass_weights.csv では gated=1、fold=3 がシーン判定通過画像を全て使った係数。シーン判定は呼び出し側で行う。学習素材が少なく、特に花柄の見逃しが多い。

ReturnBank.enter の第4引数は同じ候補の過去の特徴量。現在と履歴のコサイン類似度の最小値を使う。3回確認なら2回分たまるまで呼び出さず、異なるトラックの特徴は混ぜない。

StrandResidual.observe は基礎推定α、マスクの絶対変化量、別方式の推定α、正解αの順。apply は最後に素材の動きと誤差制限の有無を取る。素材の動きにはフレーム内のマスク変化量平均の指数移動平均を使う。blendBoundary は半透明画素のみで学習した別モデルを混合する。評価対象の正解を学習に使わない。現状は明示選択用。

## 特徴マップ、追跡の参照、CNNと共同学習

native/tiles.cu を独立したCUDA DLLとしてビルドし、kiriTiles を TileKernel として読み込む。FeatureTiles(planes,length,inner,parts,halo) は連続したfloat32の分割軸前の要素数、軸長、軸後の要素数、分割数、余白幅。elements(false) と elements(true) で必要要素数を確認し、重ならないデバイス領域を確保して launch を呼ぶ。join=false で余白生成と分割、true で余白除去と再結合。ストライドやチャンネル数が変わる場合は出力用の形状を作り直す。処理完了までメモリは解放しない。

CudaFollowStream.kernel で kiriAnchorStream、kiriSoftAnchorStream、kiriWideAnchorStream を選ぶ場合、最初の行は [x,y,1,0]、以後の行は [x,y,可視判定,初期パッチとの差の総和]。先頭画像を保持し初期パッチに照合する。通常と緩和版は非可視時に座標を固定し、広域版は非可視でも仮位置を更新する。ストリームを閉じてから入口を切り替える。

glassNet はRGB8と1401個のfloat32係数を受け、画素ごとのロジットを返す。3×3の3層は膨張率1、2、4で各8チャンネル、ReLU付き。最後は1×1で1チャンネル。学習形式は各層の重み（出力、入力、縦、横順）とバイアスを交互に格納する。輪郭用の重みには glassEdgeInput を先に適用する。しきい値0。背景誤検出に注意する。

ReturnBank.leave の prior に同一人物の過去の特徴を渡せる。候補ごとに各検出と参照群との平均類似度を求め、検出間で最小を取る。minimumMargin は次点との必要差、runnerUp は次点がなければ NaN。従来の1参照は prior 省略で使える。

StrandCosts.observe には現在の区分、推定αから正解αを引いた誤差、半透明かどうか、同一画素の前区分と前誤差を渡す。先頭は前区分を省略。fit の係数は時間誤差への重み。返された JointStrand.apply は現在の推定α、マスクの絶対変化量、別方式の推定αを使い、未来のフレームを参照しない。学習時の探索は離散的な座標降下法で、大域最適性は保証しない。

## 連続領域の分割と適応追跡

FeatureTiles.launch には従来の kiriTiles と同じ引数で kiriTilePlanes を渡せる。各片の内部を連続順に処理し、入力・出力の先頭が16バイト境界にあり片の幅と余白が4要素の倍数なら float4 を使う。非整列の領域も単精度単位で処理できる。別々の入出力領域を渡すこと。

CudaFollowStream.kernel に kiriAdaptiveStream を設定し、初回は [x,y,1,0] で開始する。7×7の初期画像と追跡点ごとに49バイトの更新用パッチを照合する。通常は半径7、非可視の次は位置を固定した地点から半径15で再探索する。両方の誤差が小さいときだけ更新用パッチへ新しい画像を25%混ぜる。第3成分は可視の推定、第4成分は更新用パッチとの差。画像端3画素は対象外。カットや入口の変更前は close する。

appearancePair はOSNetの特徴と色ヒストグラムを別々に正規化し、指定した重みでコサイン類似度を混合できるよう連結する。ReturnBank.primaryLength に元の特徴の次元（例 512）を設定すると、各参照の類似度は元特徴のみの値を上限とする。色が似ているだけで評価が上がるのを防ぐ。既定0は連結特徴の値をそのまま使う。

StrandProfile.observe には推定αとマスク変化の絶対値を渡す。select は各検証素材の特徴と候補ごとの損失を受け、似た素材の損失を重視して候補番号を返す。Labでは冒頭8枚を集計し、選んだ係数を StrandCosts.fit に渡した。評価対象の正解値を選択に使わない。先頭から補正する場合は8枚分の待ち時間がある。

## 遮蔽時の予測、透明物体、人物特徴、補正の見送り

CudaFollowStream.kernel に kiriPredictStream、kiriSearchStream、kiriWeightedSearchStream を指定できる。初期入力と出力形式は kiriAdaptiveStream と同じ。可視中の移動量を直近速度と等分に混ぜ、非可視中は速度を毎回3/4に減衰させる。初期点用の行の未使用2成分を1/16画素単位の速度に使い、探索中心は整数に丸める。非可視時の探索半径は順に15、24、24。最後の方式だけ距離15を超える候補に追加の費用を課す。状態を使い回す前に close する。

glassUnion は同じ寸法で同じ向きの新旧CNNのロジットと輪郭候補を受け取る。候補内で片方でも0以上なら採用する。両モデルの推論費用と誤検出が増え得る。

IdentityMemory はトラックごとに作り、observe(frame, observation) に端からの距離、身長、検出信頼度、外見特徴を渡す。信頼度、端からの距離、過去特徴との整合性、鮮度で5件を選ぶ。keepRecent は0〜4で最新の指定件数の除外を防ぐ。references は参照配列を返す。照合側で内容を変更しない。終了時はトラックごと解放する。

StrandProfile.selectOrSkip は補正前を0とした相対損失で候補を比較する。期待改善が margin を超えなければ−1を返す。この場合は入力αを維持する。0.001は0.1%の相対改善を要求する設定。

### Overlapping feature windows and recovery experiments

For a 16-frame online window with 8 new frames, write the encoder output into the inactive bank at offset 8, copy the previous tail into its prefix, then swap banks. Keep the previous bank alive until readers finish. This avoids a temporary clone. CUDA Graph capture of the PyTorch transformer stays in the Lab harness. Total latency varied across runs.

- CUDA patch streams keep the original ABI. Start each variant with an empty ring. kiriMotion15Stream increases the visible displacement penalty from 6 to 9 per Manhattan pixel. Context and retry streams test wider evidence and acceptance thresholds. These are opt-in experiments.
- cleanGlass uses a binary mask. At 256 square, try filling enclosed holes up to 256 pixels before removing components smaller than 64 pixels. Inspect individual false positives. voteGlass counts eight neighbours. glassUnion accepts independent logit thresholds.
- recentAppearance weights chronological observations by decay raised to age. Zero uses only the last vector. This score assumes fresh track history.
- strandResidual filters the correction at corresponding pixels. Pass zero retention on reset. Avoid automatic use across clips where edge error rises.

### Reviewing candidates after a gap

- For the CoTracker prototype a shape-keyed LRU reduces repeat captures at the cost of extra static buffers. Capture and replay stay in the PyTorch harness. Measure end-to-end before changing defaults.
- kiriConsensus16Stream, kiriConsensus17Stream and kiriConsensus18Stream use the motion-15 tracker. During recovery they add one eighth, one quarter or one half of the absolute difference between initial and learned patch costs. The first option preserved first-frame recovery in the Lab trial.
- verifyGlass checks newly filled pixels against either CNN logit. Test a floor of −0.45 after cleanGlass(mask, 256, 16, 256, true) on the Lab masks. The threshold depends on model calibration.
- archivedAppearance expects sorted timestamps. It excludes the most recent gap frames and the current frame. Use recentAppearance on a nonempty result. Long gaps need explicit rejection and independent ID labels for validation.
- strandChoice compares edge and temporal errors from annotated calibration frames. Supply the bypass first. A correction must reduce both errors to qualify. Without annotations retain bypass.

### Temporal evidence and held-out tests

- Offline recovery can review a rejected point using next-frame visibility, displacement and recoveryDifference on two grayscale frames. This costs one frame of latency. The extra hits also introduce false visibility. The damped and recent CUDA patch streams are experimental variants of the consensus stream.
- For delayed identity decisions, use descriptorMean on up to three new observations and on five stored observations, then meanAgreement. Normalize each descriptor before averaging. Do not renormalize the mean. trackletAppearance is the direct reference. The Lab also evaluates color blending and a maximum over earlier views. Strongest matches can favor IDs with more history.
- StrandProxy uses a second alpha estimate and low-motion changes without calibration labels. Strict strandChoice can return zero for all clips. Relaxation can worsen real edges. Keep bypass available.
- On unseen Trans10K-v2 masks the previous 16-pixel component rule with verifyGlass reduced both false positives and true positives. Preserve the unfiltered option when recall matters. The six-entry CoTracker graph cache also remains opt-in because repeated times varied.

### Recovery, Trans10K and reliability APIs

- For interleaved (x,y,visibility) tracks call isolatedReturn with the visibility index, stride 3 times the number of points and radius 5. A complete window is required. This offline veto delays output five frames. confirmReappearance supports a one-frame check with an optional similar-patch exception.
- Load the Lab transfit.bin as 1,401 little-endian float32 weights. Use glassRGBMask(rgb,256,weights,1) with interleaved RGB resized to 256 square. For a threshold sweep run glassNet once and call glassLogitMask for each logit threshold. These weights expect raw RGB. Do not use glassEdgeInput or the OpenCLIP gate with this preset.
- Submit one score per distinct ID to IdentityRanking.add and call accepted after the full gallery. Use meanAgreement on three observations first. If undecided try up to nine. pooledCosine is an experimental comparator that changes the score scale.
- Train StrandReliability.observe on labeled, separate clips. For predicted alpha in (0.05,0.95), confidence estimates the probability of absolute alpha error at most 0.1. Use the same alpha, temporal change and raw estimate as JointStrand. Low confidence alone does not imply a particular correction helps.

### Context masks, split-query consensus and boundary guards

- Apply glassContext to the raw transfit logits. At 256 square the exploratory outer-preserving rule is glassLogitMask(glassContext(logits,256,12,1,.75,.45f),.55f). The clipped mean uses a double integral image. The center penalty assumes framed subjects. Beyond squared normalized radius .75 the offset restores the original threshold 1. A discontinuity at the switch is possible.
- confirmedIdentity keeps a confident first decision. Otherwise pass distinct rankings for the first three and next up to six observations, and the pooled ranking. Require agreement before lowering the pooled margin. The trial used a similarity floor of .8 and margins .08, .04 and .03 for gaps of 30, 60 and 120 frames. These values need independent identity labels.
- supportedFringe(alpha,previous,alternate,.004f) limits movement to the outer .04 alpha bands and requires directional agreement. Use the prior uncorrected estimate at the same location, reset at cuts and keep bypass available. The small improvement on mixed pixels did not extend to full-image error. guardedStrand and steadyStrand are experimental comparisons.

### Still layers and fog

The public kiriscope.layers module implements two experiments from ArtifactStudio revision 40f89f7. It has no Qt, OpenCV or Python dependency.

- splitLayers(source, mask, width, 128, 5, 4, 3) thresholds a byte mask at 128 inclusive, keeps up to four 8-connected components with at least five pixels, and pads each by three pixels. The source is interleaved straight RGBA8. Place each returned crop at its x,y offset. Equal areas use raster discovery order. The label map and queue require two full-size int planes. Output crops may overlap.
- maskedRGBA(source, mask) multiplies existing alpha by soft coverage, rounding down. Pass true as the last argument for the inverse mask. RGB stays straight even at alpha zero.
- compositeFog(rgba, color, transmission, FogAlpha.coverage) modifies scene-linear premultiplied float RGBA in place. The coverage option preserves source alpha. FogAlpha.medium adds the medium opacity and can affect fully transparent pixels. HDR values above one are retained.
- cleanFringe(alpha, previous, alternate, base, priorBase, .004f, .0005f) removes faint residual alpha on consecutive zero base mattes. Elsewhere it uses supportedFringe. Use uncorrected history, bypass at cuts, and check fine transparent content before enabling.

The Lab checks reference cutout pixels and both fog policies. Segmentation, feathering and layer pack serialization remain outside these primitives.
- gapIdentity uses frame-count thresholds calibrated on annotated MOT17 gaps. Supply rankings from three initial observations, up to six subsequent observations and the combined group. The trial assumes correct boxes and track grouping. Keep it opt-in.
