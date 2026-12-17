# Changelog

このプロジェクトの重要な変更を記録する。
形式は [Keep a Changelog](https://keepachangelog.com/) に準拠し、日本語で記述する。
研究用途の特性上、通常の `Added`/`Changed`/`Fixed` に加えて、解析方法・運動学的指標
・使用ライブラリの変更を独立して追跡できるよう `Analysis` / `Library` 区分を設ける。

## [Unreleased]

### Analysis（2026-12-17: 符号付き投影角度の平滑化・方法D）
- 手関節の符号付き投影角度に、**角度を算出した後に角度を平滑化する方法（方法D）**を導入した。
  合成データで4方法（A 従来法・B 平滑化なし・C 全点平滑化・D 角度平滑化）を比較した結果に基づく。
  - 2次 Butterworth 低域通過・往復適用（filtfilt、位相ずれなし）、遮断周波数 **6 Hz（暫定、全課題共通）**。
    対象者ごとの自動変更はしない。実動画・既知角度・残差分析による検証後に確定する予定。
  - 0.1 s 以下の内部欠損のみ線形補間（fps に応じてフレーム数に換算）。長い欠損・端の欠損は補間しない。
  - NaN で区切られた連続した有効区間ごとにフィルタし、0.2 s 未満の区間はフィルタせず NaN。
    区間端から遮断周波数の1周期以内を端点フラグとして記録。
  - フィルタ前に角度を連続化（unwrap）し、フィルタ後に ±180° に折り返す。
  - 平滑化なし（`raw`）の角度と ROM も併せて保存する。
- hammer の符号付き角度は、平滑化済みの手関節（`wrist_*_px_sm`）ではなく**非平滑化の手関節**（`wrist_*_px_raw`）
  から算出するよう変更した（既存の 200 px 外れ値・`wrist_valid=0` は欠損扱い）。平滑化した点と生値の点を混ぜると
  ROM が過大になるため（合成データで真の 50° に対し約 55° → 非平滑化で約 50°）。既存 `wrist_deg` は変更していない。
- 孤立した角度の跳びの判定基準を 2000°/s から 600°/s に下げた（既存の 200 px 基準に掛からない 40 px 程度の跳びを
  検出するため）。
- サイクル内の有効フレーム率が 0.5 未満のサイクルは ROM を NaN とし、central5 は残りのサイクルで平均する
  （使用サイクル数を記録）。
- `WRIST_SIGNED_ANGLE_METHOD_VERSION` を `wrist_proj_signed_v2_2026-12` に更新。
  `ANALYSIS_METHOD_VERSION`（`kinematics_v1.2`）は変更していない。

### Added（2026-12-17: 符号付き投影角度の平滑化・方法D）
- `apraxia_analysis/core/angle_filter.py`：フィルタ指定の解釈（`none` / `bw{次数}_{遮断}hz` /
  `sg{次数}_{窓秒}s`）、短い欠損の補間、連続区間ごとのフィルタ、端点フラグ。
- `wrist_signed_rom` CLI に `--primary_filter`（既定 `bw2_6hz`）と `--compare_filters`（例：
  `bw2_8hz,sg2_0p15s`）を追加。6 Hz・8 Hz・Savitzky–Golay・平滑化なしを同じ出力で比較できる。
- `analysis_info.json` に `wrist_signed_angle_settings`（平滑化方法、フィルタ次数、遮断周波数、実際の fps、
  補間条件、区間の最小長など）を追加。`wrist_signed_summary.csv` にも同じ設定を記録。
- `tools/smoothing_comparison/run_comparison.py`：平滑化方法の比較シミュレーション（乱数シード固定・再現可能）と
  その結果（`results/conditions.json`・`results_long.csv`・`results.md`）。
- `tests/test_angle_filter.py`（14件）：フィルタ指定、fps に応じた補間上限、端点・短い区間・欠損の多いサイクル、
  hammer の非平滑化手関節の使用、跳びの検出、ノイズ下の ROM 精度。

### Changed（2026-12-17: 符号付き投影角度の平滑化・方法D）
- `wrist_signed_*.csv` の列名を `{method}_{filter}_…` 形式に変更（例：`wrist_proj_signed_raw_rom_deg`、
  `wrist_proj_signed_bw2_6hz_rom_deg`）。v1 の移動平均による感度分析列（`*_rom_sm_deg`、`*_deg_sm`）は廃止。
- `tests/test_wrist_signed_rom.py`：新しい列名に対応し、hammer を含む全タスクで真値（50°）に近いこと、
  および `analysis_info.json` の平滑化設定を確認するテストを追加（26件）。
- CI の構文チェックに `core/angle_filter.py` を追加。
- `.gitignore`：合成データのシミュレーション結果（`tools/smoothing_comparison/results/*.csv`）のみ管理対象に含める
  例外を追加（解析結果の CSV は引き続き除外）。

### Notes（2026-12-17: 符号付き投影角度の平滑化・方法D）
- 合成データ（60 fps、ROM 50°、ノイズ σ 2 px、1.32〜2.13 Hz）での ROM 誤差（bias）：
  A（hammer 型）+6〜+18°、B +2.6〜+6.7°、C −2.4〜−7.7°、D（Butterworth 6 Hz）−0.5〜+0.7°（RMSE 0.8〜1.8°）。
  鋭い折り返し（三角波）や 3 Hz 以上では 6 Hz でもやや過小評価する（三角波 2.13 Hz で約 −6°）。
- 既存の解析ロジック、既存指標、既存CSVの列構成・値は変更していない（変更前後で既存CSVがバイト単位で一致することを確認）。

### Analysis（2026-12-17: 手関節の2次元符号付き投影角度とROM・試験的指標）
- 手関節の**2次元符号付き投影角度**（atan2）と、それに基づくサイクルごとの ROM（最大 − 最小）を追加した。
  従来の `wrist_deg`（acos、0〜180°）が中間位をまたぐ運動で片側を失い ROM を過小評価する問題に対応する
  （例：−20°〜+30° の運動は従来法 30°、符号付き 50°）。
  - 算出式：u = 手関節 − 肘、v = 遠位点 − 手関節、θ = atan2(u×v, u·v)。y 軸を上向きに反転して計算し、
    `side=Left` は画面上の反時計回りを正、`side=Right` は鏡像として時計回りを正とする。
    既存との関係は `wrist_deg = 180 − |θ|`。
  - `wrist_proj_signed`：既存 `wrist_deg` と同じランドマーク（全タスク）。符号導入の効果だけを比較できる。
  - `wrist_proj_signed_hand`：比較用（byebye/comehere）。Hand 手関節 → 示指MCP を手部ベクトルとし、
    手指屈伸の影響を除く。
  - 出力：フレームごとの角度、サイクルごとの ROM・最大・最小・平均角度（平滑化版 ROM も）、
    central5（既存と同一定義）と全サイクル平均、QC 列。
  - 欠損・極端に短いベクトル（中央値の25%未満または2px未満）・孤立した角度の跳び（2000°/s超）は NaN とし、
    理由を記録する。±180° の不連続はサイクル内で円周平均を中心に展開して処理する。
  - **2次元投影角度であり、解剖学的な掌屈・背屈・橈屈・尺屈ではない**（README に解釈上の注意を記載）。
- 算出方法のバージョン `WRIST_SIGNED_ANGLE_METHOD_VERSION = "wrist_proj_signed_v1_2026-12"` を
  `version_info.py` に追加し、`analysis_info.json` と `wrist_signed_summary.csv` に記録する。
  試験的指標で既存指標は変わらないため、`ANALYSIS_METHOD_VERSION`（`kinematics_v1.2`）は更新していない。

### Added（2026-12-17: 手関節の2次元符号付き投影角度とROM）
- `apraxia_analysis/core/signed_angle.py`：符号付き角度・折り返し・短ベクトル判定・跳び検出・
  連続化しての平滑化・円周平均を中心にした区間統計。
- `apraxia_analysis/wrist_signed_rom.py`：frames.csv / cycles.csv / summary.csv（読み取りのみ）から算出し、
  `wrist_signed_frames.csv` / `wrist_signed_cycles.csv` / `wrist_signed_summary.csv` に出力する。
  - v1.3-dev の解析では、正常終了後に `main.py` から自動で算出（失敗しても既存CSVは保持し警告のみ）。
  - 既存の解析結果にも MediaPipe を再実行せず適用できる CLI
    （`python -m apraxia_analysis.wrist_signed_rom --in_dir … --out_dir …` / `--in_root … --out_root …`）。
    入力フォルダへの書き込み、入力と同じ場所・内側への出力、既存出力の上書き（`--overwrite` なし）は拒否する。
- `tests/test_wrist_signed_rom.py`（25件）と合成ランドマーク生成 `tests/_synthetic_landmarks.py` を追加。
  MediaPipe の抽出関数のみを合成ランドマークに置き換え、実際のタスク処理コードを通した検証を含む。

### Changed（2026-12-17: 手関節の2次元符号付き投影角度とROM）
- `analysis_info.json`（schema 3）：`wrist_signed_angle_method_version` と `wrist_signed_angle_status` を追加し、
  `outputs` に `wrist_signed_*.csv` の SHA-256 を追加。
- `tests/test_version_info.py`：ダミーCSVを使うテストでは手関節角度の後処理を置き換えるよう変更。

### Notes（2026-12-17: 手関節の2次元符号付き投影角度とROM）
- 既存の解析ロジック（`core/math_utils.py`・`tasks/`）、既存指標、既存CSVの列構成・値は変更していない。
  合成ランドマークを実際のタスク処理コードに通し、変更前（63e9f44）と変更後で
  frames/cycles/summary.csv（3タスク計9ファイル、各9サイクル検出）がバイト単位で一致することを確認した。
- 同じランドマークで算出した比較列は、既存の `wrist_deg`・`wrist_deg_range`・`wrist_deg_range_mean_central5`
  と 1e-9° 未満の差で一致した（同一ランドマーク・同一サイクル範囲であることの確認）。
- 既知の事項：hammer の既存ランドマークは「平滑化済み手関節」と「平滑化なしの肘・示指」の組み合わせのため、
  平滑化の遅れで角度振幅が大きく出る（合成データで真の ROM 50° に対し約 55°、手関節も平滑化なしで約 50°）。
  既存 `wrist_deg` にも同様に含まれる。比較のため既存と同じ組み合わせを維持した。
- 3次元座標による掌屈・背屈、橈屈・尺屈の識別は実装していない。

### Added（2026-12-17: バージョン情報・解析メタデータの記録）
- `apraxia_analysis/version_info.py` を新設し、以下を一元管理するようにした。
  - `APP_VERSION = "1.3.0-dev"`（画面表示 `v1.3-dev`）
  - `ANALYSIS_METHOD_VERSION = "kinematics_v1.2"`（運動学的指標の算出方法はv1.2から変更なし）
  - `ONSET_METHOD_VERSION = "onset_v2_2026-07_cue3s"`（`tasks/*.py` が summary.csv に
    書く値と一致することをテストで保証。tasks側の記述は変更していない）
  - Git情報の取得（コミットID・ブランチ・`git describe`・未コミット変更の有無と
    変更／未追跡ファイル名）。取得できない場合は `"unknown"` とし、変更なし（`false`）と区別する。
- 各試行の出力フォルダに解析情報を保存するようにした
  （`apraxia_analysis/main.py` で記録。GUI・CLIのどちらから実行しても同じ）。
  - `analysis_info.json`：そのフォルダで最後に実行した解析の情報（最新状態）。
    run_id、status、アプリ／解析方法／onsetのバージョン、Git情報、解析開始・終了日時
    （タイムゾーン付き）、タスク・condition・side・set/trial・cue_frame、
    Python／MediaPipe／OpenCV／NumPy／pandas／SciPy／Matplotlibのバージョン、
    モデルファイル名とSHA-256、出力CSV（frames/cycles/summary）のSHA-256。
  - `analysis_info_history.jsonl`：全解析実行の履歴（状態が変わるたびに1行追記。削除・上書きしない）。
  - 解析状態 `status` を `running`（解析中）／`completed`（正常終了）／`failed`（異常終了）で管理する。
    解析開始時に `running` で置き換えるため、前回の解析情報を今回のCSVの情報と取り違えない。
    `failed` 時は例外の型名のみ記録し（メッセージはパスを含みうるため記録しない）、
    途中まで出力されたCSVのSHA-256も記録する。
  - 入力動画のSHA-256はオプション（既定OFF）。GUIのチェックボックス（設定は保存せず起動時は常にOFF）、
    またはCLIの `--record_video_sha256` で有効化する。OFF時は `null`（未記録）、取得失敗時は `"unknown"`。
- メタデータの保存に失敗した場合の警告を追加した。解析は継続し、正常に生成されたCSVは保持する。
  - CLI：`[警告][analysis_info]` で始まる警告メッセージを表示。
  - GUI：警告ダイアログとログを表示。`run_id` と `status=completed` を照合し、
    古い／不完全な解析情報を今回の解析のものと誤認しない。
  - 保存に失敗した場合は古い `analysis_info.json` を削除する（前回分は履歴ファイルに残る）。
- GUI：ウィンドウタイトルとヘッダーにアプリバージョン・解析方法バージョン・
  コミットID・未コミット変更の有無を表示するようにした（変更あり＝橙、unknown＝赤系）。
- GUI：解析開始時に未コミット変更がある場合、警告ダイアログを表示するようにした
  （利用者の判断で続行可能。続行した事実はログに残り、状態は analysis_info.json に記録される）。
- `tests/test_version_info.py`（23件）を追加。
- README に「解析情報の記録（analysis_info.json）」節を追加（status の意味、SHA-256照合の方法と限界、
  個人情報の取り扱い、運用上の注意）。

### Changed（2026-12-17: バージョン情報・解析メタデータの記録）
- GUIヘッダーのバージョン表示が v1.2 時点でも `v1.0` に固定されていた問題を修正し、
  `version_info.py` の値を表示するようにした。
- `.gitignore` に `analysis_info.json` / `analysis_info_history.jsonl` / `*.json.tmp` を追加
  （解析結果フォルダ内のメタデータを誤ってコミットしないため）。
- Windows CI の構文チェック対象に `version_info.py` と `main.py` を追加。

### Security / Privacy（2026-12-17: バージョン情報・解析メタデータの記録）
- 解析情報には、参加者ID・氏名・動画ファイル名・絶対パス（動画・出力先・モデル・Python）・
  ユーザー名・ホスト名・例外メッセージを記録しない。
  - 動画は拡張子・ファイルサイズ・（任意で）SHA-256のみ。
  - condition・side・set/trial などは短い英数字の値のみ記録し、それ以外（パス・日本語・空白・
    参加者IDを含む値）は `<redacted>`。
  - 追加オプションは「オプション名＋数値」とフラグのみ記録し、数値以外の値は `<redacted>`。
  - Gitの変更ファイル名・モデルファイル名に参加者IDが含まれる場合も `<redacted>`。
  - 保存時にホームディレクトリのパスが含まれていれば `<redacted>` に置き換える（最終防御）。

### Notes（2026-12-17: バージョン情報・解析メタデータの記録）
- 解析ロジック（`apraxia_analysis/core/`・`tasks/`）、運動学的指標の算出方法、
  既存CSVの列構成・値は一切変更していない。合成動画で変更前（HEAD）と変更後の `main.py` を
  hammer・byebye・comehere の3タスクで実行し、frames/cycles/summary.csv（計9ファイル）が
  バイト単位で一致することを確認した。
- 同一内容のCSV（同一SHA-256）が複数回生成された場合、ハッシュ値のみでは解析実行を
  一意に特定できない（READMEに明記）。
- 既知の事項（本変更の対象外）：hammer の `summary.csv` の `video_file` 列には v1.2 以前から
  動画の絶対パスが記録される。既存CSVの値を変更しない方針のため修正していない（READMEに注意を記載）。
- バージョン更新ルール：`ANALYSIS_METHOD_VERSION` は指標の値が変わりうる変更時のみ更新する
  （UI・メタデータのみの変更では更新しない）。

### Added（2026-12-17: v1.3開発環境の分離）
- `~/Developer/apraxia-analysis-v1.3-dev/` を新規作成し、v1.2研究用環境
  （`~/Desktop/My Project/apraxia-analysis-main/`）から完全に分離した開発環境を構築した。
  - GitHub `origin/main`（コミット `1ba45cb`）から独立した `git clone` を実施
  - `develop` ブランチを `1ba45cb` から新規作成
  - `.venv` を `requirements_v1.2.txt` を基準に構築し、24パッケージ全てのバージョンが
    v1.2と一致することを確認済み
  - MediaPipeモデルファイル（`pose_landmarker_full.task` / `hand_landmarker.task`）を
    研究用フォルダからコピーし、SHA-256が既存記録値と一致することを確認済み
    （研究参加者データではなく、汎用の学習済みモデルファイルのため複製に問題なし）
  - 合成データによる回帰テスト（`tests/test_onset_v2.py`、7件）が全て成功することを確認
  - 専用起動スクリプト `apraxia_app_dev.command` を新設
    （研究用の `apraxia_app.command` とは独立）

### Changed
- `apraxia_app.py`：設定ファイルの保存先を `Path.home() / ".apraxia_app_config.json"`
  から `APP_DIR / ".apraxia_app_config.json"` に変更し、研究用アプリ（v1.2）の設定
  ファイルと衝突しないよう分離した。
  - **この変更は `develop` ブランチのみに適用し、`v1.2`タグ・`main`ブランチの
    研究用コードには一切適用しない。**

### Notes
- 本変更に、研究参加者の動画・CSV・解析結果は一切含まれない
  （いずれも `.gitignore` 対象であり、clone・ファイルコピーのいずれにも含まれて
  いないことを確認済み）。
- `v1.2`タグ、研究用フォルダ、研究用`.venv`、研究用Automatorアプリへの変更は
  一切行っていない。
- 解析ロジック（`apraxia_analysis/`配下、`video_to_*_metrics.py`、`tests/`）への
  変更は無し（設定ファイル分離のみ）。

---

## [v1.2] - 2026-07-24

修士研究の最終解析使用版として保全予定（研究使用環境との一致は最終確認中）。
環境の詳細は `environment_manifest_v1.2_public.txt` / `requirements_v1.2.txt` を参照。

### Analysis
- hammer・byebye・comehereの正式onset検出を、Cue+3秒以降の探索に統一
  （`onset_method_version`: `onset_v2_2026-07_cue3s`、コミット `7842b51`）
- 3秒以降にonsetを検出できない場合は旧位置へ黙って代替せず、検出不能として扱うよう変更

### Library
- v1.1から変更なし（`requirements_v1.2.txt`参照）

---

## [v1.0] - 2026-07-17

実験開始時点のバージョン。
環境の詳細は `environment_manifest_2026-07-15_public.txt` を参照。
