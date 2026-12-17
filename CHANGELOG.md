# Changelog

このプロジェクトの重要な変更を記録する。
形式は [Keep a Changelog](https://keepachangelog.com/) に準拠し、日本語で記述する。
研究用途の特性上、通常の `Added`/`Changed`/`Fixed` に加えて、解析方法・運動学的指標
・使用ライブラリの変更を独立して追跡できるよう `Analysis` / `Library` 区分を設ける。

## [Unreleased]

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
