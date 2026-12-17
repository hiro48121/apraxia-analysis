# Changelog

このプロジェクトの重要な変更を記録する。
形式は [Keep a Changelog](https://keepachangelog.com/) に準拠し、日本語で記述する。
研究用途の特性上、通常の `Added`/`Changed`/`Fixed` に加えて、解析方法・運動学的指標
・使用ライブラリの変更を独立して追跡できるよう `Analysis` / `Library` 区分を設ける。

## [Unreleased]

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
