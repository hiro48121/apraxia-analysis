# Apraxia Analysis

上肢失行症の動作解析ツール。
スマートフォンで撮影した動画から MediaPipe でキーポイントを抽出し、
繰り返し動作のサイクル指標（周期・振れ幅・ROM・リズム変動係数など）を自動算出する。

---

## 対応タスク

| タスク | 動作 | 使用モデル |
|--------|------|-----------|
| `hammer` | 打鍵動作（ハンマー振り） | Pose |
| `byebye` | 手を振る動作（バイバイ） | Pose + Hand |
| `comehere` | 手招き動作（おいでおいで） | Pose + Hand |

---

## 出力ファイル

解析結果は以下のサブフォルダ構成で保存されます：

```
出力先フォルダ/
└── {参加者ID}/
    └── {タスク}/
        └── set{セットID}_trial{試行ID}/
            ├── frames.csv
            ├── cycles.csv
            ├── summary.csv
            ├── waveform_*.png
            ├── analysis_info.json            ← v1.3-dev〜 解析情報（最新）
            ├── analysis_info_history.jsonl   ← v1.3-dev〜 解析情報（全履歴）
            ├── wrist_signed_frames.csv       ← v1.3-dev〜 手関節の符号付き投影角度（試験的）
            ├── wrist_signed_cycles.csv       ←   同 サイクル単位
            ├── wrist_signed_summary.csv      ←   同 集計
            └── overlay_*.mp4   ← オーバーレイ動画作成時のみ生成
```

| ファイル | 内容 |
|---------|------|
| `frames.csv` | フレームごとのキーポイント座標・速度・角度 |
| `cycles.csv` | 検出された各サイクルの指標 |
| `summary.csv` | 試行全体のサマリ指標（周期・CV・ROM 等） |
| `waveform_*.png` | 変位波形グラフ（hammer：手首、byebye/comehere：示指） |
| `overlay_*.mp4` | 骨格ランドマークを重畳したオーバーレイ動画 |
| `wrist_signed_*.csv` | 手関節の2次元符号付き投影角度とROM（試験的指標。「手関節の2次元符号付き投影角度と ROM」節参照） |
| `analysis_info.json` / `analysis_info_history.jsonl` | 解析情報（バージョン・コミット・日時・環境等。「バージョン管理」節の「解析情報の記録」参照） |

---

## 主な解析指標

### central5 指標（主解析）

**central5** は全検出サイクルを時間順に並べた第4〜第8サイクルを指す（selected10 内の第4〜8番ではない）。
GUI解析結果サマリは central5 指標を中心にセクション見出し付きで表示する。
summary.csv には central5 系指標を英語列名で出力する（`cycle_time_mean_s_central5` 等）。
振幅（`amp_mean_px_central5` / `amp_sd_px_central5`）は summary.csv には残るが GUI には表示しない。

### selected10 指標（補助・後方互換）

selected10 はサイクル時間 CV が最小の連続10サイクル。以下の指標は後方互換性・補助確認用として summary.csv に残すが、GUI主表示からは外れている。

全タスク共通：
- **start_to_onset_s** : Cue から動作開始までの時間（秒）
- **cycle_time_mean_s_selected10** : 選択サイクルの平均サイクル時間（秒）
- **rhythm_cv_selected10** : リズム変動係数（SD / mean）
- **waveform_mean_corr_10** : 選択サイクルの波形類似度・平均相関
- **waveform_pass_10** : 波形類似度の合格判定（1=合格）

hammer 固有：
- **hit_time_mean_s** : 打鍵時間・平均（秒）
- **lift_time_mean_s** : 振り上げ時間・平均（秒）
- **direction_deg_abs_mean** : 運動方向角度・平均（度）
- **traj_len_px_mean** : 軌道長・平均（ピクセル）
- **vmax_px_s_mean** : 最大速度・平均（ピクセル/秒）
- **shoulder/elbow/wrist_deg_range_mean** : 肩・肘・手関節可動域・平均（度）

byebye / comehere 固有：
- **selected10_area_px2_mean_over_cycles** : 面積・平均（ピクセル²）
- **selected10_traj_len_px_mean_over_cycles** : 軌道長・平均（ピクセル）
- **selected10_max_speed_px_s_mean_over_cycles** : 最大速度・平均（ピクセル/秒）
- **shoulder/elbow/wrist/index_mcp_deg_range_mean** : 肩・肘・手関節・手指MP関節可動域・平均（度）

---

## ファイル構成

```
.
├── apraxia_app.py            # デスクトップGUI（tkinter）★現在の推奨起動方法
├── apraxia_app.command       # ダブルクリック起動用ランチャー（macOS 専用）
├── apraxia_app.bat           # ダブルクリック起動用ランチャー（Windows 専用）
├── apraxia_analysis/         # 解析モジュール（パッケージ）
│   ├── main.py               # CLI エントリポイント
│   ├── core/                 # 全タスク共通モジュール
│   │   ├── math_utils.py     # 信号処理・サイクル検出・角度計算など共通ユーティリティ
│   │   └── video_extractor.py# MediaPipe による座標抽出（全タスク共通）
│   └── tasks/
│       ├── hammer.py         # hammer タスク固有ロジック
│       ├── byebye.py         # byebye タスク固有ロジック
│       └── comehere.py       # comehere タスク固有ロジック
└── video_to_*_metrics.py     # 【旧版・参照用】タスク別スタンドアロンスクリプト
                               # 現在は apraxia_app.py + apraxia_analysis/ を使用
                               # 削除せず参照用として保持
```

---

## バージョン管理

Gitタグごとに、解析プログラムの版と研究上の位置づけを以下のとおり区別する。

| タグ | 位置づけ |
|------|---------|
| `v1.0` | 実験開始時のバージョン |
| `v1.2` | 修士研究の最終解析使用版として保全予定（実際の研究使用環境との一致を最終確認する） |
| `v1.3` 以降 | 今後の研究・開発用 |

各タグ時点の実行環境（Pythonバージョン・全ライブラリバージョン・MediaPipeモデルファイルのSHA-256・onset検出方式のバージョン等）は、以下のファイルに記録している。

- `environment_manifest_2026-07-15_public.txt` … v1.0時点の環境記録
- `environment_manifest_v1.2_public.txt` … v1.2時点の環境記録
- `requirements_v1.2.txt` … v1.2時点で動作確認済みのライブラリ構成（バージョン固定）

  ※ 上記ファイル名の `_public` は、個人名を含むローカル絶対パスを
     `/Users/<user>/...` のような汎用表記に置き換えた公開用である
     ことを示す。個人のローカル環境情報を含む原本（`_public` の
     付かない同名ファイル）は `.gitignore` によりリポジトリ管理対象
     外とし、ローカルのみで保持する。

### 解析情報の記録（analysis_info.json）［v1.3-dev〜］

v1.3-dev 以降は、解析のたびに各試行の出力フォルダ（`results/<pid>/<task>/set<N>_trial<N>/`）へ、
既存のCSVとは別に以下の2ファイルを保存する。**既存CSV（frames/cycles/summary）の内容・列構成は変更しない。**

| ファイル | 内容 |
|---|---|
| `analysis_info.json` | そのフォルダで最後に実行した解析の情報（最新状態のみ。解析のたびに置き換わる） |
| `analysis_info_history.jsonl` | 全解析実行の履歴（1行1記録・追記のみ。削除・上書きしない） |

バージョンは `apraxia_analysis/version_info.py` で一元管理し、アプリ画面のタイトル・ヘッダーにも
アプリのバージョン（`v1.3-dev`）・解析方法のバージョン・コミットID・未コミット変更の有無を表示する。

**主な記録項目**：`run_id`（解析1回ごとの一意なID）、`status`、`app_version`、
`analysis_method_version`（現在 `kinematics_v1.2`）、`onset_method_version`、
Git情報（コミットID・ブランチ・`git describe`・未コミット変更の有無と変更ファイル名）、
解析開始・終了日時（タイムゾーン付き）、タスク・condition・side・set/trial・cue_frame、
Python／MediaPipe／OpenCV／NumPy／pandas／SciPy／Matplotlib のバージョン、
モデルファイル名とSHA-256、出力CSVのSHA-256。

#### 解析状態（status）

| status | 意味 |
|---|---|
| `running` | 解析開始時に記録。**この状態のまま残っている場合は、解析が中断された（強制終了・PCのスリープ等）ことを示す。結果を使用しないこと。** |
| `completed` | 解析が正常終了した。 |
| `failed` | 解析が異常終了した（`error_type` に例外の型名のみ記録）。**出力フォルダのCSVは今回の解析で途中まで書き換えられている可能性がある。** |

- 履歴ファイルには状態が変わるたびに1行追記する（1回の解析で `running` → `completed`/`failed` の2行）。
  **`run_id` ごとに最後の行が、その解析の最終状態である。**
- 解析開始時に `analysis_info.json` は今回の解析（`running`）で置き換わるため、
  前回の解析情報を今回のCSVの情報と取り違えることはない（前回分は履歴ファイルに残る）。
- メタデータの保存に失敗した場合は、古い `analysis_info.json` を削除したうえで警告を表示する
  （GUI：警告ダイアログとログ、CLI：`[警告][analysis_info]` で始まるメッセージ）。
  **解析で正常に生成されたCSVはそのまま保持する。** この場合、その解析結果のバージョン情報は
  記録されていないため、再現性が必要なら原因を確認のうえ再解析する。

#### 未コミット変更と Git 情報

- 解析開始時にコミットされていないコード変更（追跡ファイルの変更、`.gitignore` 対象外の
  未追跡ファイル）がある場合、GUIは警告ダイアログを表示する。続行は利用者の判断で可能だが、
  **その結果はコミットIDだけでは再現できない**（`git.has_uncommitted_changes: true` と変更ファイル名が記録される）。
  研究に使用する解析は、コミット済みの状態で実行すること。
- Git が使えない環境（git未インストール、ZIP配布、アプリフォルダがリポジトリでない等）では
  `commit_id` と `has_uncommitted_changes` を `"unknown"` とする。**`"unknown"` は「変更なし（`false`）」を意味しない。**

#### CSV と解析実行の対応づけ（SHA-256 による照合）

同じフォルダで再解析すると CSV と `analysis_info.json` は上書きされるが、履歴ファイルの
各 `completed` 行の `outputs.<ファイル名>.sha256` と、手元のCSVの SHA-256 を照合すれば、
そのCSVを生成した解析実行を探せる。

```bash
shasum -a 256 summary.csv        # macOS
certutil -hashfile summary.csv SHA256   # Windows
```

> **注意：SHA-256 だけでは解析実行を一意に特定できない場合がある。**
> 本解析は決定論的であるため、同じ動画・同じ条件・同じコード／環境で再解析すると、
> 内容が完全に同じCSV（＝同じSHA-256）が生成される。この場合、履歴の複数の行が一致する。
> - 一致した実行はいずれも「同じ結果を生成した」と解釈する（結果の再現が確認された記録でもある）。
> - 現在フォルダにあるCSVを**最後に書き込んだ**実行は、`analysis_info.json` の `run_id`
>   （`status: completed` かつ `outputs` のSHA-256が手元のCSVと一致する場合）である。
> - 一致した行どうしでコミットIDや環境が異なる場合、「どの版で生成したか」はハッシュからは
>   区別できない（どの版でも同じ結果になったことを示す）。
> - CSVを別の場所へコピー・集計する際は、`run_id` を併せて控えておくこと。

#### 個人情報の取り扱い

解析情報には、研究参加者を識別しうる以下の情報を**記録しない**。

- 参加者ID（`--participant_id`）、氏名
- 動画ファイル名（参加者IDや氏名を含みうるため。拡張子・ファイルサイズ・任意でSHA-256のみ記録）
- 動画・出力先・モデル・Python等の絶対パス、ユーザー名、ホスト名
- 例外メッセージ（パスを含みうるため。例外の型名のみ記録）

記録する値も、短い英数字の値（condition・side・set/trial など）と数値の追加オプションのみとし、
それ以外の文字列（パス・日本語・空白を含む値、参加者IDを含む値）は `<redacted>` に置き換える。
ホームディレクトリのパスが万一含まれた場合も、保存時に `<redacted>` に置き換える。

入力動画の SHA-256 は既定では記録しない（GUIのチェックボックス、またはCLIの
`--record_video_sha256` で有効化。長い動画では計算に時間がかかる）。
記録しなかった場合は `null`、取得に失敗した場合は `"unknown"` となる。

運用上の注意：

- **動画ファイル名に氏名を含めないこと。** 解析情報には記録しないが、hammer の `summary.csv` の
  `video_file` 列には v1.2 以前から**動画の絶対パスがそのまま記録される**（既存CSVの列構成・値を
  変更しない方針のため、本変更では修正していない）。CSVを共有・公開する際はこの列に注意する。
- `analysis_info.json` / `analysis_info_history.jsonl` は `.gitignore` 対象であり、リポジトリには含めない。
- 解析方法のバージョン（`ANALYSIS_METHOD_VERSION`）は、運動学的指標の値が変わりうる変更
  （算出式・パラメータ既定値・サイクル選択規則など）を行ったときのみ更新する。

---

## 環境構築

Python 3.10 以上を推奨。

```bash
pip install mediapipe opencv-python numpy pandas scipy matplotlib Pillow av
```

> **matplotlib** は GUI の波形連動表示機能に必要です。インストールされていない場合、波形グラフは表示されません（解析自体は実行されます）。

MediaPipe のモデルファイル（`.task`）は別途ダウンロードし、`models/` フォルダに配置してください：
- [pose_landmarker_full.task](https://developers.google.com/mediapipe/solutions/vision/pose_landmarker)
- [hand_landmarker.task](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker)

```
apraxia-analysis-main/
└── models/
    ├── pose_landmarker_full.task   ← Pose モデル
    └── hand_landmarker.task        ← Hand モデル（byebye / comehere 用）
```

`models/` フォルダに上記のファイル名で配置すると、アプリ起動時に自動でセットされます。

### Windows 環境での注意事項（日本語パス制限）

Windows 環境では、**日本語・全角文字を含むパスで OpenCV や MediaPipe の読み込みに失敗する**場合があります。

以下のすべてを英数字のみのパスに配置してください：

- アプリ本体（`apraxia_app.py` があるフォルダ）
- 動画ファイル
- `models/` フォルダ（モデルファイル）
- 出力先フォルダ

**推奨配置例：**

```
C:\apraxia-analysis-main\
├── apraxia_app.py
├── apraxia_analysis\
├── models\
│   ├── pose_landmarker_full.task
│   └── hand_landmarker.task
├── videos\       ← 動画はここに保存
└── results\      ← 出力先フォルダ
```

日本語を含むパスが検出された場合は、解析開始時に「解析前チェック」で停止し、該当パスと対処方法を案内します。

---

## 使い方

### A. デスクトップGUI（推奨）

```bash
python apraxia_app.py
```

ダブルクリックで起動するランチャーも用意されています：

| OS | ファイル | 操作 |
|----|---------|------|
| macOS | `apraxia_app.command` | ダブルクリック |
| Windows | `apraxia_app.bat` | ダブルクリック |

> **macOS の初回起動時**: Gatekeeper によりブロックされる場合は、右クリック →「開く」を選択してください。

#### GUI の機能概要

**左パネル**

| 機能 | 説明 |
|------|------|
| 動画選択・プレビュー | 解析対象の動画ファイルを選択。選択後に先頭フレームをプレビュー表示 |
| 動画プレーヤー | 再生・停止・コマ送り・シークスライダーで動画を確認 |
| 波形連動表示 | 解析完了後に波形グラフを表示。動画の再生位置に連動して縦線カーソルが動く |
| ログ | 解析の進捗・エラーメッセージをリアルタイム表示 |

**右パネル**

| 機能 | 説明 |
|------|------|
| タスク・側の選択 | hammer / byebye / comehere、Left / Right を選択 |
| 患者情報入力 | 参加者ID・セットID・試行ID・Cueフレームを入力 |
| モデルファイル設定 | Pose / Hand モデルのパスを指定 |
| 出力先フォルダ設定 | 解析結果の保存先を指定 |
| 解析前チェック | 解析開始ボタン押下時に動画・モデル・FPS・HEVC・パス・Cueフレームなどを自動確認。停止項目があれば解析を止め、詳細ウィンドウで理由を表示 |
| 解析開始ボタン | 解析をバックグラウンドで実行 |
| オーバーレイ動画作成ボタン | 解析後に骨格ランドマークを重畳した動画を生成 |
| スクリーンショット保存ボタン | 現在の動画フレームと波形グラフを1枚のPNGとして出力フォルダに保存（解析完了後に有効化） |
| 解析結果サマリ | `summary.csv` の主要指標を解析完了後にセクション見出し付きで表示。central5 指標を中心に構成し、平均値と標準偏差は「平均値 ± 標準偏差」形式で1行表示 |

#### 波形連動表示について

解析完了後、左パネルの「波形連動表示」エリアに波形グラフが自動表示されます。

- **横軸**：時刻（秒）
- **縦軸**：タスクに応じた変位
  - hammer：`wrist_y_px_sm`（MediaPipe Pose の手首関節Y座標）
  - comehere：`index_y_px_sm`（MediaPipe Hand の人差し指先端ランドマーク（#8）のY座標）
  - byebye：`index_x_px_sm`（MediaPipe Hand の人差し指先端ランドマーク（#8）のX座標）
- **赤い縦線**：動画の現在再生位置に対応するカーソル
- 外れ値フレーム（`outlier_flag = 1`）および前後 ±1 フレームはマスクされ、線が途切れて表示されます
- `frames.csv` は読み取り専用で参照しており、ファイルは変更されません
- 波形グラフをクリックすると、クリックした時刻に対応するフレームへ動画がシークします

#### シーク精度について

| 操作 | シーク方式 |
|------|----------|
| 波形クリック | 正確シーク（指定フレームへ逐次読み出し） |
| スライダードラッグ | 粗いプレビュー（ドラッグ中は速度優先） |
| スライダー解放 | 正確シーク（マウスを離したタイミングで確定） |
| コマ送り | 正確シーク（1フレームずつ逐次読み出し） |

hammer / byebye / comehere の3タスクすべてでシーク整合性を確認済みです。このシーク改善は解析ロジック・CSV・PNG・MP4 出力に影響しません。

#### オーバーレイ動画について

解析完了後に「オーバーレイ動画を作成」ボタンを押すと、骨格ランドマーク（肩・肘・手首・指先）を重畳した動画（`overlay_*.mp4`）が出力フォルダに生成されます。

タスクによって表示内容が異なります：

| タスク | 表示内容 |
|--------|---------|
| `hammer` | 肩・肘・手首・示指先端（Pose ランドマーク） |
| `byebye` / `comehere` | 上記に加え、Hand ランドマーク（手首・示指 MCP・PIP・先端）も表示 |

既存の `summary.csv`・`cycles.csv`・`frames.csv`・waveform PNG はオーバーレイ動画作成時に変更されません。

#### 解析前チェックについて

解析開始ボタンを押すと、解析実行前に以下の項目が自動確認されます。

| チェック項目 | 停止（❌） | 注意（⚠️） | OK（✅） |
|---|---|---|---|
| 動画ファイル | 未選択・存在しない | — | 存在する |
| 動画読み込み | 読み込み失敗 | HEVC形式（変換対応） | 読み込み可 |
| FPS取得 | 取得失敗 | 60fps想定と異なる | 取得成功 |
| フレーム数取得 | 取得失敗 | HEVC形式 | 取得成功 |
| Poseモデル | 未設定・見つからない | — | 存在する |
| Handモデル | byebye/comehere で未設定 | — | OK（hammerは不要） |
| 出力先フォルダ | 使用不可 | — | OK |
| 日本語・全角パス | Windows で検出 | macOS で検出 | なし |
| Cueフレーム | — | 0以外 | 0 |
| HEVC判定 | — | HEVC形式または判定不可 | 通常動画 |
| タスク選択 | 未選択 | — | 選択済み |

- **停止項目あり**：解析は開始されません。詳細ウィンドウで理由を確認してください。
- **注意のみ**：追加の確認ダイアログなしで解析を続行します。
- 「詳細」ボタンから詳細ウィンドウをいつでも開けます（非モーダル）。
- HEVC形式の動画は自動的にH.264へ変換されるため、HEVC検出は停止理由になりません。

#### スクリーンショット保存について

解析完了後、「スクリーンショット保存」ボタンが有効化されます。ボタンを押すと、現在プレーヤーに表示されている動画フレームと波形グラフを1枚のPNG画像として出力フォルダに保存します。

- ファイル名：`screenshot_{動画名}_frame{フレーム番号}.png`
- 保存先：解析結果フォルダ（`set{セットID}_trial{試行ID}/` 直下）
- レイアウト：上段に情報バー（タスク・フレーム番号・時刻・波形列名）、中段に動画フレーム、下段に波形グラフ

---

### B. コマンドライン

```bash
# hammer タスク
python -m apraxia_analysis.main \
  --task hammer \
  --video /path/to/video.mov \
  --pose_model /path/to/pose_landmarker_full.task \
  --out_dir /path/to/output \
  --participant_id P001 --set_id 1 --trial_id 1

# byebye / comehere タスク（Hand モデルも必要）
python -m apraxia_analysis.main \
  --task byebye \
  --video /path/to/video.mov \
  --pose_model /path/to/pose_landmarker_full.task \
  --hand_model /path/to/hand_landmarker.task \
  --out_dir /path/to/output \
  --participant_id P001 --set_id 1 --trial_id 1
```

v1.3-dev 以降は、`--record_video_sha256` を付けると入力動画の SHA-256 も解析情報に記録する（既定 OFF）。
解析情報の保存に失敗した場合は `[警告][analysis_info]` で始まる警告を表示する（解析結果のCSVは保持される）。

---

## サイクル選択アルゴリズム

1. 手首速度のベースライン（中央値 + k×MAD）を閾値として動作区間を自動検出
2. カスタム実装の局所極値検出（プロミネンス閾値・最小間隔・振れ幅フィルタ）でサイクルを検出
3. `target_cycles`（デフォルト10）個の連続サイクルを全窓で走査し、最適な窓を選択
   - **hammer / byebye / comehere** : サイクル時間の変動係数（CV）が最小の窓を選択（3タスク共通）
4. 選択ブロックの波形相関（各サイクル vs ブロック平均波形）で一致性を評価し `waveform_pass_10` を出力
5. 全検出サイクルを時間順に並べた第4〜第8サイクル（**central5**）の指標を `summary.csv` に追加出力
   - `central5_available` : 第4〜第8サイクルが5本揃っているか（1=揃っている / 0=不足）
   - `n_cycles_central5` : central5 として実際に使用したサイクル数（通常5）
   - `qc_cycle_count_warning` : 検出サイクル数が `target_cycles` と異なる場合に 1（要確認フラグ）
   - `cycle_time_mean_s_central5` / `cycle_time_sd_s_central5` / `rhythm_cv_central5`
   - `amp_mean_px_central5` / `amp_sd_px_central5`
   - `traj_len_mean_px_central5` / `traj_len_sd_px_central5`
   - `max_speed_mean_px_s_central5` / `max_speed_sd_px_s_central5`
   - **central5 は selected10 内の第4〜8番ではなく、全検出サイクルの時間順第4〜8サイクル**

---

## 動画形式について

### 対応形式

MOV / MP4 / AVI など主要な形式に対応しています。

### HEVC（H.265）動画について

iPhoneで撮影した動画は HEVC（H.265）形式の場合があります。
HEVC動画は **解析時に自動的に H.264 形式へ変換** されます。変換には **PyAV** が必要です。

動画選択直後にプレビューエリアへ以下のいずれかのメッセージが表示された場合、HEVC形式と判定されています：

> ⚠ HEVC（H.265）形式です　解析時に自動的にH.264へ変換されます

（PyAV がインストール済みの場合：コーデックを直接確認して確定表示）

> ⚠ HEVC（H.265）形式の可能性があります　解析時に自動的にH.264へ変換されます

（PyAV 未インストールまたは確認失敗の場合：タイムアウトにより推定表示）

HEVC形式の動画は、解析時にH.264形式へ自動変換される場合があります。変換後のファイルは `{元ファイル名}_h264.mp4` として元動画と同じフォルダに保存されます（パスに日本語が含まれる場合はアプリフォルダ直下に保存）。次回以降は変換済みファイルを直接選択することを推奨します。

動画変換により、ランドマーク推定や算出指標にごく軽微な差が生じる可能性があります。同一データの比較や再解析では、同一形式の動画を用いることを推奨します。

### PyAV のインストール手順

**Mac / Windows 共通：**

```bash
pip install av
```

**Windows でエラーが出る場合：**

PyAV は内部で ffmpeg を使用しています。Windows 環境でインストールに失敗する場合は、先に ffmpeg をインストールしてください。

1. [ffmpeg 公式サイト](https://ffmpeg.org/download.html) からインストーラーをダウンロード
2. インストール後、`ffmpeg` にパスを通す（システム環境変数の `Path` に追加）
3. 改めて `pip install av` を実行

---

## CSV files

* `frames.csv`: frame-by-frame data, including coordinates, angles, and velocities.
* `cycles.csv`: cycle-by-cycle data. Each row corresponds to one detected cycle.
* `summary.csv`: aggregated values calculated from detected cycles, including selected10, central5, and all-cycle summaries.

---

## Cycle selection

* `all`: all detected cycles.
* `selected10`: ten selected cycles used for analysis checking.
* `central5`: the central five cycles within selected10.
* The primary values for research, Excel entry, and SPSS analysis should be taken from `central5` columns in `summary.csv`.
* `selected10` and `all` values should be retained as QC/reference values.

---

## Unified kinematic variable names

For research documentation, Excel management, and SPSS analysis, the following unified variable names are used:

```text
start_to_onset
cycle_time
strike_time
upswing_time
direction
trajectory
max_velocity
shoulder_rom
elbow_rom
wrist_rom
index_mcp_rom
shoulder_rom_mean
elbow_rom_mean
wrist_rom_mean
index_mcp_rom_mean
rhythm_cv
area
```

---

## Hammer variables

For the hammer task, use the following variables.

| Unified variable name | Current summary.csv column       |
| --------------------- | -------------------------------- |
| start_to_onset        | start_to_onset_s                 |
| cycle_time            | cycle_time_mean_s_central5       |
| strike_time           | hit_time_mean_s_central5         |
| upswing_time          | lift_time_mean_s_central5        |
| direction             | direction_deg_abs_mean_central5  |
| trajectory            | traj_len_mean_px_central5        |
| max_velocity          | max_speed_mean_px_s_central5     |
| shoulder_rom          | shoulder_deg_range_mean_central5 |
| elbow_rom             | elbow_deg_range_mean_central5    |
| wrist_rom             | wrist_deg_range_mean_central5    |
| shoulder_rom_mean     | shoulder_deg_mean_mean_central5  |
| elbow_rom_mean        | elbow_deg_mean_mean_central5     |
| wrist_rom_mean        | wrist_deg_mean_mean_central5     |

The following variables are not used for the hammer task:

```text
index_mcp_rom
index_mcp_rom_mean
rhythm_cv
area
```

---

## Comehere and byebye variables

For the comehere and byebye tasks, use the following variables.

| Unified variable name | Current summary.csv column        |
| --------------------- | --------------------------------- |
| start_to_onset        | start_to_onset_s                  |
| cycle_time            | cycle_time_mean_s_central5        |
| trajectory            | traj_len_mean_px_central5         |
| max_velocity          | max_speed_mean_px_s_central5      |
| shoulder_rom          | shoulder_deg_range_mean_central5  |
| elbow_rom             | elbow_deg_range_mean_central5     |
| wrist_rom             | wrist_deg_range_mean_central5     |
| index_mcp_rom         | index_mcp_deg_range_mean_central5 |
| shoulder_rom_mean     | shoulder_deg_mean_mean_central5   |
| elbow_rom_mean        | elbow_deg_mean_mean_central5      |
| wrist_rom_mean        | wrist_deg_mean_mean_central5      |
| index_mcp_rom_mean    | index_mcp_deg_mean_mean_central5  |
| rhythm_cv             | rhythm_cv_central5                |
| area                  | area_mean_px2_central5            |

The following variables are not used for comehere and byebye:

```text
strike_time
upswing_time
direction
```

Important:

* `direction` is used only for the hammer task.
* `direction` should not be used for comehere or byebye.
* Even if internal columns such as `plane_deg` exist, they should not be treated as the research variable `direction`.
* `strike_time` and `upswing_time` are hammer-specific variables.
* `rhythm_cv` and `area` are used for comehere and byebye.
* `index_mcp_rom` and `index_mcp_rom_mean` are used for comehere and byebye, but not for hammer.

---

## Note on mean angle variables

`shoulder_rom_mean`, `elbow_rom_mean`, `wrist_rom_mean`, and `index_mcp_rom_mean` indicate mean joint angles, not the mean of ROM values.

`shoulder_rom_mean`、`elbow_rom_mean`、`wrist_rom_mean`、`index_mcp_rom_mean` は、ROM値の平均ではなく、各関節角度の平均値を示す。

---

## Output compatibility note

The CSV file names, column names, column order, and values of `frames.csv`, `cycles.csv`, and `summary.csv` must not be changed.

Do not change:

* CSV file names
* CSV column names
* CSV values
* analysis logic
* cycle detection logic
* GUI behavior
* existing output structure

---

## 手関節の2次元符号付き投影角度と ROM（v1.3-dev〜・試験的指標）

従来の `wrist_deg`（acos による 0〜180° の非符号角）は、中間位（一直線）を境に角度が折り返すため、
中間位をまたぐ運動では片側の運動が失われ ROM を過小評価する（例：−20°〜+30° の運動は
従来法で 30°、符号付きでは 50°）。そこで atan2 による**符号付きの 2 次元投影角度**を追加した。
**従来の `wrist_deg`・`wrist_deg_range`・`wrist_rom` 等は変更せず、結果は別ファイルに出力する。**

> **重要：これは画像上の 2 次元投影角度であり、解剖学的な掌屈・背屈角度や橈屈・尺屈角度ではない。**
> 研究上は「手関節の2次元投影角度（符号付き）」として扱い、掌屈・背屈と記載しないこと。

### 算出方法

```
u = 手関節 − 肘（前腕ベクトル）      v = 遠位点 − 手関節（手部ベクトル）
θ = atan2(u × v, u · v)            u × v = ux·vy − uy·vx      （単位：度、範囲 −180°〜180°）
1サイクルの ROM = max(θ) − min(θ)   （サイクル範囲は既存 cycles.csv と同一）
```

- θ = 0°：画像上で手部が前腕の延長線上にある（**画像上の**中間位）。
- 画像座標は y 軸が下向きのため、y を反転して計算する。`side=Left` では**画面上の反時計回りが正**、
  `side=Right` では鏡像として**時計回りが正**（左右の鏡像動作で符号が一致する）。
- 既存の角度との関係：`wrist_deg = 180 − |θ|`（同じランドマークなら数学的に一致。出力の QC 列で確認できる）。

| method（列名の接頭辞） | 対象 | 前腕ベクトル u | 手部ベクトル v |
|---|---|---|---|
| `wrist_proj_signed` | 全タスク | 肘→手関節（Pose、**非平滑化**） | hammer は Pose 示指（19/20）、byebye/comehere は Hand 示指先端（欠損時 Pose 示指）。既存 `wrist_deg` と同じ部位 |
| `wrist_proj_signed_hand` | byebye / comehere | 肘→手関節（Pose） | Hand 手関節（0）→ 示指MCP（5）（指先を使わないため手指屈伸の影響を受けない） |

- hammer の既存 `wrist_deg` は平滑化済みの手関節（`wrist_*_px_sm`）と平滑化なしの肘・示指を組み合わせているが、
  符号付き角度では**手関節も非平滑化座標**（`wrist_*_px_raw`）を使う（理由は「平滑化」を参照）。
  既存の 200 px 外れ値判定（`outlier_flag=1`）と `wrist_valid=0` のフレームは欠損として扱う。
- 既存 `wrist_deg` との照合（QC 列）には、既存と同じ点（hammer は平滑化済み手関節）で再計算した値を使う。

### 平滑化（方法D：角度を算出した後に角度を平滑化）

各フレームの角度を非平滑化座標から算出し、その角度の時系列を平滑化してから、既存のサイクル区間で ROM を集計する。
平滑化なし（`raw`）と平滑化あり（主たる方法 `bw2_6hz`）の両方を保存する。

| 項目 | 設定（暫定） |
|---|---|
| フィルタ | 2次 Butterworth 低域通過、往復適用（`scipy.signal.filtfilt`、位相のずれなし）、遮断周波数 **6 Hz**（全課題共通） |
| 遮断周波数の根拠 | 健常者の平均サイクル時間 0.61〜0.76 s（動作周波数 約 1.3〜1.6 Hz）。合成データで 1〜2 Hz の ROM 誤差が小さく、ノイズによる ROM の過大評価を抑えられた（下記）。実動画・既知角度・残差分析での検証は今後の課題 |
| 対象者ごとの変更 | しない（全試行に同じ設定を適用） |
| 処理順序 | ① 欠損・短ベクトル・孤立した跳びを NaN → ② NaN を飛ばして角度を連続化（unwrap、±180° の折り返しを除去） → ③ **0.1 s 以下**の内部欠損を線形補間（fps から換算：60 fps で 6 フレーム、30 fps で 3 フレーム。端の欠損・長い欠損は補間しない） → ④ 残る NaN で区切られた**連続した有効区間ごと**にフィルタ → ⑤ −180°〜180° に折り返す → ⑥ 既存サイクル区間で ROM を集計 |
| 短い区間 | 0.2 s 未満（かつ filtfilt の最低長未満）の有効区間はフィルタせず NaN（`qc_*_n_segments_too_short`） |
| 端点 | 有効区間の両端から遮断周波数の1周期（6 Hz で 10 フレーム@60fps）以内を `*_edge=1` とする（反射延長で処理するが過渡応答の影響を受けうる）。サイクル内の該当数は `*_n_edge_frames` |
| 欠損が多いサイクル | 有効フレーム率 < 0.5 のサイクルは ROM 等を NaN とし `*_excluded=1`（raw・フィルタ版とも）。central5 は残りで平均し、`*_n_cycles_valid_central5` に使用サイクル数を記録 |
| 比較用フィルタ | CLI の `--compare_filters bw2_8hz,sg2_0p15s` 等で追加出力できる（`bw{次数}_{遮断}hz`、`sg{次数}_{窓秒}s`、小数点は `p`）。主たる方法は `--primary_filter` で変更できるが、研究では全試行に同じ設定を使うこと |

**なぜ方法Dか（合成データによる比較。詳細は `tools/smoothing_comparison/`）**

| 方法 | 概要 | ROM の偏り |
|---|---|---|
| A 従来法（hammer） | 手関節のみ移動平均 0.15 s | hammer 型（前腕も動く）で**過大**（1.64 Hz で +6°、2.13 Hz で +10°）。平滑化した点と生値の点の位置がずれるため（時間遅れではない） |
| B 平滑化なし | — | ノイズがなければ 0。ノイズで**過大**（σ 2 px で +2.6〜+6.7°） |
| C 全点を移動平均 | 全ランドマークに 0.15 s | 振幅の減衰で**過小**（ROM 50°、1.64 Hz で −4.8°、2.13 Hz で −7.9°） |
| D 角度を Butterworth 6 Hz | 本実装 | ノイズなしで −0.2°（1.64 Hz）、ノイズ σ 2 px で bias −0.5〜+0.7°・RMSE 0.8〜1.8°（1.32〜2.13 Hz）、欠損・跳びにも安定 |

- 中心移動平均・filtfilt・Savitzky–Golay はいずれも位相のずれがなく、ピーク時刻のずれは 0 フレームであった。
- 鋭い折り返し（三角波）や 3 Hz 以上の速い運動では 6 Hz でも ROM をやや過小評価する（三角波 2.13 Hz で約 −6°）。
  比較用の `bw2_8hz`、`sg2_0p15s` との差を確認すること。

### 前処理・例外処理

| 項目 | 処理 |
|---|---|
| 欠損 | いずれかの点が欠損したフレームは NaN（`invalid_reason=missing`） |
| ベクトル長が極端に短い | u または v の長さが試行内中央値の 25% 未満、または 2 px 未満のフレームは NaN（`short_vector`。向きが不安定なため） |
| 異常値 | 前後の有効フレームの両方から **600°/s** を超えて逆向きに跳ぶ孤立フレームは NaN（`spike`。追跡エラー）。フィルタ版では補間される。合成データでは、ノイズのみでの誤検出は σ 2 px で 0.1% 未満、手部ベクトルが短く（MCP 約 67 px）ノイズが大きい（σ 4 px）場合は数%。既存の 200 px 基準より小さい跳びも検出できるが、手部ベクトル方向の跳びは角度をほとんど変えないため検出されない |
| ±180° の不連続 | フィルタ前に角度を連続化し、フィルタ後に折り返す。サイクル内の ROM は円周平均を中心に展開して max − min を取る（170°→−170° は 20° と評価） |
| 有効フレーム不足 | 有効フレーム率 < 0.5 または有効フレーム 2 未満のサイクルは NaN（`*_excluded=1`）。`*_valid_ratio` を確認すること |

### 出力ファイル（各試行フォルダ、既存CSVとは別）

`{m}` = `wrist_proj_signed` または `wrist_proj_signed_hand`、`{k}` = `raw`（平滑化なし）・`bw2_6hz`（主たる方法）・比較用フィルタ。

| ファイル | 主な列 | 単位 |
|---|---|---|
| `wrist_signed_frames.csv` | `{m}_{k}_deg`（フレームごとの角度）、`{m}_valid`、`{m}_invalid_reason`、`{m}_u_len_px`、`{m}_v_len_px`、フィルタ版の `{m}_{k}_interpolated`・`{m}_{k}_edge`、`wrist_unsigned_deg_recomputed` | 度 / px |
| `wrist_signed_cycles.csv` | `{m}_{k}_rom_deg`（ROM）、`_max_deg`、`_min_deg`、`_mean_deg`、`_crosses_zero`、`_crossed_pm180`、`_n_valid`、`_valid_ratio`、`_excluded`、フィルタ版の `_n_edge_frames`・`_n_interpolated`、比較用 `wrist_unsigned_rom_deg_same_frames`（同じ有効フレームでの従来法）、`wrist_deg_range_existing`（既存値の写し） | 度 |
| `wrist_signed_summary.csv` | `{m}_{k}_{rom,max,min,mean}_deg_mean_central5` / `_sd_central5` / `_mean_all`、`{m}_{k}_n_cycles_valid_central5`、平滑化の設定（`primary_filter`、`primary_filter_order`、`primary_filter_cutoff_hz`、`fps`、`interp_max_gap_s`、`interp_max_gap_frames`、`min_segment_s` 等）、QC 列、`wrist_signed_method_version`、`source_frames_sha256` 等 | 度 |

- central5 は既存と同じ定義（全検出サイクルを時間順に並べた第4〜第8サイクル。既存の `compute_central5_stats` を使用）。
- 研究用の統一変数名（案）：`wrist_rom_signed2d` = `wrist_proj_signed_bw2_6hz_rom_deg_mean_central5`、
  `wrist_rom_signed2d_raw` = `wrist_proj_signed_raw_rom_deg_mean_central5`、
  `wrist_rom_signed2d_hand` = `wrist_proj_signed_hand_bw2_6hz_rom_deg_mean_central5`（byebye/comehere）。
  `_mean_deg` は**角度の平均**であり ROM の平均ではない（`wrist_rom_mean` と同じ）。
- QC 列：`qc_legacy_frame_max_abs_diff_deg`（既存 `wrist_deg` との差。≈0 なら既存と同じ点で再計算できている）、
  `qc_legacy_cycle_max_abs_diff_deg`（既存 `wrist_deg_range` との差）、
  `qc_central5_existing_abs_diff_deg`（既存 summary の `wrist_deg_range_mean_central5` との差）、
  `qc_{m}_n_missing / n_short_vector / n_spike`、`qc_{m}_n_abs_gt150`（±180° 付近のフレーム数）、
  `qc_{m}_{k}_n_interpolated / n_segments / n_segments_too_short`。
- `analysis_info.json` の `wrist_signed_angle_settings` にも、平滑化方法・フィルタ次数・遮断周波数・実際の fps・
  補間条件を記録する（fps は summary.csv の `fps_used`、なければ `fps`・`src_fps`・frames.csv の `time_s` から取得）。

### 算出のタイミングと既存結果への適用

- v1.3-dev 以降の解析では、解析の正常終了後に自動で算出する（GUI・CLI共通）。失敗しても既存の解析結果CSVは
  保持され、警告のみ表示する。状態は `analysis_info.json` の `wrist_signed_angle_status` に記録される。
- **既存の解析結果フォルダ（v1.2 で作成したものを含む）にも、MediaPipe を再実行せずに適用できる**。
  入力フォルダには一切書き込まず、別の出力先に保存する（入力と同じ場所・入力の内側への出力は拒否する）。

```bash
# 1試行
python -m apraxia_analysis.wrist_signed_rom --in_dir <試行フォルダ> --out_dir <出力先>
# 結果フォルダ全体（相対構成を出力先に再現）。比較用フィルタも出力する例
python -m apraxia_analysis.wrist_signed_rom --in_root <結果ルート> --out_root <出力ルート> \
    --compare_filters bw2_8hz,sg2_0p15s
```

### 平滑化方法の比較シミュレーション（再現用）

`tools/smoothing_comparison/run_comparison.py` は、方法 A／B／C／D（移動平均、Butterworth 6 Hz・8 Hz、
Savitzky–Golay）を合成座標で比較する。研究用データは使用しない。乱数シードは固定
（`20261217 + 1000×条件番号 + 反復番号`）で、同じ環境なら結果はバイト単位で再現する。

```bash
.venv/bin/python tools/smoothing_comparison/run_comparison.py          # 既定 20 反復、約15秒
```

結果は `tools/smoothing_comparison/results/`（`conditions.json`：実行条件・ライブラリのバージョン、
`results_long.csv`：全条件の bias / SD / RMSE / ピーク時刻のずれ / 有効フレーム率、`results.md`：主要な表）。
想定条件：60 fps、撮影距離 2 m・1080p での概算スケール（前腕 185 px、手関節→示指先端 133 px、→示指MCP 67 px）、
正弦波・三角波、ノイズはフレーム間で独立。MediaPipe 特有の相関したノイズや Pose / Hand の切り替わりは再現していない。

### 解釈上の注意

1. **2次元投影であること**：運動面がカメラの画像面から傾くほど角度は小さく写る（真の ROM 50° の運動が、
   面の傾き 45° で約 37°、60° で約 26°）。角度の大きさは撮影方向・前腕の肢位に依存する。
2. **何の運動が写るかは課題と撮影方向で異なる**（左上肢・座位・左側方または正面撮影の場合の理論上の目安。
   実データでの確認が必要）：
   - 左側方撮影：前腕回内位（手掌下向き）や、前腕を立てて手掌を前方へ向けた肢位では、掌屈・背屈が主に画像面内に写り、
     `side=Left` の定義では掌屈方向が正になると見込まれる。一方、前腕中間位（母指が上）で道具を握る hammer では、
     画像面内の動きは主に橈屈・尺屈である。
   - 正面撮影：掌屈・背屈はカメラ方向の動きとなり写りにくく、画像面内の動きは主に橈屈・尺屈や前腕の回旋に由来する。
   - したがって、**同じ指標でも撮影方向が異なる試行どうしを直接比較しない**こと。撮影方向を試行ごとに記録しておくこと。
3. **既存ランドマークの限界**：
   - byebye / comehere の `wrist_proj_signed` は遠位点が示指の指先のため、手指の屈伸（MP・PIP・DIP）が混入する。
     比較用の `wrist_proj_signed_hand`（示指MCP）と併せて確認すること。
   - 既存の hammer `wrist_deg` は平滑化済み手関節と平滑化なしの肘・示指の組み合わせのため、ROM が大きく出る
     （合成データで真の ROM 50° に対し約 55°）。符号付き角度は非平滑化座標を使うため、この偏りを含まない。
     そのため hammer では、符号付き ROM と従来の `wrist_deg_range` の差に、符号の効果に加えてこの偏りの有無が含まれる。
   - hammer の遠位点（Pose 示指）は Hand モデルより粗く、道具の把持で指が隠れると不安定になりやすい。
4. **ROM（max − min）はノイズに敏感**：平滑化なし（`raw`）はノイズで ROM が大きく出る。`raw` と `bw2_6hz` の差、
   `*_valid_ratio`、`*_n_edge_frames`、QC 列を確認すること。
5. 前面カメラ（自撮り）など**左右反転された動画**では符号が逆になる（ROM は変わらない）。
6. 本指標は試験的指標であり、既存の運動学的指標の算出方法（`ANALYSIS_METHOD_VERSION = kinematics_v1.2`）は
   変更していない。本指標の算出方法は `WRIST_SIGNED_ANGLE_METHOD_VERSION`（現在 `wrist_proj_signed_v2_2026-12`）
   で別に管理する。v1（平滑化なしと移動平均の感度分析版）とは列名・hammer の手関節座標が異なる。
   **6 Hz は暫定値**であり、実動画・既知の角度・残差分析による検証後に確定する。

---

## Cueフレーム運用方針

本研究では、全課題・全試行において動画開始時点をCueフレームとし、`cue_frame = 0` を基本設定とする。

撮影開始後、約3秒間静止してから検者の合図で動作を開始する手順に統一している。

`start_to_onset_s` は、動画開始時点から解析上検出された動作開始時点までの時間として算出される。

> **注意**：`cue_frame` を 0 以外に設定した状態で解析を開始すると確認ダイアログが表示されます。「このまま解析する」「0 に戻す」「キャンセル」の3択から選択してください。

---

## start_to_onset_s と onset検出方式（onset v2）

### 定義

`start_to_onset_s` は、**動画開始時点から、自動検出された動作開始時点までの時間**である。

検者の声掛け（合図）からの反応時間ではない。`cue_frame` は本研究では常に 0（動画開始時点）に固定して運用しており、声掛けの実際のタイミング自体を検出・記録する仕組みは存在しない。

### 検出方式（hammer / comehere / byebye 共通）

hammer・comehere・byebye の3課題すべてで、手首の2次元座標速度に基づく共通の検出ロジック（`detect_onset_frame_v2`、通称 onset v2）を使用する。従来 hammer は「検出された第1サイクルの開始フレーム」を `start_to_onset_s` として使用していたが、2026-07 以降は他の2課題と同一の手首速度ベース検出に統一されている。

**2026-07改訂（`cue3s`）**：本研究の撮影手順（Cue後 約3秒静止 → 検者の合図 → 動作開始）に合わせ、`onset_frame` / `start_to_onset_s` は **cue_frame + 3秒（`ONSET_SEARCH3S_S`）以降のみを探索対象とする**。3秒時点を強制的な開始位置にするのではなく、3秒以降で実際に閾値を超えたフレームを検出する。これにより、Cue直後の姿勢調整・構え直しなど3秒未満の微小な動きを動作開始と誤検出することを防ぐ。

検出のゲート条件（`onset_frame` を確定させる条件）は以下のみ:

1. 動画冒頭の追跡安定化区間の除外（`onset_stabilize_s`。onset専用の平滑化と併用）
2. **cue_frame + 3秒より前を候補から除外**（撮影手順に基づく探索下限）
3. ベースライン（安静時速度の中央値 + k×MAD）による閾値
4. 閾値超過が `onset_hold_frames` 連続すること

以下の条件は検出結果（`onset_frame` / `start_to_onset_s`）を変更せず、QC（品質確認）フラグにのみ反映される:

* onset候補の直前の静止状態（`onset_pre_quiet_s`）
* onset候補からの変位量（`onset_min_disp_norm`。上腕長〈肩-肘距離〉で正規化）
* ベースラインの安定性（`onset_baseline_cv_th` / `onset_baseline_trend_ratio_th`）
* 探索開始直後の早期検出（`onset_early_margin_s`）

動作開始を検出できなかった場合（cue_frame + 3秒以降に条件を満たす動きがない場合を含む）、`onset_frame` および `start_to_onset_s` は `0.0` ではなく **NaN（空欄）** として出力される。`qc_onset_detected=0` がこの状態を示す。

### onset_method_version

`onset_method_version` 列は、`start_to_onset_s` がどのバージョンのロジックで算出されたかを記録する（例: `onset_v2_2026-07_cue3s`）。**旧バージョンで生成された過去の summary.csv（onset_method_version 列が存在しない、または値が異なるもの）と、本バージョンの結果を混在させて集計・比較しないこと。**

2026-07改訂（cue+3秒下限の追加）に伴い、値を `onset_v2_2026-07` から `onset_v2_2026-07_cue3s` に更新した。`onset_v2_2026-07`（cue3sなし）の結果と `onset_v2_2026-07_cue3s` の結果は、同じ「onset v2」という名称であっても探索範囲が異なるため、混在させて比較しないこと。

### byebye / comehere のトリミング（`trim_start_frame`）との統一

byebye・comehere では、解析対象区間を絞り込むトリミング（`trim_start_frame` / `trim_end_frame`、および `frames.csv` の `in_motion` / `in_trim_segment`）を行っている。2026-07改訂以降、**`trim_start_frame` は独自の開始検出を行わず、上記の正式 `onset_frame` をそのまま使用する。** `onset_frame` が検出できなかった場合（NaN）は、`trim_start_frame` / `trim_end_frame` も検出不能（NaN）となり、3秒より前の誤った位置へ黙って代替することはない。動作終了位置（`trim_end_frame`）の判定（速度が静穏区間まで下がった時点、またはフォールバックとして閾値を超えた最後のフレーム）自体は変更していない。

byebye は `cycle_search_start_frame` / `cycle_search_end_frame` がデフォルトで `trim_start_frame` / `trim_end_frame` に制限されるため（`cycle_search_use_trim` のデフォルトが有効）、この変更はサイクル探索区間・サイクル検出結果にも直接影響する。comehere は `cycle_search_use_trim` のデフォルトが無効（全体を探索）のため、通常運用でのサイクル検出結果への影響はない。hammer はこのトリミング機構自体を使用していないため、サイクル検出には影響しない。

### QC列の意味

| 列名 | 意味 |
| --- | --- |
| `qc_onset_detected` | 1 = onset が検出できた。0 = 検出できず `start_to_onset_s` は NaN |
| `qc_onset_early` | 1 = 追跡安定化区間の終了直後に検出された。値自体は有効だが、目視での確認を推奨 |
| `qc_onset_baseline_unstable` | 1 = ベースライン区間の変動が大きい、または単調な傾向（運動の混入の疑い）があり、閾値の信頼性が低い可能性がある |
| `qc_onset_pre_quiet_fail` | 1 = onset候補の直前が静止状態と判定できなかった |
| `qc_onset_low_displacement` | 1 = onset候補からの変位量が小さく、微小な動きの可能性がある |
| `qc_onset_warning` | 上記4項目（early / baseline_unstable / pre_quiet_fail / low_displacement）のいずれかが1の場合に1 |

**`qc_onset_warning = 1` は試行全体の自動除外を意味しない。** `start_to_onset_s` の値のみ目視等での再確認を推奨する対象であり、サイクル時間・central5・軌道長・速度・角度などの他の指標は、このフラグと無関係に判断してよい。

### hammer の補助列

`first_cycle_start_frame` と `first_cycle_start_time_s` は、hammer タスクで従来使用していた「検出された第1サイクルの開始フレーム」基準の値を保持する補助列である。**正式な研究指標としては使用しない。** 研究指標としては `start_to_onset_s`（onset v2、手首速度ベース）を使用すること。

### 互換・検証用の3秒版補助列（`_search3s`）

末尾に `_search3s` を付けた補助列は、静止中の小さな手首運動・構え直し・座標揺れを動作開始と誤検出していないかを検証する目的で導入した列である。

* `onset_frame_search3s` / `onset_thr_px_s_search3s` / `start_to_onset_s_search3s` / `onset_search_start_s_search3s` / `onset_method_version_search3s` / `qc_onset_detected_search3s` / `qc_onset_early_search3s` / `qc_onset_baseline_unstable_search3s` / `qc_onset_pre_quiet_fail_search3s` / `qc_onset_low_displacement_search3s` / `qc_motion_before_onset_search_search3s` / `qc_onset_warning_search3s`

**2026-07改訂（cue3s）により、正式な `onset_frame`（`start_to_onset_s`）自体が `onset_search_start_s_search3s`（cue_frame + 3秒）以降のみを探索するようになったため、正式呼び出しと `_search3s` 呼び出しは現在パラメータが完全に一致する。** そのため通常は `onset_frame == onset_frame_search3s`（および対応する `start_to_onset_s` 系列も一致）となるはずであり、**`_search3s` 列は「検証用」から「正式値の整合性チェック用の冗長列」という位置づけに変わった。** 一致しない summary.csv があれば、算出ロジックのどちらかが古いバージョンのまま、または何らかの不整合が生じている可能性があるため要確認とすること。

`qc_motion_before_onset_search_search3s` は、ベースライン終了後から探索開始秒数（3秒）までの間に、速度閾値の持続的な超過（`onset_hold_frames` 連続）が存在した場合に 1 となる。これは撮影手順違反（静止区間が短い、または静止中に持続的な動きがある）の可能性を示す。1 の場合も試行全体は自動除外しない。

列自体は互換性のため維持しており、削除していない。

---

## トラブルシューティング

| 症状 | 原因・対処 |
|------|----------|
| HEVC動画が開けない / プレビューが表示されない | PyAV が未インストールの可能性。`pip install av` を実行してください（Windows では ffmpeg のインストールが先に必要な場合あり） |
| 解析開始後にアプリがフリーズする | HEVC動画を変換せずに解析しようとしている可能性。PyAV をインストールするか、あらかじめ H.264 形式に変換した動画を使用してください |
| `モデルファイルが見つかりません` エラー | `models/` フォルダに `pose_landmarker_full.task`（および byebye/comehere では `hand_landmarker.task`）が配置されているか確認してください |
| 解析が異常終了する（Windowsのみ） | パスに日本語・全角文字が含まれていないか確認してください。含まれている場合は半角英数字のみのパスに変更してください |
| 解析が異常終了する（Mac） | ログに日本語パスに関するヒントが表示されている場合は同様にパスを確認してください |
| オーバーレイ動画が作成できない | 解析を先に実行してから「オーバーレイ動画を作成」ボタンを押してください。`opencv-python` が未インストールの場合は `pip install opencv-python` を実行してください |

---

## 注意事項

- 動画・解析結果ファイル（CSV / PNG / MP4）はリポジトリに含まれていません
- MediaPipe モデルファイル（`.task`）はサイズが大きいため含まれていません
- 解析数値の計算ロジックは `apraxia_analysis/tasks/` 内の各タスクファイルに実装されています
- **日本語・全角文字を含むパスは使用しないでください**：動画ファイル・モデルファイル・出力先フォルダ・アプリフォルダのいずれかに日本語や全角文字が含まれると、Windows 環境では MediaPipe が正常に動作しない場合があります。半角英数字のみのパスを推奨します（Mac 環境でも解析が異常終了する場合は同様に確認してください）。

### 既知の表示上の注意点

- **動画プレビューの再生速度**：再生がやや遅く感じられる場合がありますが、解析結果には影響しません。
- **波形連動表示のラベル切れ**：環境やウィンドウサイズによっては、GUI上の波形グラフのラベルや目盛りが端で切れて見える場合があります。保存される `waveform_*.png` 自体は `bbox_inches="tight"` により切れにくい設計です。
- **研究データの動画形式統一**：同一データの比較や再解析では、できるだけ同一形式の動画を用いてください（HEVC と H.264 の混在は避けることを推奨します）。
