#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/version_info.py

アプリ・解析方法のバージョン情報と、解析実行時のメタデータ（analysis_info.json）
を一元管理するモジュール。

方針
- 解析ロジック・運動学的指標・既存CSV（frames/cycles/summary）の列構成には
  一切関与しない。解析情報は CSV とは別の JSON ファイルにのみ保存する。
- 研究参加者を識別しうる情報（参加者ID・氏名・動画ファイル名・絶対パス・
  ユーザー名・ホスト名）は記録しない。動画は拡張子・サイズ・（任意で）SHA-256 のみ。
- Git 情報が取得できない場合は "unknown" とし、「変更なし（False）」と区別する。

解析状態（status）
- running   … 解析開始時に記録。この状態のまま残っていれば、解析が中断された
                （強制終了など）ことを示す。
- completed … 解析が正常終了した。
- failed    … 解析が例外・異常終了した（CSV が途中まで出力されている可能性がある）。

バージョン番号の更新ルール
- APP_VERSION              : アプリのリリースごとに更新する。
- ANALYSIS_METHOD_VERSION  : 運動学的指標の値が変わりうる変更（算出式・パラメータ
                             既定値・サイクル選択規則など）を行ったときのみ更新する。
                             UI・メタデータ・ログのみの変更では更新しない。
- ONSET_METHOD_VERSION     : tasks/*.py の summary.csv 列 onset_method_version と
                             必ず一致させる（tests/test_version_info.py で検証）。
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# ─────────────────────────────────────────────────────────────
#  バージョン定義（ここだけを書き換える）
# ─────────────────────────────────────────────────────────────

APP_NAME = "Apraxia Analysis"
APP_VERSION = "1.3.0-dev"
APP_DISPLAY_VERSION = "v1.3-dev"
ANALYSIS_METHOD_VERSION = "kinematics_v1.2"
ONSET_METHOD_VERSION = "onset_v2_2026-07_cue3s"
# 手関節の2次元符号付き投影角度（wrist_signed_rom.py）。別ファイル出力の試験的指標のため、
# 既存指標の算出方法を表す ANALYSIS_METHOD_VERSION とは独立して管理する。
WRIST_SIGNED_ANGLE_METHOD_VERSION = "wrist_proj_signed_v2_2026-12"
METADATA_SCHEMA_VERSION = "3"

UNKNOWN = "unknown"
REDACTED = "<redacted>"

STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_FAILED = "failed"

ANALYSIS_INFO_FILENAME = "analysis_info.json"
ANALYSIS_HISTORY_FILENAME = "analysis_info_history.jsonl"

# main.py → GUI へ渡す標準出力上の目印
RUN_ID_MARKER = "ANALYSIS_RUN_ID="
WARNING_PREFIX = "[警告][analysis_info]"

# リポジトリのルート（= apraxia_analysis/ の親フォルダ）
REPO_ROOT = Path(__file__).resolve().parent.parent

# 記録対象のライブラリ（表示名 → 配布パッケージ名の候補）
_PACKAGE_CANDIDATES: Dict[str, List[str]] = {
    "mediapipe": ["mediapipe"],
    "opencv": ["opencv-python", "opencv-contrib-python",
               "opencv-python-headless", "opencv-contrib-python-headless"],
    "numpy": ["numpy"],
    "pandas": ["pandas"],
    "scipy": ["scipy"],
    "matplotlib": ["matplotlib"],
}

# 解析結果として SHA-256 を記録する出力ファイル
OUTPUT_FILES_TO_HASH = ("frames.csv", "cycles.csv", "summary.csv",
                        "wrist_signed_frames.csv", "wrist_signed_cycles.csv",
                        "wrist_signed_summary.csv")

# 記録を許可する値の形式（これに合わない値は <redacted> にする）
_SAFE_VALUE_RE = re.compile(r"^[A-Za-z0-9_.+-]{0,40}$")
_OPTION_NAME_RE = re.compile(r"^--[a-z][a-z0-9_]*$")
_NUMBER_RE = re.compile(r"^[+-]?(\d+(\.\d*)?|\.\d+)([eE][+-]?\d+)?$")


# ─────────────────────────────────────────────────────────────
#  共通ユーティリティ
# ─────────────────────────────────────────────────────────────

def now_iso() -> str:
    """ローカルタイムゾーン付き ISO 8601 文字列（例: 2026-12-17T15:02:11+09:00）。"""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_run_id(started_at: Optional[datetime] = None) -> str:
    """解析1回ごとの一意なID（例: 20261217T150211_3f9a1c2e）。"""
    t = (started_at or datetime.now()).strftime("%Y%m%dT%H%M%S")
    return f"{t}_{uuid.uuid4().hex[:8]}"


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    """ファイルの SHA-256。読み込めない場合は "unknown"。"""
    try:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return UNKNOWN


# ─────────────────────────────────────────────────────────────
#  個人情報の除去
# ─────────────────────────────────────────────────────────────

def _contains_pid(value: str, participant_id: Optional[str]) -> bool:
    pid = (participant_id or "").strip()
    return bool(pid) and pid in value


def safe_value(value: Any, participant_id: Optional[str] = None) -> Any:
    """短い英数字の値のみ記録する。パス・空白・日本語（氏名など）・参加者IDを含む値は
    <redacted> にする。None はそのまま。"""
    if value is None:
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    s = str(value)
    if not _SAFE_VALUE_RE.match(s) or _contains_pid(s, participant_id):
        return REDACTED
    return s


def sanitize_additional_arguments(tokens: Iterable[str],
                                  participant_id: Optional[str] = None) -> Dict[str, Any]:
    """タスクへ渡された追加オプションのうち、解析パラメータとして必要な
    「オプション名 + 数値」「フラグ」のみを記録する。

    数値以外の値（文字列・パスなど）は <redacted>、オプション形式でない語は
    記録せず件数のみ数える。
    """
    toks = list(tokens)
    options: Dict[str, Any] = {}
    dropped = 0
    i = 0
    while i < len(toks):
        tok = toks[i]
        if not tok.startswith("--"):
            dropped += 1
            i += 1
            continue
        name, eq, val = tok.partition("=")
        if not eq:
            if i + 1 < len(toks) and not toks[i + 1].startswith("--"):
                val = toks[i + 1]
                i += 1
            else:
                val = None
        i += 1
        if not _OPTION_NAME_RE.match(name):
            dropped += 1
            continue
        if val is None:
            options[name] = True
        elif _NUMBER_RE.match(val) and not _contains_pid(val, participant_id):
            options[name] = val
        else:
            options[name] = REDACTED
    return {"options": options, "dropped_token_count": dropped}


# ─────────────────────────────────────────────────────────────
#  Git 情報
# ─────────────────────────────────────────────────────────────

def _run_git(args: List[str], cwd: Path) -> Optional[str]:
    """git コマンドを実行して stdout を返す。失敗時は None。"""
    env = dict(os.environ)
    env["GIT_OPTIONAL_LOCKS"] = "0"      # 読み取り専用操作で index.lock を作らない
    env["LC_ALL"] = "C"
    kwargs: Dict[str, Any] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        r = subprocess.run(
            ["git", "-c", "core.quotepath=false", *args],
            cwd=str(cwd), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", errors="replace",
            timeout=10, **kwargs,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    return r.stdout


def get_git_info(repo_root: Path | str = REPO_ROOT) -> Dict[str, Any]:
    """Git のコミット情報と未コミット変更の有無を返す。

    has_uncommitted_changes:
      True      … 追跡ファイルの変更、または .gitignore 対象外の未追跡ファイルがある
      False     … 変更なし（Git で確認できた）
      "unknown" … git が無い／リポジトリでない／取得失敗（変更なしとは区別する）
    """
    root = Path(repo_root).resolve()
    info: Dict[str, Any] = {
        "available": False,
        "commit_id": UNKNOWN,
        "commit_short": UNKNOWN,
        "branch": UNKNOWN,
        "describe": UNKNOWN,
        "has_uncommitted_changes": UNKNOWN,
        "modified_files": [],
        "untracked_files": [],
    }

    top = _run_git(["rev-parse", "--show-toplevel"], root)
    # アプリのフォルダ自体がリポジトリのルートである場合のみ信頼する
    # （別リポジトリの中に置かれた場合に、無関係なコミットを記録しないため）
    if top is None or Path(top.strip()).resolve() != root:
        return info

    head = _run_git(["rev-parse", "HEAD"], root)
    if head:
        info["commit_id"] = head.strip()
        info["commit_short"] = head.strip()[:7]
    branch = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], root)
    if branch:
        info["branch"] = branch.strip()
    describe = _run_git(["describe", "--tags", "--always"], root)
    if describe:
        info["describe"] = describe.strip()

    status = _run_git(["status", "--porcelain=v1", "--untracked-files=all"], root)
    if status is not None:
        modified: List[str] = []
        untracked: List[str] = []
        for line in status.splitlines():
            if len(line) < 4:
                continue
            code, path = line[:2], line[3:]
            (untracked if code == "??" else modified).append(path)
        info["modified_files"] = modified
        info["untracked_files"] = untracked
        info["has_uncommitted_changes"] = bool(modified or untracked)

    info["available"] = info["commit_id"] != UNKNOWN
    return info


def git_status_label(git: Dict[str, Any]) -> str:
    """画面・ログ表示用の短い文字列。"""
    state = git.get("has_uncommitted_changes", UNKNOWN)
    commit = git.get("commit_short", UNKNOWN)
    if commit == UNKNOWN:
        return "commit: unknown"
    if state is True:
        return f"commit: {commit} (未コミット変更あり)"
    if state is False:
        return f"commit: {commit}"
    return f"commit: {commit} (変更状況: unknown)"


def _sanitize_git(git: Dict[str, Any], participant_id: Optional[str]) -> Dict[str, Any]:
    """リポジトリ内の相対パス一覧のうち、参加者IDを含む名前は伏せる。"""
    g = dict(git)
    for key in ("modified_files", "untracked_files"):
        g[key] = [REDACTED if _contains_pid(p, participant_id) else p
                  for p in g.get(key, [])]
    return g


# ─────────────────────────────────────────────────────────────
#  実行環境
# ─────────────────────────────────────────────────────────────

def get_package_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {}
    for label, dists in _PACKAGE_CANDIDATES.items():
        ver = UNKNOWN
        for dist in dists:
            try:
                ver = importlib_metadata.version(dist)
                break
            except importlib_metadata.PackageNotFoundError:
                continue
        versions[label] = ver
    return versions


def get_environment_info() -> Dict[str, Any]:
    # sys.executable 等の絶対パスはユーザー名を含むため記録しない
    return {
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "os": platform.system(),
        "os_release": platform.release(),
        "machine": platform.machine(),
        "packages": get_package_versions(),
    }


def get_version_summary() -> Dict[str, str]:
    return {
        "app_name": APP_NAME,
        "app_version": APP_VERSION,
        "app_display_version": APP_DISPLAY_VERSION,
        "analysis_method_version": ANALYSIS_METHOD_VERSION,
        "onset_method_version": ONSET_METHOD_VERSION,
        "wrist_signed_angle_method_version": WRIST_SIGNED_ANGLE_METHOD_VERSION,
    }


# ─────────────────────────────────────────────────────────────
#  analysis_info.json の作成
# ─────────────────────────────────────────────────────────────

def video_entry(video_path: Optional[str], record_sha256: bool) -> Dict[str, Any]:
    """入力動画の記録。ファイル名は参加者ID・氏名を含みうるため記録しない。"""
    entry: Dict[str, Any] = {
        "file_name_recorded": False,
        "extension": UNKNOWN,
        "size_bytes": UNKNOWN,
        "sha256_recorded": bool(record_sha256),
        "sha256": None,   # None = 未記録（オプションOFF）。"unknown" = 取得失敗
    }
    if not video_path:
        return entry
    p = Path(video_path)
    ext = p.suffix.lower()
    entry["extension"] = ext if _SAFE_VALUE_RE.match(ext) else REDACTED
    try:
        entry["size_bytes"] = p.stat().st_size
    except OSError:
        pass
    if record_sha256:
        entry["sha256"] = sha256_file(p)
    return entry


def model_entry(model_path: Optional[str],
                participant_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """モデルファイル名（汎用の学習済みモデル名）と SHA-256。絶対パスは記録しない。"""
    if not model_path:
        return None
    p = Path(model_path)
    name = p.name
    if not re.match(r"^[A-Za-z0-9_.+-]{1,80}$", name) or _contains_pid(name, participant_id):
        name = REDACTED
    return {"file_name": name, "sha256": sha256_file(p) if p.exists() else UNKNOWN}


def output_hashes(out_dir: Path | str) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    result: Dict[str, Any] = {}
    for name in OUTPUT_FILES_TO_HASH:
        p = out_dir / name
        result[name] = {"sha256": sha256_file(p)} if p.exists() else {"sha256": None, "missing": True}
    return result


def build_running_record(
    *,
    run_id: str,
    task: str,
    started_at: str,
    participant_id: Optional[str],
    parameters: Dict[str, Any],
    additional_arguments: Iterable[str],
    video_path: Optional[str],
    record_video_sha256: bool,
    pose_model_path: Optional[str],
    hand_model_path: Optional[str],
    git: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """解析開始時（status=running）の記録を作る。participant_id は伏字処理にのみ使い、
    記録には含めない。"""
    pid = participant_id
    models: Dict[str, Any] = {}
    for key, path in (("pose", pose_model_path), ("hand", hand_model_path)):
        e = model_entry(path, pid)
        if e:
            models[key] = e

    return {
        "metadata_schema_version": METADATA_SCHEMA_VERSION,
        "run_id": run_id,
        "status": STATUS_RUNNING,
        **get_version_summary(),
        "git": _sanitize_git(git if git is not None else get_git_info(), pid),
        "analysis_started_at": started_at,
        "analysis_finished_at": None,
        "duration_s": None,
        "error_type": None,
        "task": safe_value(task),
        "parameters": {k: safe_value(v, pid) for k, v in parameters.items()},
        "additional_arguments": sanitize_additional_arguments(additional_arguments, pid),
        "input": {"video": video_entry(video_path, record_video_sha256)},
        "models": models,
        "outputs": None,
        "environment": get_environment_info(),
        "privacy_note": ("参加者ID・氏名・動画ファイル名・絶対パス・ユーザー名・ホスト名は"
                         "記録しない。"),
    }


def finalize_record(record: Dict[str, Any], *, status: str, out_dir: Path | str,
                    duration_s: Optional[float], error_type: Optional[str] = None,
                    extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """running の記録を completed / failed に更新した新しい dict を返す。"""
    assert status in (STATUS_COMPLETED, STATUS_FAILED)
    rec = dict(record)
    rec.update(extra or {})
    rec["status"] = status
    rec["analysis_finished_at"] = now_iso()
    rec["duration_s"] = duration_s
    rec["error_type"] = error_type        # 例外の型名のみ（メッセージはパスを含みうるため記録しない）
    rec["outputs"] = output_hashes(out_dir)   # failed の場合も、残っているCSVを特定できるよう記録
    return rec


# ─────────────────────────────────────────────────────────────
#  保存・確認
# ─────────────────────────────────────────────────────────────

def _scrub_home(text: str) -> str:
    """念のための最終防御：ホームディレクトリの絶対パスが紛れ込んだら伏せる。"""
    home = str(Path.home())
    if len(home) > 1 and home in text:
        text = text.replace(home, REDACTED)
    return text


def write_analysis_info(out_dir: Path | str, info: Dict[str, Any]) -> Dict[str, Path]:
    """analysis_info.json（最新状態）を置き換え、analysis_info_history.jsonl に1行追記する。

    履歴は状態が変わるたびに追記する（1回の解析で running → completed/failed の2行）。
    run_id ごとに最後の行がその解析の最終状態。

    保存に失敗した場合は、古い analysis_info.json を新しい解析のものと誤認しないよう
    削除を試みたうえで例外を送出する（古い内容は履歴ファイルに残っている）。
    """
    out_dir = Path(out_dir)
    latest = out_dir / ANALYSIS_INFO_FILENAME
    history = out_dir / ANALYSIS_HISTORY_FILENAME
    tmp = out_dir / (ANALYSIS_INFO_FILENAME + ".tmp")
    try:
        pretty = _scrub_home(json.dumps(info, ensure_ascii=False, indent=2))
        line = _scrub_home(json.dumps(info, ensure_ascii=False))
        with open(history, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        tmp.write_text(pretty + "\n", encoding="utf-8")
        os.replace(tmp, latest)
    except Exception:
        for p in (tmp, latest):
            try:
                p.unlink()
            except OSError:
                pass
        raise
    return {"latest": latest, "history": history}


def check_analysis_info(out_dir: Path | str, run_id: Optional[str]) -> Tuple[bool, str]:
    """GUI 用：out_dir の analysis_info.json が、今回の解析（run_id）の
    completed 記録であるかを確認する。"""
    if not run_id:
        return False, "今回の解析の run_id を取得できませんでした。"
    p = Path(out_dir) / ANALYSIS_INFO_FILENAME
    try:
        info = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return False, f"{ANALYSIS_INFO_FILENAME} がありません。"
    except Exception as e:  # noqa: BLE001
        return False, f"{ANALYSIS_INFO_FILENAME} を読み込めません（{type(e).__name__}）。"
    if info.get("run_id") != run_id:
        return False, (f"{ANALYSIS_INFO_FILENAME} は別の解析（run_id={info.get('run_id')}）の"
                       "ものです。")
    if info.get("status") != STATUS_COMPLETED:
        return False, f"{ANALYSIS_INFO_FILENAME} の status が {info.get('status')} です。"
    return True, f"run_id={run_id}, status={STATUS_COMPLETED}"
