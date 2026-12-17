#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/main.py

統合 CLI エントリポイント。
--task hammer / byebye / comehere で解析タスクを切り替える。

使用例:
  python -m apraxia_analysis.main --task hammer   --video ... --pose_model ... --out_dir ...
  python -m apraxia_analysis.main --task byebye   --video ... --pose_model ... --hand_model ... --out_dir ...
  python -m apraxia_analysis.main --task comehere --video ... --pose_model ... --hand_model ... --out_dir ...

v1.3-dev 追加（解析メタデータ）:
  out_dir に analysis_info.json（最新状態）と analysis_info_history.jsonl（履歴）を保存する。
    解析開始時 … status=running
    正常終了時 … status=completed
    異常終了時 … status=failed（例外の型名のみ記録。例外はそのまま再送出する）
  CSV（frames/cycles/summary）の内容・列構成には一切手を加えない。
  メタデータの保存に失敗しても解析は継続し、CSV は保持する（警告のみ表示）。
  --record_video_sha256 を付けると入力動画の SHA-256 も記録する（既定 OFF）。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


def _dispatch(task: str, remaining: list[str]):
    """タスク本体を実行する（v1.2 と同一の振り分け）。"""
    if task == "hammer":
        from .tasks.hammer import run_hammer
        return run_hammer(remaining)
    elif task == "byebye":
        from .tasks.byebye import run_byebye
        return run_byebye(remaining)
    else:
        from .tasks.comehere import run_comehere
        return run_comehere(remaining)


def _warn(message: str) -> None:
    """メタデータ関連の警告（CLI ではそのまま表示、GUI はこの接頭辞を検出してダイアログ表示）。"""
    from .version_info import WARNING_PREFIX
    print(f"{WARNING_PREFIX} {message}", flush=True)


def _parse_for_metadata(remaining: list[str]):
    """メタデータ記録用に、タスク引数を読み取り専用で解釈する（タスク側の解釈には影響しない）。

    パス系（video/pose_model/hand_model/out_dir）と participant_id はここで取り出し、
    additional_arguments には含めない。
    """
    ap = argparse.ArgumentParser(add_help=False)
    for name in ("--video", "--pose_model", "--hand_model", "--out_dir",
                 "--participant_id", "--condition", "--side",
                 "--set_id", "--trial_id", "--cue_frame"):
        ap.add_argument(name, default=None)
    return ap.parse_known_args(remaining)


class _MetadataRecorder:
    """running → completed / failed の記録を担う。どの段階で失敗しても例外を外へ出さない。"""

    def __init__(self, task: str, remaining: list[str], record_video_sha256: bool):
        self.task = task
        self.remaining = remaining
        self.record_video_sha256 = record_video_sha256
        self.out_dir: Optional[Path] = None
        self.record: Optional[Dict[str, Any]] = None
        self.t0 = time.perf_counter()

    def start(self) -> None:
        from . import version_info as vi
        try:
            started_dt = datetime.now()
            known, extra = _parse_for_metadata(self.remaining)
            if not known.out_dir:
                _warn("out_dir が不明のため解析情報を保存できません。")
                return
            self.out_dir = Path(known.out_dir)
            self.out_dir.mkdir(parents=True, exist_ok=True)   # タスク側でも作成される
            run_id = vi.new_run_id(started_dt)
            print(f"{vi.RUN_ID_MARKER}{run_id}", flush=True)
            self.record = vi.build_running_record(
                run_id=run_id,
                task=self.task,
                started_at=started_dt.astimezone().isoformat(timespec="seconds"),
                participant_id=known.participant_id,
                parameters={
                    "condition": known.condition,
                    "side": known.side,
                    "set_id": known.set_id,
                    "trial_id": known.trial_id,
                    "cue_frame": (int(known.cue_frame)
                                  if (known.cue_frame or "").lstrip("-").isdigit()
                                  else known.cue_frame),
                },
                additional_arguments=extra,
                video_path=known.video,
                record_video_sha256=self.record_video_sha256,
                pose_model_path=known.pose_model,
                hand_model_path=known.hand_model if self.task in ("byebye", "comehere") else None,
            )
            vi.write_analysis_info(self.out_dir, self.record)
        except Exception as e:  # noqa: BLE001
            _warn(f"解析開始時の解析情報（status=running）を保存できませんでした: "
                  f"{type(e).__name__}")

    def finish(self, status: str, error_type: Optional[str] = None,
               extra: Optional[Dict[str, Any]] = None) -> None:
        from . import version_info as vi
        if self.record is None or self.out_dir is None:
            _warn(f"解析情報（status={status}）を保存できませんでした: 開始時の記録がありません。")
            return
        try:
            rec = vi.finalize_record(
                self.record, status=status, out_dir=self.out_dir,
                duration_s=round(time.perf_counter() - self.t0, 2), error_type=error_type,
                extra=extra)
            paths = vi.write_analysis_info(self.out_dir, rec)
        except Exception as e:  # noqa: BLE001
            _warn(f"解析情報（status={status}）を保存できませんでした: {type(e).__name__}。"
                  "解析結果のCSVは保持されています。")
            return
        print("Analysis info:")
        print(f"  run_id={rec['run_id']}, status={status}")
        print(f"  app_version={rec['app_version']}, "
              f"analysis_method_version={rec['analysis_method_version']}")
        print(f"  {vi.git_status_label(rec['git'])}")
        print(f"  {paths['latest']}", flush=True)


def _run_wrist_signed(task: str, remaining: list[str]) -> Dict[str, Any]:
    """解析の正常終了後、出力済みの frames/cycles/summary.csv（読み取りのみ）から
    手関節の2次元符号付き投影角度を算出し、別ファイル（wrist_signed_*.csv）に保存する。
    失敗しても解析結果（既存CSV）には影響させず、警告のみ表示する。
    返り値は analysis_info.json に追記する項目（状態と、平滑化の設定）。"""
    try:
        from .wrist_signed_rom import P_LEGACY, RAW, run_for_trial
        known, _ = _parse_for_metadata(remaining)
        if not known.out_dir:
            raise ValueError("out_dir が不明です")
        r = run_for_trial(known.out_dir, known.out_dir, task=task, side=known.side,
                          overwrite=True, allow_in_place=True)
        s, st = r["summary"], r["settings"]
        pf = st["primary_filter"]
        print("Wrist signed 2D angle (projection):")
        print(f"  ROM central5 mean: {pf} = {s.get(f'{P_LEGACY}_{pf}_rom_deg_mean_central5')} deg, "
              f"raw = {s.get(f'{P_LEGACY}_{RAW}_rom_deg_mean_central5')} deg, "
              f"unsigned = {s.get('wrist_unsigned_rom_deg_same_frames_mean_central5')} deg")
        print(f"  filter={pf} fps={st['fps']} interp<= {st['interp_max_gap_s']} s "
              f"({st['interp_max_gap_frames']} frames)", flush=True)
        return {"wrist_signed_angle_status": "completed", "wrist_signed_angle_settings": st}
    except Exception as e:  # noqa: BLE001
        _warn(f"手関節の符号付き投影角度（wrist_signed_*.csv）を算出できませんでした: "
              f"{type(e).__name__}。既存の解析結果CSVは保持されています。")
        return {"wrist_signed_angle_status": f"failed:{type(e).__name__}"}


def main():
    # --task / --record_video_sha256 だけをここで取り出し、残りの引数はそのままタスク側へ渡す。
    top = argparse.ArgumentParser(add_help=False)
    top.add_argument("--task", choices=["hammer", "byebye", "comehere"], required=True,
                     help="解析タスクを選択: hammer / byebye / comehere")
    top.add_argument("--record_video_sha256", action="store_true",
                     help="入力動画の SHA-256 を analysis_info.json に記録する（既定 OFF）")
    known, remaining = top.parse_known_args()

    if "-h" in remaining or "--help" in remaining:
        return _dispatch(known.task, remaining)

    from .version_info import STATUS_COMPLETED, STATUS_FAILED
    recorder = _MetadataRecorder(known.task, remaining, known.record_video_sha256)
    recorder.start()

    try:
        rc = _dispatch(known.task, remaining)
    except SystemExit as e:
        ok = e.code in (None, 0)
        recorder.finish(STATUS_COMPLETED if ok else STATUS_FAILED,
                        None if ok else f"SystemExit({e.code})")
        raise
    except BaseException as e:
        recorder.finish(STATUS_FAILED, type(e).__name__)
        raise

    if rc in (None, 0):
        recorder.finish(STATUS_COMPLETED, extra=_run_wrist_signed(known.task, remaining))
    else:
        recorder.finish(STATUS_FAILED, f"return_code={rc}")
    return rc


if __name__ == "__main__":
    import traceback
    import faulthandler
    faulthandler.enable()
    try:
        main()
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)
