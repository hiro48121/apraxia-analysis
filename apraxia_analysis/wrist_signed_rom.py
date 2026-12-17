#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/wrist_signed_rom.py

手関節の 2 次元符号付き投影角度と、それに基づく ROM（最大 − 最小）を算出する（v1.3-dev 追加）。

- 入力は各試行の frames.csv / cycles.csv / summary.csv（読み取りのみ）。
  そのため、新しい解析の直後にも、既存の解析結果フォルダに対しても同じ計算ができる。
- 出力は別ファイル（wrist_signed_frames.csv / wrist_signed_cycles.csv /
  wrist_signed_summary.csv）。既存 CSV の内容・列構成は変更しない。
- 既存の wrist_deg（acos による 0〜180° の非符号角）・wrist_deg_range 等は変更しない。

算出方法（method）
  wrist_proj_signed      … 既存 wrist_deg と同じランドマーク（全タスク）
      hammer          : u = 手関節(平滑化) − 肘,  v = 示指(Pose) − 手関節(平滑化)
      byebye/comehere : u = 手関節(Pose) − 肘,    v = 示指(Hand指先、欠損時Pose) − 手関節(Pose)
  wrist_proj_signed_hand … 比較用（byebye/comehere のみ）
      u = 手関節(Pose) − 肘(Pose),  v = 示指MCP(Hand 5) − 手関節(Hand 0)
      （指先ではなく MCP を使うため、手指の屈伸の影響を受けない）

角度の定義は core/signed_angle.py を参照（θ = atan2(u×v, u·v)、y 上向きで計算、
side=Left は画面上の反時計回りが正、Right は鏡像で時計回りが正）。
これは 2 次元の投影角度であり、解剖学的な掌屈・背屈や橈屈・尺屈の角度ではない。

CLI（既存の解析結果に適用する場合。入力フォルダには書き込まない）:
  python -m apraxia_analysis.wrist_signed_rom --in_dir <試行フォルダ> --out_dir <出力先>
  python -m apraxia_analysis.wrist_signed_rom --in_root <結果ルート> --out_root <出力ルート>
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .core.math_utils import compute_central5_stats
from .core.signed_angle import (
    REASON_LABELS, REASON_MISSING, REASON_OK, REASON_SHORT_VECTOR, REASON_SPIKE,
    segment_stats_deg, short_vector_mask, signed_angle_2d_deg, smooth_angle_deg, spike_mask,
)

FRAMES_OUT = "wrist_signed_frames.csv"
CYCLES_OUT = "wrist_signed_cycles.csv"
SUMMARY_OUT = "wrist_signed_summary.csv"
OUTPUT_FILES = (FRAMES_OUT, CYCLES_OUT, SUMMARY_OUT)

TASKS = ("hammer", "byebye", "comehere")

# 平滑化窓の既定値（各タスクの既存の平滑化設定に合わせる）
DEFAULT_SMOOTH_S = {"hammer": 0.15, "byebye": 0.10, "comehere": 0.10}

P_LEGACY = "wrist_proj_signed"
P_HAND = "wrist_proj_signed_hand"

# (proximal, vertex, distal) の列名。u = vertex − proximal, v = distal − vertex
_LEGACY_POINTS = {
    "hammer": (("elbow_x_px", "elbow_y_px"), ("wrist_x_px_sm", "wrist_y_px_sm"),
               ("index_x_px", "index_y_px")),
    "byebye": (("elbow_x_px", "elbow_y_px"), ("wrist_x_px", "wrist_y_px"),
               ("index_x_px", "index_y_px")),
}
_LEGACY_POINTS["comehere"] = _LEGACY_POINTS["byebye"]

CYCLE_METRICS = ("rom_deg", "max_deg", "min_deg", "mean_deg", "rom_sm_deg")


@dataclass(frozen=True)
class Params:
    smooth_s: float
    short_vector_rel_min: float = 0.25     # 試行内中央値に対する比
    short_vector_abs_min_px: float = 2.0
    spike_max_deg_per_s: float = 2000.0
    min_valid_frames_per_cycle: int = 2


# ─────────────────────────────────────────────────────────────
#  フレーム単位
# ─────────────────────────────────────────────────────────────

def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        raise KeyError(f"frames.csv に列 {name} がありません")
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def _vectors(frames: pd.DataFrame, task: str, method: str) -> Tuple[np.ndarray, ...]:
    if method == P_LEGACY:
        (px, py), (wx, wy), (dx, dy) = _LEGACY_POINTS[task]
        Wx, Wy = _col(frames, wx), _col(frames, wy)
        return (Wx - _col(frames, px), Wy - _col(frames, py),
                _col(frames, dx) - Wx, _col(frames, dy) - Wy)
    if method == P_HAND:
        return (_col(frames, "wrist_x_px") - _col(frames, "elbow_x_px"),
                _col(frames, "wrist_y_px") - _col(frames, "elbow_y_px"),
                _col(frames, "index_mcp_x_px") - _col(frames, "hand_wrist_x_px"),
                _col(frames, "index_mcp_y_px") - _col(frames, "hand_wrist_y_px"))
    raise ValueError(method)


def frame_angles(frames: pd.DataFrame, *, task: str, side: str, method: str,
                 fps: float, params: Params) -> Dict[str, np.ndarray]:
    ux, uy, vx, vy = _vectors(frames, task, method)
    raw = signed_angle_2d_deg(ux, uy, vx, vy, side=side)      # マスク前（既存値との照合用）
    ulen, vlen = np.hypot(ux, uy), np.hypot(vx, vy)

    reason = np.full(len(raw), REASON_OK, dtype=int)
    reason[~np.isfinite(raw)] = REASON_MISSING
    short = (short_vector_mask(ulen, rel_min=params.short_vector_rel_min,
                               abs_min_px=params.short_vector_abs_min_px)
             | short_vector_mask(vlen, rel_min=params.short_vector_rel_min,
                                 abs_min_px=params.short_vector_abs_min_px))
    reason[(reason == REASON_OK) & short] = REASON_SHORT_VECTOR
    theta = np.where(reason == REASON_OK, raw, np.nan)
    spikes = spike_mask(theta, fps, max_deg_per_s=params.spike_max_deg_per_s)
    reason[spikes] = REASON_SPIKE
    theta = np.where(reason == REASON_OK, theta, np.nan)

    win = int(round(params.smooth_s * fps)) if fps > 0 else 1
    return {"raw": raw, "deg": theta, "deg_sm": smooth_angle_deg(theta, win),
            "reason": reason, "u_len": ulen, "v_len": vlen, "smooth_win": np.array(win)}


# ─────────────────────────────────────────────────────────────
#  サイクル単位・集計
# ─────────────────────────────────────────────────────────────

def _cycle_bounds(cycles: pd.DataFrame, task: str) -> List[Tuple[int, int]]:
    """各サイクルの frames.csv 上の行範囲（両端を含む）。既存コードと同じ範囲を使う。"""
    if task == "hammer":
        s_col, e_col = "start_i", "end_i"            # hammer は行番号を start_i/end_i に持つ
    else:
        s_col, e_col = "start_frame", "end_frame"    # byebye/comehere は start_frame が行番号
    if len(cycles) == 0:
        return []
    return [(int(s), int(e)) for s, e in zip(cycles[s_col], cycles[e_col])]


def _key_columns(cycles: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("cycle_id", "cycle_id_detected", "cycle_seq", "start_i", "end_i",
                        "start_frame", "end_frame", "selected10") if c in cycles.columns]
    return cycles[keep].copy().reset_index(drop=True)


def compute_wrist_signed(frames: pd.DataFrame, cycles: pd.DataFrame, *, task: str, side: str,
                         fps: float, params: Optional[Params] = None,
                         existing_summary: Optional[pd.Series] = None
                         ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    from .version_info import WRIST_SIGNED_ANGLE_METHOD_VERSION
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}: {task!r}")
    params = params or Params(smooth_s=DEFAULT_SMOOTH_S[task])
    methods = [P_LEGACY] + ([P_HAND] if task in ("byebye", "comehere") else [])

    f_out = pd.DataFrame({"frame_idx": frames["frame_idx"] if "frame_idx" in frames.columns
                          else np.arange(len(frames))})
    if "time_s" in frames.columns:
        f_out["time_s"] = frames["time_s"]
    angles: Dict[str, Dict[str, np.ndarray]] = {}
    for m in methods:
        a = frame_angles(frames, task=task, side=side, method=m, fps=fps, params=params)
        angles[m] = a
        f_out[f"{m}_deg"] = a["deg"]
        f_out[f"{m}_deg_sm"] = a["deg_sm"]
        f_out[f"{m}_valid"] = (a["reason"] == REASON_OK).astype(int)
        f_out[f"{m}_invalid_reason"] = [REASON_LABELS[r] for r in a["reason"]]
        f_out[f"{m}_u_len_px"] = a["u_len"]
        f_out[f"{m}_v_len_px"] = a["v_len"]
    leg = angles[P_LEGACY]
    # 既存 wrist_deg との関係: wrist_deg = 180 − |θ|（同じランドマークであることの確認用）
    f_out["wrist_unsigned_deg_recomputed"] = 180.0 - np.abs(leg["raw"])

    # ── サイクル ──
    bounds = _cycle_bounds(cycles, task)
    c_out = _key_columns(cycles)
    rows: List[Dict[str, Any]] = []
    for s, e in bounds:
        row: Dict[str, Any] = {"n_frames_in_cycle": e - s + 1}
        for m in methods:
            seg = angles[m]["deg"][s:e + 1]
            nv = int(np.isfinite(seg).sum())
            if nv >= params.min_valid_frames_per_cycle:
                rom, vmax, vmin, vmean, crossed = segment_stats_deg(seg)
                rom_sm = segment_stats_deg(angles[m]["deg_sm"][s:e + 1])[0]
            else:
                rom = vmax = vmin = vmean = rom_sm = np.nan
                crossed = False
            row.update({f"{m}_rom_deg": rom, f"{m}_max_deg": vmax, f"{m}_min_deg": vmin,
                        f"{m}_mean_deg": vmean, f"{m}_rom_sm_deg": rom_sm,
                        f"{m}_crosses_zero": int(np.isfinite(vmax) and vmax > 0 > vmin),
                        f"{m}_crossed_pm180": int(crossed),
                        f"{m}_n_valid": nv,
                        f"{m}_valid_ratio": nv / float(e - s + 1)})
        # 比較用：同じ有効フレームでの非符号角（180 − |θ|）の範囲（＝符号導入前の算出法）
        seg_leg = leg["deg"][s:e + 1]
        uns = 180.0 - np.abs(seg_leg[np.isfinite(seg_leg)])
        row["wrist_unsigned_rom_deg_same_frames"] = (float(uns.max() - uns.min())
                                                     if len(uns) >= 2 else np.nan)
        # 照合用：マスク前の非符号角の範囲（既存 cycles.csv の wrist_deg_range と一致するはず）
        seg_raw = 180.0 - np.abs(leg["raw"][s:e + 1])
        row["wrist_unsigned_rom_deg_recomputed"] = (float(np.nanmax(seg_raw) - np.nanmin(seg_raw))
                                                    if np.isfinite(seg_raw).any() else np.nan)
        rows.append(row)
    c_out = pd.concat([c_out, pd.DataFrame(rows)], axis=1) if rows else c_out
    if "wrist_deg_range" in cycles.columns and len(cycles):
        c_out["wrist_deg_range_existing"] = pd.to_numeric(cycles["wrist_deg_range"],
                                                          errors="coerce").to_numpy()

    # ── 集計（central5 は既存の compute_central5_stats と同一定義）──
    summary: Dict[str, Any] = {
        "task": task, "side": side, "fps": fps,
        "wrist_signed_method_version": WRIST_SIGNED_ANGLE_METHOD_VERSION,
        "angle_type": "2d_projected_signed",
        "sign_convention": ("Left: 画面上で反時計回りが正 / Right: 時計回りが正"
                            "（θ=0: 遠位部が近位部の延長線上）"),
        **{f"param_{k}": v for k, v in asdict(params).items()},
        "smooth_win_frames": int(leg["smooth_win"]),
        "n_cycles_detected": int(len(bounds)),
    }
    extra: List[Tuple[str, str, str]] = []
    for m in methods:
        for k in CYCLE_METRICS:
            extra.append((f"{m}_{k}", f"{m}_{k}_mean_central5", f"{m}_{k}_sd_central5"))
    for k in ("wrist_unsigned_rom_deg_same_frames", "wrist_deg_range_existing"):
        if k in c_out.columns:
            extra.append((k, f"{k}_mean_central5", f"{k}_sd_central5"))
    c5 = compute_central5_stats(c_out if len(c_out) else pd.DataFrame(), extra_cols=extra)
    summary["central5_available"] = c5.get("central5_available", 0)
    summary["n_cycles_central5"] = c5.get("n_cycles_central5", 0)
    for _, mean_name, sd_name in extra:
        summary[mean_name] = c5.get(mean_name, np.nan)
        summary[sd_name] = c5.get(sd_name, np.nan)
    for m in methods:
        for k in CYCLE_METRICS:
            col = f"{m}_{k}"
            vals = c_out[col].to_numpy(dtype=float) if col in c_out.columns else np.array([])
            summary[f"{col}_mean_all"] = (float(np.nanmean(vals)) if np.isfinite(vals).any()
                                          else np.nan)

    # ── QC ──
    for m in methods:
        r = angles[m]["reason"]
        summary[f"qc_{m}_n_frames"] = int(len(r))
        for code, label in REASON_LABELS.items():
            summary[f"qc_{m}_n_{label}"] = int((r == code).sum())
        d = angles[m]["deg"]
        summary[f"qc_{m}_n_abs_gt150"] = int(np.sum(np.abs(d[np.isfinite(d)]) > 150))
    if "wrist_deg" in frames.columns:
        ex = pd.to_numeric(frames["wrist_deg"], errors="coerce").to_numpy(dtype=float)
        rc = f_out["wrist_unsigned_deg_recomputed"].to_numpy(dtype=float)
        both = np.isfinite(ex) & np.isfinite(rc)
        summary["qc_legacy_frame_max_abs_diff_deg"] = (float(np.max(np.abs(ex[both] - rc[both])))
                                                       if both.any() else np.nan)
        summary["qc_legacy_frame_nan_mismatch"] = int(np.sum(np.isfinite(ex) != np.isfinite(rc)))
    if "wrist_deg_range_existing" in c_out.columns and len(c_out):
        a = c_out["wrist_deg_range_existing"].to_numpy(dtype=float)
        b = c_out["wrist_unsigned_rom_deg_recomputed"].to_numpy(dtype=float)
        both = np.isfinite(a) & np.isfinite(b)
        summary["qc_legacy_cycle_max_abs_diff_deg"] = (float(np.max(np.abs(a[both] - b[both])))
                                                       if both.any() else np.nan)
    if existing_summary is not None and "wrist_deg_range_mean_central5" in existing_summary.index:
        a = pd.to_numeric(existing_summary["wrist_deg_range_mean_central5"], errors="coerce")
        b = summary.get("wrist_deg_range_existing_mean_central5", np.nan)
        summary["qc_central5_existing_abs_diff_deg"] = (abs(float(a) - float(b))
                                                        if np.isfinite(a) and np.isfinite(b)
                                                        else np.nan)
    return f_out, c_out, summary


# ─────────────────────────────────────────────────────────────
#  試行フォルダ単位
# ─────────────────────────────────────────────────────────────

def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fps_from(summary: Optional[pd.Series], frames: pd.DataFrame) -> float:
    if summary is not None:
        for k in ("fps_used", "fps", "src_fps"):
            if k in summary.index:
                v = pd.to_numeric(summary[k], errors="coerce")
                if np.isfinite(v) and v > 0:
                    return float(v)
    if "time_s" in frames.columns and "frame_idx" in frames.columns and len(frames) > 1:
        t = pd.to_numeric(frames["time_s"], errors="coerce").to_numpy(dtype=float)
        fi = pd.to_numeric(frames["frame_idx"], errors="coerce").to_numpy(dtype=float)
        dt = np.nanmedian(np.diff(t) / np.diff(fi))
        if np.isfinite(dt) and dt > 0:
            return float(1.0 / dt)
    raise ValueError("fps を summary.csv / frames.csv から取得できません")


def run_for_trial(in_dir: Path | str, out_dir: Path | str, *, task: Optional[str] = None,
                  side: Optional[str] = None, overwrite: bool = False,
                  allow_in_place: bool = False, params: Optional[Params] = None
                  ) -> Dict[str, Any]:
    """試行フォルダの frames.csv / cycles.csv / summary.csv から算出して out_dir に保存する。

    入力ファイルは読み取りのみ。out_dir が in_dir と同じ場合は allow_in_place=True が必要
    （既存の研究用結果フォルダへ誤って書き込まないため）。
    """
    from . import version_info as vi
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    if in_dir.resolve() == out_dir.resolve() and not allow_in_place:
        raise ValueError("出力先が入力フォルダと同じです（既存結果を保護するため中止）。"
                         "別の --out_dir を指定してください。")
    frames_p, cycles_p, summary_p = (in_dir / n for n in ("frames.csv", "cycles.csv", "summary.csv"))
    frames = pd.read_csv(frames_p)
    cycles = pd.read_csv(cycles_p) if cycles_p.exists() else pd.DataFrame()
    summ = pd.read_csv(summary_p).iloc[0] if summary_p.exists() else None

    task = task or (str(summ["task"]) if summ is not None and "task" in summ.index else None)
    side = side or (str(summ["side"]) if summ is not None and "side" in summ.index else None)
    if task not in TASKS:
        raise ValueError(f"task を特定できません: {task!r}（--task で指定してください）")
    if side not in ("Left", "Right"):
        raise ValueError(f"side を特定できません: {side!r}（--side で指定してください）")
    fps = _fps_from(summ, frames)

    f_out, c_out, summary = compute_wrist_signed(frames, cycles, task=task, side=side, fps=fps,
                                                 params=params, existing_summary=summ)
    git = vi.get_git_info()
    summary.update({
        "app_version": vi.APP_VERSION,
        "analysis_method_version": vi.ANALYSIS_METHOD_VERSION,
        "git_commit": git.get("commit_short", vi.UNKNOWN),
        "git_has_uncommitted_changes": git.get("has_uncommitted_changes", vi.UNKNOWN),
        "computed_at": vi.now_iso(),
        "source_frames_sha256": _sha256(frames_p),
        "source_cycles_sha256": _sha256(cycles_p) if cycles_p.exists() else None,
    })

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {n: out_dir / n for n in OUTPUT_FILES}
    if not overwrite:
        exists = [p.name for p in paths.values() if p.exists()]
        if exists:
            raise FileExistsError(f"出力ファイルが既に存在します: {exists}（--overwrite で上書き）")
    f_out.to_csv(paths[FRAMES_OUT], index=False)
    c_out.to_csv(paths[CYCLES_OUT], index=False)
    pd.DataFrame([summary]).to_csv(paths[SUMMARY_OUT], index=False)
    return {"paths": paths, "summary": summary}


def _find_trial_dirs(root: Path) -> List[Path]:
    return sorted(p.parent for p in root.rglob("frames.csv")
                  if (p.parent / "cycles.csv").exists() and (p.parent / "summary.csv").exists())


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="既存の frames.csv から手関節の2次元符号付き投影角度とROMを算出する"
                    "（入力フォルダには書き込まない）")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--in_dir", help="1試行の結果フォルダ（frames/cycles/summary.csv がある）")
    g.add_argument("--in_root", help="結果ルート（配下の試行フォルダをすべて処理）")
    ap.add_argument("--out_dir", help="--in_dir 用の出力先（入力と別のフォルダ）")
    ap.add_argument("--out_root", help="--in_root 用の出力ルート（相対構成を再現）")
    ap.add_argument("--task", choices=TASKS, default=None, help="省略時は summary.csv から取得")
    ap.add_argument("--side", choices=["Left", "Right"], default=None,
                    help="省略時は summary.csv から取得")
    ap.add_argument("--overwrite", action="store_true", help="既存の出力ファイルを上書きする")
    a = ap.parse_args(argv)

    if a.in_dir:
        if not a.out_dir:
            ap.error("--in_dir には --out_dir が必要です")
        pairs = [(Path(a.in_dir), Path(a.out_dir))]
    else:
        if not a.out_root:
            ap.error("--in_root には --out_root が必要です")
        root = Path(a.in_root)
        out_root = Path(a.out_root)
        if out_root.resolve() == root.resolve() or root.resolve() in out_root.resolve().parents:
            ap.error("--out_root は --in_root の外に指定してください（既存結果の保護）")
        pairs = [(d, out_root / d.relative_to(root)) for d in _find_trial_dirs(root)]

    n_ok = n_ng = 0
    for src, dst in pairs:
        try:
            r = run_for_trial(src, dst, task=a.task, side=a.side, overwrite=a.overwrite)
            s = r["summary"]
            print(f"[OK] {dst}  task={s['task']} cycles={s['n_cycles_detected']} "
                  f"ROM(central5)={s.get(P_LEGACY + '_rom_deg_mean_central5')}")
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"[NG] {src}: {type(e).__name__}: {e}", file=sys.stderr)
            n_ng += 1
    print(f"完了: 成功 {n_ok} 件 / 失敗 {n_ng} 件")
    return 0 if n_ng == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
