#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/wrist_signed_rom.py

手関節の 2 次元符号付き投影角度と、それに基づく ROM（最大 − 最小）を算出する（v1.3-dev 追加）。

- 入力は各試行の frames.csv / cycles.csv / summary.csv（読み取りのみ）。
  新しい解析の直後にも、既存の解析結果フォルダに対しても同じ計算ができる。
- 出力は別ファイル（wrist_signed_frames.csv / wrist_signed_cycles.csv /
  wrist_signed_summary.csv）。既存 CSV の内容・列構成は変更しない。
- 既存の wrist_deg（acos による 0〜180° の非符号角）・wrist_deg_range 等は変更しない。

算出方法（method、列名の接頭辞）
  wrist_proj_signed      … 既存 wrist_deg と同じ部位（肘・手関節・示指）の非平滑化座標（全タスク）
      hammer          : u = 手関節(Pose 生値) − 肘,  v = 示指(Pose) − 手関節(Pose 生値)
                        （既存の 200px 外れ値判定 outlier_flag=1 と wrist_valid=0 のフレームは欠損扱い。
                          既存 wrist_deg は平滑化済み手関節 wrist_*_px_sm を使うが、平滑化した点と
                          生値の点を混ぜると ROM が過大になるため、ここでは生値を使う）
      byebye/comehere : u = 手関節(Pose) − 肘,        v = 示指(Hand指先、欠損時Pose) − 手関節(Pose)
  wrist_proj_signed_hand … 比較用（byebye/comehere のみ）
      u = 手関節(Pose) − 肘(Pose),  v = 示指MCP(Hand 5) − 手関節(Hand 0)

平滑化（filter、列名の中間部）… 角度を算出した後に角度を平滑化する（方法D）
  raw      … 平滑化なし（欠損・短ベクトル・孤立した跳びのみ除外）
  bw2_6hz  … 主たる方法（暫定）。2次 Butterworth・往復適用（filtfilt）・遮断 6 Hz
  比較用   … --compare_filters で追加（例: bw2_8hz, sg2_0p15s）。core/angle_filter.py 参照

CLI（既存の解析結果に適用する場合。入力フォルダには書き込まない）:
  python -m apraxia_analysis.wrist_signed_rom --in_dir <試行フォルダ> --out_dir <出力先>
  python -m apraxia_analysis.wrist_signed_rom --in_root <結果ルート> --out_root <出力ルート>
      [--compare_filters bw2_8hz,sg2_0p15s]
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .core.angle_filter import FilterSpec, filter_angle_series, parse_filter
from .core.math_utils import compute_central5_stats
from .core.signed_angle import (
    REASON_LABELS, REASON_OK, REASON_MISSING, REASON_SHORT_VECTOR, REASON_SPIKE,
    segment_stats_deg, short_vector_mask, signed_angle_2d_deg, spike_mask,
)

FRAMES_OUT = "wrist_signed_frames.csv"
CYCLES_OUT = "wrist_signed_cycles.csv"
SUMMARY_OUT = "wrist_signed_summary.csv"
OUTPUT_FILES = (FRAMES_OUT, CYCLES_OUT, SUMMARY_OUT)

TASKS = ("hammer", "byebye", "comehere")

P_LEGACY = "wrist_proj_signed"
P_HAND = "wrist_proj_signed_hand"

RAW = "raw"
PRIMARY_FILTER = "bw2_6hz"          # 暫定（全課題共通。対象者ごとの自動変更はしない）

# (proximal, vertex, distal) の列名。u = vertex − proximal, v = distal − vertex
# 符号付き角度の算出に使う非平滑化座標
_SIGNED_POINTS = {
    "hammer": (("elbow_x_px", "elbow_y_px"), ("wrist_x_px_raw", "wrist_y_px_raw"),
               ("index_x_px", "index_y_px")),
    "byebye": (("elbow_x_px", "elbow_y_px"), ("wrist_x_px", "wrist_y_px"),
               ("index_x_px", "index_y_px")),
}
_SIGNED_POINTS["comehere"] = _SIGNED_POINTS["byebye"]
# 既存 wrist_deg と同じ点（照合用 QC のみに使用）
_EXISTING_POINTS = dict(_SIGNED_POINTS)
_EXISTING_POINTS["hammer"] = (("elbow_x_px", "elbow_y_px"), ("wrist_x_px_sm", "wrist_y_px_sm"),
                              ("index_x_px", "index_y_px"))

CYCLE_STATS = ("rom_deg", "max_deg", "min_deg", "mean_deg")


@dataclass(frozen=True)
class Params:
    primary_filter: str = PRIMARY_FILTER
    compare_filters: Tuple[str, ...] = ()
    max_gap_s: float = 0.10                  # これ以下の欠損のみ補間（fps に応じてフレーム数に換算）
    min_segment_s: float = 0.20              # これより短い有効区間はフィルタせず NaN
    min_cycle_valid_ratio: float = 0.50      # サイクル内の有効フレーム率がこれ未満なら ROM を NaN
    short_vector_rel_min: float = 0.25       # 試行内中央値に対する比
    short_vector_abs_min_px: float = 2.0
    spike_max_deg_per_s: float = 600.0       # 前後どちらからもこの角速度を超えて逆向きに跳ぶ孤立フレーム

    def filter_keys(self) -> List[str]:
        keys = [self.primary_filter] + [k for k in self.compare_filters if k != self.primary_filter]
        return [k for k in keys if k not in (RAW, "none")]


# ─────────────────────────────────────────────────────────────
#  フレーム単位
# ─────────────────────────────────────────────────────────────

def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        raise KeyError(f"frames.csv に列 {name} がありません")
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def _point_vectors(frames: pd.DataFrame, points) -> Tuple[np.ndarray, ...]:
    (px, py), (wx, wy), (dx, dy) = points
    Wx, Wy = _col(frames, wx), _col(frames, wy)
    return (Wx - _col(frames, px), Wy - _col(frames, py), _col(frames, dx) - Wx, _col(frames, dy) - Wy)


def existing_unsigned_deg(frames: pd.DataFrame, task: str, side: str) -> np.ndarray:
    """既存 wrist_deg と同じ点から 180 − |θ| を再計算する（照合用）。"""
    return 180.0 - np.abs(signed_angle_2d_deg(*_point_vectors(frames, _EXISTING_POINTS[task]), side=side))


def _vectors(frames: pd.DataFrame, task: str, method: str) -> Tuple[np.ndarray, ...]:
    if method == P_LEGACY:
        ux, uy, vx, vy = _point_vectors(frames, _SIGNED_POINTS[task])
        if task == "hammer":
            bad = np.zeros(len(frames), dtype=bool)
            if "outlier_flag" in frames.columns:
                bad |= pd.to_numeric(frames["outlier_flag"], errors="coerce").fillna(0).to_numpy() == 1
            if "wrist_valid" in frames.columns:
                bad |= pd.to_numeric(frames["wrist_valid"], errors="coerce").fillna(0).to_numpy() != 1
            ux, uy, vx, vy = (np.where(bad, np.nan, a) for a in (ux, uy, vx, vy))
        return ux, uy, vx, vy
    if method == P_HAND:
        return (_col(frames, "wrist_x_px") - _col(frames, "elbow_x_px"),
                _col(frames, "wrist_y_px") - _col(frames, "elbow_y_px"),
                _col(frames, "index_mcp_x_px") - _col(frames, "hand_wrist_x_px"),
                _col(frames, "index_mcp_y_px") - _col(frames, "hand_wrist_y_px"))
    raise ValueError(method)


def raw_angles(frames: pd.DataFrame, *, task: str, side: str, method: str, fps: float,
               params: Params) -> Dict[str, np.ndarray]:
    """平滑化なしの符号付き角度。欠損・短ベクトル・孤立した跳びを NaN とする。"""
    ux, uy, vx, vy = _vectors(frames, task, method)
    unmasked = signed_angle_2d_deg(ux, uy, vx, vy, side=side)
    ulen, vlen = np.hypot(ux, uy), np.hypot(vx, vy)
    reason = np.full(len(unmasked), REASON_OK, dtype=int)
    reason[~np.isfinite(unmasked)] = REASON_MISSING
    short = (short_vector_mask(ulen, rel_min=params.short_vector_rel_min,
                               abs_min_px=params.short_vector_abs_min_px)
             | short_vector_mask(vlen, rel_min=params.short_vector_rel_min,
                                 abs_min_px=params.short_vector_abs_min_px))
    reason[(reason == REASON_OK) & short] = REASON_SHORT_VECTOR
    theta = np.where(reason == REASON_OK, unmasked, np.nan)
    reason[spike_mask(theta, fps, max_deg_per_s=params.spike_max_deg_per_s)] = REASON_SPIKE
    theta = np.where(reason == REASON_OK, unmasked, np.nan)
    return {"unmasked": unmasked, "deg": theta, "reason": reason, "u_len": ulen, "v_len": vlen}


# ─────────────────────────────────────────────────────────────
#  サイクル
# ─────────────────────────────────────────────────────────────

def _cycle_bounds(cycles: pd.DataFrame, task: str) -> List[Tuple[int, int]]:
    """各サイクルの frames.csv 上の行範囲（両端を含む）。既存コードと同じ範囲を使う。"""
    if len(cycles) == 0:
        return []
    s_col, e_col = ("start_i", "end_i") if task == "hammer" else ("start_frame", "end_frame")
    return [(int(s), int(e)) for s, e in zip(cycles[s_col], cycles[e_col])]


def _key_columns(cycles: pd.DataFrame) -> pd.DataFrame:
    keep = [c for c in ("cycle_id", "cycle_id_detected", "cycle_seq", "start_i", "end_i",
                        "start_frame", "end_frame", "selected10") if c in cycles.columns]
    return cycles[keep].copy().reset_index(drop=True)


def _cycle_row(prefix: str, seg: np.ndarray, min_ratio: float,
               edge: Optional[np.ndarray] = None, interp: Optional[np.ndarray] = None
               ) -> Dict[str, Any]:
    n = len(seg)
    nv = int(np.isfinite(seg).sum())
    ratio = nv / float(n) if n else 0.0
    excluded = int(ratio < min_ratio or nv < 2)
    if excluded:
        rom = vmax = vmin = vmean = np.nan
        crossed = False
    else:
        rom, vmax, vmin, vmean, crossed = segment_stats_deg(seg)
    row = {f"{prefix}_rom_deg": rom, f"{prefix}_max_deg": vmax, f"{prefix}_min_deg": vmin,
           f"{prefix}_mean_deg": vmean,
           f"{prefix}_crosses_zero": int(np.isfinite(vmax) and vmax > 0 > vmin),
           f"{prefix}_crossed_pm180": int(crossed),
           f"{prefix}_n_valid": nv, f"{prefix}_valid_ratio": ratio, f"{prefix}_excluded": excluded}
    if edge is not None:
        row[f"{prefix}_n_edge_frames"] = int(np.sum(edge & np.isfinite(seg)))
    if interp is not None:
        row[f"{prefix}_n_interpolated"] = int(np.sum(interp))
    return row


# ─────────────────────────────────────────────────────────────
#  本体
# ─────────────────────────────────────────────────────────────

def compute_wrist_signed(frames: pd.DataFrame, cycles: pd.DataFrame, *, task: str, side: str,
                         fps: float, params: Optional[Params] = None,
                         existing_summary: Optional[pd.Series] = None
                         ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    from .version_info import WRIST_SIGNED_ANGLE_METHOD_VERSION
    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}: {task!r}")
    if not (fps and fps > 0):
        raise ValueError("fps が不正です")
    params = params or Params()
    specs: Dict[str, FilterSpec] = {k: parse_filter(k) for k in params.filter_keys()}
    methods = [P_LEGACY] + ([P_HAND] if task in ("byebye", "comehere") else [])
    variants = [RAW] + list(specs)

    f_out = pd.DataFrame({"frame_idx": frames["frame_idx"] if "frame_idx" in frames.columns
                          else np.arange(len(frames))})
    if "time_s" in frames.columns:
        f_out["time_s"] = frames["time_s"]

    series: Dict[Tuple[str, str], Dict[str, Any]] = {}
    raws: Dict[str, Dict[str, np.ndarray]] = {}
    for m in methods:
        r = raw_angles(frames, task=task, side=side, method=m, fps=fps, params=params)
        raws[m] = r
        series[(m, RAW)] = {"deg": r["deg"]}
        f_out[f"{m}_{RAW}_deg"] = r["deg"]
        f_out[f"{m}_valid"] = (r["reason"] == REASON_OK).astype(int)
        f_out[f"{m}_invalid_reason"] = [REASON_LABELS[x] for x in r["reason"]]
        f_out[f"{m}_u_len_px"] = r["u_len"]
        f_out[f"{m}_v_len_px"] = r["v_len"]
        for k, spec in specs.items():
            fr = filter_angle_series(r["deg"], spec, fps, max_gap_s=params.max_gap_s,
                                     min_segment_s=params.min_segment_s)
            series[(m, k)] = fr
            f_out[f"{m}_{k}_deg"] = fr["deg"]
            f_out[f"{m}_{k}_interpolated"] = fr["interpolated"].astype(int)
            f_out[f"{m}_{k}_edge"] = fr["edge"].astype(int)
    leg = raws[P_LEGACY]
    # 既存 wrist_deg との関係: wrist_deg = 180 − |θ|（既存と同じ点で再計算できることの確認用）
    existing_unsigned = existing_unsigned_deg(frames, task, side)
    f_out["wrist_unsigned_deg_recomputed"] = existing_unsigned

    # ── サイクル（既存 cycles.csv と同じ範囲）──
    bounds = _cycle_bounds(cycles, task)
    c_out = _key_columns(cycles)
    rows: List[Dict[str, Any]] = []
    for s, e in bounds:
        row: Dict[str, Any] = {"n_frames_in_cycle": e - s + 1}
        for m in methods:
            for k in variants:
                sr = series[(m, k)]
                row.update(_cycle_row(f"{m}_{k}", sr["deg"][s:e + 1], params.min_cycle_valid_ratio,
                                      edge=None if k == RAW else sr["edge"][s:e + 1],
                                      interp=None if k == RAW else sr["interpolated"][s:e + 1]))
        # 比較用：同じ有効フレームでの非符号角（180 − |θ|）の範囲（＝符号導入前の算出法）
        seg_leg = leg["deg"][s:e + 1]
        uns = 180.0 - np.abs(seg_leg[np.isfinite(seg_leg)])
        ok = (len(uns) >= 2 and len(uns) / float(e - s + 1) >= params.min_cycle_valid_ratio)
        row["wrist_unsigned_rom_deg_same_frames"] = float(uns.max() - uns.min()) if ok else np.nan
        # 照合用：既存と同じ点での非符号角の範囲（既存 cycles.csv の wrist_deg_range と一致するはず）
        seg_raw = existing_unsigned[s:e + 1]
        row["wrist_unsigned_rom_deg_recomputed"] = (float(np.nanmax(seg_raw) - np.nanmin(seg_raw))
                                                    if np.isfinite(seg_raw).any() else np.nan)
        rows.append(row)
    if rows:
        c_out = pd.concat([c_out, pd.DataFrame(rows)], axis=1)
    if "wrist_deg_range" in cycles.columns and len(cycles):
        c_out["wrist_deg_range_existing"] = pd.to_numeric(cycles["wrist_deg_range"],
                                                          errors="coerce").to_numpy()

    # ── 設定・メタデータ ──
    first = specs.get(params.primary_filter)
    probe = (filter_angle_series(np.zeros(1), first, fps, max_gap_s=params.max_gap_s,
                                 min_segment_s=params.min_segment_s) if first else {})
    summary: Dict[str, Any] = {
        "task": task, "side": side, "fps": fps,
        "wrist_signed_method_version": WRIST_SIGNED_ANGLE_METHOD_VERSION,
        "angle_type": "2d_projected_signed",
        "sign_convention": ("Left: 画面上で反時計回りが正 / Right: 時計回りが正"
                            "（θ=0: 遠位部が近位部の延長線上）"),
        "smoothing_approach": "angle_then_filter (method D)",
        "primary_filter": params.primary_filter,
        "compare_filters": ";".join(k for k in specs if k != params.primary_filter),
        "primary_filter_kind": first.kind if first else "none",
        "primary_filter_order": first.order if first else None,
        "primary_filter_cutoff_hz": first.cutoff_hz if first else None,
        "primary_filter_zero_phase": bool(first and first.kind == "butterworth"),
        "interp_max_gap_s": params.max_gap_s,
        "interp_max_gap_frames": probe.get("max_gap_frames"),
        "min_segment_s": params.min_segment_s,
        "min_segment_frames": probe.get("min_segment_frames"),
        "edge_frames": probe.get("edge_frames"),
        "min_cycle_valid_ratio": params.min_cycle_valid_ratio,
        "short_vector_rel_min": params.short_vector_rel_min,
        "short_vector_abs_min_px": params.short_vector_abs_min_px,
        "spike_max_deg_per_s": params.spike_max_deg_per_s,
        "n_cycles_detected": int(len(bounds)),
    }

    # ── 集計（central5 は既存の compute_central5_stats と同一定義）──
    extra: List[Tuple[str, str, str]] = []
    for m in methods:
        for k in variants:
            for st in CYCLE_STATS:
                col = f"{m}_{k}_{st}"
                extra.append((col, f"{col}_mean_central5", f"{col}_sd_central5"))
    for col in ("wrist_unsigned_rom_deg_same_frames", "wrist_deg_range_existing"):
        if col in c_out.columns:
            extra.append((col, f"{col}_mean_central5", f"{col}_sd_central5"))
    c5 = compute_central5_stats(c_out if len(c_out) else pd.DataFrame(), extra_cols=extra)
    summary["central5_available"] = c5.get("central5_available", 0)
    summary["n_cycles_central5"] = c5.get("n_cycles_central5", 0)
    for _, mean_name, sd_name in extra:
        summary[mean_name] = c5.get(mean_name, np.nan)
        summary[sd_name] = c5.get(sd_name, np.nan)
    c5_rows = (c_out.sort_values("start_frame").reset_index(drop=True).iloc[3:8]
               if len(c_out) and "start_frame" in c_out.columns else pd.DataFrame())
    for m in methods:
        for k in variants:
            rom_col = f"{m}_{k}_rom_deg"
            summary[f"{m}_{k}_n_cycles_valid_central5"] = (
                int(np.isfinite(c5_rows[rom_col].to_numpy(dtype=float)).sum())
                if rom_col in c5_rows.columns else 0)
            for st in CYCLE_STATS:
                col = f"{m}_{k}_{st}"
                vals = c_out[col].to_numpy(dtype=float) if col in c_out.columns else np.array([])
                summary[f"{col}_mean_all"] = (float(np.nanmean(vals)) if np.isfinite(vals).any()
                                              else np.nan)

    # ── QC ──
    for m in methods:
        r = raws[m]["reason"]
        summary[f"qc_{m}_n_frames"] = int(len(r))
        for code, label in REASON_LABELS.items():
            summary[f"qc_{m}_n_{label}"] = int((r == code).sum())
        d = raws[m]["deg"]
        summary[f"qc_{m}_n_abs_gt150"] = int(np.sum(np.abs(d[np.isfinite(d)]) > 150))
        for k in specs:
            fr = series[(m, k)]
            summary[f"qc_{m}_{k}_n_interpolated"] = int(fr["interpolated"].sum())
            summary[f"qc_{m}_{k}_n_segments"] = fr["n_segments"]
            summary[f"qc_{m}_{k}_n_segments_too_short"] = fr["n_segments_too_short"]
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

SETTINGS_KEYS = ("fps", "wrist_signed_method_version", "smoothing_approach", "primary_filter",
                 "compare_filters", "primary_filter_kind", "primary_filter_order",
                 "primary_filter_cutoff_hz", "primary_filter_zero_phase", "interp_max_gap_s",
                 "interp_max_gap_frames", "min_segment_s", "min_segment_frames", "edge_frames",
                 "min_cycle_valid_ratio", "short_vector_rel_min", "short_vector_abs_min_px",
                 "spike_max_deg_per_s")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fps_from(summary: Optional[pd.Series], frames: pd.DataFrame) -> float:
    """実際の fps（summary.csv の fps_used → fps → src_fps、なければ frames.csv の time_s）。"""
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
    settings = {k: summary.get(k) for k in SETTINGS_KEYS}
    return {"paths": paths, "summary": summary, "settings": settings}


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
    ap.add_argument("--primary_filter", default=PRIMARY_FILTER,
                    help=f"主たる平滑化（既定 {PRIMARY_FILTER}）。全試行に同じ設定を適用する")
    ap.add_argument("--compare_filters", default="",
                    help="比較用に追加する平滑化（カンマ区切り。例: bw2_8hz,sg2_0p15s）")
    ap.add_argument("--overwrite", action="store_true", help="既存の出力ファイルを上書きする")
    a = ap.parse_args(argv)

    try:
        params = Params(primary_filter=a.primary_filter,
                        compare_filters=tuple(k for k in a.compare_filters.split(",") if k.strip()))
        for k in params.filter_keys():
            parse_filter(k)
    except ValueError as e:
        ap.error(str(e))

    if a.in_dir:
        if not a.out_dir:
            ap.error("--in_dir には --out_dir が必要です")
        pairs = [(Path(a.in_dir), Path(a.out_dir))]
    else:
        if not a.out_root:
            ap.error("--in_root には --out_root が必要です")
        root, out_root = Path(a.in_root), Path(a.out_root)
        if out_root.resolve() == root.resolve() or root.resolve() in out_root.resolve().parents:
            ap.error("--out_root は --in_root の外に指定してください（既存結果の保護）")
        pairs = [(d, out_root / d.relative_to(root)) for d in _find_trial_dirs(root)]

    n_ok = n_ng = 0
    key = f"{P_LEGACY}_{params.primary_filter}_rom_deg_mean_central5"
    for src, dst in pairs:
        try:
            r = run_for_trial(src, dst, task=a.task, side=a.side, overwrite=a.overwrite,
                              params=params)
            s = r["summary"]
            print(f"[OK] {dst}  task={s['task']} cycles={s['n_cycles_detected']} "
                  f"ROM(central5, {params.primary_filter})={s.get(key)}")
            n_ok += 1
        except Exception as e:  # noqa: BLE001
            print(f"[NG] {src}: {type(e).__name__}: {e}", file=sys.stderr)
            n_ng += 1
    print(f"完了: 成功 {n_ok} 件 / 失敗 {n_ng} 件")
    return 0 if n_ng == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
