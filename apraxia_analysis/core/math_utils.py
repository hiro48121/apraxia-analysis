#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""math_utils.py

byebye / comehere タスクで共通して使う数学・信号処理ユーティリティ。
計算ロジック・型変換・NaN 判定順序はオリジナルスクリプトから変更していない。
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


# =========================
# 基本数学ヘルパー
# =========================

def angle_deg(
    ax: float, ay: float,
    bx: float, by: float,
    cx: float, cy: float,
) -> float:
    """3点 A-B-C のなす角を度数法で返す（B を頂点とする角度）。
    いずれかの座標が欠損（NaN）の場合は NaN を返す。
    Angle ABC in degrees. Returns NaN if any point is missing."""
    pts = [ax, ay, bx, by, cx, cy]
    if any(pd.isna(v) for v in pts):
        return np.nan
    v1x, v1y = ax - bx, ay - by
    v2x, v2y = cx - bx, cy - by
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 == 0 or n2 == 0:
        return np.nan
    cosv = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (n1 * n2)))
    return math.degrees(math.acos(cosv))


def pca_plane_deg(x: np.ndarray, y: np.ndarray) -> float:
    """2次元軌跡の主方向角度（度）を返す。
    PCA（主成分分析）で第1主成分の方向を算出する。
    Principal direction angle (deg) of trajectory in 2D."""
    xy = np.column_stack([x, y]).astype(float)
    xy = xy[~np.isnan(xy).any(axis=1)]
    if len(xy) < 3:
        return np.nan
    xy = xy - xy.mean(axis=0, keepdims=True)
    cov = np.cov(xy.T)
    w, v = np.linalg.eig(cov)
    pc = v[:, int(np.argmax(w))]
    return float(math.degrees(math.atan2(pc[1], pc[0])))


def traj_len_px(x: np.ndarray, y: np.ndarray) -> float:
    """軌跡の総移動距離をピクセル単位で返す（NaN安全）。
    連続フレーム間のユークリッド距離の合計値。
    Total trajectory length in pixels (NaN-safe)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = ~np.isnan(x) & ~np.isnan(y)
    x = x[m]; y = y[m]
    if len(x) < 2:
        return np.nan
    dx = np.diff(x); dy = np.diff(y)
    return float(np.nansum(np.hypot(dx, dy)))


def max_speed_px_s(x: np.ndarray, y: np.ndarray, fps: float) -> float:
    """フレーム間最大速度（px/s）を返す（NaN安全）。
    連続フレーム間の移動距離 × fps の最大値。
    Maximum frame-to-frame speed in px/s (NaN-safe)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = ~np.isnan(x) & ~np.isnan(y)
    x = x[m]; y = y[m]
    if len(x) < 2:
        return np.nan
    dx = np.diff(x); dy = np.diff(y)
    v = np.hypot(dx, dy) * float(fps)
    return float(np.nanmax(v)) if len(v) else np.nan


def rolling_mean(x: np.ndarray, win: int) -> np.ndarray:
    """中心揃えの移動平均を返す（NaN安全、min_periods=1）。
    端点でも NaN にならないよう min_periods=1 を使用する。
    Centred rolling mean with min_periods=1 (NaN-safe)."""
    s = pd.Series(x, dtype="float64")
    return s.rolling(int(win), center=True, min_periods=1).mean().to_numpy()


def speed_series_px_s(x: np.ndarray, y: np.ndarray, fps: float) -> np.ndarray:
    """フレームごとの速度（px/s）を配列で返す。
    speed[0] は前フレームがないため NaN。
    Per-frame speed (px/s) aligned to frame indices. speed[0] is NaN."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    v = np.full(n, np.nan, dtype=float)
    if n < 2:
        return v
    for i in range(1, n):
        if np.isfinite(x[i]) and np.isfinite(y[i]) and np.isfinite(x[i-1]) and np.isfinite(y[i-1]):
            v[i] = math.hypot(x[i] - x[i-1], y[i] - y[i-1]) * float(fps)
    return v


def _odd(n: int) -> int:
    """n が奇数ならそのまま、偶数なら n+1 を返す（最小値は 1）。
    rolling_mean の center=True には奇数ウィンドウが必要なため使用する。
    Return n if odd, n+1 if even. Minimum value is 1."""
    n = int(max(1, n))
    return n if (n % 2 == 1) else (n + 1)


# =========================
# 外れ値処理ヘルパー
# =========================

def _as_str_array(a: Any) -> np.ndarray:
    """任意の配列を文字列型の numpy object 配列に変換する。
    Convert any array-like to a numpy object array of strings."""
    if a is None:
        return np.array([], dtype=object)
    s = pd.Series(a).astype(str).to_numpy(dtype=object)
    return s


def detect_index_outliers(
    ix_raw: np.ndarray,
    iy_raw: np.ndarray,
    index_source: np.ndarray,
    pose_ix_x: np.ndarray,
    pose_ix_y: np.ndarray,
    hand_ix_x: np.ndarray,
    hand_ix_y: np.ndarray,
    jump_px: float = 200.0,
    hand_pose_dist_px: float = 150.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """代表指先座標（x, y）の外れ値を検出する。

    外れ値ルール:
      1) jump     : フレーム間移動距離 hypot(dx,dy) > jump_px
      2) hand_pose: index_source が 'hand' かつ Pose/Hand 両方の座標が存在する場合に
                    hypot(hand_index - pose_index) > hand_pose_dist_px

    Returns:
      outlier_flag (int 0/1)        : 外れ値フラグ（1=外れ値）
      outlier_reason (str)          : 外れ値の理由（'jump' / 'hand_pose' / 'jump|hand_pose'）
      step_px (float)               : フレーム間移動距離（px）
      hand_pose_dist_px_arr (float) : Hand と Pose の指先間距離（px）
    """
    ix = np.asarray(ix_raw, dtype=float)
    iy = np.asarray(iy_raw, dtype=float)
    n = int(len(ix))
    src = _as_str_array(index_source)
    if src.size != n:
        src = np.array(["none"] * n, dtype=object)

    step = np.full(n, np.nan, dtype=float)
    if n >= 2:
        dx = np.diff(ix)
        dy = np.diff(iy)
        step[1:] = np.hypot(dx, dy)

    jump = np.isfinite(step) & (step > float(jump_px))

    # hand vs pose distance (only meaningful when both exist)
    pose_x = np.asarray(pose_ix_x, dtype=float)
    pose_y = np.asarray(pose_ix_y, dtype=float)
    hand_x = np.asarray(hand_ix_x, dtype=float)
    hand_y = np.asarray(hand_ix_y, dtype=float)

    hp_dist = np.hypot(hand_x - pose_x, hand_y - pose_y)
    hand_pose = (src == "hand") & np.isfinite(hp_dist) & (hp_dist > float(hand_pose_dist_px))

    flag = (jump | hand_pose).astype(int)

    reason = np.array([""] * n, dtype=object)
    reason[jump] = "jump"
    # append if both apply
    both = jump & hand_pose
    reason[hand_pose & ~jump] = "hand_pose"
    reason[both] = "jump|hand_pose"

    return flag, reason, step, hp_dist


def _interpolate_with_gap_limit(arr: np.ndarray, max_gap_frames: int) -> np.ndarray:
    """欠損区間に線形補間を適用する（最大連続欠損フレーム数で制限）。
    max_gap_frames を超える連続欠損は補間せず NaN のまま残す。
    Linear interpolation with a maximum consecutive-gap limit."""
    s = pd.Series(arr, dtype="float64")
    lim = int(max(1, max_gap_frames))
    # interpolate only small gaps
    s = s.interpolate(method="linear", limit=lim, limit_direction="both")
    # fill edges only for small gaps
    s = s.ffill(limit=lim).bfill(limit=lim)
    return s.to_numpy(dtype=float)


def apply_outlier_cleaning_2d(
    ix_raw: np.ndarray,
    iy_raw: np.ndarray,
    outlier_flag: np.ndarray,
    max_gap_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """外れ値フレームを NaN に置換し、制限付き線形補間で補正した (x, y) を返す。
    Replace outlier frames with NaN, then interpolate (limited gap) for x and y."""
    ix = np.asarray(ix_raw, dtype=float).copy()
    iy = np.asarray(iy_raw, dtype=float).copy()
    m = np.asarray(outlier_flag, dtype=int) == 1
    ix[m] = np.nan
    iy[m] = np.nan
    ix_c = _interpolate_with_gap_limit(ix, int(max_gap_frames))
    iy_c = _interpolate_with_gap_limit(iy, int(max_gap_frames))
    return ix_c, iy_c


# =========================
# 動作開始・区間検出
# =========================

def detect_onset_frame(
    speed_px_s_arr: np.ndarray,
    cue_frame: int,
    baseline_frames: int,
    k_mad: float = 3.0,
    hold_frames: int = 5,
) -> tuple[int | None, float]:
    """キュー後の動作開始フレームを速度ベースで検出する。

    ベースライン（安静時速度）の中央値 + k × MAD を閾値とし、
    閾値超えが hold_frames 連続したフレームを動作開始とみなす。
    ベースラインはキュー直前を優先し、直前が不足する場合はキュー直後を使用。
    キュー直後の区間をベースラインに使う場合、その区間自体は動作開始候補
    として評価しない（探索はベースライン区間の終端から開始する）。

    Returns (onset_frame_index または None, threshold_px_s).
    """
    speed = np.asarray(speed_px_s_arr, dtype=float)
    n = len(speed)
    cue_frame = int(cue_frame)
    if n == 0 or cue_frame >= n:
        return None, np.nan

    bf = max(1, int(baseline_frames))

    if cue_frame >= bf:
        b0 = cue_frame - bf
        b1 = cue_frame
        search_start = cue_frame
    else:
        b0 = cue_frame
        b1 = min(n, cue_frame + bf)
        search_start = b1

    baseline = speed[b0:b1]
    baseline = baseline[np.isfinite(baseline)]
    if len(baseline) == 0:
        baseline = speed[:min(n, bf)]
        baseline = baseline[np.isfinite(baseline)]
    if len(baseline) == 0:
        return None, np.nan

    med = float(np.nanmedian(baseline))
    mad = float(np.nanmedian(np.abs(baseline - med)))
    thr = med + float(k_mad) * mad

    hold = max(1, int(hold_frames))
    for i in range(search_start, n - hold + 1):
        w = speed[i:i+hold]
        if np.all(np.isfinite(w)) and np.all(w > thr):
            return int(i), float(thr)

    return None, float(thr)


def detect_movement_segment(
    speed_px_s_arr: np.ndarray,
    cue_frame: int,
    baseline_frames: int,
    k_mad: float = 3.0,
    hold_frames: int = 5,
    quiet_frames: int = 15,
    min_movement_frames: int = 15,
    use_start_override: bool = False,
    start_frame_override: int | None = None,
) -> tuple[int | None, int | None, float, str]:
    """速度ベースで動作区間 [start_frame, end_frame] を検出する。

    開始: use_start_override=False（デフォルト）の場合は detect_onset_frame と同じ
         閾値ベースで検出する（従来通り、cue直後から探索する v1 ロジック）。
         use_start_override=True の場合は、この関数内部での開始探索を行わず、
         start_frame_override を開始フレームとしてそのまま使用する。
         start_frame_override が None の場合（呼び出し側で開始検出に失敗したことを表す）は、
         開始・終了とも検出不能として (None, None, thr, "no_onset_override") を返す
         （3秒より前の検出結果への黙った代替を避けるため）。
    終了: 閾値以下が quiet_frames 連続した時点（method='quiet'）、または
         最後に閾値を超えたフレーム（method='last_above_thr'）のどちらか早い方。
         この終了判定ロジック自体は use_start_override の値に関わらず変更しない。

    Returns (start_frame, end_frame, threshold_px_s, method).
    """
    speed = np.asarray(speed_px_s_arr, dtype=float)
    n = len(speed)
    cue_frame = int(cue_frame)
    if n == 0 or cue_frame >= n:
        return None, None, np.nan, "no_data"

    # threshold (same baseline logic as detect_onset_frame)
    bf = max(1, int(baseline_frames))
    if cue_frame >= bf:
        b0, b1 = cue_frame - bf, cue_frame
    else:
        b0, b1 = cue_frame, min(n, cue_frame + bf)

    baseline = speed[b0:b1]
    baseline = baseline[np.isfinite(baseline)]
    if len(baseline) == 0:
        baseline = speed[:min(n, bf)]
        baseline = baseline[np.isfinite(baseline)]
    if len(baseline) == 0:
        return None, None, np.nan, "no_baseline"

    med = float(np.nanmedian(baseline))
    mad = float(np.nanmedian(np.abs(baseline - med)))
    thr = med + float(k_mad) * mad

    if use_start_override:
        if start_frame_override is None:
            return None, None, float(thr), "no_onset_override"
        start_frame = int(start_frame_override)
        if start_frame < 0 or start_frame >= n:
            return None, None, float(thr), "invalid_start_override"
    else:
        start_frame, _ = detect_onset_frame(
            speed_px_s_arr=speed,
            cue_frame=cue_frame,
            baseline_frames=baseline_frames,
            k_mad=float(k_mad),
            hold_frames=int(hold_frames),
        )
        if start_frame is None:
            return None, None, float(thr), "no_onset"
        start_frame = int(start_frame)
    quiet = max(1, int(quiet_frames))
    min_mv = max(0, int(min_movement_frames))

    # Find the first sustained quiet window after at least min_movement_frames.
    end_by_quiet = None
    search0 = min(n - quiet, start_frame + min_mv)
    for i in range(search0, n - quiet + 1):
        w = speed[i:i+quiet]
        # require finite values for stability
        if np.all(np.isfinite(w)) and np.all(w <= thr):
            end_by_quiet = int(i - 1)
            break

    if end_by_quiet is not None and end_by_quiet >= start_frame:
        return start_frame, end_by_quiet, float(thr), "quiet"

    # fallback: last frame above threshold
    last = None
    for i in range(n - 1, start_frame - 1, -1):
        if np.isfinite(speed[i]) and speed[i] > thr:
            last = int(i)
            break
    if last is None:
        last = n - 1
    return start_frame, last, float(thr), "last_above_thr"


# =========================
# 動作開始検出 v2（hammer/byebye/comehere 共通）
# =========================
#
# detect_onset_frame / detect_movement_segment（上記, v1）は既存の呼び出し元
# （旧 trim ロジック等）のために変更せず残す。v2 は以下の点が異なる:
#   - onset 専用の平滑化関数（smooth_speed_for_onset）を使用し、rolling_mean は変更しない。
#   - 動画冒頭の追跡安定化区間をベースライン計算・探索の両方から除外する。
#   - 検出のゲートは「安定化除外 → ベースライン閾値 → hold_frames連続超過」のみ。
#   - 直前静止・変位量・ベースライン安定性・早期検出は QC フラグのみに反映し、
#     検出結果（onset_frame）自体は変更しない。

def smooth_speed_for_onset(speed_raw: np.ndarray, win: int) -> np.ndarray:
    """onset検出専用の平滑化（中心揃え、min_periods=win）。

    既存の rolling_mean(center=True, min_periods=1) とは異なり、窓が完全に揃わない
    端点（配列の先頭・末尾付近）は NaN のまま残す。これにより、動画冒頭フレームで
    前フレームが存在しない/欠損しているために窓の一部だけで平均を取ってしまい、
    実際より過大な速度値が算出される端点効果を避ける。
    既存の rolling_mean は一切変更しない（他の指標算出との互換性を保つため）。
    """
    s = pd.Series(np.asarray(speed_raw, dtype=float))
    return s.rolling(int(win), center=True, min_periods=int(win)).mean().to_numpy()


def _safe_ratio(numer: float, denom: float, eps: float = 1e-9) -> float:
    """分母がゼロまたはゼロに極めて近い場合に NaN を返す安全な除算。"""
    if not np.isfinite(numer) or not np.isfinite(denom) or abs(denom) < eps:
        return np.nan
    return float(numer / denom)


# 検証用「3秒版」onset（_search3s列）で使用する探索開始下限（秒）。
# 本番プロトコル（撮影開始後 約3秒静止 → 合図 → 動作）の動画で、
# 静止中の微小な手首運動・構え直しを動作開始と誤検出していないかを
# 確認するための補助計算に使用する。正式採用値ではなく検証中の値。
ONSET_SEARCH3S_S = 3.0


def detect_onset_frame_v2(
    wrist_x: np.ndarray,
    wrist_y: np.ndarray,
    fps: float,
    cue_frame: int = 0,
    baseline_s: float = 0.5,
    k_mad: float = 3.0,
    hold_frames: int = 5,
    smooth_win: int = 5,
    stabilize_s: float = 0.10,
    search_start_s: float = 0.0,
    pre_quiet_s: float = 0.3,
    disp_check_s: float = 0.4,
    min_disp_norm: float = 0.15,
    upper_arm_px: float | None = None,
    early_margin_s: float = 0.10,
    baseline_cv_th: float = 0.5,
    baseline_trend_ratio_th: float = 1.5,
) -> dict[str, Any]:
    """手首2次元速度ベースの動作開始検出（hammer/byebye/comehere 共通）。

    検出のゲートは「追跡安定化区間の除外 → ベースライン(median+k*MAD)閾値
    → hold_frames連続超過」のみ。直前静止・変位量・ベースライン安定性・
    早期検出は検出結果を変えず、QC フラグにのみ反映する。

    search_start_s: onset探索を開始する下限（秒、cue_frame基準）。
        0.0（デフォルト）の場合は従来通りベースライン終了直後から探索する
        （既存呼び出しの挙動を完全に維持する）。0より大きい値を指定すると、
        ベースライン終了位置とこの下限の遅い方から探索する。
        ベースライン計算自体の区間は変更しない。

    Returns dict:
        onset_frame, onset_time_s, thr_px_s,
        qc_onset_detected, qc_onset_early, qc_onset_baseline_unstable,
        qc_onset_pre_quiet_fail, qc_onset_low_displacement,
        qc_onset_displacement_evaluable, qc_motion_before_onset_search,
        qc_onset_warning, reason
    """
    wrist_x = np.asarray(wrist_x, dtype=float)
    wrist_y = np.asarray(wrist_y, dtype=float)
    n = len(wrist_x)
    fps = float(fps)
    cue_frame = int(cue_frame)

    result: dict[str, Any] = dict(
        onset_frame=np.nan, onset_time_s=np.nan, thr_px_s=np.nan,
        qc_onset_detected=0, qc_onset_early=0, qc_onset_baseline_unstable=0,
        qc_onset_pre_quiet_fail=0, qc_onset_low_displacement=0,
        qc_onset_displacement_evaluable=0, qc_motion_before_onset_search=0,
        qc_onset_warning=0,
        reason="no_data",
    )

    def _finalize_warning(r: dict[str, Any]) -> dict[str, Any]:
        r["qc_onset_warning"] = int(bool(
            r["qc_onset_early"]
            or r["qc_onset_baseline_unstable"]
            or r["qc_onset_pre_quiet_fail"]
            or r["qc_onset_low_displacement"]
            or r["qc_motion_before_onset_search"]
        ))
        return r

    if n == 0 or not np.isfinite(fps) or fps <= 0:
        # データ自体が無く、ベースラインの信頼性を評価できないため
        # qc_onset_baseline_unstable=1 として安全側に倒す。
        result["qc_onset_baseline_unstable"] = 1
        return _finalize_warning(result)

    speed_raw = speed_series_px_s(wrist_x, wrist_y, fps)
    speed = smooth_speed_for_onset(speed_raw, max(1, int(smooth_win)))

    stabilize_frames = int(round(float(stabilize_s) * fps))
    baseline_frames = max(1, int(round(float(baseline_s) * fps)))
    hold = max(1, int(hold_frames))
    pre_quiet_frames = int(round(float(pre_quiet_s) * fps))
    disp_check_frames = max(1, int(round(float(disp_check_s) * fps)))
    early_margin_frames = int(round(float(early_margin_s) * fps))

    b0 = min(n, max(0, cue_frame) + max(0, stabilize_frames))
    b1 = min(n, b0 + baseline_frames)
    baseline = speed[b0:b1]
    baseline_f = baseline[np.isfinite(baseline)]

    if len(baseline_f) == 0:
        result["reason"] = "baseline_insufficient"
        result["qc_onset_baseline_unstable"] = 1
        return _finalize_warning(result)

    med = float(np.median(baseline_f))
    mad = float(np.median(np.abs(baseline_f - med)))
    thr = med + float(k_mad) * mad
    result["thr_px_s"] = thr

    # --- QC: ベースライン不安定性(分母ゼロ対策込み) ---
    cv = _safe_ratio(mad, med)
    if not np.isfinite(cv) or cv > float(baseline_cv_th):
        result["qc_onset_baseline_unstable"] = 1
    else:
        half = len(baseline_f) // 2
        if half >= 2:
            first_half_med = float(np.median(baseline_f[:half]))
            second_half_med = float(np.median(baseline_f[-half:]))
            trend_ratio = _safe_ratio(second_half_med, first_half_med)
            if not np.isfinite(trend_ratio) or trend_ratio > float(baseline_trend_ratio_th):
                result["qc_onset_baseline_unstable"] = 1

    # search_start_s は「この秒数以上」を厳密に保証するため round ではなく ceil を使う
    # （round だと fps によっては search_start_s 未満のフレームが探索対象に入り得るため）。
    search_start_floor = max(0, cue_frame) + int(math.ceil(float(search_start_s) * fps))
    search_start = max(b1, search_start_floor)
    search_end = n - hold + 1

    # --- QC: 探索開始点(search_start)より前、ベースライン終了後の区間に
    #     持続的な運動(閾値をhold_frames連続で超過)がなかったか ---
    if search_start > b1:
        for i in range(b1, min(search_start, search_end)):
            w = speed[i:i + hold]
            if np.all(np.isfinite(w)) and np.all(w > thr):
                result["qc_motion_before_onset_search"] = 1
                break

    onset_frame = None
    for i in range(search_start, search_end):
        w = speed[i:i + hold]
        if np.all(np.isfinite(w)) and np.all(w > thr):
            onset_frame = int(i)
            break

    if onset_frame is None:
        result["reason"] = "no_onset_found"
        return _finalize_warning(result)

    # --- 検出成功。以降は QC のみで onset_frame は変更しない ---
    result["onset_frame"] = int(onset_frame)
    result["onset_time_s"] = float((onset_frame - cue_frame) / fps)
    result["qc_onset_detected"] = 1
    result["reason"] = "ok"

    if (onset_frame - search_start) <= early_margin_frames:
        result["qc_onset_early"] = 1

    # --- QC: 直前静止条件 ---
    if pre_quiet_frames > 0:
        pre = speed[max(0, onset_frame - pre_quiet_frames):onset_frame]
        pre_f = pre[np.isfinite(pre)]
        if len(pre_f) == 0:
            result["qc_onset_pre_quiet_fail"] = 1
        elif np.median(pre_f) > thr:
            result["qc_onset_pre_quiet_fail"] = 1

    # --- QC: 変位量条件(上腕長で正規化。分母無効時は判定不能として扱う) ---
    if upper_arm_px is not None and np.isfinite(upper_arm_px) and upper_arm_px > 1e-6:
        j = min(n - 1, onset_frame + disp_check_frames)
        if (np.isfinite(wrist_x[onset_frame]) and np.isfinite(wrist_y[onset_frame])
                and np.isfinite(wrist_x[j]) and np.isfinite(wrist_y[j])):
            disp_px = float(np.hypot(wrist_x[j] - wrist_x[onset_frame],
                                      wrist_y[j] - wrist_y[onset_frame]))
            result["qc_onset_displacement_evaluable"] = 1
            if disp_px < float(min_disp_norm) * float(upper_arm_px):
                result["qc_onset_low_displacement"] = 1
        # 座標がNaNで計測不能な場合は qc_onset_displacement_evaluable=0 のまま
        # （qc_onset_low_displacement は誤って1にしない）
    # upper_arm_px が NaN/0/取得不能な場合も同様に qc_onset_low_displacement=0 のまま
    # （判定不能を qc_onset_displacement_evaluable=0 で表す）

    return _finalize_warning(result)


def select_best_contiguous_cycles_by_cv(
    cycles: list[dict],
    fps: float,
    target_n: int = 10,
) -> tuple[list[dict], float, int]:
    """サイクル時間の変動係数（CV）が最小となる連続 target_n サイクルの窓を選択する。

    全サイクル中のすべての連続窓を走査し CV 最小の窓を返す（byebye で使用）。
    len(cycles) < target_n の場合は全サイクルをそのまま返す。

    Returns (selected_cycles, best_cv, window_start_index).
    """
    cycles = list(cycles) if cycles is not None else []
    if len(cycles) < int(target_n) or int(target_n) <= 0:
        return cycles, np.nan, 0

    durs = np.array([(c["end_frame"] - c["start_frame"]) / float(fps) for c in cycles], dtype=float)
    best_cv = None
    best_i = 0

    for i in range(0, len(cycles) - int(target_n) + 1):
        w = durs[i:i+int(target_n)]
        if not np.all(np.isfinite(w)):
            continue
        m = float(np.mean(w))
        if m == 0:
            continue
        sd = float(np.std(w, ddof=1)) if len(w) >= 2 else 0.0
        cv = sd / m
        if (best_cv is None) or (cv < best_cv):
            best_cv = cv
            best_i = i

    if best_cv is None:
        # if all windows invalid, return first target_n
        best_i = 0
        best_cv = np.nan

    selected = cycles[best_i:best_i+int(target_n)]
    return selected, float(best_cv) if best_cv is not None else np.nan, int(best_i)


# =========================
# サイクル検出
# =========================

def find_local_extrema_prom(
    x: np.ndarray,
    min_sep_frames: int = 6,
    min_amp_px: float = 20.0,
    min_prom_ratio: float = 0.15,
    min_prom_px: float = 0.0,
    prom_win_frames: int = 15,
) -> tuple[list[int], list[int]]:
    """平滑化系列 x の局所極大・極小インデックスを返す。

    以下の条件を全て満たす点を有効な極値として検出する:
      - 局所的な極値（前後の点より大きい/小さい）
      - 最小間隔（min_sep_frames フレーム以上）
      - 全体振幅の下限（min_amp_px 以上）
      - プロミネンス（突出度）閾値:
          prom_px >= max(min_prom_px, min_prom_ratio × 全体レンジ)
        ※ プロミネンスは ±prom_win_frames 窓内で推定

    Returns (maxima_idx, minima_idx).
    """
    x = np.asarray(x, dtype=float)
    n = len(x)
    maxima: list[int] = []
    minima: list[int] = []
    last_max = -10**9
    last_min = -10**9

    x_valid = x[~np.isnan(x)]
    if len(x_valid) == 0:
        return maxima, minima

    x_min = float(np.nanmin(x_valid))
    x_max = float(np.nanmax(x_valid))
    global_range = x_max - x_min
    prom_thr = max(float(min_prom_px), float(min_prom_ratio) * float(global_range))

    w = int(max(3, prom_win_frames))

    for i in range(1, n - 1):
        if np.isnan(x[i-1]) or np.isnan(x[i]) or np.isnan(x[i+1]):
            continue

        # local max
        if (x[i] >= x[i-1] and x[i] >= x[i+1]) and (x[i] > x[i-1] or x[i] > x[i+1]):
            if i - last_max >= int(min_sep_frames):
                if (x[i] - x_min) >= float(min_amp_px):
                    l0 = max(0, i - w)
                    r1 = min(n, i + w + 1)
                    left = x[l0:i+1]
                    right = x[i:r1]
                    left_min = float(np.nanmin(left)) if np.any(~np.isnan(left)) else np.nan
                    right_min = float(np.nanmin(right)) if np.any(~np.isnan(right)) else np.nan
                    base = max(left_min, right_min)
                    prom = float(x[i] - base) if np.isfinite(base) else np.nan
                    if np.isfinite(prom) and prom >= prom_thr:
                        maxima.append(i)
                        last_max = i

        # local min
        if (x[i] <= x[i-1] and x[i] <= x[i+1]) and (x[i] < x[i-1] or x[i] < x[i+1]):
            if i - last_min >= int(min_sep_frames):
                if (x_max - x[i]) >= float(min_amp_px):
                    l0 = max(0, i - w)
                    r1 = min(n, i + w + 1)
                    left = x[l0:i+1]
                    right = x[i:r1]
                    left_max = float(np.nanmax(left)) if np.any(~np.isnan(left)) else np.nan
                    right_max = float(np.nanmax(right)) if np.any(~np.isnan(right)) else np.nan
                    base = min(left_max, right_max)
                    prom = float(base - x[i]) if np.isfinite(base) else np.nan
                    if np.isfinite(prom) and prom >= prom_thr:
                        minima.append(i)
                        last_min = i

    return maxima, minima


def build_cycles_from_extrema(
    x_smooth: np.ndarray,
    maxima: list[int],
    minima: list[int],
    start_search_frame: int,
    fps: float,
    min_cycle_s: float = 0.3,
    max_cycle_s: float = 3.0,
) -> list[dict]:
    """検出された極値からサイクルリストを構築する。

    サイクルの定義（search_start 以降の最初の極値の種類で決まる）:
      最初の極値が MAX の場合: max → min → 次の max
      最初の極値が MIN の場合: min → max → 次の min
    min_cycle_s〜max_cycle_s の範囲外のサイクルは除外する。

    Returns list of dict: {cycle_id, start_frame, opp_frame, end_frame}.
    """
    x_smooth = np.asarray(x_smooth, dtype=float)
    start_search = int(start_search_frame)

    ext = [(i, "max") for i in maxima] + [(i, "min") for i in minima]
    ext = [(i, t) for (i, t) in ext if i >= start_search]
    ext.sort(key=lambda z: z[0])
    if not ext:
        return []

    start_kind = ext[0][1]  # "max" or "min"
    cycles: list[dict] = []
    cid = 1

    if start_kind == "max":
        starts = [i for i in maxima if i >= start_search]
        opps = minima
        for k in range(len(starts) - 1):
            s = starts[k]
            e = starts[k + 1]
            mids = [j for j in opps if s < j < e]
            if not mids:
                continue
            mid = mids[int(np.nanargmin(x_smooth[mids]))]  # deepest minimum
            dur = (e - s) / float(fps)
            if dur < float(min_cycle_s) or dur > float(max_cycle_s):
                continue
            cycles.append({"cycle_id": cid, "start_frame": s, "opp_frame": mid, "end_frame": e})
            cid += 1
    else:
        starts = [i for i in minima if i >= start_search]
        opps = maxima
        for k in range(len(starts) - 1):
            s = starts[k]
            e = starts[k + 1]
            mids = [j for j in opps if s < j < e]
            if not mids:
                continue
            mid = mids[int(np.nanargmax(x_smooth[mids]))]  # highest maximum
            dur = (e - s) / float(fps)
            if dur < float(min_cycle_s) or dur > float(max_cycle_s):
                continue
            cycles.append({"cycle_id": cid, "start_frame": s, "opp_frame": mid, "end_frame": e})
            cid += 1

    return cycles


# =========================
# 波形類似度
# =========================

def _resample_1d_nan(arr: np.ndarray, n: int) -> np.ndarray:
    """1次元配列を n 点に線形補間でリサンプリングする（NaN安全）。
    Resample a 1D array to n points using linear interpolation (NaN-safe)."""
    a = np.asarray(arr, dtype=float)
    n = int(n)
    if n <= 1:
        return np.array([float(np.nanmean(a))]) if np.isfinite(a).any() else np.array([np.nan])
    if a.size < 2 or (np.isfinite(a).sum() < 2):
        return np.full(n, np.nan, dtype=float)
    x = np.arange(a.size, dtype=float)
    m = np.isfinite(a)
    xp = x[m]
    fp = a[m]
    x_new = np.linspace(0.0, float(a.size - 1), n)
    y_new = np.interp(x_new, xp, fp)
    return y_new.astype(float)


def _cycle_waveforms_from_y(
    y_sm: np.ndarray,
    cycles_df: pd.DataFrame,
    resample_n: int,
) -> np.ndarray:
    """y_sm から各サイクルの波形を切り出し、(n_cycles, resample_n) の行列として返す。
    各サイクルは resample_n 点に統一してリサンプリングする。
    Return (n_cycles, resample_n) matrix of per-cycle waveforms from y_sm."""
    y_sm = np.asarray(y_sm, dtype=float)
    resample_n = int(resample_n)
    if cycles_df is None or len(cycles_df) == 0:
        return np.empty((0, resample_n), dtype=float)

    mats = []
    for _, r in cycles_df.iterrows():
        s = r.get("start_frame", np.nan)
        e = r.get("end_frame", np.nan)
        if not (np.isfinite(s) and np.isfinite(e)):
            mats.append(np.full(resample_n, np.nan, dtype=float))
            continue
        s_i = int(max(0, int(s)))
        e_i = int(min(len(y_sm) - 1, int(e)))
        if e_i <= s_i:
            mats.append(np.full(resample_n, np.nan, dtype=float))
            continue
        seg = y_sm[s_i : e_i + 1]
        mats.append(_resample_1d_nan(seg, resample_n))

    return np.vstack(mats).astype(float) if len(mats) else np.empty((0, resample_n), dtype=float)


def _corr_to_mean_wave(waves: np.ndarray) -> np.ndarray:
    """各波形と平均波形のピアソン相関係数を配列で返す（NaN安全）。
    有効点が全体の 20% 未満の場合は NaN を返す。
    Correlation of each waveform to the mean waveform (NaN-safe, requires enough valid points)."""
    w = np.asarray(waves, dtype=float)
    if w.ndim != 2 or w.size == 0:
        return np.array([], dtype=float)

    mean_w = np.nanmean(w, axis=0)
    corrs = []
    min_pts = max(10, int(0.20 * w.shape[1]))
    for i in range(w.shape[0]):
        a = w[i, :]
        m = np.isfinite(a) & np.isfinite(mean_w)
        if int(m.sum()) < min_pts:
            corrs.append(np.nan)
            continue
        aa = a[m]
        bb = mean_w[m]
        if np.nanstd(aa) == 0 or np.nanstd(bb) == 0:
            corrs.append(np.nan)
            continue
        c = float(np.corrcoef(aa, bb)[0, 1])
        corrs.append(c)
    return np.asarray(corrs, dtype=float)



# ─── サイクル時間統計 ─────────────────────────────────────────────────────────

def cycle_time_stats(df: pd.DataFrame) -> tuple[float, float, float]:
    """cycle_time_s 列の平均・標準偏差・変動係数（CV）を計算して返す。
    データが不足している場合は (NaN, NaN, NaN) を返す。
    Returns (mean, sd, cv)."""
    if df is None or len(df) == 0 or "cycle_time_s" not in df.columns:
        return np.nan, np.nan, np.nan
    t = df["cycle_time_s"].to_numpy(dtype=float)
    if not np.any(np.isfinite(t)):
        return np.nan, np.nan, np.nan
    t_mean = float(np.nanmean(t))
    t_sd = float(np.nanstd(t, ddof=1)) if np.sum(np.isfinite(t)) >= 2 else np.nan
    cv = float(t_sd / t_mean) if (np.isfinite(t_sd) and t_mean != 0) else np.nan
    return t_mean, t_sd, cv


# ─── サイクル指標平均 ─────────────────────────────────────────────────────────

def add_cycle_means(meta: dict, prefix: str, df: pd.DataFrame) -> None:
    """各サイクル指標の NaN を無視した平均値を meta に追加する。
    キー名は ``{prefix}{key}_mean_over_cycles`` の形式。
    Append nanmean of each cycle metric to *meta* under ``{prefix}{key}_mean_over_cycles``."""
    if df is None or len(df) == 0:
        return
    for k in [
        "area_px2", "x_range_px", "y_range_px", "traj_len_px", "max_speed_px_s",
        "dist_range_px", "plane_deg",
        "shoulder_deg_range", "elbow_deg_range", "wrist_deg_range", "index_mcp_deg_range",
        "shoulder_deg_mean", "elbow_deg_mean", "wrist_deg_mean", "index_mcp_deg_mean",
    ]:
        if k in df.columns:
            meta[f"{prefix}{k}_mean_over_cycles"] = float(np.nanmean(df[k].to_numpy(dtype=float)))


# ─── central5 統計 ────────────────────────────────────────────────────────────

def compute_central5_stats(
    cycles_df: "pd.DataFrame",
    target_cycles: int = 10,
    amp_col: str = "amp_px",
    speed_col: str = "max_speed_px_s",
    extra_cols: "list[tuple[str, str, str]] | None" = None,
) -> dict:
    """全検出サイクルを時間順に並べた第4〜第8サイクル（central5）の統計を算出する。

    central5 は selected10 内の第4〜第8サイクルではなく、
    全検出サイクルの start_frame 順 [3:8]（cycle_id 4〜8 に相当）。

    Parameters
    ----------
    cycles_df    : 全検出サイクルの DataFrame（start_frame 列必須）
    target_cycles: 研究設計上の予定サイクル数（デフォルト10）
    amp_col      : 振幅列名（hammer は amp_y_px、byebye/comehere は amp_px）
    speed_col    : 最大速度列名（hammer は vmax_px_s、byebye/comehere は max_speed_px_s）
    extra_cols   : タスク固有追加列のリスト。各要素は
                   (cycles_df列名, mean出力列名, sd出力列名) の3タプル。
    """
    C5_START = 3  # 0-indexed slice start（第4サイクル）
    C5_END   = 8  # 0-indexed slice end exclusive（第8サイクルまで）

    n_det = int(len(cycles_df)) if (cycles_df is not None and len(cycles_df) > 0) else 0

    if n_det > 0 and "start_frame" in cycles_df.columns:
        c5_df = (cycles_df
                 .sort_values("start_frame")
                 .reset_index(drop=True)
                 .iloc[C5_START:C5_END])
    else:
        c5_df = pd.DataFrame()

    n_c5 = int(len(c5_df))

    result: dict = {
        "central5_available":    1 if n_c5 == 5 else 0,
        "n_cycles_central5":     n_c5,
        "qc_cycle_count_warning": 0 if n_det == int(target_cycles) else 1,
    }

    def _stat(col: str) -> "tuple[float, float]":
        if col not in c5_df.columns or n_c5 == 0:
            return np.nan, np.nan
        vals = c5_df[col].to_numpy(dtype=float)
        vals = vals[np.isfinite(vals)]
        mean = float(np.nanmean(vals)) if len(vals) >= 1 else np.nan
        sd   = float(np.nanstd(vals, ddof=1)) if len(vals) >= 2 else np.nan
        return mean, sd

    ct_mean, ct_sd = _stat("cycle_time_s")
    result["cycle_time_mean_s_central5"] = ct_mean
    result["cycle_time_sd_s_central5"]   = ct_sd
    result["rhythm_cv_central5"] = (
        float(ct_sd / ct_mean)
        if (np.isfinite(ct_sd) and np.isfinite(ct_mean) and ct_mean != 0.0)
        else np.nan
    )

    amp_mean,  amp_sd  = _stat(amp_col)
    tl_mean,   tl_sd   = _stat("traj_len_px")
    spd_mean,  spd_sd  = _stat(speed_col)

    result["amp_mean_px_central5"]          = amp_mean
    result["amp_sd_px_central5"]            = amp_sd
    result["traj_len_mean_px_central5"]     = tl_mean
    result["traj_len_sd_px_central5"]       = tl_sd
    result["max_speed_mean_px_s_central5"]  = spd_mean
    result["max_speed_sd_px_s_central5"]    = spd_sd

    if extra_cols:
        for src_col, mean_name, sd_name in extra_cols:
            m, s = _stat(src_col)
            result[mean_name] = m
            result[sd_name]   = s

    return result
