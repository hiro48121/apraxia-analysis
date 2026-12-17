#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/core/signed_angle.py

2次元の符号付き投影角度（atan2）を算出する汎用関数群（v1.3-dev 追加）。

既存の angle_deg()（acos による 0〜180° の非符号角）は変更しない。
本モジュールの関数は既存の解析ロジックから呼ばれない。

定義
----
  u = 近位ベクトル（例: 肘 → 手関節）
  v = 遠位ベクトル（例: 手関節 → 示指）
  θ = atan2(u × v, u · v)   （u × v = ux·vy − uy·vx）

  - θ = 0° … 画像上で u と v が一直線（遠位部が近位部の延長線上）
  - 範囲は [−180°, 180°)
  - 画像座標は y 軸が下向きのため、y を反転した「上向き y」の座標系で計算する。
    この座標系で θ > 0 は「画面上で反時計回り」。
  - side="Right" の場合は符号を反転し、左右の鏡像動作で符号が一致するようにする
    （side="Left": 画面上で反時計回りが正 / side="Right": 時計回りが正）。

  既存の非符号角との関係: angle_deg(E, W, D) = 180° − |θ|（数学的に恒等）。

注意: これは 2 次元の投影角度であり、解剖学的な掌屈・背屈や橈屈・尺屈の角度ではない。
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# 無効理由コード
REASON_OK = 0
REASON_MISSING = 1        # いずれかの座標が欠損
REASON_SHORT_VECTOR = 2   # ベクトル長が極端に短い（向きが不安定）
REASON_SPIKE = 3          # 前後フレームから孤立した角度の跳び（追跡エラー）

REASON_LABELS = {
    REASON_OK: "ok",
    REASON_MISSING: "missing",
    REASON_SHORT_VECTOR: "short_vector",
    REASON_SPIKE: "spike",
}


def wrap_deg(a):
    """角度を [−180, 180) に折り返す（NaN はそのまま）。"""
    a = np.asarray(a, dtype=float)
    return (a + 180.0) % 360.0 - 180.0


def side_sign(side: str) -> float:
    if side not in ("Left", "Right"):
        raise ValueError(f"side must be 'Left' or 'Right': {side!r}")
    return 1.0 if side == "Left" else -1.0


def signed_angle_2d_deg(ux, uy, vx, vy, *, side: str = "Left", y_down: bool = True) -> np.ndarray:
    """ベクトル u から v への 2 次元符号付き角度（度、[−180, 180)）。

    いずれかの成分が NaN、またはベクトル長が 0 の場合は NaN。
    """
    ux, uy, vx, vy = (np.asarray(a, dtype=float) for a in (ux, uy, vx, vy))
    if y_down:
        uy, vy = -uy, -vy
    cross = ux * vy - uy * vx
    dot = ux * vx + uy * vy
    with np.errstate(invalid="ignore"):
        theta = np.degrees(np.arctan2(cross, dot))
    zero = (np.hypot(ux, uy) == 0) | (np.hypot(vx, vy) == 0)
    theta = np.where(zero, np.nan, theta)
    return wrap_deg(theta) * side_sign(side)


def short_vector_mask(length: np.ndarray, *, rel_min: float, abs_min_px: float) -> np.ndarray:
    """ベクトル長が試行内中央値の rel_min 倍未満、または abs_min_px 未満なら True。"""
    length = np.asarray(length, dtype=float)
    finite = np.isfinite(length)
    if not finite.any():
        return np.zeros(length.shape, dtype=bool)
    med = float(np.nanmedian(length[finite]))
    thr = max(float(abs_min_px), float(rel_min) * med)
    return finite & (length < thr)


def spike_mask(theta: np.ndarray, fps: float, *, max_deg_per_s: float) -> np.ndarray:
    """前後の有効フレームの両方から max_deg_per_s を超えて逆向きに跳んでいる
    孤立フレーム（1フレームだけ外れた追跡エラー）を True とする。

    角度差は折り返し（wrap）して評価するため、±180° 付近の連続な動きを誤検出しない。
    持続的な段差（複数フレーム続く変化）は対象外。
    """
    theta = np.asarray(theta, dtype=float)
    out = np.zeros(theta.shape, dtype=bool)
    idx = np.flatnonzero(np.isfinite(theta))
    if len(idx) < 3 or not (fps and fps > 0):
        return out
    dt = 1.0 / float(fps)
    for k in range(1, len(idx) - 1):
        p, i, n = idx[k - 1], idx[k], idx[k + 1]
        d1 = float(wrap_deg(theta[i] - theta[p])) / ((i - p) * dt)
        d2 = float(wrap_deg(theta[n] - theta[i])) / ((n - i) * dt)
        if abs(d1) > max_deg_per_s and abs(d2) > max_deg_per_s and np.sign(d1) != np.sign(d2):
            out[i] = True
    return out


def unwrap_deg_nan(theta: np.ndarray) -> np.ndarray:
    """NaN を飛ばして連続化（unwrap）した角度列。NaN の位置は NaN のまま。"""
    theta = np.asarray(theta, dtype=float)
    out = np.full(theta.shape, np.nan)
    m = np.isfinite(theta)
    if m.any():
        out[m] = np.degrees(np.unwrap(np.radians(theta[m])))
    return out


def smooth_angle_deg(theta: np.ndarray, win: int) -> np.ndarray:
    """角度列の移動平均（中心窓・NaN を除いた平均）。±180° をまたぐ場合に備え、
    連続化してから平滑化し、[−180, 180) に戻す。元が NaN のフレームは NaN のまま。"""
    theta = np.asarray(theta, dtype=float)
    win = int(max(1, win))
    if win % 2 == 0:
        win += 1
    if win == 1:
        return theta.copy()
    un = unwrap_deg_nan(theta)
    m = np.isfinite(un)
    vals = np.where(m, un, 0.0)
    kernel = np.ones(win)
    s = np.convolve(vals, kernel, mode="same")
    c = np.convolve(m.astype(float), kernel, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        sm = s / c
    sm = np.where(m, sm, np.nan)
    return wrap_deg(sm)


def circular_mean_deg(theta: np.ndarray) -> float:
    theta = np.asarray(theta, dtype=float)
    theta = theta[np.isfinite(theta)]
    if len(theta) == 0:
        return float("nan")
    r = np.radians(theta)
    return float(np.degrees(np.arctan2(np.mean(np.sin(r)), np.mean(np.cos(r)))))


def segment_stats_deg(theta: np.ndarray) -> Tuple[float, float, float, float, bool]:
    """区間の (ROM, 最大, 最小, 平均, ±180°をまたいだか) を返す。

    区間の円周平均を中心に角度を展開してから max − min を取るため、
    ±180° 付近で値が折り返しても ROM が過大にならない。
    生理的な範囲（|θ| < 180° 未満で中心付近に分布）では単純な max − min と一致する。
    有効値が 2 未満なら NaN。
    """
    theta = np.asarray(theta, dtype=float)
    v = theta[np.isfinite(theta)]
    if len(v) < 2:
        return (float("nan"),) * 4 + (False,)
    mu = circular_mean_deg(v)
    c = wrap_deg(v - mu) + mu
    vmax, vmin = float(np.max(c)), float(np.min(c))
    crossed = bool(np.max(v) - np.min(v) > (vmax - vmin) + 1e-9)
    return (vmax - vmin,
            float(wrap_deg(vmax)),
            float(wrap_deg(vmin)),
            float(wrap_deg(float(np.mean(c)))),
            crossed)
