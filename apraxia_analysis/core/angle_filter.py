#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""apraxia_analysis/core/angle_filter.py

角度時系列の平滑化（v1.3-dev 追加・手関節の符号付き投影角度用）。
既存の解析ロジック（hammer の手関節平滑化など）からは呼ばれない。

処理の流れ（filter_angle_series）
  1. NaN を飛ばして角度を連続化（unwrap）… ±180° 付近の折り返しをなくす
  2. max_gap_frames 以下の内部欠損を線形補間（長い欠損・端の欠損は補間しない）
  3. 残った NaN で区切られた「連続した有効区間」ごとにフィルタを適用
     - 区間長が min_segment_frames 未満の区間はフィルタせず NaN（短い断片は信頼できないため）
  4. [−180°, 180°) に折り返して返す

フィルタの指定（キー文字列）
  "none"        … 平滑化なし（補間も行わない）
  "bw{次数}_{遮断周波数}hz" … Butterworth 低域通過・往復適用（scipy.signal.filtfilt、位相ずれなし）
                    例: "bw2_6hz", "bw2_8hz", "bw2_7p5hz"（p は小数点）
  "sg{次数}_{窓秒}s"       … Savitzky–Golay（窓は秒で指定し fps に応じて奇数フレームに変換）
                    例: "sg2_0p15s"
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter

from .signed_angle import unwrap_deg_nan, wrap_deg

_BW_RE = re.compile(r"^bw(\d)_(\d+(?:p\d+)?)hz$")
_SG_RE = re.compile(r"^sg(\d)_(\d+(?:p\d+)?)s$")


def _num(s: str) -> float:
    return float(s.replace("p", "."))


@dataclass(frozen=True)
class FilterSpec:
    key: str
    kind: str                       # "none" | "butterworth" | "savgol"
    order: Optional[int] = None
    cutoff_hz: Optional[float] = None
    window_s: Optional[float] = None

    def describe(self, fps: float) -> Dict[str, Any]:
        d: Dict[str, Any] = {"key": self.key, "kind": self.kind}
        if self.kind == "butterworth":
            d.update({"order": self.order, "cutoff_hz": self.cutoff_hz, "zero_phase": "filtfilt",
                      "padtype": "odd"})
        elif self.kind == "savgol":
            d.update({"polyorder": self.order, "window_s": self.window_s,
                      "window_frames": savgol_window_frames(self.window_s, fps, self.order)})
        return d


def parse_filter(key: str) -> FilterSpec:
    key = key.strip()
    if key == "none":
        return FilterSpec("none", "none")
    m = _BW_RE.match(key)
    if m:
        order, fc = int(m.group(1)), _num(m.group(2))
        if order < 1 or fc <= 0:
            raise ValueError(f"不正なフィルタ指定: {key}")
        return FilterSpec(key, "butterworth", order=order, cutoff_hz=fc)
    m = _SG_RE.match(key)
    if m:
        order, w = int(m.group(1)), _num(m.group(2))
        if w <= 0:
            raise ValueError(f"不正なフィルタ指定: {key}")
        return FilterSpec(key, "savgol", order=order, window_s=w)
    raise ValueError(f"フィルタ指定を解釈できません: {key!r}"
                     "（例: none / bw2_6hz / bw2_8hz / sg2_0p15s）")


def savgol_window_frames(window_s: float, fps: float, polyorder: int) -> int:
    w = int(round(window_s * fps))
    if w % 2 == 0:
        w += 1
    return max(w, polyorder + 2 + (polyorder % 2 == 0))


def min_segment_frames(spec: FilterSpec, fps: float, min_segment_s: float) -> int:
    """フィルタを適用する区間の最小長（フレーム）。filtfilt / savgol の要件も満たす。"""
    base = int(math.ceil(min_segment_s * fps))
    if spec.kind == "butterworth":
        return max(base, 3 * (spec.order + 1) + 1)        # filtfilt の padlen = 3*max(len(a),len(b))
    if spec.kind == "savgol":
        return max(base, savgol_window_frames(spec.window_s, fps, spec.order))
    return 1


def edge_frames(spec: FilterSpec, fps: float) -> int:
    """区間端からこのフレーム数以内を「端点付近」とする（フィルタの過渡応答の目安）。
    Butterworth: 遮断周波数の1周期、Savitzky–Golay: 窓の半分。"""
    if spec.kind == "butterworth":
        return int(math.ceil(fps / spec.cutoff_hz))
    if spec.kind == "savgol":
        return savgol_window_frames(spec.window_s, fps, spec.order) // 2
    return 0


def interpolate_short_gaps(x: np.ndarray, max_gap_frames: int) -> Tuple[np.ndarray, np.ndarray]:
    """両端が有効値で挟まれた max_gap_frames 以下の NaN 区間を線形補間する。
    Returns (filled, interpolated_flag)。端の欠損・長い欠損は NaN のまま。"""
    x = np.asarray(x, dtype=float).copy()
    flag = np.zeros(len(x), dtype=bool)
    if max_gap_frames <= 0:
        return x, flag
    isn = ~np.isfinite(x)
    i, n = 0, len(x)
    while i < n:
        if not isn[i]:
            i += 1
            continue
        j = i
        while j < n and isn[j]:
            j += 1
        if (j - i) <= max_gap_frames and i > 0 and j < n:
            x[i:j] = np.linspace(x[i - 1], x[j], j - i + 2)[1:-1]
            flag[i:j] = True
        i = j
    return x, flag


def contiguous_segments(mask: np.ndarray) -> List[Tuple[int, int]]:
    """True が連続する区間 [(start, end_inclusive), ...]。"""
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    if len(idx) == 0:
        return []
    cuts = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[cuts + 1]]
    ends = np.r_[idx[cuts], idx[-1]]
    return list(zip(starts.tolist(), ends.tolist()))


def _apply(spec: FilterSpec, y: np.ndarray, fps: float) -> np.ndarray:
    if spec.kind == "butterworth":
        nyq = fps / 2.0
        if spec.cutoff_hz >= nyq:
            raise ValueError(f"遮断周波数 {spec.cutoff_hz} Hz がナイキスト周波数 {nyq} Hz 以上です")
        b, a = butter(spec.order, spec.cutoff_hz / nyq)
        return filtfilt(b, a, y, padtype="odd")
    if spec.kind == "savgol":
        return savgol_filter(y, savgol_window_frames(spec.window_s, fps, spec.order), spec.order,
                             mode="interp")
    return y


def filter_angle_series(theta: np.ndarray, spec: FilterSpec, fps: float, *, max_gap_s: float,
                        min_segment_s: float) -> Dict[str, Any]:
    """角度列（度、NaN は欠損）を平滑化する。

    Returns dict:
      deg          … 平滑化後の角度 [−180, 180)（短い区間・長い欠損は NaN）
      interpolated … 補間で埋めたフレーム
      edge         … 有効区間の端点付近（過渡応答の影響を受けうる）フレーム
      n_segments / n_segments_filtered / n_segments_too_short
      max_gap_frames / min_segment_frames / edge_frames
    """
    theta = np.asarray(theta, dtype=float)
    n = len(theta)
    if not (fps and fps > 0):
        raise ValueError("fps が不正です")
    max_gap = int(round(max_gap_s * fps))
    if spec.kind == "none":
        return {"deg": theta.copy(), "interpolated": np.zeros(n, bool), "edge": np.zeros(n, bool),
                "n_segments": len(contiguous_segments(np.isfinite(theta))),
                "n_segments_filtered": 0, "n_segments_too_short": 0,
                "max_gap_frames": 0, "min_segment_frames": 1, "edge_frames": 0}

    un = unwrap_deg_nan(theta)
    filled, interp = interpolate_short_gaps(un, max_gap)
    min_seg = min_segment_frames(spec, fps, min_segment_s)
    e_len = edge_frames(spec, fps)
    out = np.full(n, np.nan)
    edge = np.zeros(n, dtype=bool)
    segs = contiguous_segments(np.isfinite(filled))
    n_ok = n_short = 0
    for s, e in segs:
        L = e - s + 1
        if L < min_seg:
            n_short += 1
            continue
        out[s:e + 1] = _apply(spec, filled[s:e + 1], fps)
        edge[s:min(e + 1, s + e_len)] = True
        edge[max(s, e + 1 - e_len):e + 1] = True
        n_ok += 1
    return {"deg": wrap_deg(out), "interpolated": interp & np.isfinite(out), "edge": edge,
            "n_segments": len(segs), "n_segments_filtered": n_ok, "n_segments_too_short": n_short,
            "max_gap_frames": max_gap, "min_segment_frames": min_seg, "edge_frames": e_len}
