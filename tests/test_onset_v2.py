#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_onset_v2.py

Cue後3秒までの静止・微小動作を動作開始と誤検出しないための回帰テスト。
実動画・実座標データは一切使用せず、合成した手首座標のみで検証する。

実行方法:
    .venv/bin/python -m unittest tests.test_onset_v2 -v
"""

from __future__ import annotations

import unittest

import numpy as np

from apraxia_analysis.core.math_utils import (
    detect_onset_frame_v2,
    detect_movement_segment,
    ONSET_SEARCH3S_S,
    speed_series_px_s,
    rolling_mean,
)


def _make_synthetic_wrist(
    fps: float,
    duration_s: float = 12.0,
    micro_window_s: tuple[float, float] = (0.85, 1.5),
    micro_amp_px: float = 15.0,
    real_window_s: tuple[float, float] | None = (3.5, 10.8),
    real_amp_px: float = 150.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cue直後の微小な姿勢調整（micro）と、本来の反復運動（real）を模した
    合成手首座標を作る。real_window_s=None の場合は本動作を含めない
    （「3秒以降に動作が検出できないケース」の再現に使う）。

    Returns (t, wrist_x, wrist_y).
    """
    n = int(round(duration_s * fps))
    t = np.arange(n) / fps
    rng = np.random.default_rng(seed)
    wrist_x = 500.0 + rng.normal(0, 0.5, n)
    wrist_y = 500.0 + rng.normal(0, 0.5, n)

    m0, m1 = micro_window_s
    micro_mask = (t >= m0) & (t <= m1)
    wrist_x[micro_mask] += micro_amp_px * np.sin(2 * np.pi * 3 * (t[micro_mask] - m0))

    if real_window_s is not None:
        r0, r1 = real_window_s
        real_mask = (t >= r0) & (t <= r1)
        wrist_x[real_mask] += real_amp_px * np.sin(2 * np.pi * 1.5 * (t[real_mask] - r0))

    return t, wrist_x, wrist_y


class DetectOnsetFrameV2Cue3sTest(unittest.TestCase):
    """撮影プロトコル（Cue後3秒静止→動作開始）を模した検出テスト。"""

    FPS = 59.9306

    def _run(self, wrist_x, wrist_y, search_start_s):
        return detect_onset_frame_v2(
            wrist_x, wrist_y, self.FPS, cue_frame=0,
            baseline_s=0.5, k_mad=3.0, hold_frames=5, smooth_win=5,
            stabilize_s=0.10, search_start_s=search_start_s,
            pre_quiet_s=0.3, disp_check_s=0.4, min_disp_norm=0.15,
            upper_arm_px=300.0, early_margin_s=0.10,
            baseline_cv_th=0.5, baseline_trend_ratio_th=1.5,
        )

    def test_without_3s_floor_misdetects_pre_cue_micro_movement(self):
        """search_start_s=0.0（旧・正式呼び出し相当）は、Cue直後の微小な動きを
        誤って動作開始として検出してしまうことを確認する（今回の不具合の再現）。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        result = self._run(wrist_x, wrist_y, search_start_s=0.0)
        self.assertEqual(result["qc_onset_detected"], 1)
        self.assertLess(result["onset_time_s"], 3.0)

    def test_with_3s_floor_finds_real_onset_after_cue(self):
        """search_start_s=ONSET_SEARCH3S_S（新・正式呼び出し）は、Cue+3秒より前の
        候補を除外し、実際の反復運動開始（3.5秒付近）を検出することを確認する。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        result = self._run(wrist_x, wrist_y, search_start_s=ONSET_SEARCH3S_S)
        self.assertEqual(result["qc_onset_detected"], 1)
        self.assertGreaterEqual(result["onset_time_s"], ONSET_SEARCH3S_S)
        self.assertLess(abs(result["onset_time_s"] - 3.5), 0.2)

    def test_no_motion_after_3s_is_not_detected(self):
        """Cue+3秒以降に本来の動作がない場合（プロトコル逸脱や検出失敗）は、
        3秒時点や旧検出位置へ黙って代替せず、検出不能（qc_onset_detected=0,
        onset_frame=NaN）となることを確認する。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS, real_window_s=None)
        result = self._run(wrist_x, wrist_y, search_start_s=ONSET_SEARCH3S_S)
        self.assertEqual(result["qc_onset_detected"], 0)
        self.assertTrue(np.isnan(result["onset_frame"]))

    def test_official_and_search3s_calls_are_identical_when_same_params(self):
        """正式呼び出し（search_start_s=ONSET_SEARCH3S_S）と _search3s 呼び出しは、
        同一パラメータで呼ぶ限り常に同一の結果になる（onset_frame ==
        onset_frame_search3s という整合性チェックの根拠となる決定性の確認）。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        a = self._run(wrist_x, wrist_y, search_start_s=ONSET_SEARCH3S_S)
        b = self._run(wrist_x, wrist_y, search_start_s=ONSET_SEARCH3S_S)
        self.assertEqual(a["onset_frame"], b["onset_frame"])
        self.assertEqual(a["qc_onset_detected"], b["qc_onset_detected"])


class DetectMovementSegmentOverrideTest(unittest.TestCase):
    """byebye/comehere のトリミングが、正式 onset_frame をそのまま
    開始位置として使うようになったことの回帰テスト。"""

    FPS = 59.9306

    def _speed(self, wrist_x, wrist_y):
        speed_raw = speed_series_px_s(wrist_x, wrist_y, self.FPS)
        return rolling_mean(speed_raw, 5)

    def test_override_start_is_used_as_is(self):
        """use_start_override=True の場合、内部での独自onset探索を行わず、
        start_frame_override をそのまま開始フレームとして使うことを確認する。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        speed_smooth = self._speed(wrist_x, wrist_y)
        baseline_frames = int(round(0.5 * self.FPS))
        quiet_frames = int(round(0.60 * self.FPS))
        min_movement_frames = int(round(0.50 * self.FPS))

        official = detect_onset_frame_v2(
            wrist_x, wrist_y, self.FPS, cue_frame=0,
            baseline_s=0.5, k_mad=3.0, hold_frames=5, smooth_win=5,
            stabilize_s=0.10, search_start_s=ONSET_SEARCH3S_S,
            pre_quiet_s=0.3, disp_check_s=0.4, min_disp_norm=0.15,
            upper_arm_px=300.0, early_margin_s=0.10,
            baseline_cv_th=0.5, baseline_trend_ratio_th=1.5,
        )
        onset_frame = int(official["onset_frame"])

        start, end, thr, method = detect_movement_segment(
            speed_smooth, cue_frame=0, baseline_frames=baseline_frames,
            k_mad=3.0, hold_frames=5, quiet_frames=quiet_frames,
            min_movement_frames=min_movement_frames,
            use_start_override=True, start_frame_override=onset_frame,
        )
        self.assertEqual(start, onset_frame)
        self.assertIsNotNone(end)
        self.assertGreater(end, start)
        self.assertEqual(method, "quiet")

    def test_override_none_returns_no_detection_without_silent_fallback(self):
        """start_frame_override=None（呼び出し側でonset検出に失敗した状態）の場合、
        3秒より前の値等へ黙って代替せず、開始・終了とも検出不能になることを確認する。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        speed_smooth = self._speed(wrist_x, wrist_y)
        baseline_frames = int(round(0.5 * self.FPS))
        quiet_frames = int(round(0.60 * self.FPS))
        min_movement_frames = int(round(0.50 * self.FPS))

        start, end, thr, method = detect_movement_segment(
            speed_smooth, cue_frame=0, baseline_frames=baseline_frames,
            k_mad=3.0, hold_frames=5, quiet_frames=quiet_frames,
            min_movement_frames=min_movement_frames,
            use_start_override=True, start_frame_override=None,
        )
        self.assertIsNone(start)
        self.assertIsNone(end)
        self.assertEqual(method, "no_onset_override")

    def test_default_behavior_unchanged_for_backward_compatibility(self):
        """use_start_override を指定しない（デフォルト False）場合、従来通り
        detect_movement_segment 内部の独自onset探索（v1）が使われることを確認する
        （既存呼び出し元との後方互換性の回帰テスト）。"""
        _, wrist_x, wrist_y = _make_synthetic_wrist(self.FPS)
        speed_smooth = self._speed(wrist_x, wrist_y)
        baseline_frames = int(round(0.5 * self.FPS))
        quiet_frames = int(round(0.60 * self.FPS))
        min_movement_frames = int(round(0.50 * self.FPS))

        start, end, thr, method = detect_movement_segment(
            speed_smooth, cue_frame=0, baseline_frames=baseline_frames,
            k_mad=3.0, hold_frames=5, quiet_frames=quiet_frames,
            min_movement_frames=min_movement_frames,
        )
        # 従来ロジックは、Cue直後の微小な動き（0.85-1.5秒付近）を
        # 動作開始として検出してしまう（今回の不具合の再現）。
        self.assertIsNotNone(start)
        self.assertLess(start / self.FPS, 3.0)


if __name__ == "__main__":
    unittest.main()
