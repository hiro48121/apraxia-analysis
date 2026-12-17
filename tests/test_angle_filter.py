#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_angle_filter.py

符号付き投影角度の平滑化（方法D: 角度算出後に Butterworth 等で平滑化）の検証。
合成座標のみを使用し、実動画・研究参加者データは一切使用しない。

実行方法:
    .venv/bin/python -m unittest tests.test_angle_filter -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from apraxia_analysis import wrist_signed_rom as wsr
from apraxia_analysis.core import angle_filter as af
import tests.test_wrist_signed_rom as base   # ヘルパーのみ利用（テストクラスは取り込まない）

SEED = 20261217


def _sine_trial(*, f=1.5, rom=50.0, center=5.0, n_cycles=10, fps=60.0, noise=0.0,
                seed=SEED):
    n = int(round(n_cycles / f * fps))
    t = np.arange(n) / fps
    true = center + rom / 2 * np.sin(2 * np.pi * f * t - np.pi / 2)
    fr = base._frames(true)            # 前腕250px・手部150px（Hand MCP 60px）
    fr["time_s"] = t
    if noise > 0:
        rng = np.random.default_rng(seed)
        for c in ("elbow_x_px", "elbow_y_px", "wrist_x_px", "wrist_y_px", "index_x_px", "index_y_px"):
            fr[c] = fr[c] + rng.normal(0, noise, n)
    L = fps / f
    cyc = pd.DataFrame({"cycle_id": range(n_cycles),
                        "start_frame": [int(round(i * L)) for i in range(n_cycles)],
                        "end_frame": [int(round((i + 1) * L)) - 1 for i in range(n_cycles)]})
    return fr, cyc, true


def _compute(fr, cyc, fps=60.0, **params):
    return wsr.compute_wrist_signed(fr, cyc, task="byebye", side="Left", fps=fps,
                                    params=wsr.Params(**params))


class TestFilterSpec(unittest.TestCase):

    def test_parse(self):
        self.assertEqual(af.parse_filter("bw2_6hz"), af.FilterSpec("bw2_6hz", "butterworth", 2, 6.0))
        self.assertEqual(af.parse_filter("bw2_7p5hz").cutoff_hz, 7.5)
        self.assertEqual(af.parse_filter("sg2_0p15s").window_s, 0.15)
        self.assertEqual(af.parse_filter("none").kind, "none")
        for bad in ("bw6", "butter", "bw2_0hz", "sg2_0s", ""):
            with self.assertRaises(ValueError):
                af.parse_filter(bad)

    def test_nyquist_guard(self):
        x = np.sin(np.linspace(0, 6, 200))
        with self.assertRaises(ValueError):
            af.filter_angle_series(x, af.parse_filter("bw2_6hz"), 10.0, max_gap_s=0.1, min_segment_s=0.2)

    def test_fps_dependent_frames(self):
        spec = af.parse_filter("sg2_0p15s")
        self.assertEqual(af.savgol_window_frames(0.15, 60, 2), 9)
        self.assertEqual(af.savgol_window_frames(0.15, 30, 2), 5)
        self.assertEqual(af.edge_frames(af.parse_filter("bw2_6hz"), 60), 10)
        self.assertEqual(af.edge_frames(af.parse_filter("bw2_6hz"), 30), 5)
        self.assertGreaterEqual(af.min_segment_frames(af.parse_filter("bw2_6hz"), 30, 0.2), 10)
        self.assertEqual(af.min_segment_frames(spec, 60, 0.2), 12)


class TestButterworthAccuracy(unittest.TestCase):

    def test_clean_sinusoid_rom_and_zero_phase(self):
        fr, cyc, true = _sine_trial(f=1.5)
        f, c, s = _compute(fr, cyc)
        self.assertAlmostEqual(s["wrist_proj_signed_bw2_6hz_rom_deg_mean_central5"], 50.0, delta=0.3)
        self.assertAlmostEqual(s["wrist_proj_signed_raw_rom_deg_mean_central5"], 50.0, delta=0.05)
        # 位相ずれなし：中央付近のサイクルで最大値の時刻が真値と一致（±1フレーム）
        th = f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()
        for _, r in cyc.iloc[3:8].iterrows():
            s0, e0 = int(r.start_frame), int(r.end_frame)
            self.assertLessEqual(abs(int(np.argmax(th[s0:e0 + 1])) - int(np.argmax(true[s0:e0 + 1]))), 1)

    def test_noise_reduces_rom_inflation(self):
        errs = {"raw": [], "bw2_6hz": []}
        for k in range(10):
            fr, cyc, _ = _sine_trial(f=1.5, noise=2.0, seed=SEED + k)
            _, c, _ = _compute(fr, cyc)
            for key in errs:
                errs[key].extend((c[f"wrist_proj_signed_{key}_rom_deg"].to_numpy()[1:-1] - 50.0).tolist())
        raw, bw = np.array(errs["raw"]), np.array(errs["bw2_6hz"])
        self.assertGreater(raw.mean(), 2.0)                         # 平滑化なしは過大評価
        self.assertLess(abs(bw.mean()), 1.0)
        self.assertLess(np.sqrt(np.mean(bw ** 2)), np.sqrt(np.mean(raw ** 2)))

    def test_compare_filters_present(self):
        fr, cyc, _ = _sine_trial(f=1.5)
        f, c, s = _compute(fr, cyc, compare_filters=("bw2_8hz", "sg2_0p15s", "none", "raw"))
        for k in ("raw", "bw2_6hz", "bw2_8hz", "sg2_0p15s"):
            self.assertIn(f"wrist_proj_signed_{k}_rom_deg", c.columns)
            self.assertIn(f"wrist_proj_signed_{k}_rom_deg_mean_central5", s)
            self.assertAlmostEqual(s[f"wrist_proj_signed_{k}_rom_deg_mean_central5"], 50.0, delta=1.0)
        self.assertNotIn("wrist_proj_signed_none_rom_deg", c.columns)
        self.assertEqual(s["compare_filters"], "bw2_8hz;sg2_0p15s")

    def test_settings_recorded(self):
        fr, cyc, _ = _sine_trial(f=1.5, fps=30.0, n_cycles=10)
        _, _, s = _compute(fr, cyc, fps=30.0)
        self.assertEqual(s["primary_filter"], "bw2_6hz")
        self.assertEqual(s["primary_filter_kind"], "butterworth")
        self.assertEqual(s["primary_filter_order"], 2)
        self.assertEqual(s["primary_filter_cutoff_hz"], 6.0)
        self.assertTrue(s["primary_filter_zero_phase"])
        self.assertEqual(s["fps"], 30.0)
        self.assertEqual(s["interp_max_gap_s"], 0.10)
        self.assertEqual(s["interp_max_gap_frames"], 3)              # 0.1 s × 30 fps
        self.assertEqual(s["smoothing_approach"], "angle_then_filter (method D)")


class TestGapsSegmentsCycles(unittest.TestCase):

    def _gap_trial(self, fps, gap):
        fr, cyc, _ = _sine_trial(f=1.5, fps=fps)
        st = int(len(fr) * 0.5)
        fr.loc[st:st + gap - 1, "index_x_px"] = np.nan
        f, c, s = _compute(fr, cyc, fps=fps)
        return f, st

    def test_interpolation_limit_depends_on_fps(self):
        for fps, ok_gap in ((60.0, 6), (30.0, 3)):
            f, st = self._gap_trial(fps, ok_gap)
            seg = f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()[st:st + ok_gap]
            self.assertTrue(np.isfinite(seg).all(), (fps, ok_gap))
            self.assertEqual(int(f["wrist_proj_signed_bw2_6hz_interpolated"].sum()), ok_gap)
            self.assertTrue(np.isnan(f["wrist_proj_signed_raw_deg"].to_numpy()[st:st + ok_gap]).all())
            f, st = self._gap_trial(fps, ok_gap + 1)                 # 0.1 秒を超える欠損は補間しない
            self.assertTrue(np.isnan(f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()[st:st + ok_gap + 1]).all())
            self.assertEqual(int(f["wrist_proj_signed_bw2_6hz_interpolated"].sum()), 0)

    def test_leading_gap_not_interpolated_and_edges_flagged(self):
        fr, cyc, _ = _sine_trial(f=1.5)
        fr.loc[0:2, "index_x_px"] = np.nan                         # 端の欠損（短くても補間しない）
        fr.loc[300:320, "index_x_px"] = np.nan                     # 長い欠損 → 区間が分かれる
        f, c, s = _compute(fr, cyc)
        d = f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()
        self.assertTrue(np.isnan(d[0:3]).all())
        self.assertEqual(s["qc_wrist_proj_signed_bw2_6hz_n_segments"], 2)
        e = f["wrist_proj_signed_bw2_6hz_edge"].to_numpy().astype(bool)
        for idx in (3, 12, 299, 321, len(d) - 1):                  # 各区間の端から 10 フレーム以内
            self.assertTrue(e[idx], idx)
        self.assertFalse(e[100])

    def test_short_segment_not_filtered(self):
        fr, cyc, _ = _sine_trial(f=1.5)
        fr.loc[200:219, "index_x_px"] = np.nan
        fr.loc[226:245, "index_x_px"] = np.nan                     # 220〜225 の 6 フレームだけ孤立
        f, c, s = _compute(fr, cyc)
        self.assertTrue(np.isnan(f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()[220:226]).all())
        self.assertTrue(np.isfinite(f["wrist_proj_signed_raw_deg"].to_numpy()[220:226]).all())
        self.assertEqual(s["qc_wrist_proj_signed_bw2_6hz_n_segments_too_short"], 1)

    def test_cycle_with_many_missing_is_excluded(self):
        fr, cyc, _ = _sine_trial(f=1.5)
        r = cyc.iloc[5]
        s0, e0 = int(r.start_frame), int(r.end_frame)
        fr.loc[s0:s0 + int(0.6 * (e0 - s0 + 1)), "index_x_px"] = np.nan   # 60% 欠損
        _, c, s = _compute(fr, cyc)
        for k in ("raw", "bw2_6hz"):
            self.assertEqual(int(c.loc[5, f"wrist_proj_signed_{k}_excluded"]), 1)
            self.assertTrue(np.isnan(c.loc[5, f"wrist_proj_signed_{k}_rom_deg"]))
            self.assertEqual(s[f"wrist_proj_signed_{k}_n_cycles_valid_central5"], 4)
            self.assertAlmostEqual(s[f"wrist_proj_signed_{k}_rom_deg_mean_central5"], 50.0, delta=0.5)


class TestHammerUsesUnsmoothedWrist(unittest.TestCase):

    def test_smoothed_wrist_is_not_used_and_outliers_masked(self):
        n = 120
        th = 5 + 25 * np.sin(np.linspace(0, 4 * np.pi, n))
        fr = base._frames(th, task="hammer")
        fr["wrist_x_px_sm"] = fr["wrist_x_px_sm"] + 15.0           # 平滑化済み手関節だけずらす
        fr.loc[[30, 31], "outlier_flag"] = 1
        fr.loc[60, "wrist_valid"] = 0
        f, c, s = wsr.compute_wrist_signed(fr, base._one_cycle(n, "hammer"), task="hammer",
                                           side="Left", fps=60.0)
        raw = f["wrist_proj_signed_raw_deg"].to_numpy()
        ok = np.isfinite(raw)
        np.testing.assert_allclose(raw[ok], th[ok], atol=1e-9)    # 生値の手関節から算出
        self.assertTrue(np.isnan(raw[[30, 31, 60]]).all())
        self.assertTrue(np.isfinite(f["wrist_proj_signed_bw2_6hz_deg"].to_numpy()[[30, 31, 60]]).all())
        # 照合用（既存 wrist_deg と同じ点）は平滑化済み手関節を使う
        exp = 180 - np.abs(base.sa.signed_angle_2d_deg(
            fr.wrist_x_px_sm - fr.elbow_x_px, fr.wrist_y_px_sm - fr.elbow_y_px,
            fr.index_x_px - fr.wrist_x_px_sm, fr.index_y_px - fr.wrist_y_px_sm, side="Left"))
        np.testing.assert_allclose(f["wrist_unsigned_deg_recomputed"], exp, atol=1e-9)


class TestOutliers(unittest.TestCase):

    def test_40px_jump_is_detected(self):
        fr, cyc, _ = _sine_trial(f=1.5, noise=1.0)
        # 手部ベクトルに直交する 40px の跳び（既存の 200px 基準には掛からない）。
        # ベクトル方向の跳びは角度をほとんど変えず ROM への影響も小さいため対象外。
        fr.loc[150, "index_y_px"] += 40.0
        f, c, s = _compute(fr, cyc)
        self.assertEqual(f.loc[150, "wrist_proj_signed_invalid_reason"], "spike")
        self.assertTrue(np.isfinite(f.loc[150, "wrist_proj_signed_bw2_6hz_deg"]))   # 補間で埋まる

    def test_no_false_spikes_in_fast_motion(self):
        for k in range(5):
            fr, cyc, _ = _sine_trial(f=3.0, rom=80.0, noise=2.0, seed=SEED + k)
            _, _, s = _compute(fr, cyc)
            self.assertEqual(s["qc_wrist_proj_signed_n_spike"], 0)


if __name__ == "__main__":
    unittest.main()
