#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_wrist_signed_rom.py

手関節の2次元符号付き投影角度（atan2）と ROM（最大 − 最小）の検証。
合成座標のみを使用し、実動画・研究参加者データは一切使用しない。

実行方法:
    .venv/bin/python -m unittest tests.test_wrist_signed_rom -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from apraxia_analysis import main as main_mod
from apraxia_analysis import version_info as vi
from apraxia_analysis import wrist_signed_rom as wsr
from apraxia_analysis.core import signed_angle as sa
from apraxia_analysis.core.math_utils import angle_deg as core_angle_deg
from apraxia_analysis.tasks import byebye, comehere, hammer
from apraxia_analysis.tasks.hammer import angle_deg as hammer_angle_deg

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _synthetic_landmarks as syn  # noqa: E402

FPS = 60.0
IMG_H = 1080.0


def _points(theta_deg, *, forearm_dir_deg=180.0, Lf=250.0, Lh=150.0, mirror=False):
    """既知の投影角 θ（side=Left、画面上で反時計回りが正）から画像座標の肘・手関節・遠位点を作る。"""
    th = np.asarray(theta_deg, dtype=float)
    phi = math.radians(forearm_dir_deg)
    E = np.array([900.0, 500.0])
    W = E + Lf * np.array([math.cos(phi), math.sin(phi)])
    H = phi + np.radians(th)
    D = W[None, :] + Lh * np.c_[np.cos(H), np.sin(H)]
    n = len(th)
    pts = {"E": np.repeat(E[None], n, 0), "W": np.repeat(W[None], n, 0), "D": D}
    out = {}
    for k, P in pts.items():
        x, y = P[:, 0], IMG_H - P[:, 1]             # y 下向きの画像座標へ
        if mirror:
            x = 1920.0 - x                           # 左右反転
        out[k] = (x, y)
    return out


def _frames(theta_deg, task="byebye", **kw) -> pd.DataFrame:
    p = _points(theta_deg, **kw)
    n = len(np.asarray(theta_deg))
    df = pd.DataFrame({"frame_idx": np.arange(n), "time_s": np.arange(n) / FPS,
                       "elbow_x_px": p["E"][0], "elbow_y_px": p["E"][1],
                       "index_x_px": p["D"][0], "index_y_px": p["D"][1]})
    wx, wy = p["W"]
    if task == "hammer":
        df["wrist_x_px_sm"], df["wrist_y_px_sm"] = wx, wy     # 既存 wrist_deg 用（照合 QC）
        df["wrist_x_px_raw"], df["wrist_y_px_raw"] = wx, wy   # 符号付き角度用（非平滑化）
        df["wrist_valid"], df["outlier_flag"] = 1, 0
    else:
        df["wrist_x_px"], df["wrist_y_px"] = wx, wy
        df["hand_wrist_x_px"], df["hand_wrist_y_px"] = wx, wy
        mcp = _points(theta_deg, Lh=60.0, **kw)["D"]
        df["index_mcp_x_px"], df["index_mcp_y_px"] = mcp
    return df


def _one_cycle(n, task="byebye"):
    if task == "hammer":
        return pd.DataFrame({"cycle_id": [0], "start_i": [0], "end_i": [n - 1],
                             "start_frame": [0], "end_frame": [n - 1]})
    return pd.DataFrame({"cycle_id": [1], "start_frame": [0], "end_frame": [n - 1]})


def _sweep(a, b, n=61):
    """a → b → a の1サイクル（往復）。"""
    half = np.linspace(a, b, n // 2 + 1)
    return np.r_[half, half[-2::-1]]


def _rom(theta, task="byebye", side="Left", **kw):
    fr = _frames(theta, task=task, **kw)
    _, c, s = wsr.compute_wrist_signed(fr, _one_cycle(len(fr), task), task=task, side=side, fps=FPS)
    return c.iloc[0], s


# ─────────────────────────────────────────────────────────────

class TestSignedAngleCore(unittest.TestCase):

    def test_recovers_known_angle_and_sign(self):
        th = np.array([-170, -90, -30, 0, 10, 45, 90, 170], dtype=float)
        p = _points(th)
        ux, uy = p["W"][0] - p["E"][0], p["W"][1] - p["E"][1]
        vx, vy = p["D"][0] - p["W"][0], p["D"][1] - p["W"][1]
        np.testing.assert_allclose(sa.signed_angle_2d_deg(ux, uy, vx, vy, side="Left"), th, atol=1e-9)
        # 右側は鏡像で符号が反転する定義
        np.testing.assert_allclose(sa.signed_angle_2d_deg(ux, uy, vx, vy, side="Right"), -th, atol=1e-9)

    def test_image_y_axis_is_down(self):
        # 前腕 右向き、遠位部が画面上方へ（画像の y は小さくなる）→ 反時計回り → 正
        self.assertAlmostEqual(float(sa.signed_angle_2d_deg(1, 0, 1, -1, side="Left")), 45.0)
        self.assertAlmostEqual(float(sa.signed_angle_2d_deg(1, 0, 1, 1, side="Left")), -45.0)

    def test_relation_to_existing_unsigned_angle(self):
        """既存の 0〜180° 角度との恒等式: angle_deg(E,W,D) = 180 − |θ|（core版・hammer版とも）。"""
        rng = np.random.default_rng(1)
        for _ in range(200):
            E, W, D = rng.uniform(0, 1000, size=(3, 2))
            th = float(sa.signed_angle_2d_deg(*(W - E), *(D - W)))
            self.assertAlmostEqual(core_angle_deg(*E, *W, *D), 180 - abs(th), places=9)
            self.assertAlmostEqual(hammer_angle_deg(tuple(E), tuple(W), tuple(D)), 180 - abs(th),
                                   places=9)

    def test_missing_and_zero_length(self):
        r = sa.signed_angle_2d_deg([np.nan, 1, 0], [0, 0, 0], [1, 0, 1], [0, 0, 0])
        self.assertTrue(np.isnan(r).all())

    def test_wrap(self):
        np.testing.assert_allclose(sa.wrap_deg([180, -180, 190, -190, 360, 0]),
                                   [-180, -180, -170, 170, 0, 0])

    def test_side_validation(self):
        with self.assertRaises(ValueError):
            sa.signed_angle_2d_deg(1, 0, 1, 0, side="left")


class TestROMExamples(unittest.TestCase):
    """指定された算出例（1サイクル内で a → b → a と往復）。"""

    CASES = [((0, 30), 30), ((-30, 20), 50), ((-30, 30), 60), ((20, 50), 30), ((-50, -20), 30)]

    def test_examples_all_tasks(self):
        for task in ("hammer", "byebye", "comehere"):
            for (a, b), rom in self.CASES:
                with self.subTest(task=task, a=a, b=b):
                    c, _ = _rom(_sweep(a, b), task=task)
                    self.assertAlmostEqual(c["wrist_proj_signed_raw_rom_deg"], rom, places=6)
                    self.assertAlmostEqual(c["wrist_proj_signed_raw_max_deg"], max(a, b), places=6)
                    self.assertAlmostEqual(c["wrist_proj_signed_raw_min_deg"], min(a, b), places=6)
                    self.assertEqual(c["wrist_proj_signed_raw_crosses_zero"], int(min(a, b) < 0 < max(a, b)))

    def test_unsigned_comparison(self):
        """符号導入前（180 − |θ|）では中間位をまたぐと小さい側が失われる。"""
        expected_unsigned = {(0, 30): 30, (-30, 20): 30, (-30, 30): 30, (20, 50): 30, (-50, -20): 30}
        for (a, b), _ in self.CASES:
            c, _ = _rom(_sweep(a, b))
            self.assertAlmostEqual(c["wrist_unsigned_rom_deg_same_frames"],
                                   expected_unsigned[(a, b)], places=6)

    def test_hand_mcp_method(self):
        c, _ = _rom(_sweep(-30, 20), task="comehere")
        self.assertAlmostEqual(c["wrist_proj_signed_hand_raw_rom_deg"], 50.0, places=6)

    def test_forearm_direction_does_not_matter(self):
        for d in (0, 45, 90, 180, 270):
            c, _ = _rom(_sweep(-30, 20), forearm_dir_deg=d)
            self.assertAlmostEqual(c["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)


class TestMirror(unittest.TestCase):

    def test_mirror_keeps_rom_and_side_flip_keeps_sign(self):
        th = _sweep(-30, 20)
        base, _ = _rom(th, side="Left")
        mir_same, _ = _rom(th, side="Left", mirror=True)
        mir_flip, _ = _rom(th, side="Right", mirror=True)
        self.assertAlmostEqual(mir_same["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)
        self.assertAlmostEqual(mir_flip["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)
        # 左右反転 + side 反転で最大・最小（符号）も一致
        for k in ("max_deg", "min_deg", "mean_deg"):
            self.assertAlmostEqual(mir_flip[f"wrist_proj_signed_raw_{k}"], base[f"wrist_proj_signed_raw_{k}"],
                                   places=6)
        # 左右反転のみでは符号が入れ替わる
        self.assertAlmostEqual(mir_same["wrist_proj_signed_raw_max_deg"], 30.0, places=6)
        self.assertAlmostEqual(mir_same["wrist_proj_signed_raw_min_deg"], -20.0, places=6)


class TestRobustness(unittest.TestCase):

    def test_missing_frames(self):
        th = _sweep(-30, 20)
        fr = _frames(th)
        fr.loc[5:12, "index_x_px"] = np.nan             # 欠損区間（最小値付近ではない）
        _, c, s = wsr.compute_wrist_signed(fr, _one_cycle(len(fr)), task="byebye", side="Left", fps=FPS)
        self.assertAlmostEqual(c.iloc[0]["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)
        self.assertEqual(int(c.iloc[0]["wrist_proj_signed_raw_n_valid"]), len(th) - 8)
        self.assertEqual(s["qc_wrist_proj_signed_n_missing"], 8)

    def test_all_missing_gives_nan(self):
        fr = _frames(_sweep(-30, 20))
        fr["index_x_px"] = np.nan
        _, c, s = wsr.compute_wrist_signed(fr, _one_cycle(len(fr)), task="byebye", side="Left", fps=FPS)
        self.assertTrue(np.isnan(c.iloc[0]["wrist_proj_signed_raw_rom_deg"]))
        self.assertEqual(int(c.iloc[0]["wrist_proj_signed_raw_n_valid"]), 0)

    def test_spike_is_excluded(self):
        th = _sweep(-30, 20)
        th[10] = 160.0                                   # 1フレームだけの追跡エラー
        fr = _frames(th)
        f, c, s = wsr.compute_wrist_signed(fr, _one_cycle(len(fr)), task="byebye", side="Left", fps=FPS)
        self.assertEqual(f.loc[10, "wrist_proj_signed_invalid_reason"], "spike")
        self.assertEqual(s["qc_wrist_proj_signed_n_spike"], 1)
        self.assertAlmostEqual(c.iloc[0]["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)

    def test_short_vector_is_excluded(self):
        th = _sweep(-30, 20)
        fr = _frames(th)
        fr.loc[7, "index_x_px"] = fr.loc[7, "wrist_x_px"] + 1.0     # 遠位ベクトル長 ≈ 1px
        fr.loc[7, "index_y_px"] = fr.loc[7, "wrist_y_px"]
        f, c, s = wsr.compute_wrist_signed(fr, _one_cycle(len(fr)), task="byebye", side="Left", fps=FPS)
        self.assertEqual(f.loc[7, "wrist_proj_signed_invalid_reason"], "short_vector")
        self.assertAlmostEqual(c.iloc[0]["wrist_proj_signed_raw_rom_deg"], 50.0, places=6)

    def test_pm180_discontinuity(self):
        """±180° をまたぐ連続な動き（170°→−170°）を 340° ではなく 20° と評価する。"""
        th = sa.wrap_deg(_sweep(170, 190))
        self.assertTrue((th < 0).any() and (th > 0).any())
        c, s = _rom(th)
        self.assertAlmostEqual(c["wrist_proj_signed_raw_rom_deg"], 20.0, places=6)
        self.assertEqual(c["wrist_proj_signed_raw_crossed_pm180"], 1)
        self.assertAlmostEqual(c["wrist_proj_signed_bw2_6hz_rom_deg"], 20.0, delta=1.0)
        self.assertEqual(c["wrist_proj_signed_bw2_6hz_crossed_pm180"], 1)
        self.assertEqual(s["qc_wrist_proj_signed_n_spike"], 0)
        self.assertGreater(s["qc_wrist_proj_signed_n_abs_gt150"], 0)

    def test_smoothing(self):
        const = np.full(30, 12.0)
        np.testing.assert_allclose(sa.smooth_angle_deg(const, 5), const)
        x = np.r_[np.full(5, 10.0), np.nan, np.full(5, 10.0)]
        y = sa.smooth_angle_deg(x, 3)
        self.assertTrue(np.isnan(y[5]))
        np.testing.assert_allclose(y[np.isfinite(y)], 10.0)


class TestCentral5(unittest.TestCase):

    def test_central5_matches_definition(self):
        roms = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
        th = np.concatenate([_sweep(0, r) for r in roms])
        fr = _frames(th)
        n = len(_sweep(0, 10))
        cyc = pd.DataFrame({"cycle_id": range(10), "start_frame": [i * n for i in range(10)],
                            "end_frame": [i * n + n - 1 for i in range(10)]})
        cyc = cyc.sample(frac=1.0, random_state=0)       # 並び順に依存しないこと
        _, c, s = wsr.compute_wrist_signed(fr, cyc, task="byebye", side="Left", fps=FPS)
        self.assertEqual(s["central5_available"], 1)
        self.assertAlmostEqual(s["wrist_proj_signed_raw_rom_deg_mean_central5"], np.mean([40, 50, 60, 70, 80]),
                               places=6)
        self.assertAlmostEqual(s["wrist_proj_signed_raw_rom_deg_sd_central5"],
                               np.std([40, 50, 60, 70, 80], ddof=1), places=6)
        self.assertAlmostEqual(s["wrist_proj_signed_raw_rom_deg_mean_all"], np.mean(roms), places=6)

    def test_no_cycles(self):
        fr = _frames(_sweep(0, 30))
        _, c, s = wsr.compute_wrist_signed(fr, pd.DataFrame(), task="byebye", side="Left", fps=FPS)
        self.assertEqual(s["n_cycles_detected"], 0)
        self.assertEqual(s["central5_available"], 0)
        self.assertTrue(np.isnan(s["wrist_proj_signed_raw_rom_deg_mean_central5"]))


class TestTrialFolderAndCLI(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.src = self.tmp / "results" / "SYN01" / "byebye" / "set1_trial1"
        self.src.mkdir(parents=True)
        th = _sweep(-30, 20)
        fr = _frames(th)
        fr["wrist_deg"] = [core_angle_deg(*r) for r in fr[["elbow_x_px", "elbow_y_px", "wrist_x_px",
                                                           "wrist_y_px", "index_x_px", "index_y_px"]].to_numpy()]
        fr.to_csv(self.src / "frames.csv", index=False)
        cyc = _one_cycle(len(fr))
        cyc["wrist_deg_range"] = fr["wrist_deg"].max() - fr["wrist_deg"].min()
        cyc.to_csv(self.src / "cycles.csv", index=False)
        pd.DataFrame([{"task": "byebye", "side": "Left", "fps_used": FPS,
                       "wrist_deg_range_mean_central5": np.nan}]).to_csv(self.src / "summary.csv", index=False)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _hashes(self):
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in self.src.iterdir()}

    def test_existing_results_are_read_only(self):
        before = self._hashes()
        out = self.tmp / "derived"
        r = wsr.run_for_trial(self.src, out)
        self.assertEqual(self._hashes(), before)                     # 入力は一切変更しない
        self.assertEqual(sorted(p.name for p in out.iterdir()), sorted(wsr.OUTPUT_FILES))
        s = pd.read_csv(out / wsr.SUMMARY_OUT).iloc[0]
        self.assertEqual(s["wrist_signed_method_version"], vi.WRIST_SIGNED_ANGLE_METHOD_VERSION)
        self.assertLess(s["qc_legacy_frame_max_abs_diff_deg"], 1e-9)
        self.assertLess(s["qc_legacy_cycle_max_abs_diff_deg"], 1e-9)
        self.assertEqual(s["source_frames_sha256"], before["frames.csv"])
        self.assertAlmostEqual(r["summary"]["wrist_proj_signed_raw_rom_deg_mean_all"], 50.0, places=6)

    def test_refuses_in_place_and_overwrite(self):
        with self.assertRaises(ValueError):
            wsr.run_for_trial(self.src, self.src)
        out = self.tmp / "derived"
        wsr.run_for_trial(self.src, out)
        with self.assertRaises(FileExistsError):
            wsr.run_for_trial(self.src, out)
        wsr.run_for_trial(self.src, out, overwrite=True)

    def test_cli_batch(self):
        before = self._hashes()
        out_root = self.tmp / "derived_root"
        with contextlib.redirect_stdout(io.StringIO()):
            rc = wsr.main(["--in_root", str(self.tmp / "results"), "--out_root", str(out_root)])
        self.assertEqual(rc, 0)
        self.assertTrue((out_root / "SYN01" / "byebye" / "set1_trial1" / wsr.SUMMARY_OUT).exists())
        self.assertEqual(self._hashes(), before)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            wsr.main(["--in_root", str(self.tmp / "results"),
                      "--out_root", str(self.tmp / "results" / "inside")])


class TestRealTaskPipeline(unittest.TestCase):
    """MediaPipe の抽出関数だけを合成ランドマークに置き換え、実際のタスク処理
    （サイクル検出・既存の wrist_deg / wrist_deg_range 算出）と main.py を通して検証する。
    合成データの真の投影角は 5 ± 25°（−20°〜30°、ROM 50°）。"""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.results = {}
        for task in ("hammer", "byebye", "comehere"):
            out = cls.tmp / task
            argv = ["main", "--task", task, "--video", "synthetic.mp4", "--pose_model", "p.task",
                    "--hand_model", "h.task", "--out_dir", str(out), "--participant_id", "SYN",
                    "--set_id", "1", "--trial_id", "1", "--cue_frame", "0", "--side", "Left"]
            if task == "hammer":
                argv += ["--condition", "pantomime"]
                patch = mock.patch.object(hammer, "extract_pose_px_from_video",
                                          lambda **k: (syn.hammer_raw()[0], syn.FPS, "synthetic.mp4"))
            else:
                mod = byebye if task == "byebye" else comehere
                patch = mock.patch.object(mod, "extract_pose_hand_px_from_video",
                                          lambda t=task, **k: (syn.gesture_raw(t)[0], 1920, 1080,
                                                               syn.FPS, syn.FPS))
            buf = io.StringIO()
            with patch, mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(buf):
                main_mod.main()
            cls.results[task] = (out, buf.getvalue())

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_outputs_and_consistency_with_existing(self):
        for task, (out, log) in self.results.items():
            with self.subTest(task=task):
                self.assertNotIn(vi.WARNING_PREFIX, log)
                s = pd.read_csv(out / wsr.SUMMARY_OUT).iloc[0]
                self.assertGreaterEqual(s["n_cycles_detected"], 8)
                self.assertEqual(s["central5_available"], 1)
                # 既存 wrist_deg / wrist_deg_range / summary と同じランドマーク・同じ範囲であること
                self.assertLess(s["qc_legacy_frame_max_abs_diff_deg"], 1e-9)
                self.assertEqual(s["qc_legacy_frame_nan_mismatch"], 0)
                self.assertLess(s["qc_legacy_cycle_max_abs_diff_deg"], 1e-9)
                self.assertLess(s["qc_central5_existing_abs_diff_deg"], 1e-9)
                existing = pd.read_csv(out / "summary.csv").iloc[0]["wrist_deg_range_mean_central5"]
                self.assertAlmostEqual(s["wrist_deg_range_existing_mean_central5"], existing, places=9)
                # 符号付きは中間位をまたぐ 50° を捉え、非符号は過小評価する
                self.assertLess(s["wrist_unsigned_rom_deg_same_frames_mean_central5"], 35.0)
                self.assertGreater(s["wrist_proj_signed_raw_rom_deg_mean_central5"], 45.0)
                info = json.loads((out / vi.ANALYSIS_INFO_FILENAME).read_text(encoding="utf-8"))
                self.assertEqual(info["wrist_signed_angle_status"], "completed")
                self.assertEqual(info["wrist_signed_angle_method_version"],
                                 vi.WRIST_SIGNED_ANGLE_METHOD_VERSION)
                self.assertIsNotNone(info["outputs"][wsr.SUMMARY_OUT]["sha256"])

    def test_all_tasks_close_to_truth(self):
        """非平滑化座標 → 角度 → 角度を平滑化（hammer も平滑化済み手関節を使わない）。"""
        for task in ("hammer", "byebye", "comehere"):
            s = pd.read_csv(self.results[task][0] / wsr.SUMMARY_OUT).iloc[0]
            for k in ("raw", "bw2_6hz"):
                with self.subTest(task=task, filter=k):
                    self.assertAlmostEqual(s[f"wrist_proj_signed_{k}_rom_deg_mean_central5"], 50.0,
                                           delta=1.5)
                    if task != "hammer":
                        self.assertAlmostEqual(s[f"wrist_proj_signed_hand_{k}_rom_deg_mean_central5"],
                                               50.0, delta=1.5)

    def test_filter_settings_in_analysis_info(self):
        for task, (out, _) in self.results.items():
            info = json.loads((out / vi.ANALYSIS_INFO_FILENAME).read_text(encoding="utf-8"))
            st = info["wrist_signed_angle_settings"]
            with self.subTest(task=task):
                self.assertEqual(st["primary_filter"], "bw2_6hz")
                self.assertEqual(st["primary_filter_kind"], "butterworth")
                self.assertEqual(st["primary_filter_order"], 2)
                self.assertEqual(st["primary_filter_cutoff_hz"], 6.0)
                self.assertTrue(st["primary_filter_zero_phase"])
                self.assertEqual(st["fps"], syn.FPS)
                self.assertEqual(st["interp_max_gap_s"], 0.1)
                self.assertEqual(st["interp_max_gap_frames"], 6)
                self.assertEqual(st["smoothing_approach"], "angle_then_filter (method D)")

    def test_existing_csv_columns_unchanged(self):
        """新しい列は既存CSVに追加されない。"""
        for task, (out, _) in self.results.items():
            for name in ("frames.csv", "cycles.csv", "summary.csv"):
                cols = pd.read_csv(out / name, nrows=0).columns
                self.assertFalse([c for c in cols if "signed" in c], f"{task}/{name}")


if __name__ == "__main__":
    unittest.main()
