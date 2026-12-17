#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tools/smoothing_comparison/run_comparison.py

手関節の符号付き投影角度における平滑化方法の比較シミュレーション（合成座標のみ）。
研究用データ・実動画は一切使用しない。乱数シードを固定しており、同じ環境なら結果は再現する。

比較する方法
  A          従来法（hammer）: 手関節のみ「≤0.1 s の欠損を補間 → 中心移動平均 0.15 s」、肘・遠位点は生値
  B          平滑化なし（wrist_signed_rom の raw と同じ：欠損・短ベクトル・孤立した跳びを除外）
  C          全ランドマークに A と同じ処理
  D_MA9      角度算出後、角度を中心移動平均 0.15 s（調査段階の方法D）
  D_bw2_6hz  角度算出後、2次 Butterworth 6 Hz 往復（採用・暫定）   ← wrist_signed_rom の実装をそのまま使用
  D_bw2_8hz  同 8 Hz（比較用）
  D_sg2_0p15s Savitzky–Golay 2次・0.15 s（比較用）

シナリオ
  gesture … 前腕は静止、手部のみ往復（byebye / comehere 型）
  hammer  … 前腕も手部と同位相で ±15° 回転（hammer 型。A の幾何学的な偏りが出る）
  動作周波数 … 健常者の平均サイクル時間（0.609〜0.760 s）から 1.32〜1.64 Hz を中心に、
               ±1SD 相当の 1.0 / 2.13 Hz と、速い場合の 3.0 Hz

実行方法（リポジトリのルートで）:
  .venv/bin/python tools/smoothing_comparison/run_comparison.py            # 既定 20 反復
  .venv/bin/python tools/smoothing_comparison/run_comparison.py --reps 5 --out <出力先>

出力（--out、既定は tools/smoothing_comparison/results/）
  conditions.json   … 実行条件（シード、スケール、パラメータ、ライブラリのバージョン）
  results_long.csv  … 全条件 × 全方法の bias / SD / RMSE / ピーク時刻のずれ / 有効率
  results.md        … 主要な表（Markdown）
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from apraxia_analysis import wrist_signed_rom as wsr  # noqa: E402
from apraxia_analysis.core.signed_angle import segment_stats_deg, signed_angle_2d_deg, unwrap_deg_nan, wrap_deg  # noqa: E402,E501
from apraxia_analysis.tasks.hammer import _interpolate_small_gaps, _rolling_mean  # noqa: E402

SEED_BASE = 20261217
FPS = 60.0
# 撮影距離 2 m・1080p（横長）での概算スケール ≈ 740 px/m を仮定
SCALE = {"forearm_px": 185.0, "wrist_to_index_tip_px": 133.0, "wrist_to_index_mcp_px": 67.0}
LEGACY_SMOOTH_S, LEGACY_GAP_S = 0.15, 0.10
METHODS = ["A", "B", "C", "D_MA9", "D_bw2_6hz", "D_bw2_8hz", "D_sg2_0p15s"]
CYCLE_TIMES_S = {"hammer_pantomime": 0.760, "hammer_demonstration": 0.738, "hammer_tool_use": 0.732,
                 "byebye": 0.656, "comehere": 0.609}
FREQS = [1.0, 1.32, 1.64, 2.13, 3.0]


# ─────────────────────────────────────────────────────────────
#  合成試行
# ─────────────────────────────────────────────────────────────

def make_trial(*, scenario: str, f: float, rom: float, center: float = 5.0, n_cycles: int = 10,
               Lh: float = SCALE["wrist_to_index_tip_px"], noise: float = 0.0, miss: str = "none",
               spikes: float = 0.0, seed: int = 0, waveform: str = "sin"):
    rng = np.random.default_rng(seed)
    n = int(round(n_cycles / f * FPS))
    t = np.arange(n) / FPS
    ph = 2 * np.pi * f * t - np.pi / 2                        # 谷から開始
    s = np.sin(ph) if waveform == "sin" else (2 / np.pi) * np.arcsin(np.sin(ph))
    theta = center + rom / 2 * s
    phi = np.radians(180 + (15 * s if scenario == "hammer" else 0.0))
    E = np.repeat([[1100.0, 600.0]], n, 0)
    W = E + SCALE["forearm_px"] * np.c_[np.cos(phi), np.sin(phi)]
    H = phi + np.radians(theta)
    D = W + Lh * np.c_[np.cos(H), np.sin(H)]
    pts = {}
    for k, P in (("E", E), ("W", W), ("D", D)):
        P = P + rng.normal(0, noise, size=P.shape) if noise > 0 else P.copy()
        P[:, 1] = 1080.0 - P[:, 1]                             # 画像座標（y 下向き）
        pts[k] = P
    if spikes > 0:                                            # 遠位点の単発の跳び 40px（既存の 200px 基準に掛からない）
        idx = rng.choice(np.arange(2, n - 2), size=max(1, int(spikes * n)), replace=False)
        ang = rng.uniform(0, 2 * np.pi, len(idx))
        pts["D"][idx] += 40.0 * np.c_[np.cos(ang), np.sin(ang)]
    mask = np.zeros(n, dtype=bool)
    if miss == "random10":
        mask = rng.random(n) < 0.10
    elif miss == "bursts":                                    # 4 フレーム × 6、12 フレーム × 2
        for L in [4] * 6 + [12] * 2:
            st = rng.integers(0, n - L)
            mask[st:st + L] = True
    for k in pts:
        pts[k][mask] = np.nan
    L = FPS / f
    bounds = [(int(round(i * L)), int(round((i + 1) * L)) - 1) for i in range(n_cycles)]
    return theta, pts, bounds


# ─────────────────────────────────────────────────────────────
#  各方法の角度
# ─────────────────────────────────────────────────────────────

def _legacy_smooth(a: np.ndarray) -> np.ndarray:
    filled, _ = _interpolate_small_gaps(pd.Series(a), max_gap=int(round(LEGACY_GAP_S * FPS)))
    return _rolling_mean(filled.to_numpy(dtype=float), win=int(round(LEGACY_SMOOTH_S * FPS)))


def _theta(E, W, D):
    return signed_angle_2d_deg(W[:, 0] - E[:, 0], W[:, 1] - E[:, 1], D[:, 0] - W[:, 0], D[:, 1] - W[:, 1])


def _impl_series(pts, keys) -> Dict[str, np.ndarray]:
    """wrist_signed_rom の実装（byebye と同じ列構成）で raw と各フィルタの角度列を得る。"""
    E, W, D = pts["E"], pts["W"], pts["D"]
    fr = pd.DataFrame({"frame_idx": np.arange(len(E)), "elbow_x_px": E[:, 0], "elbow_y_px": E[:, 1],
                       "wrist_x_px": W[:, 0], "wrist_y_px": W[:, 1],
                       "index_x_px": D[:, 0], "index_y_px": D[:, 1],
                       "hand_wrist_x_px": W[:, 0], "hand_wrist_y_px": W[:, 1],
                       "index_mcp_x_px": D[:, 0], "index_mcp_y_px": D[:, 1]})
    params = wsr.Params(primary_filter=keys[0], compare_filters=tuple(keys[1:]))
    f_out, _, _ = wsr.compute_wrist_signed(fr, pd.DataFrame(), task="byebye", side="Left", fps=FPS,
                                           params=params)
    out = {"B": f_out[f"{wsr.P_LEGACY}_raw_deg"].to_numpy()}
    for k in keys:
        out[f"D_{k}"] = f_out[f"{wsr.P_LEGACY}_{k}_deg"].to_numpy()
    return out


def all_angles(pts) -> Dict[str, np.ndarray]:
    E, W, D = pts["E"], pts["W"], pts["D"]
    sm = lambda P: np.c_[_legacy_smooth(P[:, 0]), _legacy_smooth(P[:, 1])]  # noqa: E731
    out = {"A": _theta(E, sm(W), D), "C": _theta(sm(E), sm(W), sm(D)),
           "D_MA9": wrap_deg(_legacy_smooth(unwrap_deg_nan(_theta(E, W, D))))}
    out.update(_impl_series(pts, ["bw2_6hz", "bw2_8hz", "sg2_0p15s"]))
    return out


# ─────────────────────────────────────────────────────────────
#  評価
# ─────────────────────────────────────────────────────────────

def evaluate(trial, min_valid: float = 0.5):
    true, pts, bounds = trial
    res = {}
    for m, est in all_angles(pts).items():
        errs, lags = [], []
        for s, e in bounds[1:-1]:                              # 端のサイクルは除外
            seg = est[s:e + 1]
            if np.isfinite(seg).mean() < min_valid:
                continue
            errs.append(segment_stats_deg(seg)[0] - (np.max(true[s:e + 1]) - np.min(true[s:e + 1])))
            if np.isfinite(seg).all():
                lags.append(int(np.argmax(seg)) - int(np.argmax(true[s:e + 1])))
        res[m] = (errs, lags, float(np.isfinite(est).mean()))
    return res


def run_condition(reps: int, cond_id: int, **kw) -> List[Dict]:
    acc = {m: ([], [], []) for m in METHODS}
    for r in range(reps):
        seed = SEED_BASE + 1000 * cond_id + r
        for m, (e, l, v) in evaluate(make_trial(seed=seed, **kw)).items():
            acc[m][0].extend(e)
            acc[m][1].extend(l)
            acc[m][2].append(v)
    rows = []
    for m in METHODS:
        e, l, v = (np.asarray(x, dtype=float) for x in acc[m])
        rows.append({**kw, "method": m, "n_cycles": len(e),
                     "bias_deg": e.mean() if len(e) else np.nan,
                     "sd_deg": e.std(ddof=1) if len(e) > 1 else np.nan,
                     "rmse_deg": math.sqrt(np.mean(e ** 2)) if len(e) else np.nan,
                     "peak_lag_frames": l.mean() if len(l) else np.nan,
                     "valid_ratio": v.mean()})
    return rows


def conditions():
    """(セクション名, 条件 dict) の一覧。"""
    out = []
    for sc in ("gesture", "hammer"):
        for f in FREQS:
            for rom in (30.0, 50.0, 80.0):
                out.append(("1_clean", dict(scenario=sc, f=f, rom=rom)))
    for f in (1.0, 2.13):
        out.append(("2_triangle", dict(scenario="gesture", f=f, rom=50.0, noise=2.0, waveform="tri")))
    for sc in ("gesture", "hammer"):
        for f in (1.32, 1.64, 2.13):
            for Lh, lab in ((SCALE["wrist_to_index_tip_px"], "tip"), (SCALE["wrist_to_index_mcp_px"], "mcp")):
                for sd in (2.0, 4.0):
                    out.append(("3_noise", dict(scenario=sc, f=f, rom=50.0, Lh=Lh, noise=sd)))
    for miss, sp in (("random10", 0.0), ("bursts", 0.0), ("none", 0.01)):
        out.append(("4_missing_spikes", dict(scenario="gesture", f=1.5, rom=50.0, noise=2.0,
                                             miss=miss, spikes=sp)))
    return out


def _md(df: pd.DataFrame) -> str:
    """Markdown 表（追加パッケージ不要）。"""
    fmt = lambda v: f"{v:g}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines)


def _table(df: pd.DataFrame, index: List[str]) -> str:
    cell = df.assign(v=df.apply(lambda r: f"{r.bias_deg:+.1f} / {r.rmse_deg:.1f}", axis=1))
    piv = cell.pivot_table(index=index, columns="method", values="v", aggfunc="first")[METHODS]
    return _md(piv.reset_index())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "results"))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, (sec, kw) in enumerate(conditions()):
        reps = 1 if sec == "1_clean" else a.reps
        for r in run_condition(reps, i, **kw):
            rows.append({"section": sec, "condition_id": i, "reps": reps, **r})
    df = pd.DataFrame(rows)
    df.to_csv(out / "results_long.csv", index=False, float_format="%.4f")

    import scipy
    cond = {
        "seed_base": SEED_BASE, "seed_rule": "SEED_BASE + 1000*condition_id + rep",
        "reps": a.reps, "fps": FPS, "scale_assumption": SCALE,
        "scale_note": "撮影距離2m・1080p 横長での概算（約740 px/m）",
        "legacy_smoothing": {"moving_average_s": LEGACY_SMOOTH_S, "interp_max_gap_s": LEGACY_GAP_S},
        "impl_params": {k: v for k, v in wsr.Params().__dict__.items()},
        "healthy_mean_cycle_time_s": CYCLE_TIMES_S, "frequencies_hz": FREQS,
        "waveforms": ["sin", "tri"], "center_deg": 5.0, "n_cycles": 10,
        "evaluation": "端の2サイクルを除く8サイクル。ROM=max−min（符号付き・±180°対応）、有効率<0.5 のサイクルは除外",
        "noise_model": "各ランドマーク x,y に独立な正規ノイズ（フレーム間相関なし）",
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "pandas": pd.__version__, "scipy": scipy.__version__},
    }
    (out / "conditions.json").write_text(json.dumps(cond, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# 平滑化方法の比較（合成座標）", "",
          "各セルは ROM 誤差の **bias / RMSE（度）**（推定 − 真値）。条件は conditions.json を参照。", ""]
    s1 = df[df.section == "1_clean"]
    md += ["## 1. ノイズなし（振幅・周波数の影響）", "", _table(s1, ["scenario", "f", "rom"]), ""]
    md += ["## 2. 三角波（鋭い折り返し、σ=2px）", "", _table(df[df.section == "2_triangle"], ["f"]), ""]
    s3 = df[df.section == "3_noise"].assign(hand=lambda d: np.where(d.Lh > 100, "tip", "mcp"))
    md += ["## 3. ノイズ（ROM 50°）", "", _table(s3, ["scenario", "f", "hand", "noise"]), ""]
    s4 = df[df.section == "4_missing_spikes"].assign(cond=lambda d: d.miss + "/spikes=" + d.spikes.astype(str))
    md += ["## 4. 欠損・跳び（f=1.5Hz、σ=2px）", "", _table(s4, ["cond"]), "",
           "有効フレーム率:", "",
           _md(s4.pivot_table(index="cond", columns="method", values="valid_ratio")[METHODS]
               .round(3).reset_index()), ""]
    lag = df[df.section == "1_clean"].groupby("method")["peak_lag_frames"].agg(["mean", "min", "max"])
    md += ["## 5. ピーク時刻のずれ（フレーム、ノイズなし）", "",
           _md(lag.loc[METHODS].round(2).reset_index()), ""]
    (out / "results.md").write_text("\n".join(md), encoding="utf-8")
    print(f"保存しました: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
