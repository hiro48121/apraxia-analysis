#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/_synthetic_landmarks.py

合成ランドマーク（実在の人物データではない）。手関節の投影角 θ は既知（side=Left の定義で、画面上の反時計回りを正とした値）。

実在の人物・研究参加者のデータは一切含まない。MediaPipe の抽出関数を置き換えて、
実際のタスク処理コード（サイクル検出・既存の wrist_deg 算出）を通すために使う。
"""
import numpy as np, pandas as pd
FPS = 60.0
def _traj(task, n_cycles=10, f=1.2, rest_s=3.5, theta_c=5.0, theta_a=25.0, seed=0):
    rng = np.random.default_rng(seed)
    n = int((rest_s + n_cycles / f + 1.0) * FPS)
    t = np.arange(n) / FPS
    act = (t >= rest_s) & (t < rest_s + n_cycles / f)
    ph = 2 * np.pi * f * (t - rest_s)
    s = np.where(act, np.sin(ph), 0.0)
    E = np.array([900.0, 500.0])                    # y 上向き座標系（後で画像座標へ変換）
    if task == "hammer":                            # 前腕を肘まわりに上下回転、手関節角も振動
        phi = np.radians(180 + 20 * s)               # 前腕は左（前方）向き
        Lf, Lh = 260.0, 150.0
    elif task == "byebye":                           # 前腕は上向き、手部を左右に振る
        phi = np.radians(90 + 3 * s); Lf, Lh = 260.0, 220.0
    else:                                            # comehere: 前腕は左向き、手部を上下
        phi = np.radians(180 + 3 * s); Lf, Lh = 260.0, 220.0
    theta = theta_c + theta_a * s                    # 既知の投影角（Left: 反時計回り正）
    W = E[None, :] + Lf * np.c_[np.cos(phi), np.sin(phi)]
    H = phi + np.radians(theta)
    D = W + Lh * np.c_[np.cos(H), np.sin(H)]
    noise = lambda: rng.normal(0, 0.3, size=(n, 2))
    to_img = lambda P: np.c_[P[:, 0], 1080.0 - P[:, 1]]       # y 下向きの画像座標へ
    pts = {"E": to_img(np.repeat(E[None], n, 0) + noise()), "W": to_img(W + noise()),
           "D": to_img(D + noise()), "S": to_img(np.repeat([[900.0, 800.0]], n, 0) + noise()),
           "Hp": to_img(np.repeat([[900.0, 300.0]], n, 0) + noise()),
           "MCP": to_img(W + 0.45 * Lh * np.c_[np.cos(H), np.sin(H)] + noise()),
           "PIP": to_img(W + 0.7 * Lh * np.c_[np.cos(H), np.sin(H)] + noise()),
           "HW": to_img(W + noise())}
    return n, pts, theta
def hammer_raw(**kw):
    n, p, th = _traj("hammer", **kw)
    df = pd.DataFrame({"frame_idx": np.arange(n), "wrist_x_px_raw": p["W"][:, 0], "wrist_y_px_raw": p["W"][:, 1],
        "wrist_valid": 1, "hip_x_px": p["Hp"][:, 0], "hip_y_px": p["Hp"][:, 1],
        "shoulder_x_px": p["S"][:, 0], "shoulder_y_px": p["S"][:, 1], "elbow_x_px": p["E"][:, 0],
        "elbow_y_px": p["E"][:, 1], "index_x_px": p["D"][:, 0], "index_y_px": p["D"][:, 1]})
    return df, th
def gesture_raw(task, **kw):
    n, p, th = _traj(task, **kw)
    df = pd.DataFrame({"frame": np.arange(n), "hip_x_px": p["Hp"][:, 0], "hip_y_px": p["Hp"][:, 1],
        "shoulder_x_px": p["S"][:, 0], "shoulder_y_px": p["S"][:, 1], "elbow_x_px": p["E"][:, 0], "elbow_y_px": p["E"][:, 1],
        "wrist_x_px": p["W"][:, 0], "wrist_y_px": p["W"][:, 1], "pose_index_x_px": p["D"][:, 0], "pose_index_y_px": p["D"][:, 1],
        "hand_index_tip_x_px": p["D"][:, 0], "hand_index_tip_y_px": p["D"][:, 1], "index_x_px": p["D"][:, 0], "index_y_px": p["D"][:, 1],
        "index_source": "hand", "hand_wrist_x_px": p["HW"][:, 0], "hand_wrist_y_px": p["HW"][:, 1],
        "index_mcp_x_px": p["MCP"][:, 0], "index_mcp_y_px": p["MCP"][:, 1], "index_pip_x_px": p["PIP"][:, 0], "index_pip_y_px": p["PIP"][:, 1]})
    return df, th
