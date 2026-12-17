#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_version_info.py

バージョン情報・解析メタデータ（analysis_info.json）の検証。
実動画・研究参加者データは一切使用しない（ダミーのCSV・一時Gitリポジトリのみ）。
氏名・IDはすべて架空のダミー値。

実行方法:
    .venv/bin/python -m unittest tests.test_version_info -v
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from apraxia_analysis import main as main_mod
from apraxia_analysis import version_info as vi

REPO = Path(__file__).resolve().parent.parent
HAS_GIT = shutil.which("git") is not None

DUMMY_PID = "P-SECRET-001"
DUMMY_NAME = "山田太郎"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-c", "commit.gpgsign=false", *args],
                   cwd=cwd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _history(out: Path) -> list[dict]:
    p = out / vi.ANALYSIS_HISTORY_FILENAME
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


def _latest(out: Path) -> dict:
    return json.loads((out / vi.ANALYSIS_INFO_FILENAME).read_text(encoding="utf-8"))


# ─────────────────────────────────────────────────────────────

class TestVersionConstants(unittest.TestCase):

    def test_values(self):
        self.assertEqual(vi.APP_DISPLAY_VERSION, "v1.3-dev")
        self.assertEqual(vi.ANALYSIS_METHOD_VERSION, "kinematics_v1.2")
        self.assertTrue(vi.APP_VERSION.startswith("1.3"))

    def test_onset_version_matches_tasks(self):
        """summary.csv に書かれる onset_method_version と一元管理値が一致すること。"""
        pat = re.compile(r'"onset_method_version(?:_search3s)?"\s*:\s*"([^"]+)"')
        for task in ("hammer", "byebye", "comehere"):
            src = (REPO / "apraxia_analysis" / "tasks" / f"{task}.py").read_text(encoding="utf-8")
            self.assertEqual(set(pat.findall(src)), {vi.ONSET_METHOD_VERSION}, task)


# ─────────────────────────────────────────────────────────────

class TestGitInfo(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_unknown(self, g):
        self.assertFalse(g["available"])
        self.assertEqual(g["commit_id"], vi.UNKNOWN)
        self.assertEqual(g["has_uncommitted_changes"], vi.UNKNOWN)
        self.assertIsNot(g["has_uncommitted_changes"], False)   # 「変更なし」と区別

    def test_non_repository_is_unknown(self):
        self._assert_unknown(vi.get_git_info(self.tmp))

    def test_git_missing_is_unknown(self):
        with mock.patch.object(vi.subprocess, "run", side_effect=FileNotFoundError):
            self._assert_unknown(vi.get_git_info(REPO))

    def test_subdirectory_of_other_repo_is_unknown(self):
        self.assertEqual(vi.get_git_info(REPO / "apraxia_analysis")["commit_id"], vi.UNKNOWN)

    @unittest.skipUnless(HAS_GIT, "git not installed")
    def test_clean_modified_untracked(self):
        repo = self.tmp / "repo"
        repo.mkdir()
        _git(repo, "init", "-q")
        (repo / "a.py").write_text("x = 1\n", encoding="utf-8")
        (repo / ".gitignore").write_text("analysis_info.json\n", encoding="utf-8")
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "-m", "init")

        g = vi.get_git_info(repo)
        self.assertTrue(g["available"])
        self.assertRegex(g["commit_id"], r"^[0-9a-f]{40}$")
        self.assertIs(g["has_uncommitted_changes"], False)

        (repo / "analysis_info.json").write_text("{}", encoding="utf-8")   # ignore 対象
        self.assertIs(vi.get_git_info(repo)["has_uncommitted_changes"], False)

        (repo / "a.py").write_text("x = 2\n", encoding="utf-8")
        g = vi.get_git_info(repo)
        self.assertIs(g["has_uncommitted_changes"], True)
        self.assertEqual(g["modified_files"], ["a.py"])

        _git(repo, "checkout", "-q", "--", "a.py")
        (repo / "new_module.py").write_text("", encoding="utf-8")
        g = vi.get_git_info(repo)
        self.assertIs(g["has_uncommitted_changes"], True)
        self.assertEqual(g["untracked_files"], ["new_module.py"])

    @unittest.skipUnless(HAS_GIT, "git not installed")
    def test_this_repository(self):
        g = vi.get_git_info()
        self.assertTrue(g["available"])
        self.assertIn(g["has_uncommitted_changes"], (True, False))


# ─────────────────────────────────────────────────────────────

class TestPrivacy(unittest.TestCase):

    def test_safe_value(self):
        self.assertEqual(vi.safe_value("pantomime"), "pantomime")
        self.assertEqual(vi.safe_value("1"), "1")
        self.assertEqual(vi.safe_value(30), 30)
        self.assertIsNone(vi.safe_value(None))
        self.assertEqual(vi.safe_value("/Users/someone/x"), vi.REDACTED)
        self.assertEqual(vi.safe_value(DUMMY_NAME), vi.REDACTED)
        self.assertEqual(vi.safe_value(f"{DUMMY_PID}_1", DUMMY_PID), vi.REDACTED)

    def test_additional_arguments_allowlist(self):
        r = vi.sanitize_additional_arguments(
            ["--onset_k_mad", "3.0", "--outlier_disable", "--min_amp_px=80",
             "--note", "/abs/P-SECRET-001/memo.txt", "--label", DUMMY_NAME,
             "--trial_label", "7", "stray_token", "--BadName", "1"],
            DUMMY_PID)
        self.assertEqual(r["options"], {
            "--onset_k_mad": "3.0", "--outlier_disable": True, "--min_amp_px": "80",
            "--note": vi.REDACTED, "--label": vi.REDACTED, "--trial_label": "7",
        })
        self.assertEqual(r["dropped_token_count"], 2)

    def test_video_entry_has_no_file_name(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            v = tmp / f"{DUMMY_PID}_{DUMMY_NAME}.MOV"
            v.write_bytes(b"0123456789")
            off = vi.video_entry(str(v), record_sha256=False)
            self.assertEqual(off, {"file_name_recorded": False, "extension": ".mov",
                                   "size_bytes": 10, "sha256_recorded": False, "sha256": None})
            on = vi.video_entry(str(v), record_sha256=True)
            self.assertEqual(on["sha256"], _sha(v))
            self.assertEqual(vi.video_entry(str(tmp / "missing.mp4"), True)["sha256"], vi.UNKNOWN)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_model_entry(self):
        self.assertEqual(vi.model_entry("/x/pose_landmarker_full.task")["file_name"],
                         "pose_landmarker_full.task")
        self.assertEqual(vi.model_entry(f"/x/{DUMMY_PID}.task", DUMMY_PID)["file_name"], vi.REDACTED)
        self.assertEqual(vi.model_entry(f"/x/{DUMMY_NAME}.task")["file_name"], vi.REDACTED)

    def test_git_file_list_with_pid_is_redacted(self):
        rec = vi.build_running_record(
            run_id="r", task="hammer", started_at=vi.now_iso(), participant_id=DUMMY_PID,
            parameters={}, additional_arguments=[], video_path=None,
            record_video_sha256=False, pose_model_path=None, hand_model_path=None,
            git={"modified_files": ["a.py"], "untracked_files": [f"notes_{DUMMY_PID}.txt"]})
        self.assertEqual(rec["git"]["untracked_files"], [vi.REDACTED])
        self.assertEqual(rec["git"]["modified_files"], ["a.py"])

    def test_home_path_scrubbed_on_write(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            vi.write_analysis_info(tmp, {"x": str(Path.home() / "leak")})
            self.assertNotIn(str(Path.home()),
                             (tmp / vi.ANALYSIS_INFO_FILENAME).read_text(encoding="utf-8"))
            self.assertNotIn(str(Path.home()),
                             (tmp / vi.ANALYSIS_HISTORY_FILENAME).read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


# ─────────────────────────────────────────────────────────────

class _MainBase(unittest.TestCase):
    """main.py をダミータスクで検証（実際の解析は実行しない）。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.out = self.tmp / DUMMY_PID / "byebye" / "set1_trial2"
        self.video = self.tmp / f"{DUMMY_PID}_{DUMMY_NAME}.mp4"
        self.video.write_bytes(b"dummy video")
        self.args = ["--task", "byebye",
                     "--video", str(self.video),
                     "--pose_model", str(self.tmp / "pose_landmarker_full.task"),
                     "--hand_model", str(self.tmp / "hand_landmarker.task"),
                     "--out_dir", str(self.out),
                     "--side", "Left", "--participant_id", DUMMY_PID,
                     "--set_id", "1", "--trial_id", "2", "--cue_frame", "30",
                     "--condition", ""]

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_main(self, fake, extra=()):
        buf = io.StringIO()
        # ダミーCSVでは手関節角度を算出できないため、ここでは後処理を置き換える
        # （後処理そのものは tests/test_wrist_signed_rom.py で実タスクコードを通して検証）
        with mock.patch.object(sys, "argv", ["main", *self.args, *extra]), \
             mock.patch.object(main_mod, "_dispatch", fake), \
             mock.patch.object(main_mod, "_run_wrist_signed", lambda *a: {"wrist_signed_angle_status": "skipped"}), \
             contextlib.redirect_stdout(buf):
            try:
                rc = main_mod.main()
                exc = None
            except BaseException as e:  # noqa: BLE001
                rc, exc = None, e
        return rc, exc, buf.getvalue()

    def fake_task(self, content="a,b\n1,2\n", rc=None, exc=None, seen=None):
        def fake(task, remaining):
            if seen is not None:
                seen["remaining"] = list(remaining)
                seen["during"] = _latest(self.out)        # 解析中の状態を記録
            for n in vi.OUTPUT_FILES_TO_HASH:
                (self.out / n).write_text(content, encoding="utf-8")
            if exc:
                raise exc
            return rc
        return fake


class TestMainLifecycle(_MainBase):

    def test_running_then_completed(self):
        seen = {}
        rc, exc, out = self.run_main(self.fake_task(seen=seen), ["--record_video_sha256"])
        self.assertIsNone(exc)
        # 解析中は running
        self.assertEqual(seen["during"]["status"], vi.STATUS_RUNNING)
        self.assertIsNone(seen["during"]["outputs"])
        # --record_video_sha256 はタスク側に渡らない
        self.assertEqual(seen["remaining"], self.args[2:])

        info = _latest(self.out)
        self.assertEqual(info["status"], vi.STATUS_COMPLETED)
        self.assertEqual(info["run_id"], seen["during"]["run_id"])
        self.assertIsNone(info["error_type"])
        self.assertEqual(info["parameters"],
                         {"condition": "", "side": "Left", "set_id": "1",
                          "trial_id": "2", "cue_frame": 30})
        self.assertEqual(info["outputs"]["summary.csv"]["sha256"], _sha(self.out / "summary.csv"))
        self.assertEqual(info["input"]["video"]["sha256"], _sha(self.video))
        self.assertIn("hand", info["models"])
        self.assertEqual([h["status"] for h in _history(self.out)],
                         [vi.STATUS_RUNNING, vi.STATUS_COMPLETED])
        self.assertIn(f"{vi.RUN_ID_MARKER}{info['run_id']}", out)
        self.assertNotIn(vi.WARNING_PREFIX, out)
        self.assertEqual(vi.check_analysis_info(self.out, info["run_id"])[0], True)

    def test_no_personal_info_in_any_file(self):
        self.run_main(self.fake_task(), ["--record_video_sha256", "--onset_k_mad", "3.0"])
        for name in (vi.ANALYSIS_INFO_FILENAME, vi.ANALYSIS_HISTORY_FILENAME):
            text = (self.out / name).read_text(encoding="utf-8")
            for secret in (DUMMY_PID, DUMMY_NAME, str(self.tmp), str(Path.home()),
                           sys.executable):
                self.assertNotIn(secret, text, f"{secret} in {name}")
        self.assertEqual(_latest(self.out)["additional_arguments"]["options"],
                         {"--onset_k_mad": "3.0"})

    def test_exception_marks_failed_and_keeps_csv(self):
        rc, exc, _ = self.run_main(self.fake_task(content="partial\n",
                                                  exc=RuntimeError(f"/secret/{DUMMY_PID}")))
        self.assertIsInstance(exc, RuntimeError)       # 例外はそのまま送出
        info = _latest(self.out)
        self.assertEqual(info["status"], vi.STATUS_FAILED)
        self.assertEqual(info["error_type"], "RuntimeError")    # メッセージは記録しない
        self.assertNotIn(DUMMY_PID, json.dumps(info, ensure_ascii=False))
        self.assertEqual((self.out / "summary.csv").read_text(encoding="utf-8"), "partial\n")
        self.assertEqual(info["outputs"]["summary.csv"]["sha256"], _sha(self.out / "summary.csv"))
        self.assertFalse(vi.check_analysis_info(self.out, info["run_id"])[0])

    def test_systemexit_and_nonzero_rc_mark_failed(self):
        _, exc, _ = self.run_main(self.fake_task(exc=SystemExit(2)))
        self.assertIsInstance(exc, SystemExit)
        self.assertEqual(_latest(self.out)["error_type"], "SystemExit(2)")
        rc, _, _ = self.run_main(self.fake_task(rc=3))
        self.assertEqual(rc, 3)
        self.assertEqual(_latest(self.out)["status"], vi.STATUS_FAILED)

    def test_old_metadata_never_mistaken(self):
        """前回 completed → 今回 failed のとき、最新ファイルは今回の failed になり、
        前回の記録は履歴に残る。"""
        self.run_main(self.fake_task(content="v1\n"))
        first = _latest(self.out)
        self.run_main(self.fake_task(content="v2\n", exc=ValueError()))
        second = _latest(self.out)
        self.assertNotEqual(first["run_id"], second["run_id"])
        self.assertEqual(second["status"], vi.STATUS_FAILED)
        self.assertFalse(vi.check_analysis_info(self.out, first["run_id"])[0])
        hist = _history(self.out)
        self.assertEqual([(h["run_id"], h["status"]) for h in hist], [
            (first["run_id"], "running"), (first["run_id"], "completed"),
            (second["run_id"], "running"), (second["run_id"], "failed")])

    def test_interrupted_run_stays_running(self):
        """強制終了（KeyboardInterrupt 等）でも failed が残る。プロセスごと落ちた場合は
        running のまま残り、completed と誤認されない。"""
        _, exc, _ = self.run_main(self.fake_task(exc=KeyboardInterrupt()))
        self.assertIsInstance(exc, KeyboardInterrupt)
        self.assertEqual(_latest(self.out)["status"], vi.STATUS_FAILED)

        seen = {}

        def killed(task, remaining):
            seen["during"] = _latest(self.out)
            raise SystemExit(-9)
        self.run_main(killed)
        self.assertEqual(seen["during"]["status"], vi.STATUS_RUNNING)

    def test_same_csv_hash_multiple_runs(self):
        """同一内容のCSVが複数回生成されると、ハッシュでは run を一意に特定できない
        （README に明記）。最新ファイルの run_id が現在のCSVを書いた実行を示す。"""
        for _ in range(3):
            self.run_main(self.fake_task(content="same\n"))
        cur = _sha(self.out / "summary.csv")
        matched = [h["run_id"] for h in _history(self.out)
                   if h["status"] == "completed" and h["outputs"]["summary.csv"]["sha256"] == cur]
        self.assertEqual(len(matched), 3)
        self.assertEqual(_latest(self.out)["run_id"], matched[-1])


class TestMainMetadataFailure(_MainBase):

    def test_write_failure_warns_and_keeps_csv(self):
        with mock.patch.object(vi, "write_analysis_info", side_effect=OSError("disk full")):
            rc, exc, out = self.run_main(self.fake_task())
        self.assertIsNone(exc)
        self.assertIsNone(rc)
        self.assertIn(vi.WARNING_PREFIX, out)
        self.assertIn("CSVは保持されています", out)
        self.assertEqual((self.out / "summary.csv").read_text(encoding="utf-8"), "a,b\n1,2\n")

    def test_failed_final_write_removes_stale_latest(self):
        """running は保存できたが completed の保存に失敗した場合、running の記録を
        completed と誤認させないよう最新ファイルを削除する。"""
        self.run_main(self.fake_task())              # 前回の completed が存在する状態
        real_write = vi.write_analysis_info
        calls = {"n": 0}

        def flaky(out_dir, info):
            calls["n"] += 1
            if info["status"] == vi.STATUS_COMPLETED:
                with mock.patch.object(vi.os, "replace", side_effect=OSError("io")):
                    return real_write(out_dir, info)
            return real_write(out_dir, info)

        with mock.patch.object(vi, "write_analysis_info", flaky):
            _, _, out = self.run_main(self.fake_task())
        self.assertIn(vi.WARNING_PREFIX, out)
        self.assertFalse((self.out / vi.ANALYSIS_INFO_FILENAME).exists())
        self.assertFalse((self.out / (vi.ANALYSIS_INFO_FILENAME + ".tmp")).exists())
        self.assertTrue((self.out / "summary.csv").exists())


class TestCheckAnalysisInfo(unittest.TestCase):
    """GUI が今回の解析情報かどうかを判定する関数。"""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_cases(self):
        self.assertFalse(vi.check_analysis_info(self.tmp, "")[0])
        self.assertFalse(vi.check_analysis_info(self.tmp, "r1")[0])          # ファイルなし
        vi.write_analysis_info(self.tmp, {"run_id": "r0", "status": "completed"})
        ok, msg = vi.check_analysis_info(self.tmp, "r1")                     # 古いファイル
        self.assertFalse(ok)
        self.assertIn("別の解析", msg)
        vi.write_analysis_info(self.tmp, {"run_id": "r1", "status": "running"})
        self.assertFalse(vi.check_analysis_info(self.tmp, "r1")[0])
        vi.write_analysis_info(self.tmp, {"run_id": "r1", "status": "completed"})
        self.assertTrue(vi.check_analysis_info(self.tmp, "r1")[0])


if __name__ == "__main__":
    unittest.main()
