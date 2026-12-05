"""Unit tests for mouse sub-frame interpolation, smooth batch handoff, and inertia decay."""

from concurrent.futures import Future
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lumine2_client import cli
from lumine2_client.env.mouse_motion import (
    DEFAULT_MOUSE_INTERP_HZ,
    INERTIA_MAX_DURATION_SECONDS,
    MouseInertiaDecay,
    compute_handoff_grace_seconds,
    compute_substep_count,
    resolve_mouse_inertia_enabled,
    resolve_mouse_interp_hz,
    resolve_smooth_handoff_enabled,
    split_mouse_substeps,
)
from test_window_crop_and_timing import _import_game_env_and_run


class MouseSmoothnessTests(unittest.TestCase):
    def test_split_mouse_substeps_preserves_exact_totals_and_spacing(self):
        deltas = [0, 1, -1, 2, -2, 5, -5, 17, -19, 37, -101, 1000, -9999]
        for substeps in (1, 3, 6, 7, 10, 12):
            for total in deltas:
                with self.subTest(total=total, substeps=substeps):
                    parts = split_mouse_substeps(total, substeps)
                    self.assertEqual(len(parts), substeps)
                    self.assertEqual(sum(parts), total)
                    if total >= 0:
                        self.assertTrue(all(p >= 0 for p in parts))
                    else:
                        self.assertTrue(all(p <= 0 for p in parts))
                    # Uniform spacing: max and min magnitudes differ by at most 1
                    mags = [abs(p) for p in parts]
                    self.assertLessEqual(max(mags) - min(mags), 1)

    def test_compute_substep_count_stays_within_80_to_120hz(self):
        for time_scale in (1.0, 1.5, 1.8, 2.0, 2.5, 3.0):
            slice_dur = (1.0 / 30.0) * time_scale
            substeps = compute_substep_count(slice_dur, DEFAULT_MOUSE_INTERP_HZ)
            effective_hz = substeps / slice_dur
            substep_ms = (slice_dur * 1000.0) / substeps
            with self.subTest(time_scale=time_scale):
                self.assertGreaterEqual(effective_hz, 80.0)
                self.assertLessEqual(effective_hz, 120.0)
                self.assertGreaterEqual(substep_ms, 8.0)
                self.assertLessEqual(substep_ms, 12.5)

    def test_execute_one_step_interpolates_mouse_only_without_duplicate_keys_or_scroll(self):
        game_env, _ = _import_game_env_and_run()
        sent_moves = []
        sent_keys = []
        sent_buttons = []
        sent_scrolls = []

        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None):
            env = game_env.GeneralGameEnv(time_scale=1.8, mouse_scale="auto")
            self.assertEqual(env.mouse_substeps, 6)  # 60ms * 100Hz = 6 substeps
            env._executing_realtime = True
            with patch.object(env, "_check_realtime_input"), \
                 patch.object(env, "_wait") as wait_mock, \
                 patch.object(game_env.inputs, "set_key", side_effect=lambda k, p: sent_keys.append((k, p)) or True), \
                 patch.object(game_env.inputs, "set_mouse_button", side_effect=lambda b, p: sent_buttons.append((b, p)) or True), \
                 patch.object(game_env.inputs, "scroll", side_effect=lambda clicks: sent_scrolls.append(clicks) or True), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=lambda dx, dy: sent_moves.append((dx, dy)) or True):
                env._execute_one_step(((37, -19, 1), ["w", "LMB"]))
                env.close()

        # Total displacement must match exactly across multiple high-rate substeps
        self.assertEqual(len(sent_moves), 6)
        self.assertEqual((sum(x for x, _ in sent_moves), sum(y for _, y in sent_moves)), (37, -19))
        # Keys, mouse buttons, and wheel fire once on slice start (released cleanly on close)
        self.assertEqual(sent_keys, [("w", True), ("w", False)])
        self.assertEqual(sent_buttons, [("left", True), ("left", False)])
        self.assertEqual(sent_scrolls, [1])
        self.assertEqual(wait_mock.call_count, 6)

    def test_execute_one_step_interrupts_immediately_mid_interpolation(self):
        game_env, _ = _import_game_env_and_run()
        stop_event = threading.Event()
        sent_moves = []

        def move_and_trigger_stop(dx, dy):
            sent_moves.append((dx, dy))
            if len(sent_moves) == 2:
                stop_event.set()
            return True

        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None):
            env = game_env.GeneralGameEnv(time_scale=2.0, stop_event=stop_event)
            with patch.object(env, "_assert_game_focus", return_value=False), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=move_and_trigger_stop):
                with self.assertRaises(KeyboardInterrupt):
                    env._execute_one_step(((60, 0, 0), []))
            env.close()

        # Stopped after the 2nd substep rather than running all 7 substeps
        self.assertEqual(len(sent_moves), 2)

    def test_handoff_grace_scaling_keeps_movement_keys_until_ready_or_timeout(self):
        self.assertAlmostEqual(compute_handoff_grace_seconds(0.05), 0.100)
        self.assertAlmostEqual(compute_handoff_grace_seconds(0.20), 0.170)
        self.assertAlmostEqual(compute_handoff_grace_seconds(0.40), 0.340)
        self.assertAlmostEqual(compute_handoff_grace_seconds(0.60), 0.510)
        self.assertAlmostEqual(compute_handoff_grace_seconds(1.20), 0.800)

        game_env, run = _import_game_env_and_run()
        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None):
            # Case A: successor arrives before grace expiry -> 'w' stays held across boundary
            env = game_env.GeneralGameEnv(time_scale=2.0, mouse_inertia=False)  # batch=400ms -> grace=340ms
            pending = Future()

            def complete_soon():
                time.sleep(0.03)
                pending.set_result(("", [((0, 0, 0), ["w"])], {}))

            t = threading.Thread(target=complete_soon, daemon=True)
            t.start()
            released_batches = []
            timing = {}
            with patch.object(env, "_assert_game_focus", return_value=False), \
                 patch.object(env, "_wait"), \
                 patch.object(game_env.inputs, "set_key", return_value=True), \
                 patch.object(env, "_release_keys", side_effect=lambda ks: released_batches.append(set(ks))):
                run._execute_batch(env, [((0, 0, 0), ["w"])] * 6, timing, {"w", "a", "s", "d"}, next_response=pending)
                # 'w' stayed active across boundary because successor was ready
                self.assertEqual(env.active_keys, {"w"})
                env.close()
            t.join(timeout=1.0)
            # Movement key 'w' stayed held seamlessly (never released on any slice or handoff)
            self.assertEqual(len(released_batches), 7)  # 6 empty slice diffs + close()
            self.assertTrue(all(batch == set() for batch in released_batches[:6]))
            self.assertIn("action_input_grace_ms", timing)

            # Case B: inference exceeds grace -> all held keys released safely
            env_timeout = game_env.GeneralGameEnv(time_scale=0.5, mouse_inertia=False)
            # Make batch small enough for fast test while testing real timeout release
            slow_future = Future()
            timing_timeout = {}
            with patch.object(env_timeout, "_assert_game_focus", return_value=False), \
                 patch.object(env_timeout, "_wait"), \
                 patch.object(game_env.inputs, "set_key", return_value=True), \
                 patch.object(run, "compute_handoff_grace_seconds", return_value=0.02):
                run._execute_batch(
                    env_timeout, [((0, 0, 0), ["w", "shift"])] * 2, timing_timeout, {"w"}, next_response=slow_future
                )
            self.assertEqual(env_timeout.active_keys, set())
            self.assertGreaterEqual(timing_timeout["action_input_grace_ms"], 15.0)
            env_timeout.close()

            # Case C: LUMINE_SMOOTH_HANDOFF=0 restores immediate release_keys release + 100ms grace
            env_legacy = game_env.GeneralGameEnv(time_scale=2.0, mouse_inertia=False)
            slow_legacy = Future()
            released_legacy = []
            timing_legacy = {}
            with patch.dict(os.environ, {"LUMINE_SMOOTH_HANDOFF": "0"}), \
                 patch.object(env_legacy, "_assert_game_focus", return_value=False), \
                 patch.object(env_legacy, "_wait"), \
                 patch.object(game_env.inputs, "set_key", return_value=True), \
                 patch.object(env_legacy, "_release_keys", side_effect=lambda ks: released_legacy.append(set(ks))), \
                 patch.object(run, "INPUT_HANDOFF_GRACE_SECONDS", 0.02):
                run._execute_batch(env_legacy, [((0, 0, 0), ["w", "shift"])] * 2, timing_legacy, {"w"}, next_response=slow_legacy)
                env_legacy.close()
            # Inside successor_ready, 'w' (movement release_key) was dropped first, then 'shift' on timeout
            self.assertIn({"w"}, released_legacy)
            self.assertLess(timing_legacy["action_input_grace_ms"], 80.0)

            # Case D: Ctrl+F12 (stop_event) during grace wait aborts immediately and releases all keys
            stop_ev = threading.Event()
            env_stop = game_env.GeneralGameEnv(time_scale=2.0, mouse_inertia=False, stop_event=stop_ev)
            never_done = Future()

            def trigger_stop_soon():
                time.sleep(0.02)
                stop_ev.set()

            t_stop = threading.Thread(target=trigger_stop_soon, daemon=True)
            t_stop.start()
            with patch.object(env_stop, "_assert_game_focus", return_value=False), \
                 patch.object(env_stop, "_wait"), \
                 patch.object(game_env.inputs, "set_key", return_value=True):
                with self.assertRaises(KeyboardInterrupt):
                    run._execute_batch(env_stop, [((0, 0, 0), ["w", "shift"])], {}, {"w"}, next_response=never_done)
                self.assertEqual(env_stop.active_keys, set())
                env_stop.close()
            t_stop.join(timeout=1.0)

    def test_mouse_inertia_decay_and_disable_controls(self):
        inertia = MouseInertiaDecay(1000.0, -500.0)
        self.assertTrue(inertia.is_active(0.0))
        self.assertFalse(inertia.is_active(INERTIA_MAX_DURATION_SECONDS))

        steps = []
        t = 0.0
        while t < 0.20:
            steps.append(inertia.step(t, t + 0.01))
            t += 0.01
        total_x = sum(dx for dx, _ in steps)
        total_y = sum(dy for _, dy in steps)
        # Moves conservatively in initial direction and reaches zero after 150ms
        self.assertGreater(total_x, 0)
        self.assertLess(total_x, 70)  # analytical integral ~ 50.3px (bounded, no overshoot)
        self.assertLess(total_y, 0)
        self.assertGreater(total_y, -35)
        self.assertEqual(inertia.step(INERTIA_MAX_DURATION_SECONDS, INERTIA_MAX_DURATION_SECONDS + 0.05), (0, 0))

        # Grace loop streams inertia deltas during wait and stops when disabled
        game_env, run = _import_game_env_and_run()
        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None):
            env = game_env.GeneralGameEnv(time_scale=2.0, mouse_inertia=True)
            env._executing_realtime = True
            sent_inertia = []
            pending = Future()

            def finish_later():
                time.sleep(0.06)
                pending.set_result(("", [((0, 0, 0), [])], {}))

            t_done = threading.Thread(target=finish_later, daemon=True)
            t_done.start()
            with patch.object(env, "_assert_game_focus", return_value=False), \
                 patch.object(env, "_wait"), \
                 patch.object(game_env.inputs, "set_key", return_value=True), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=lambda dx, dy: sent_inertia.append((dx, dy)) or True):
                run._execute_batch(env, [((30, 0, 0), ["w"])], {}, {"w"}, next_response=pending)
                env.close()
            t_done.join(timeout=1.0)
            # First substeps + extra decaying inertia steps during wait
            self.assertGreater(sum(dx for dx, _ in sent_inertia), 30)
            self.assertLess(sum(dx for dx, _ in sent_inertia), 65)

            # Disabled via mouse_inertia=False or env var LUMINE_MOUSE_INERTIA=0
            with patch.dict(os.environ, {"LUMINE_MOUSE_INERTIA": "0"}):
                self.assertFalse(resolve_mouse_inertia_enabled())
                env_off = game_env.GeneralGameEnv(time_scale=2.0)
                env_off._last_mouse_velocity = (500.0, 0.0)
                self.assertIsNone(env_off.create_mouse_inertia())
                env_off.close()

            with patch.dict(os.environ, {"LUMINE_SMOOTH_HANDOFF": "0"}):
                self.assertFalse(resolve_smooth_handoff_enabled())

        self.assertFalse(resolve_mouse_inertia_enabled(cli_disable=True))
        with patch.dict(os.environ, {"LUMINE_MOUSE_INTERP_HZ": "120"}):
            self.assertAlmostEqual(resolve_mouse_interp_hz(), 120.0)

    def test_cli_no_mouse_inertia_and_startup_log(self):
        game_env, _ = _import_game_env_and_run()
        args_default = cli.parse_args([])
        self.assertFalse(args_default.no_mouse_inertia)

        args_disabled = cli.parse_args(["--time-scale", "2.0", "--no-mouse-inertia"])
        self.assertTrue(args_disabled.no_mouse_inertia)

        # Verify startup prints the 1-line summary when running run_evaluation
        buf = io.StringIO()
        fake_env_cls = unittest.mock.MagicMock()
        fake_model_client = unittest.mock.MagicMock()
        fake_model_client.__enter__.return_value = fake_model_client
        fake_model_client.mode = "instant"
        fake_model_client.check_server_config.return_value = {}
        fake_stop = unittest.mock.MagicMock()
        fake_stop.__enter__.return_value = fake_stop
        fake_stop.call.side_effect = lambda fn, **kw: fn(**kw)

        with patch.dict(sys.modules, {"lumine2_client.env.game_env": game_env}), \
             patch("lumine2_client.cli.StopController", return_value=fake_stop), \
             patch("lumine2_client.model.client.make_model_client", return_value=fake_model_client), \
             patch.object(game_env, "GeneralGameEnv", fake_env_cls), \
             redirect_stdout(buf):
            cli.run_evaluation(
                lambda *a, **kw: None,
                ["--game", "genshin_impact_cn", "--time-scale", "2.0", "--no-mouse-inertia"],
            )
        output = buf.getvalue()
        self.assertIn("Playback config:", output)
        self.assertIn("time_scale=2x", output)
        self.assertIn("batch_ms=400.0", output)
        self.assertIn("grace_ms=340.0", output)
        self.assertIn("smooth_handoff=on", output)
        self.assertIn("mouse_interp_hz=", output)
        self.assertIn("mouse_inertia=off", output)


if __name__ == "__main__":
    unittest.main()
