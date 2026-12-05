"""Unit tests for --crop-window client-area cropping and --time-scale playback scaling."""

import base64
from contextlib import redirect_stdout
import importlib
import io
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client import cli
from lumine2_client.env.window_crop import (
    MouseScaler,
    compute_client_crop_rect,
    crop_frame_to_rect,
    get_window_client_crop_rect,
    parse_mouse_scale,
)
from lumine2_client.model.inference import process_frame


def _import_game_env_and_run():
    """Import game_env and run even when gymnasium is absent in the test environment."""
    try:
        import gymnasium  # noqa: F401
        need_stub = False
    except ImportError:
        need_stub = True

    if not need_stub:
        from lumine2_client import run
        from lumine2_client.env import game_env
        return game_env, run

    gym_mod = types.ModuleType("gymnasium")

    class _DummyEnv:
        def reset(self, seed=None):
            pass

    gym_mod.Env = _DummyEnv
    spaces_mod = types.ModuleType("gymnasium.spaces")

    class _DummyBox:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    spaces_mod.Box = _DummyBox
    gym_mod.spaces = spaces_mod

    with patch.dict(sys.modules, {"gymnasium": gym_mod, "gymnasium.spaces": spaces_mod}):
        sys.modules.pop("lumine2_client.env.game_env", None)
        sys.modules.pop("lumine2_client.run", None)
        game_env = importlib.import_module("lumine2_client.env.game_env")
        run = importlib.import_module("lumine2_client.run")
        return game_env, run


class WindowCropAndTimingTests(unittest.TestCase):
    def test_cli_defaults_and_flags(self):
        default_args = cli.parse_args([])
        self.assertFalse(default_args.crop_window)
        self.assertEqual(default_args.time_scale, 1.0)
        self.assertEqual(default_args.mouse_scale, "auto")

        custom_args = cli.parse_args([
            "--process-name", "Game.exe",
            "--crop-window",
            "--time-scale", "1.75",
            "--mouse-scale", "0.5",
        ])
        self.assertTrue(custom_args.crop_window)
        self.assertAlmostEqual(custom_args.time_scale, 1.75)
        self.assertAlmostEqual(custom_args.mouse_scale, 0.5)
        self.assertEqual(custom_args.process_name, "Game.exe")

        auto_upper = cli.parse_args(["--mouse-scale", "AUTO"])
        self.assertEqual(auto_upper.mouse_scale, "auto")

    def test_cli_rejects_invalid_time_scale(self):
        for bad in ("0", "-0.5", "nan", "inf", "-inf"):
            with self.subTest(time_scale=bad), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as ctx:
                    cli.parse_args(["--time-scale", bad])
                self.assertEqual(ctx.exception.code, 2)

    def test_cli_rejects_invalid_mouse_scale(self):
        for bad in ("0", "-0.2", "nan", "inf", "-inf", "abc"):
            with self.subTest(mouse_scale=bad), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit) as ctx:
                    cli.parse_args(["--mouse-scale", bad])
                self.assertEqual(ctx.exception.code, 2)

    def test_compute_client_crop_rect_primary_and_secondary_monitors(self):
        # Centered 800x600 window on primary 1920x1080 display
        self.assertEqual(
            compute_client_crop_rect((560, 240, 1360, 840), (0, 0, 1920, 1080), (1080, 1920, 3)),
            (560, 240, 1360, 840),
        )
        # Window on secondary monitor at positive X offset (+1920, 0)
        self.assertEqual(
            compute_client_crop_rect((2020, 100, 3300, 820), (1920, 0, 3840, 1080), (1080, 1920, 3)),
            (100, 100, 1380, 820),
        )
        # Window on secondary monitor at negative X offset (-1920, 0)
        self.assertEqual(
            compute_client_crop_rect((-1720, 140, -440, 860), (-1920, 0, 0, 1080), (1080, 1920, 3)),
            (200, 140, 1480, 860),
        )

    def test_compute_client_crop_rect_dpi_scaling_clamping_and_invalid(self):
        # 150% DPI scaling: logical monitor is 1280x720 while physical frame is 1920x1080
        self.assertEqual(
            compute_client_crop_rect((100, 100, 900, 500), (0, 0, 1280, 720), (1080, 1920, 3)),
            (150, 150, 1350, 750),
        )
        # Partially overhanging left/bottom edges are clamped inside the monitor frame
        self.assertEqual(
            compute_client_crop_rect((-100, 500, 700, 1200), (0, 0, 1920, 1080), (1080, 1920, 3)),
            (0, 500, 700, 1080),
        )
        # Minimized, zero-area, or completely off-monitor rects return None
        self.assertIsNone(compute_client_crop_rect((100, 100, 100, 500), (0, 0, 1920, 1080), (1080, 1920, 3)))
        self.assertIsNone(compute_client_crop_rect((2000, 100, 2800, 700), (0, 0, 1920, 1080), (1080, 1920, 3)))
        self.assertIsNone(compute_client_crop_rect((0, 0, 800, 600), (0, 0, 1920, 1080), (0, 0, 3)))

    def test_crop_and_resize_excludes_surrounding_desktop(self):
        # Simulate a full 1080p desktop covered with red (adjacent terminal) and a
        # green 800x600 game client window inside [560:1360, 240:840].
        desktop = np.zeros((1080, 1920, 3), dtype=np.uint8)
        desktop[:, :] = (0, 0, 255)  # BGR red outside game
        rect = compute_client_crop_rect((560, 240, 1360, 840), (0, 0, 1920, 1080), desktop.shape)
        x0, y0, x1, y1 = rect
        desktop[y0:y1, x0:x1] = (0, 255, 0)  # BGR green game client area

        cropped = crop_frame_to_rect(desktop, rect)
        self.assertEqual(cropped.shape, (600, 800, 3))
        encoded_b64 = process_frame(cropped)
        decoded = cv2.imdecode(np.frombuffer(base64.b64decode(encoded_b64), dtype=np.uint8), cv2.IMREAD_COLOR)
        self.assertEqual(decoded.shape, (720, 1280, 3))
        # Confirm green dominates and zero red desktop background leaked in.
        self.assertGreater(float(decoded[:, :, 1].mean()), 240.0)
        self.assertLess(float(decoded[:, :, 2].max()), 15.0)

    def test_get_window_client_crop_rect_uses_win32_client_rect(self):
        fake_win32gui = types.SimpleNamespace(
            IsWindow=lambda hwnd: hwnd == 101,
            IsIconic=lambda hwnd: False,
            GetClientRect=lambda hwnd: (0, 0, 960, 540),
            ClientToScreen=lambda hwnd, pt: (1920 + 100 + pt[0], 80 + pt[1]),
        )
        fake_win32api = types.SimpleNamespace(
            EnumDisplayMonitors=lambda: [(1, None, (0, 0, 1920, 1080)), (2, None, (1920, 0, 3840, 1080))],
            GetMonitorInfo=lambda hmon: {"Monitor": (0, 0, 1920, 1080) if hmon == 1 else (1920, 0, 3840, 1080)},
        )
        with patch.dict(sys.modules, {"win32gui": fake_win32gui, "win32api": fake_win32api, "win32con": types.SimpleNamespace(MONITOR_DEFAULTTONEAREST=2)}):
            rect = get_window_client_crop_rect(101, (1080, 1920, 3), monitor_index=2)
        self.assertEqual(rect, (100, 80, 1060, 620))

    def test_game_env_crop_toggle_and_time_scale(self):
        game_env, run = _import_game_env_and_run()

        full_frame = np.full((1080, 1920, 3), 10, dtype=np.uint8)
        full_frame[200:800, 400:1200] = 200

        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None), \
             patch.object(game_env, "enable_dpi_awareness", return_value=True) as dpi_mock:
            # 1. Default crop_window=False keeps full monitor frame untouched
            env_full = game_env.GeneralGameEnv(crop_window=False, time_scale=1.0)
            env_full.game_hwnd = 42
            env_full._store_frame(full_frame)
            with patch.object(game_env, "get_window_client_crop_rect") as crop_mock, \
                 patch.object(env_full, "refocus_game_window", return_value=False), \
                 patch.object(env_full, "_assert_game_focus", return_value=False):
                obs, meta = env_full.observe()
            self.assertEqual(obs.shape, (1080, 1920, 3))
            self.assertNotIn("observation_crop_rect", meta)
            crop_mock.assert_not_called()
            dpi_mock.assert_not_called()
            self.assertAlmostEqual(env_full.action_duration, 1.0 / 30.0)
            env_full.close()

            # 2. crop_window=True crops strictly to client area and time_scale scales slice duration
            env_crop = game_env.GeneralGameEnv(crop_window=True, time_scale=1.8)
            dpi_mock.assert_called_once()
            env_crop.game_hwnd = 42
            env_crop._store_frame(full_frame)
            with patch.object(game_env, "get_window_client_crop_rect", return_value=(400, 200, 1200, 800)), \
                 patch.object(env_crop, "refocus_game_window", return_value=False), \
                 patch.object(env_crop, "_assert_game_focus", return_value=False), \
                 redirect_stdout(io.StringIO()):
                obs, meta = env_crop.observe()
            self.assertEqual(obs.shape, (600, 800, 3))
            self.assertEqual(meta["observation_crop_rect"], [400, 200, 1200, 800])
            self.assertTrue(np.all(obs == 200))

            # Minimized / unavailable window rect falls back safely to full frame
            with patch.object(game_env, "get_window_client_crop_rect", return_value=None), \
                 patch.object(env_crop, "refocus_game_window", return_value=False), \
                 patch.object(env_crop, "_assert_game_focus", return_value=False), \
                 redirect_stdout(io.StringIO()):
                obs_fallback, meta_fallback = env_crop.observe()
            self.assertEqual(obs_fallback.shape, (1080, 1920, 3))
            self.assertNotIn("observation_crop_rect", meta_fallback)

            self.assertAlmostEqual(env_crop.action_duration, (1.0 / 30.0) * 1.8)
            timing = {}
            with patch.object(env_crop, "step", return_value=None):
                run._execute_batch(env_crop, [((0, 0, 0), [])] * 6, timing, set())
            self.assertAlmostEqual(timing["action_target_duration_ms"], 6 * (1000.0 / 30.0) * 1.8)
            env_crop.close()

            for bad in (0.0, -1.0, float("nan"), float("inf")):
                with self.subTest(time_scale=bad):
                    with self.assertRaises(ValueError):
                        game_env.GeneralGameEnv(time_scale=bad)

    def test_mouse_scaler_residual_accumulator(self):
        self.assertEqual(parse_mouse_scale(" Auto "), "auto")
        self.assertAlmostEqual(parse_mouse_scale("0.5"), 0.5)
        for bad in (0, -1, True, "abc", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                parse_mouse_scale(bad)

        scaler = MouseScaler()
        # 1/4 scale: 4 x (1, -1) -> cumulative move (1, -1), zero lost sub-pixel aim
        moves = [scaler.scale(1, -1, 0.25, 0.25) for _ in range(4)]
        self.assertEqual((sum(m[0] for m in moves), sum(m[1] for m in moves)), (1, -1))
        self.assertEqual((scaler.rem_x, scaler.rem_y), (0.0, 0.0))

        # 1280x720 relative to 1920x1080 -> exact 2/3 factor: 3 x (1, 1) -> sum (2, 2)
        sx, sy = 1280.0 / 1920.0, 720.0 / 1080.0
        moves_720 = [scaler.scale(1, 1, sx, sy) for _ in range(3)]
        self.assertEqual((sum(m[0] for m in moves_720), sum(m[1] for m in moves_720)), (2, 2))
        self.assertAlmostEqual(scaler.rem_x, 0.0, places=9)
        self.assertAlmostEqual(scaler.rem_y, 0.0, places=9)

        # Zero input preserves residual without emitting movement
        scaler.scale(1, 0, 0.3, 0.3)
        rem_before = scaler.rem_x
        self.assertEqual(scaler.scale(0, 0, 0.3, 0.3), (0, 0))
        self.assertEqual(scaler.rem_x, rem_before)

        # Reset zeroes residual
        scaler.reset()
        self.assertEqual((scaler.rem_x, scaler.rem_y), (0.0, 0.0))

        # 1.0 factor passes through cleanly
        self.assertEqual(scaler.scale(17, -9, 1.0, 1.0), (17, -9))

    def test_game_env_mouse_scale_auto_and_manual(self):
        game_env, _ = _import_game_env_and_run()
        full_frame = np.zeros((1080, 1920, 3), dtype=np.uint8)

        with patch.object(game_env.GeneralGameEnv, "_init_capture", return_value=None), \
             patch.object(game_env, "enable_dpi_awareness", return_value=True):
            # 1. No crop_window + auto -> 1.0x total preserved across interpolated substeps
            env_full = game_env.GeneralGameEnv(crop_window=False, mouse_scale="auto")
            self.assertEqual(env_full._resolve_mouse_scale(), (1.0, 1.0))
            sent_full = []
            with patch.object(env_full, "_check_realtime_input"), \
                 patch.object(env_full, "_wait"), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=lambda dx, dy: sent_full.append((dx, dy)) or True):
                env_full._execute_one_step(((15, -9, 0), []))
            self.assertEqual((sum(x for x, _ in sent_full), sum(y for _, y in sent_full)), (15, -9))
            self.assertEqual(len(sent_full), env_full.mouse_substeps)
            env_full.close()

            # 2. crop_window=True (1280x720) + auto -> (1280/1920, 720/1080) with residual accumulation
            env_crop = game_env.GeneralGameEnv(crop_window=True, mouse_scale="auto")
            env_crop.game_hwnd = 77
            env_crop._store_frame(full_frame)
            with patch.object(game_env, "get_window_client_crop_rect", return_value=(100, 100, 1380, 820)), \
                 patch.object(env_crop, "refocus_game_window", return_value=False), \
                 patch.object(env_crop, "_assert_game_focus", return_value=False), \
                 redirect_stdout(io.StringIO()):
                env_crop.observe()
            sx, sy = env_crop._resolve_mouse_scale()
            self.assertAlmostEqual(sx, 1280.0 / 1920.0)
            self.assertAlmostEqual(sy, 720.0 / 1080.0)

            sent_crop = []
            with patch.object(env_crop, "_check_realtime_input"), \
                 patch.object(env_crop, "_wait"), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=lambda dx, dy: sent_crop.append((dx, dy)) or True):
                for _ in range(3):
                    env_crop._execute_one_step(((1, 1, 0), []))
            self.assertEqual((sum(x for x, _ in sent_crop), sum(y for _, y in sent_crop)), (2, 2))
            env_crop.close()

            # 3. Manual --mouse-scale 0.5 overrides auto even with crop_window=True
            env_manual = game_env.GeneralGameEnv(crop_window=True, mouse_scale=0.5)
            env_manual._last_crop_rect = (0, 0, 1280, 720)
            self.assertEqual(env_manual._resolve_mouse_scale(), (0.5, 0.5))
            sent_manual = []
            with patch.object(env_manual, "_check_realtime_input"), \
                 patch.object(env_manual, "_wait"), \
                 patch.object(game_env.inputs, "move_mouse", side_effect=lambda dx, dy: sent_manual.append((dx, dy)) or True):
                for _ in range(4):
                    env_manual._execute_one_step(((1, 0, 0), []))
            # Two (1, 0) steps hit rem=0.5->round(1.0)=1? Wait: bank rounding in Python round(0.5)==0, then 1.0->1 (exact sum=2).
            self.assertEqual(sum(x for x, _ in sent_manual), 2)
            # Sub-pixel steps yielding (0, 0) do not invoke move_mouse
            self.assertTrue(all(x != 0 or y != 0 for x, y in sent_manual))
            env_manual.close()

            for bad in (0.0, -0.5, True, "bad", float("nan"), float("inf")):
                with self.subTest(mouse_scale=bad):
                    with self.assertRaises(ValueError):
                        game_env.GeneralGameEnv(mouse_scale=bad)


if __name__ == "__main__":
    unittest.main()
