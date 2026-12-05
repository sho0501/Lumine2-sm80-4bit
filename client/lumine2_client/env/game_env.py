"""Gymnasium environment for controlling an already-running Windows game.

The operator opens the game. Attach by process name for automatic focus, or
use the foreground window.
"""

import ctypes
from ctypes import wintypes
import math
import sys
import warnings
from numbers import Integral
import threading
import time

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from lumine2_client.env import windows_input as inputs
from lumine2_client.env.mouse_motion import (
    MouseInertiaDecay,
    compute_substep_count,
    resolve_mouse_inertia_enabled,
    resolve_mouse_interp_hz,
    split_mouse_substeps,
)
from lumine2_client.env.window_crop import (
    MOUSE_REF_HEIGHT,
    MOUSE_REF_WIDTH,
    MouseScaler,
    crop_frame_to_rect,
    enable_dpi_awareness,
    get_window_client_crop_rect,
    get_window_client_size,
    parse_mouse_scale,
)


MOUSE_BUTTON_MAPPING = {"LMB": "left", "MMB": "middle", "RMB": "right"}
MAX_FRAME_AGE_SECONDS = 2


def _open_timer():
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateWaitableTimerExW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR,
                                             wintypes.DWORD, wintypes.DWORD]
    kernel.CreateWaitableTimerExW.restype = wintypes.HANDLE
    kernel.SetWaitableTimer.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_longlong),
                                       wintypes.LONG, ctypes.c_void_p, ctypes.c_void_p,
                                       wintypes.BOOL]
    kernel.SetWaitableTimer.restype = wintypes.BOOL
    kernel.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL
    # CREATE_WAITABLE_TIMER_HIGH_RESOLUTION; SYNCHRONIZE | TIMER_MODIFY_STATE.
    handle = kernel.CreateWaitableTimerExW(None, None, 0x2, 0x100002)
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    return kernel, handle


class ActionTimer:
    """Event.wait-compatible, single-waiter timer owned by the environment.

    Native timed waits release the GIL. A 5ms timeout bounds checks of the
    existing Python stop Event while a perf_counter hybrid tail removes Windows
    15.6ms sleep jitter for sub-10ms mouse substeps.
    close() serializes with a wait to avoid closing an in-use Windows handle.
    """

    def __init__(self):
        self._kernel = self._handle = None
        self._winmm = None
        self._timer_period_set = False
        self._closed = False
        self._lock = threading.Lock()
        if sys.platform == "win32":
            try:
                self._winmm = ctypes.WinDLL("winmm", use_last_error=True)
                self._winmm.timeBeginPeriod.argtypes = [wintypes.UINT]
                self._winmm.timeBeginPeriod.restype = wintypes.UINT
                self._winmm.timeEndPeriod.argtypes = [wintypes.UINT]
                self._winmm.timeEndPeriod.restype = wintypes.UINT
                if self._winmm.timeBeginPeriod(1) == 0:
                    self._timer_period_set = True
            except (AttributeError, OSError):
                self._winmm = None
            try:
                self._kernel, self._handle = _open_timer()
            except OSError as exc:
                warnings.warn(f"High-resolution action timer unavailable; using Event.wait: {exc}",
                              RuntimeWarning, stacklevel=2)

    def wait(self, seconds, stop_event):
        if not math.isfinite(seconds):
            raise ValueError("Action wait must be finite")
        with self._lock:
            if self._closed:
                raise RuntimeError("Action timer is closed")
            if stop_event.is_set() or seconds <= 0:
                return stop_event.is_set()
            deadline = time.perf_counter() + seconds
            if self._handle is not None:
                coarse = seconds - 0.0015
                if coarse > 0.0005:
                    # Negative relative due time, in 100ns units; one-shot timer.
                    due = ctypes.c_longlong(-max(1, math.ceil(coarse * 10_000_000)))
                    if not self._kernel.SetWaitableTimer(self._handle, ctypes.byref(due), 0,
                                                        None, None, False):
                        raise ctypes.WinError(ctypes.get_last_error())
                    while not stop_event.is_set():
                        result = self._kernel.WaitForSingleObject(self._handle, 5)
                        if result == 0:  # WAIT_OBJECT_0
                            break
                        if result != 258:  # WAIT_TIMEOUT
                            raise ctypes.WinError(ctypes.get_last_error())
                    if stop_event.is_set():
                        return True
            else:
                while not stop_event.is_set():
                    coarse = deadline - time.perf_counter() - 0.0015
                    if coarse <= 0.0005:
                        break
                    if stop_event.wait(min(0.005, coarse)):
                        return True
            while not stop_event.is_set():
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    return False
                if remaining > 0.0005:
                    time.sleep(0)
            return True

    def close(self):
        with self._lock:
            try:
                if self._handle is not None:
                    if not self._kernel.CloseHandle(self._handle):
                        raise ctypes.WinError(ctypes.get_last_error())
                    self._handle = None
            finally:
                if self._timer_period_set and self._winmm is not None:
                    try:
                        self._winmm.timeEndPeriod(1)
                    except OSError:
                        pass
                    self._timer_period_set = False
                self._closed = True


class GeneralGameEnv(gym.Env):
    def __init__(self, obs_fps=5, action_fps=30, monitor_index=1,
                 *, stop_event=None, process_name=None,
                 crop_window=False, time_scale=1.0, mouse_scale="auto",
                 mouse_interp_hz=None, mouse_inertia=None):
        super().__init__()
        if obs_fps <= 0 or action_fps < obs_fps:
            raise ValueError("Expected action_fps >= obs_fps > 0")
        if not (math.isfinite(time_scale) and time_scale > 0):
            raise ValueError("Expected finite time_scale > 0")
        self.obs_fps = obs_fps
        self.action_fps = action_fps
        self.time_scale = float(time_scale)
        self.action_duration = (1 / action_fps) * self.time_scale
        self.crop_window = bool(crop_window)
        self.mouse_scale = parse_mouse_scale(mouse_scale)
        self._mouse_scaler = MouseScaler()
        self.mouse_interp_hz = resolve_mouse_interp_hz(mouse_interp_hz)
        self.mouse_inertia_enabled = resolve_mouse_inertia_enabled(value=mouse_inertia)
        self.mouse_substeps = compute_substep_count(self.action_duration, self.mouse_interp_hz)
        self.effective_mouse_interp_hz = self.mouse_substeps / self.action_duration
        self._last_mouse_velocity = (0.0, 0.0)
        self._last_crop_rect = None
        self._crop_warned = False
        self.max_frame_age_seconds = MAX_FRAME_AGE_SECONDS
        self._executing_realtime = False
        self._focus_wait_seconds = 0.0
        self._action_timer = None
        self.monitor_index = monitor_index
        self.observation_space = spaces.Box(low=0, high=255, shape=(1080, 1920, 3), dtype=np.uint8)
        self.active_keys = set()
        self.frame_buffer = None
        self.frame_num = 0
        self.frame_captured_monotonic = None
        self.frame_captured_at_unix = None
        self.frame_lock = threading.Lock()
        self.running = True
        self.stop_event = stop_event if stop_event is not None else threading.Event()
        self.capture_closed = threading.Event()
        self.capture_error = None
        self.capture_control = None
        self.game_hwnd = None
        self.game_pid = None
        self.process_name = process_name
        if self.crop_window:
            enable_dpi_awareness()
        try:
            self._init_capture()
        except BaseException:
            self.close()
            raise

    def _check_stop(self):
        if self.stop_event.is_set():
            raise KeyboardInterrupt
        if not self.running:
            raise RuntimeError("Environment is closed")

    def _wait(self, seconds):
        if self._executing_realtime and seconds > 0 and not self.stop_event.is_set():
            if self._action_timer is None:
                self._action_timer = ActionTimer()
            stopped = self._action_timer.wait(seconds, self.stop_event)
        else:
            stopped = self.stop_event.wait(max(0, seconds))
        if stopped:
            raise KeyboardInterrupt

    def _init_capture(self):
        from windows_capture import WindowsCapture, Frame, InternalCaptureControl
        capture = WindowsCapture(cursor_capture=True, monitor_index=self.monitor_index)

        @capture.event
        def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
            try:
                self._store_frame(frame.convert_to_bgr().frame_buffer)
            except Exception as exc:
                self._capture_failed(exc)

        @capture.event
        def on_closed():
            self.capture_closed.set()

        self.capture_control = capture.start_free_threaded()

    def _store_frame(self, frame):
        captured_monotonic, captured_at_unix = time.monotonic(), time.time()
        snapshot = frame.copy()
        with self.frame_lock:
            self.frame_buffer = snapshot
            self.frame_num += 1
            self.frame_captured_monotonic = captured_monotonic
            self.frame_captured_at_unix = captured_at_unix

    def _capture_failed(self, error):
        self.capture_error = error
        self.capture_closed.set()


    def _resolve_mouse_scale(self):
        if isinstance(self.mouse_scale, float):
            return (self.mouse_scale, self.mouse_scale)
        if not self.crop_window:
            return (1.0, 1.0)
        if self._last_crop_rect is not None:
            x0, y0, x1, y1 = self._last_crop_rect
            w, h = x1 - x0, y1 - y0
            if w > 0 and h > 0:
                return (w / MOUSE_REF_WIDTH, h / MOUSE_REF_HEIGHT)
        if self.game_hwnd:
            try:
                size = get_window_client_size(self.game_hwnd)
            except Exception:
                size = None
            if size is not None:
                return (size[0] / MOUSE_REF_WIDTH, size[1] / MOUSE_REF_HEIGHT)
        return (1.0, 1.0)

    def _scale_mouse_delta(self, dx, dy):
        scale_x, scale_y = self._resolve_mouse_scale()
        return self._mouse_scaler.scale(dx, dy, scale_x, scale_y)

    def _crop_observation(self, frame, metadata):
        if not self.crop_window or not self.game_hwnd:
            return frame, metadata
        try:
            rect = get_window_client_crop_rect(
                self.game_hwnd, frame.shape, monitor_index=self.monitor_index
            )
        except Exception as exc:
            if not self._crop_warned:
                self._crop_warned = True
                print(f"Window crop failed ({exc}); using full monitor frame.", flush=True)
            return frame, metadata
        if rect is None:
            if not self._crop_warned:
                self._crop_warned = True
                print(
                    f"Window client area is unavailable on monitor {self.monitor_index} "
                    "(minimized or on another display); using full monitor frame.",
                    flush=True,
                )
            return frame, metadata
        self._crop_warned = False
        if rect != self._last_crop_rect:
            self._last_crop_rect = rect
            x0, y0, x1, y1 = rect
            scale_info = ""
            if self.mouse_scale == "auto":
                sx = (x1 - x0) / MOUSE_REF_WIDTH
                sy = (y1 - y0) / MOUSE_REF_HEIGHT
                scale_info = f", mouse_scale={sx:.3f}x{sy:.3f}"
            print(
                f"Window crop rect: ({x0}, {y0})-({x1}, {y1}) "
                f"({x1 - x0}x{y1 - y0} -> 1280x720{scale_info})",
                flush=True,
            )
        cropped = crop_frame_to_rect(frame, rect)
        metadata["observation_crop_rect"] = list(rect)
        return cropped, metadata

    def _get_obs(self):
        return self._read_observation()[0]

    def _read_observation(self, *, check_age=True, after_frame_id=None,
                          captured_after=None, on_stale=None):
        self._check_stop()
        timeout = 10 if after_frame_id is None else self.max_frame_age_seconds
        deadline = time.monotonic() + timeout
        stale_reported = False
        while True:
            self._check_stop()
            if self.capture_error is not None:
                raise RuntimeError(f"Screen capture failed: {self.capture_error}") from self.capture_error
            if self.capture_closed.is_set():
                raise RuntimeError("Screen capture closed")
            stale_age = None
            raw_frame = None
            metadata = None
            with self.frame_lock:
                if (self.frame_buffer is not None and
                        (after_frame_id is None or self.frame_num > after_frame_id) and
                        (captured_after is None or
                         (self.frame_captured_monotonic is not None and
                          self.frame_captured_monotonic >= captured_after))):
                    captured = self.frame_captured_monotonic
                    if captured is None or self.frame_captured_at_unix is None:
                        raise RuntimeError("Screen capture frame has no capture timestamp")
                    age = max(0, time.monotonic() - captured)
                    if check_age and age > self.max_frame_age_seconds:
                        stale_age = age
                    else:
                        raw_frame = self.frame_buffer.copy()
                        metadata = {
                            "observation_captured_at_unix": self.frame_captured_at_unix,
                            "observation_frame_id": self.frame_num,
                            "observation_age_ms": age * 1000,
                        }
            if raw_frame is not None:
                return self._crop_observation(raw_frame, metadata)
            if stale_age is not None and not stale_reported:
                stale_reported = True
                if on_stale is not None:
                    on_stale()
                print(f"Screen capture frame is stale ({stale_age:.3f}s old); "
                      f"waiting up to {timeout:g}s for a fresh frame", flush=True)
            if time.monotonic() >= deadline:
                raise RuntimeError(f"No fresh screenshot received within {timeout:g} seconds")
            self._wait(0.01)

    def observe(self):
        """Return the newest healthy game frame and its capture timestamps."""
        self._check_stop()
        focus_changed = self.refocus_game_window() is True
        while True:
            focus_changed = (self._assert_game_focus() is True) or focus_changed
            after_frame_id = None
            captured_after = None
            if focus_changed:
                captured_after = time.monotonic()
                with self.frame_lock:
                    after_frame_id = self.frame_num
            observation = self._read_observation(after_frame_id=after_frame_id,
                                                 captured_after=captured_after,
                                                 on_stale=self._execute_no_op_action)
            if self._assert_game_focus() is not True:
                return observation
            # A frame taken before a manual switch back may show another app.
            focus_changed = True

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._check_stop()
        self._mouse_scaler.reset()
        self._last_mouse_velocity = (0.0, 0.0)
        self._execute_no_op_action()
        if self.process_name:
            self._attach_game()
            self.refocus_game_window()
        import win32gui
        import win32process
        if not self.process_name:
            self.game_hwnd = win32gui.GetForegroundWindow()
            _, self.game_pid = win32process.GetWindowThreadProcessId(self.game_hwnd)
        if ctypes.windll.user32.GetKeyState(0x14) & 1:
            self.active_keys.add("capslock")
            try:
                self._set_key("capslock", True)
            finally:
                self._release_keys({"capslock"})
        self._set_key('shift', False)
        self._set_key('alt', False)
        if self.process_name:
            # Discard the terminal frame captured before focusing the game.
            with self.frame_lock:
                self.frame_buffer = None
        return self._get_obs()


    def _attach_game(self):
        import psutil
        import win32gui
        import win32process

        processes = {}
        for process in psutil.process_iter(['name']):
            try:
                if (process.info['name'] or '').casefold() == self.process_name.casefold():
                    processes[process.pid] = process
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        windows = []

        def collect(hwnd, _):
            if win32gui.IsWindowVisible(hwnd):
                _, pid = win32process.GetWindowThreadProcessId(hwnd)
                if pid in processes:
                    windows.append((pid, hwnd))
            return True

        win32gui.EnumWindows(collect, None)
        if not windows:
            raise RuntimeError(f"No visible window for running game process {self.process_name!r}")
        if len({pid for pid, _ in windows}) > 1:
            raise RuntimeError(f"Multiple games match {self.process_name!r}; keep only one instance open")

        def _client_area(entry):
            try:
                l, t, r, b = win32gui.GetClientRect(entry[1])
                return max(0, r - l) * max(0, b - t)
            except Exception:
                return 0

        self.game_pid, self.game_hwnd = max(windows, key=_client_area) if len(windows) > 1 else windows[0]
        print(f"Attached to {self.process_name} (PID {self.game_pid})", flush=True)

    def refocus_game_window(self):
        self._check_stop()
        if self.game_hwnd:
            import pywintypes
            import win32gui
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() != self.game_hwnd:
                if win32gui.IsIconic(self.game_hwnd):
                    import win32con
                    win32gui.ShowWindow(self.game_hwnd, win32con.SW_RESTORE)
                focus_error = None
                try:
                    win32gui.SetForegroundWindow(self.game_hwnd)
                except pywintypes.error as exc:
                    # Windows may deny foreground activation even for a valid HWND.
                    focus_error = exc
                # Activation of another thread's window is asynchronous. Do not
                # interpret an immediate foreground check as a failed request.
                if self._wait_for_game_focus(2):
                    return True
                print("Could not focus the game automatically; switch to it within 10s "
                      "with Alt+Tab or a click. (Ctrl+F12 stops)", flush=True)
                if self._wait_for_game_focus(10):
                    return True
                foreground = win32gui.GetForegroundWindow()
                raise RuntimeError(
                    f"Unable to focus the game window: target HWND={self.game_hwnd}, "
                    f"title={win32gui.GetWindowText(self.game_hwnd)!r}; "
                    f"foreground HWND={foreground}, "
                    f"title={win32gui.GetWindowText(foreground)!r}. "
                    "Switch to the game when prompted, or rerun with --start-delay 5."
                ) from focus_error
        return False

    def _assert_game_focus(self):
        """Allow ten seconds to switch back, with held inputs released."""
        self._check_stop()
        if self.game_hwnd:
            import win32gui
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() != self.game_hwnd:
                held_keys = self.active_keys.copy()
                started = time.perf_counter()
                while True:
                    self._execute_no_op_action()
                    print("Game lost focus; input paused. Switch back within 10s. "
                          "(Ctrl+F12 stops)", flush=True)
                    if not self._wait_for_game_focus(10):
                        raise RuntimeError("Game focus was lost for 10 seconds; aborting input")
                    # Restore even a partly pressed slice before its caller
                    # resumes. Recheck each press in case focus is lost again.
                    for key in held_keys:
                        self._check_stop()
                        if (not win32gui.IsWindow(self.game_hwnd) or
                                win32gui.GetForegroundWindow() != self.game_hwnd):
                            break
                        self.active_keys.add(key)
                        self._set_key(key, True)
                    else:
                        break
                self._focus_wait_seconds += time.perf_counter() - started
                print("Game focus restored; resuming.", flush=True)
                return True
        return False

    def _wait_for_game_focus(self, timeout):
        import win32gui
        deadline = time.monotonic() + timeout
        while True:
            self._check_stop()
            if not win32gui.IsWindow(self.game_hwnd):
                raise RuntimeError("The selected game window has closed")
            if win32gui.GetForegroundWindow() == self.game_hwnd:
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._wait(min(0.05, remaining))

    def step(self, action, *, keep_inputs=None):
        """Execute every slice of one batch, optionally keeping inputs held.

        No observation is captured here; the coordinator in run.py takes its
        own frames. Only the action worker owns input state while a batch is
        executing. keep_inputs is called only after every slice succeeds; if
        it is absent or returns False, all inputs are released here.
        """
        retain_inputs = False
        self._last_mouse_velocity = (0.0, 0.0)
        try:
            self._assert_game_focus()
            self._executing_realtime = True
            for slice_action in action:
                self._execute_one_step(slice_action)
            self._check_realtime_input()
            if keep_inputs is not None:
                retain_inputs = bool(keep_inputs())
        finally:
            self._executing_realtime = False
            if not retain_inputs:
                self._execute_no_op_action()

    def _set_key(self, key, pressed):
        if key in MOUSE_BUTTON_MAPPING:
            result = inputs.set_mouse_button(MOUSE_BUTTON_MAPPING[key], pressed)
        else:
            result = inputs.set_key(key.lower(), pressed)
        if result is False or result is None:
            raise RuntimeError(f"Input {'press' if pressed else 'release'} failed for {key!r}")
        return result

    def send_mouse_delta(self, dx, dy):
        """Send one relative mouse delta after checking stop and game focus."""
        if dx or dy:
            self._check_realtime_input()
            result = inputs.move_mouse(int(dx), int(dy))
            if result is False or result is None:
                raise RuntimeError("Input mouse movement failed")

    def create_mouse_inertia(self):
        """Build an exponential inertia decay model from the latest slice velocity."""
        if not self.mouse_inertia_enabled:
            return None
        vx, vy = self._last_mouse_velocity
        if vx == 0.0 and vy == 0.0:
            return None
        return MouseInertiaDecay(vx, vy)

    def _check_realtime_input(self):
        self._check_stop()
        if self._executing_realtime:
            self._assert_game_focus()

    def _execute_one_step(self, action):
        self._check_realtime_input()
        mouse, keys = action
        if (len(mouse) != 3 or any(isinstance(value, bool) or not isinstance(value, Integral)
                                   for value in mouse) or
                abs(mouse[0]) > 10_000 or abs(mouse[1]) > 10_000 or abs(mouse[2]) > 120):
            raise ValueError("Action mouse values must be bounded integers: dx/dy <= 10000, wheel <= 120")
        started = time.perf_counter()
        focus_wait_before = self._focus_wait_seconds
        desired = {key if key in MOUSE_BUTTON_MAPPING else key.lower() for key in keys}
        # Reserve the stop chord for the operator.
        if desired & {"ctrl", "ctrlleft", "ctrlright"}:
            desired.discard("f12")
        self._release_keys(self.active_keys - desired)
        # Real-time handoffs preserve held keys/buttons without sending a new
        # down event. Paused callers retain their existing repeat behavior.
        press_keys = desired - self.active_keys if self._executing_realtime else desired
        for key in press_keys:
            self._check_realtime_input()
            self.active_keys.add(key)
            self._set_key(key, True)
        x, y, wheel = mouse
        self._check_realtime_input()
        sx, sy = self._scale_mouse_delta(x, y) if (x or y) else (0, 0)
        if wheel:
            self._check_realtime_input()
            result = inputs.scroll(clicks=int(wheel))
            if result is False or result is None:
                raise RuntimeError("Input mouse wheel failed")
        if sx or sy:
            self._last_mouse_velocity = (sx / self.action_duration, sy / self.action_duration)
            if self.mouse_substeps > 1:
                sub_xs = split_mouse_substeps(sx, self.mouse_substeps)
                sub_ys = split_mouse_substeps(sy, self.mouse_substeps)
                for idx, (sub_dx, sub_dy) in enumerate(zip(sub_xs, sub_ys)):
                    self._check_realtime_input()
                    if sub_dx or sub_dy:
                        self.send_mouse_delta(sub_dx, sub_dy)
                    sub_deadline = (started
                                    + self.action_duration * ((idx + 1) / self.mouse_substeps)
                                    + self._focus_wait_seconds - focus_wait_before)
                    self._wait(sub_deadline - time.perf_counter())
                return
            self.send_mouse_delta(sx, sy)
        else:
            self._last_mouse_velocity = (0.0, 0.0)
        # Each slice gets its own duration. Scheduler lateness must not abort
        # the batch or squeeze its remaining slices into an expired deadline.
        deadline = (started + self.action_duration
                    + self._focus_wait_seconds - focus_wait_before)
        self._wait(deadline - time.perf_counter())

    def _release_keys(self, keys):
        failures = {}
        for key in list(keys):
            for _ in range(3):
                try:
                    if self._set_key(key, False) is False:
                        raise RuntimeError(f"Input release failed for {key!r}")
                except Exception as exc:
                    failures[key] = exc
                else:
                    self.active_keys.discard(key)
                    failures.pop(key, None)
                    break
        if failures:
            raise RuntimeError(f"Failed to release inputs: {', '.join(sorted(failures))}") from next(iter(failures.values()))

    def _execute_no_op_action(self):
        self._release_keys(self.active_keys)


    def close(self):
        self.running = False
        try:
            try:
                self._execute_no_op_action()
            finally:
                if self._action_timer is not None:
                    self._action_timer.close()
                    self._action_timer = None
        finally:
            if self.capture_control is not None:
                self.capture_control.stop()
                self.capture_control = None
