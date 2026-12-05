"""Window client-area cropping helpers for monitor captures."""

import ctypes
from ctypes import wintypes
import math
import sys

MOUSE_REF_WIDTH = 1920.0
MOUSE_REF_HEIGHT = 1080.0


def parse_mouse_scale(value):
    """Parse ``--mouse-scale`` ('auto' or a positive finite float)."""
    if isinstance(value, bool):
        raise ValueError("mouse_scale must be 'auto' or a finite number > 0")
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "auto":
            return "auto"
        try:
            parsed = float(text)
        except ValueError as exc:
            raise ValueError("mouse_scale must be 'auto' or a finite number > 0") from exc
    elif isinstance(value, (int, float)):
        parsed = float(value)
    else:
        raise ValueError("mouse_scale must be 'auto' or a finite number > 0")
    if not (math.isfinite(parsed) and parsed > 0):
        raise ValueError("mouse_scale must be 'auto' or a finite number > 0")
    return parsed


class MouseScaler:
    """Sub-pixel residual accumulator for scaled relative mouse deltas."""

    def __init__(self):
        self.rem_x = 0.0
        self.rem_y = 0.0

    def reset(self):
        self.rem_x = 0.0
        self.rem_y = 0.0

    def _scale_axis(self, delta, factor, rem):
        if delta == 0:
            return 0, rem
        if factor == 1.0 and rem == 0.0:
            return int(delta), 0.0
        total = delta * factor + rem
        out = int(round(total))
        return out, total - out

    def scale(self, dx, dy, scale_x, scale_y):
        out_x, self.rem_x = self._scale_axis(dx, scale_x, self.rem_x)
        out_y, self.rem_y = self._scale_axis(dy, scale_y, self.rem_y)
        return out_x, out_y


def enable_dpi_awareness():
    """Enable Per-Monitor V2 DPI awareness on Windows so Win32 rects match physical pixels."""
    if sys.platform != "win32":
        return False
    try:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.SetProcessDpiAwarenessContext.argtypes = [wintypes.HANDLE]
        user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = (DPI_AWARENESS_CONTEXT)-4
        if user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):
            return True
    except (AttributeError, OSError):
        pass
    try:
        shcore = ctypes.WinDLL("shcore", use_last_error=True)
        shcore.SetProcessDpiAwareness.argtypes = [ctypes.c_int]
        shcore.SetProcessDpiAwareness.restype = ctypes.c_long
        # PROCESS_PER_MONITOR_DPI_AWARE = 2; S_OK (0) or E_ACCESSDENIED (already set)
        hr = shcore.SetProcessDpiAwareness(2)
        return hr == 0
    except (AttributeError, OSError):
        return False


def compute_client_crop_rect(client_screen_rect, monitor_rect, frame_shape):
    """Map a screen-space client rect onto clamped monitor-local frame pixel bounds.

    Returns ``(x0, y0, x1, y1)`` in pixel coordinates relative to ``frame_shape``,
    or ``None`` if the rect is invalid, minimized, or outside the captured monitor.
    """
    if frame_shape is None or len(frame_shape) < 2:
        return None
    frame_h, frame_w = int(frame_shape[0]), int(frame_shape[1])
    if frame_w <= 0 or frame_h <= 0:
        return None

    left, top, right, bottom = client_screen_rect
    mon_left, mon_top, mon_right, mon_bottom = monitor_rect
    mon_w = mon_right - mon_left
    mon_h = mon_bottom - mon_top
    if mon_w <= 0 or mon_h <= 0 or right <= left or bottom <= top:
        return None

    scale_x = frame_w / mon_w
    scale_y = frame_h / mon_h
    x0 = max(0, min(frame_w, int(round((left - mon_left) * scale_x))))
    y0 = max(0, min(frame_h, int(round((top - mon_top) * scale_y))))
    x1 = max(0, min(frame_w, int(round((right - mon_left) * scale_x))))
    y1 = max(0, min(frame_h, int(round((bottom - mon_top) * scale_y))))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def crop_frame_to_rect(frame, rect):
    """Return a contiguous cropped view copy for ``rect``, or ``frame`` when ``rect`` is None."""
    if rect is None:
        return frame
    x0, y0, x1, y1 = rect
    return frame[y0:y1, x0:x1].copy()


def get_monitor_rect(monitor_index, hwnd=None, frame_shape=None):
    """Resolve virtual-desktop monitor coordinates for 1-based ``monitor_index``."""
    try:
        import win32api
        import win32con
    except ImportError:
        win32api = None
        win32con = None

    if win32api is not None:
        try:
            monitors = win32api.EnumDisplayMonitors()
            if 1 <= monitor_index <= len(monitors):
                hmon = monitors[monitor_index - 1][0]
                return tuple(win32api.GetMonitorInfo(hmon)["Monitor"])
        except Exception:
            pass
        if hwnd:
            try:
                hmon = win32api.MonitorFromWindow(hwnd, win32con.MONITOR_DEFAULTTONEAREST)
                return tuple(win32api.GetMonitorInfo(hmon)["Monitor"])
            except Exception:
                pass

    if frame_shape is not None and len(frame_shape) >= 2:
        return (0, 0, int(frame_shape[1]), int(frame_shape[0]))
    return None


def get_window_client_size(hwnd):
    """Return ``(width, height)`` of ``hwnd``'s Win32 client area, or ``None`` if unavailable."""
    if not hwnd:
        return None
    import win32gui

    if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        return None
    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
    if cr <= cl or cb <= ct:
        return None
    return (cr - cl, cb - ct)


def get_window_client_crop_rect(hwnd, frame_shape, monitor_index=1):
    """Query Win32 client area (`GetClientRect` + `ClientToScreen`) in frame pixel coords."""
    if not hwnd:
        return None
    import win32gui

    if not win32gui.IsWindow(hwnd) or win32gui.IsIconic(hwnd):
        return None
    cl, ct, cr, cb = win32gui.GetClientRect(hwnd)
    if cr <= cl or cb <= ct:
        return None
    left, top = win32gui.ClientToScreen(hwnd, (cl, ct))
    right, bottom = win32gui.ClientToScreen(hwnd, (cr, cb))
    monitor_rect = get_monitor_rect(monitor_index, hwnd=hwnd, frame_shape=frame_shape)
    if monitor_rect is None:
        return None
    return compute_client_crop_rect((left, top, right, bottom), monitor_rect, frame_shape)
