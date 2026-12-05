"""Command line, prompt loading, and startup for the evaluation loop."""

import argparse
from datetime import datetime
import math
from pathlib import Path

from lumine2_client.config import CONFIG_PATH, apply_config
from lumine2_client.env.mouse_motion import (
    MIN_HANDOFF_GRACE_SECONDS,
    compute_handoff_grace_seconds,
    compute_substep_count,
    resolve_mouse_inertia_enabled,
    resolve_mouse_interp_hz,
    resolve_smooth_handoff_enabled,
)
from lumine2_client.env.stop_hotkey import StopController
from lumine2_client.env.window_crop import parse_mouse_scale
from lumine2_client.model.action_protocol import ACTION_FPS, NUM_CHUNK, OBS_FPS
from lumine2_client.model.interruptible import InterruptibleModel
from lumine2_client.paths import PROMPT_ROOT


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Manually open a game and run real-time evaluation. Press Ctrl+F12 to stop.")
    parser.add_argument("--instruction",
                        help="Task instruction; overrides games.<game>.instruction and "
                             "default_instruction in config.json")
    parser.add_argument("--process-name",
                        help="Running game executable name, e.g. GTA5.exe (used to focus the game window); "
                             "overrides games.<game>.process_name in config.json")
    parser.add_argument("--game", help="Prompt name in prompts/games/; omit to choose interactively")
    parser.add_argument("--start-delay", type=float, default=5,
                        help="Seconds before focusing/controlling the game (default: %(default)s)")
    parser.add_argument("--monitor-index", type=int, default=1)
    parser.add_argument("--crop-window", action="store_true",
                        help="Crop captured monitor frames to the target window's client area "
                             "(GetClientRect + ClientToScreen) before resizing to 720p; "
                             "omit to capture the full monitor")
    parser.add_argument("--time-scale", type=float, default=1.0,
                        help="Multiplier for each 33ms action slice duration (default: %(default)s; "
                             "increase e.g. 1.5-2.0 when inference exceeds 200ms)")
    parser.add_argument("--mouse-scale", default="auto",
                        help="Mouse dx/dy scale factor or 'auto' (default: %(default)s; "
                             "with --crop-window, 'auto' uses client_w/1920 and client_h/1080; "
                             "otherwise 1.0)")
    parser.add_argument("--no-mouse-inertia", action="store_true",
                        help="Disable exponential mouse inertia decay while waiting for the next "
                             "inference batch (also controllable via LUMINE_MOUSE_INERTIA=0)")
    parser.add_argument("--max-steps", type=int, default=0, help="0 runs until Ctrl+F12")
    parser.add_argument("--execution-data-path", type=Path)
    parser.add_argument("--config", type=Path,
                        help=f"JSON config file (default: {CONFIG_PATH.name} in the client directory)")
    args = parser.parse_args(argv)
    if args.process_name is not None:
        args.process_name = args.process_name.strip()
        if not args.process_name:
            parser.error("--process-name must not be empty")
    if args.instruction is not None and not args.instruction.strip():
        parser.error("--instruction must not be empty")
    if not 0 <= args.start_delay < float("inf"):
        parser.error("--start-delay must be finite and >= 0")
    if args.monitor_index < 1 or args.max_steps < 0:
        parser.error("--monitor-index must be >= 1 and --max-steps must be >= 0")
    if not (math.isfinite(args.time_scale) and args.time_scale > 0):
        parser.error("--time-scale must be finite and > 0")
    try:
        args.mouse_scale = parse_mouse_scale(args.mouse_scale)
    except ValueError as exc:
        parser.error(f"--mouse-scale: {exc}")
    return args


# prompts/games/<game>.txt holds everything up to the mode section and is shared by
# both modes; prompts/modes/<mode>[.en].txt supplies the mode-specific ending.
# Games whose name ends in "_en" (or "-en") use the English mode endings.
GAME_ROOT = PROMPT_ROOT / "games"
MODE_ROOT = PROMPT_ROOT / "modes"


def prompt_language(game):
    """Prompt language: "en" for games named "*_en" (or "*-en"), otherwise "zh"."""
    return "en" if game.endswith(("_en", "-en")) else "zh"


def list_games():
    """Prompt names in prompts/games/, which are also the game names in config.json."""
    return sorted((path.stem for path in GAME_ROOT.glob("*.txt")), key=str.casefold)


def select_game(args, games):
    """Resolve --game, or ask for it, before connecting to the model server."""
    if not games:
        raise ValueError(f"No game prompts found in {GAME_ROOT}")
    if args.game is None:
        print(f"Select a game prompt ({GAME_ROOT}):", flush=True)
        for index, game in enumerate(games, 1):
            print(f"  {index}. {game}")
        while True:
            try:
                choice = input("Enter a game number or full game name: ").strip()
            except EOFError as exc:
                raise ValueError("Cannot choose interactively; pass --game with a prompt name.") from exc
            if choice in games:
                args.game = choice
                break
            if choice.isdecimal() and 1 <= int(choice) <= len(games):
                args.game = games[int(choice) - 1]
                break
            print("Invalid choice; enter a number or full game name from the list.", flush=True)
    if args.game not in games:
        raise ValueError(f"No prompt for game {args.game!r}; omit --game to list and choose one.")
    return args.game


def load_prompt(game, mode):
    """Join the shared game prompt with the ending for the server-selected mode."""
    game_path = GAME_ROOT / f"{game}.txt"
    suffix = "" if prompt_language(game) == "zh" else f".{prompt_language(game)}"
    mode_path = MODE_ROOT / f"{mode}{suffix}.txt"
    body = game_path.read_text(encoding="utf-8-sig").rstrip()
    if not body:
        raise ValueError(f"Empty system prompt: {game_path}")
    ending = mode_path.read_text(encoding="utf-8-sig").strip()
    print(f"Using game prompt ({mode} mode): {game_path} + {mode_path.name}", flush=True)
    return body + "\n\n" + ending


def build_system_prompt(template, instruction, history_rounds=None):
    """Fill the runtime placeholders of a complete system prompt template."""
    if "<instruction>" not in template:
        raise ValueError("System prompt template is missing the <instruction> placeholder")
    if "<history_rounds>" in template:
        if history_rounds is None:
            raise ValueError("Template contains <history_rounds>, but the server did not report reasoning_history_rounds")
        template = template.replace("<history_rounds>", str(history_rounds))
    return template.replace("<instruction>", instruction)


def run_evaluation(run_loop, argv=None):
    args = parse_args(argv)
    games = list_games()
    select_game(args, games)
    apply_config(args, games)
    print(f"Instruction: {args.instruction}", flush=True)
    print(f"Keys released at batch handoff: {', '.join(sorted(args.handoff_release_keys)) or '(none)'}", flush=True)
    if args.crop_window:
        if args.process_name:
            print(f"Window crop: enabled (client area of {args.process_name} -> 1280x720)", flush=True)
        else:
            print("Window crop: enabled (client area of active game window -> 1280x720; "
                  "pass --process-name to target a specific process)", flush=True)
    if args.time_scale != 1.0:
        slice_ms = (1000.0 / ACTION_FPS) * args.time_scale
        print(f"Action time scale: {args.time_scale:g}x ({slice_ms:.2f} ms/slice)", flush=True)
    if args.mouse_scale == "auto" and args.crop_window:
        print("Mouse scale: auto (client_w/1920 x client_h/1080)", flush=True)
    elif args.mouse_scale != "auto" and args.mouse_scale != 1.0:
        print(f"Mouse scale: {args.mouse_scale:g}x (manual)", flush=True)
    mouse_interp_hz = resolve_mouse_interp_hz()
    mouse_inertia_enabled = resolve_mouse_inertia_enabled(cli_disable=args.no_mouse_inertia)
    smooth_handoff_enabled = resolve_smooth_handoff_enabled()
    slice_duration = (1.0 / ACTION_FPS) * args.time_scale
    batch_duration = NUM_CHUNK * slice_duration
    grace_duration = (
        compute_handoff_grace_seconds(batch_duration)
        if smooth_handoff_enabled
        else MIN_HANDOFF_GRACE_SECONDS
    )
    substeps = compute_substep_count(slice_duration, mouse_interp_hz)
    effective_hz = substeps / slice_duration
    print(
        f"Playback config: time_scale={args.time_scale:g}x, slice_ms={slice_duration * 1000:.1f}, "
        f"batch_ms={batch_duration * 1000:.1f}, grace_ms={grace_duration * 1000:.1f}, "
        f"smooth_handoff={'on' if smooth_handoff_enabled else 'off'}, "
        f"mouse_interp_hz={effective_hz:.1f} ({substeps} substeps/slice), "
        f"mouse_inertia={'on' if mouse_inertia_enabled else 'off'}",
        flush=True,
    )
    from lumine2_client.env.game_env import GeneralGameEnv
    from lumine2_client.model.client import make_model_client
    save_path = args.execution_data_path or Path(
        f"execution_data/general_game_async_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Execution log: {save_path.resolve()}", flush=True)
    print("Press Ctrl+F12 to stop at any time (Ctrl+C also works).", flush=True)
    try:
        with StopController() as stop, make_model_client() as client:
            server_config = stop.call(client.check_server_config, log_path=save_path)
            prompt = load_prompt(args.game, client.mode)
            system_prompt = build_system_prompt(
                prompt, args.instruction, server_config.get("reasoning_history_rounds"))
            model = InterruptibleModel(client, stop)
            # Reset before the countdown so server setup cannot consume switch time.
            model.reset()
            if args.process_name:
                print(f"Model ready; focusing game process {args.process_name} in {args.start_delay:g}s.", flush=True)
            else:
                print(f"Model ready; switch to the open game within {args.start_delay:g}s.", flush=True)
            stop.wait(args.start_delay)
            game = GeneralGameEnv(obs_fps=OBS_FPS, action_fps=ACTION_FPS,
                                  monitor_index=args.monitor_index, stop_event=stop.event,
                                  process_name=args.process_name,
                                  crop_window=args.crop_window,
                                  time_scale=args.time_scale,
                                  mouse_scale=args.mouse_scale,
                                  mouse_interp_hz=mouse_interp_hz,
                                  mouse_inertia=mouse_inertia_enabled)
            try:
                with save_path.open("a", encoding="utf-8") as fout:
                    run_loop(game, model, args, fout, system_prompt=system_prompt)
            finally:
                game.close()
    except KeyboardInterrupt:
        print("Stopped. Model-controlled keys and mouse buttons released.", flush=True)
