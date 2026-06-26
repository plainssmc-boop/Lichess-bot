#!/usr/bin/env python3
"""
JustinBot Ultimate - Full bot with extensive self-learning, anti-blunder, protection,
pawn-push hard restriction for files a,b,g,h until after fullmove 6, king safety,
immediate punishments for hanging/undefended pieces, postgame PGN-based corrective learning,
rolling recent-games buffer (last 5 games) for Leela-like training from recent self-play,
auto-rematch after game end (3s) with improved scope handling, and many heuristics.

Set TOKEN to your lichess bot token before running.
Install dependencies: pip install python-chess berserk numpy requests
"""

import os
import time
import io
import json
import datetime
import threading
import traceback
from pathlib import Path
import random
import math
import collections
import shutil

import requests
import chess
import chess.pgn
import numpy as np
from berserk import TokenSession, Client

# Standard Polyglot support from python-chess: opening books and Zobrist keys.
try:
    import chess.polyglot
    POLYGLOT_AVAILABLE = True
except Exception:
    POLYGLOT_AVAILABLE = False

# Optional engine import (python-chess)
try:
    import chess.engine
    chess_engine_available = True
except Exception:
    chess_engine_available = False

# -------------------------
# Configuration
# -------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config.yml"

DEFAULT_BOT_SETTINGS = {
    "token": "",
    "url": "https://lichess.org/",
    "challenge": {
        "variants": ["standard"],
        "time_controls": ["rapid", "classical"],
        "modes": ["casual", "rated"],
        "accept_bot": True,
        "only_bot": False,
        "min_increment": 0,
        "max_increment": 20,
        "min_base": 0,
        "max_base": 1800,
        "min_days": 1,
        "max_days": 14,
    },
}

def strip_config_comment(line):
    in_single = False
    in_double = False
    for idx, ch in enumerate(line):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return line[:idx]
    return line

def parse_config_scalar(raw):
    val = strip_config_comment(str(raw)).strip()
    if val == "":
        return ""
    if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
        return val[1:-1]
    lowered = val.lower()
    if lowered == "true":
        return True
    if lowered == "false":
        return False
    if lowered in ("none", "null"):
        return None
    try:
        if "." in val:
            return float(val)
        return int(val)
    except Exception:
        return val

def merge_settings(defaults, overrides):
    merged = dict(defaults)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            child = dict(merged[key])
            child.update(value)
            merged[key] = child
        else:
            merged[key] = value
    return merged

def load_bot_settings():
    settings = {
        "token": DEFAULT_BOT_SETTINGS["token"],
        "url": DEFAULT_BOT_SETTINGS["url"],
        "challenge": dict(DEFAULT_BOT_SETTINGS["challenge"]),
    }
    if not CONFIG_PATH.exists():
        return settings

    parsed = {}
    current_section = None
    current_list_key = None
    try:
        for raw_line in CONFIG_PATH.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            clean = strip_config_comment(raw_line).rstrip()
            if not clean.strip():
                continue
            indent = len(clean) - len(clean.lstrip(" "))
            stripped = clean.strip()

            if indent == 0 and ":" in stripped:
                key, raw_value = stripped.split(":", 1)
                key = key.strip()
                raw_value = raw_value.strip()
                current_section = key
                current_list_key = None
                if raw_value:
                    parsed[key] = parse_config_scalar(raw_value)
                else:
                    parsed.setdefault(key, {})
                continue

            if current_section is None:
                continue

            if indent == 2 and ":" in stripped:
                key, raw_value = stripped.split(":", 1)
                key = key.strip()
                raw_value = raw_value.strip()
                section = parsed.setdefault(current_section, {})
                if raw_value:
                    section[key] = parse_config_scalar(raw_value)
                    current_list_key = None
                else:
                    section[key] = []
                    current_list_key = key
                continue

            if indent >= 4 and stripped.startswith("-") and current_list_key:
                section = parsed.setdefault(current_section, {})
                section.setdefault(current_list_key, [])
                section[current_list_key].append(parse_config_scalar(stripped[1:].strip()))
    except Exception as e:
        print(f"[CONFIG] Failed to parse {CONFIG_PATH}: {e}; using defaults.")
        return settings

    if parsed.get("token"):
        settings["token"] = str(parsed.get("token", "")).strip().strip('"').strip("'")
    if parsed.get("url"):
        settings["url"] = str(parsed.get("url", settings["url"]))
    if isinstance(parsed.get("challenge"), dict):
        settings["challenge"] = merge_settings(settings["challenge"], parsed["challenge"])

    # Enforce the requested challenge classes even if config is edited later.
    allowed = [str(x).lower() for x in settings["challenge"].get("time_controls", [])]
    settings["challenge"]["time_controls"] = [tc for tc in allowed if tc in ("rapid", "classical")]
    if not settings["challenge"]["time_controls"]:
        settings["challenge"]["time_controls"] = ["rapid", "classical"]
    return settings

def load_lichess_token():
    token = os.getenv("LICHESS_TOKEN") or os.getenv("TOKEN")
    if token:
        return token.strip().strip('"').strip("'")
    try:
        if CONFIG_PATH.exists():
            for line in CONFIG_PATH.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped.startswith("token:"):
                    raw = stripped.split(":", 1)[1].split("#", 1)[0].strip()
                    return raw.strip('"').strip("'")
    except Exception:
        pass
    return ""

BOT_SETTINGS = load_bot_settings()
TOKEN = (os.getenv("LICHESS_TOKEN") or os.getenv("TOKEN") or BOT_SETTINGS.get("token") or load_lichess_token()).strip().strip('"').strip("'")
PGN_SAVE_DIR = PROJECT_ROOT / "game_records"
os.makedirs(PGN_SAVE_DIR, exist_ok=True)

NN_WEIGHTS_FILE = PROJECT_ROOT / "nn_weights.npz"
REPLAY_FILE = PROJECT_ROOT / "replay_buffer.jsonl"
BLUNDER_LOG = PROJECT_ROOT / "blunder_log.jsonl"

WEIGHTS_LOCK = threading.RLock()
REPLAY_LOCK = threading.Lock()
OPENING_LOCK = threading.Lock()
EPSILON_LOCK = threading.Lock()
ENGINE_LOCK = threading.Lock()
LIVE_MOVE_LOCK = threading.Lock()
PRESEARCH_LOCK = threading.RLock()

OPENING_FREQ = {}

# Engine settings (optional)
ENGINE_PATHS = [
    "stockfish",
    "/usr/bin/stockfish",
    "C:\\Program Files\\Stockfish\\stockfish.exe",
    "C:\\Program Files (x86)\\Stockfish\\stockfish.exe"
]
ENGINE = None
ENGINE_AVAILABLE = False

# Polyglot opening book readers are opened lazily on first lookup.
POLYGLOT_READERS = []
POLYGLOT_BOOK_PATHS = []
POLYGLOT_INIT_DONE = False
POLYGLOT_LOCK = threading.RLock()

# -------------------------
# Postgame learning configuration (Option B)
# -------------------------
BLUNDER_REASONS_FILE = PROJECT_ROOT / "blunder_reasons.json"

# -------------------------
# Recent-games rolling buffer (Leela-like small dataset)
# -------------------------
RECENT_GAMES_FILE = PROJECT_ROOT / "recent_games.jsonl"
RECENT_GAMES_LOCK = threading.Lock()

# -------------------------
# Lichess API Setup
# -------------------------
session = TokenSession(TOKEN)
client = Client(session=session)

try:
    BOT_INFO = client.account.get()
    BOT_ID = BOT_INFO.get("id")
    print(f"[BOOT] Bot account id: {BOT_ID}")
except Exception as e:
    BOT_INFO = {}
    BOT_ID = None
    print(f"[BOOT] Could not fetch bot account info: {e}")
    traceback.print_exc()

# -------------------------
# Globals
# -------------------------
GAME_STATE = {}
TRAIN_THREAD_RUNNING = True

KILLER1 = {}
KILLER2 = {}
HISTORY_HEUR = {}
TT = {}
EVAL_CACHE = {}
PRESEARCH_JOBS = {}

# -------------------------
# Utilities
# -------------------------
def extract_player_id(player_obj):
    if not isinstance(player_obj, dict):
        return None
    if "id" in player_obj and player_obj.get("id"):
        return player_obj.get("id")
    if "user" in player_obj and isinstance(player_obj["user"], dict):
        if player_obj["user"].get("id"):
            return player_obj["user"].get("id")
    if "name" in player_obj and player_obj.get("name"):
        return player_obj.get("name")
    return None

def normalize_time(val):
    if val is None:
        return None
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, datetime.timedelta):
        return int(val.total_seconds() * 1000)
    if isinstance(val, str):
        try:
            return int(val)
        except Exception:
            return None
    return None

def ms_to_clock(ms):
    if ms is None:
        return "N/A"
    if isinstance(ms, datetime.timedelta):
        ms = int(ms.total_seconds() * 1000)
    if isinstance(ms, str):
        try:
            ms = int(ms)
        except Exception:
            return "N/A"
    try:
        s = int(ms // 1000)
    except Exception:
        return "N/A"
    m = s // 60
    s = s % 60
    return f"{m:02d}:{s:02d}"

def event_player_ids(event):
    white_id = extract_player_id(event.get("white"))
    black_id = extract_player_id(event.get("black"))
    if (not white_id or not black_id) and isinstance(event.get("game"), dict):
        white_id = white_id or extract_player_id(event["game"].get("white"))
        black_id = black_id or extract_player_id(event["game"].get("black"))
    if (not white_id or not black_id) and isinstance(event.get("state"), dict):
        players = event["state"].get("players") or {}
        white_id = white_id or extract_player_id(players.get("white"))
        black_id = black_id or extract_player_id(players.get("black"))
    return white_id, black_id

def update_game_color_from_event(game_id, event):
    white_id, black_id = event_player_ids(event)
    state = GAME_STATE.get(game_id)
    my_color = state.get("my_color") if state else None
    if BOT_ID and state is not None:
        if white_id == BOT_ID:
            my_color = chess.WHITE
        elif black_id == BOT_ID:
            my_color = chess.BLACK
        state["my_color"] = my_color
    return white_id, black_id, my_color

def update_game_clocks_from_event(game_id, event):
    state = GAME_STATE.get(game_id)
    if state is None:
        return None, None
    raw_w = event.get("wtime")
    raw_b = event.get("btime")
    if "state" in event and isinstance(event["state"], dict):
        st = event["state"]
        if st.get("wtime") is not None:
            raw_w = st.get("wtime")
        if st.get("btime") is not None:
            raw_b = st.get("btime")
    wtime_ms = normalize_time(raw_w)
    btime_ms = normalize_time(raw_b)
    if wtime_ms is not None:
        state["wtime"] = wtime_ms
    if btime_ms is not None:
        state["btime"] = btime_ms
    return wtime_ms, btime_ms

def clock_for_color(game_id, color, default=1000):
    state = GAME_STATE.get(game_id)
    if state is None or color is None:
        return default
    key = "wtime" if color == chess.WHITE else "btime"
    return normalize_clock_ms(state.get(key), default=default)

# -------------------------
# PSTs and handcrafted eval
# -------------------------
PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

PST_PAWN = np.array([
     0,   0,   0,   0,   0,   0,   0,   0,
    50,  50,  50,  50,  50,  50,  50,  50,
    10,  10,  20,  30,  30,  20,  10,  10,
     5,   5,  10,  25,  25,  10,   5,   5,
     0, -10,   5,  20,  20,   0, -10, -10,
     5,   0, -10,  10,  10, -10,   0,   5,
     5,  10,  10, -20, -20,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0
], dtype=np.int32)

PST_KNIGHT = np.array([
   -50, -40, -15, -15, -15, -15, -40, -50,
   -40, -20,  10,   5,   5,  10, -20, -40,
   -30,   5,  10,  15,  15,  10,   5, -30,
   -30,  15,  15,  20,  20,  15,  15, -30,
   -30,  10,  15,  20,  20,  15,  10, -30,
   -30,  10,  20,  15,  15,  20,  10, -30,
   -40, -20,  10,  10,  10,  10, -20, -40,
   -50, -40, -15, -15, -15, -15, -40, -50
], dtype=np.int32)

PST_BISHOP = np.array([
   -20, -10, -10, -10, -10, -10, -10, -20,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -10,  10,  10,  10,  10,  10,  10, -10,
   -10,   0,  10,  10,  10,  10,   0, -10,
   -10,   5,   5,  10,  10,   5,   5, -10,
   -10,   0,   5,  10,  10,   5,   0, -10,
   -10,   5,   0,   0,   0,   0,   5, -10,
   -20, -10, -10, -10, -10, -10, -10, -20
], dtype=np.int32)

PST_ROOK = np.array([
     0,   0,   5,  10,  10,   5,   0,   0,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
    -5,   0,   0,   0,   0,   0,   0,  -5,
     5,  10,  10,  10,  10,  10,  10,   5,
     0,   0,   0,   0,   0,   0,   0,   0
], dtype=np.int32)

PST_QUEEN = np.array([
   -20, -10, -10,  -5,  -5, -10, -10, -20,
   -10,   0,   5,   0,   0,   0,   0, -10,
   -10,   5,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
   -10,   0,   5,   5,   5,   5,   0, -10,
   -10,   0,   0,   0,   0,   0,   0, -10,
   -20, -10, -10,  -5,  -5, -10, -10, -20
], dtype=np.int32)

PST_KING = np.array([
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -30, -40, -40, -50, -50, -40, -40, -30,
   -20, -30, -30, -40, -40, -30, -30, -20,
   -10, -20, -20, -20, -20, -20, -20, -10,
    20,  20, -10, -15, -15, -10,  20,  20,
    20,  30, -25,   0,   0, -25,  30,  20
], dtype=np.int32)

PST_MAP = {
    chess.PAWN: PST_PAWN,
    chess.KNIGHT: PST_KNIGHT,
    chess.BISHOP: PST_BISHOP,
    chess.ROOK: PST_ROOK,
    chess.QUEEN: PST_QUEEN,
    chess.KING: PST_KING
}

def pst_value(piece_type, square, color):
    table = PST_MAP.get(piece_type)
    if table is None:
        return 0
    return int(table[square] if color == chess.WHITE else table[chess.square_mirror(square)])

def is_opening_phase(board: chess.Board) -> bool:
    ply = len(board.move_stack)
    return ply <= 14

def is_endgame_phase(board: chess.Board) -> bool:
    queens = sum(1 for p in board.piece_map().values() if p.piece_type == chess.QUEEN)
    minors = sum(1 for p in board.piece_map().values() if p.piece_type in (chess.BISHOP, chess.KNIGHT))
    return queens == 0 and minors <= 2

OPENING_BOOK = {
    # White: main 1.e4 repertoire.
    (): ["e2e4"],
    ("e2e4", "e7e5"): ["g1f3"],
    ("e2e4", "e7e5", "g1f3", "b8c6"): ["f1b5", "f1c4"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"): ["b5a4"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"): ["e1g1"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6", "e1g1", "f8e7"): ["f1e1"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "g8f6"): ["e1g1"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "f8c5"): ["c2c3"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6"): ["d2d3", "e1g1"],
    ("e2e4", "e7e5", "g1f3", "f7f5"): ["f3e5"],
    ("e2e4", "c7c5"): ["g1f3"],
    ("e2e4", "c7c5", "g1f3", "d7d6"): ["d2d4"],
    ("e2e4", "c7c5", "g1f3", "b8c6"): ["d2d4"],
    ("e2e4", "c7c5", "g1f3", "e7e6"): ["d2d4"],
    ("e2e4", "c7c5", "g1f3", "g7g6"): ["d2d4"],
    ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4"): ["f3d4"],
    ("e2e4", "e7e6"): ["d2d4"],
    ("e2e4", "e7e6", "d2d4", "d7d5"): ["b1c3"],
    ("e2e4", "c7c6"): ["d2d4"],
    ("e2e4", "c7c6", "d2d4", "d7d5"): ["e4e5"],
    ("e2e4", "d7d5"): ["e4d5"],
    ("e2e4", "d7d5", "e4d5", "d8d5"): ["b1c3"],
    ("e2e4", "g8f6"): ["e4e5"],
    ("e2e4", "d7d6"): ["d2d4"],
    ("e2e4", "g7g6"): ["d2d4"],
    ("e2e4", "b8c6"): ["d2d4"],

    # Black: 1...e5 against e4, classical development.
    ("e2e4",): ["e7e5"],
    ("e2e4", "e7e5", "g1f3"): ["b8c6"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "b1c3"): ["g8f6"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4"): ["g8f6"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5"): ["a7a6"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4"): ["g8f6"],
    ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5c6"): ["d7c6"],

    # Black: sound d-pawn openings.
    ("d2d4",): ["d7d5"],
    ("d2d4", "d7d5", "c2c4"): ["e7e6"],
    ("d2d4", "d7d5", "c2c4", "e7e6", "b1c3"): ["g8f6"],
    ("d2d4", "d7d5", "g1f3"): ["g8f6"],
    ("d2d4", "d7d5", "c1f4"): ["g8f6"],
    ("d2d4", "d7d5", "e2e3"): ["g8f6"],

}

def _normalize_polyglot_path(raw_path):
    try:
        raw_path = str(raw_path).strip().strip('"').strip("'")
        if not raw_path:
            return None
        path = Path(raw_path).expanduser()
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        return path
    except Exception:
        return None

def discover_polyglot_book_paths():
    paths = []
    seen = set()

    def add_path(path):
        if path is None:
            return
        try:
            resolved = Path(path).resolve()
        except Exception:
            resolved = Path(path)
        key = str(resolved).lower()
        if key in seen:
            return
        seen.add(key)
        if resolved.exists() and resolved.is_file():
            paths.append(resolved)

    for env_name in ("POLYGLOT_BOOK", "POLYGLOT_BOOKS"):
        raw = os.getenv(env_name, "")
        if raw:
            for item in raw.split(os.pathsep):
                add_path(_normalize_polyglot_path(item))

    config_path = PROJECT_ROOT / "config.yml"
    try:
        if config_path.exists():
            for line in config_path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                lowered = stripped.lower()
                if lowered.startswith(("polyglot_book:", "polyglot_books:", "opening_book:")):
                    raw = stripped.split(":", 1)[1].split("#", 1)[0].strip()
                    for item in raw.split(os.pathsep):
                        add_path(_normalize_polyglot_path(item))
    except Exception:
        pass

    for directory in (
        PROJECT_ROOT / "books",
        PROJECT_ROOT / "book",
        PROJECT_ROOT / "polyglot",
        SCRIPT_DIR / "books",
        SCRIPT_DIR,
    ):
        try:
            if directory.exists():
                for path in sorted(directory.glob("*.bin")):
                    add_path(path)
        except Exception:
            continue

    return paths

def init_polyglot_books():
    global POLYGLOT_INIT_DONE, POLYGLOT_BOOK_PATHS
    if POLYGLOT_INIT_DONE:
        return bool(POLYGLOT_READERS)
    with POLYGLOT_LOCK:
        if POLYGLOT_INIT_DONE:
            return bool(POLYGLOT_READERS)
        POLYGLOT_INIT_DONE = True
        if not POLYGLOT_AVAILABLE:
            print("[POLYGLOT] python-chess polyglot support unavailable; using built-in opening fallback.")
            return False
        POLYGLOT_BOOK_PATHS = discover_polyglot_book_paths()
        for path in POLYGLOT_BOOK_PATHS:
            try:
                reader = chess.polyglot.open_reader(str(path))
                POLYGLOT_READERS.append((path, reader))
                print(f"[POLYGLOT] Loaded opening book: {path}")
            except Exception as e:
                print(f"[POLYGLOT] Failed to load {path}: {e}")
        if not POLYGLOT_READERS:
            print("[POLYGLOT] No .bin book found; using built-in opening fallback.")
        return bool(POLYGLOT_READERS)

def close_polyglot_books():
    with POLYGLOT_LOCK:
        while POLYGLOT_READERS:
            _, reader = POLYGLOT_READERS.pop()
            try:
                reader.close()
            except Exception:
                pass

def board_zobrist_key(board: chess.Board):
    if POLYGLOT_AVAILABLE:
        try:
            return chess.polyglot.zobrist_hash(board)
        except Exception:
            pass
    return (board.board_fen(), board.turn, board.castling_rights, board.ep_square)

def fast_position_key(board: chess.Board):
    try:
        return board._transposition_key()
    except Exception:
        return (board.board_fen(), board.turn, board.castling_rights, board.ep_square)

def select_polyglot_book_move(board: chess.Board, prefer_best=False):
    if board is None or board.is_game_over():
        return None, None
    if not init_polyglot_books():
        return None, None

    legal = {mv.uci(): mv for mv in board.legal_moves}
    if not legal:
        return None, None

    weighted = []
    with POLYGLOT_LOCK:
        readers = list(POLYGLOT_READERS)
    for path, reader in readers:
        try:
            for entry in reader.find_all(board):
                mv = entry.move
                legal_move = legal.get(mv.uci())
                if legal_move is None:
                    continue
                weight = max(1, int(getattr(entry, "weight", 1)))
                weighted.append((weight, legal_move, path.name))
        except Exception:
            continue

    if not weighted:
        return None, None
    weighted.sort(key=lambda item: item[0], reverse=True)
    if prefer_best:
        _, mv, source = weighted[0]
        return mv, f"polyglot:{source}"

    total = sum(weight for weight, _, _ in weighted)
    pick = random.randint(1, max(1, total))
    running = 0
    for weight, mv, source in weighted:
        running += weight
        if running >= pick:
            return mv, f"polyglot:{source}"
    _, mv, source = weighted[0]
    return mv, f"polyglot:{source}"

def select_exact_opening_book_move(board: chess.Board):
    if not opening_book_enabled(board) or len(board.move_stack) >= opening_book_ply_limit(board):
        return None, None

    legal = {mv.uci(): mv for mv in board.legal_moves}
    if not legal:
        return None, None

    poly_move, poly_reason = select_polyglot_book_move(board)
    if poly_move is not None:
        return poly_move, poly_reason

    key = tuple(m.uci() for m in board.move_stack)
    for uci in OPENING_BOOK.get(key, []):
        if uci in legal:
            return legal[uci], "book"
    return None, None

def is_forbidden_early_edge_pawn_push(board: chess.Board, move: chess.Move) -> bool:
    return edge_pawn_restriction_active(board, move)

def normalize_clock_ms(my_time_ms, default=1000):
    try:
        return max(0, int(my_time_ms))
    except Exception:
        return int(default)

def is_critical_time_pressure(my_time_ms, board: chess.Board = None) -> bool:
    return normalize_clock_ms(my_time_ms) < critical_clock_ms(board)

def is_emergency_time_pressure(my_time_ms, board: chess.Board = None) -> bool:
    return normalize_clock_ms(my_time_ms) < emergency_clock_ms(board)

def position_complexity_profile(board: chess.Board):
    legal_moves = list(board.legal_moves)
    legal_count = max(1, len(legal_moves))
    tactical_count = 0
    capture_count = 0
    check_count = 0
    promotion_count = 0
    for mv in legal_moves:
        try:
            is_capture = board.is_capture(mv)
            gives_check = board.gives_check(mv)
            is_promotion = mv.promotion is not None
            if is_capture:
                capture_count += 1
            if gives_check:
                check_count += 1
            if is_promotion:
                promotion_count += 1
            if is_capture or gives_check or is_promotion:
                tactical_count += 1
        except Exception:
            continue
    piece_count = len(board.piece_map())
    in_check = board.is_check()
    endgame = is_endgame_phase(board)
    complexity = legal_count + tactical_count * 2
    if in_check:
        complexity += 12
    if piece_count >= 24:
        complexity += 6
    if endgame:
        complexity -= 6
    return {
        "legal_count": legal_count,
        "tactical_count": tactical_count,
        "capture_count": capture_count,
        "check_count": check_count,
        "promotion_count": promotion_count,
        "piece_count": piece_count,
        "in_check": in_check,
        "endgame": endgame,
        "complexity": max(1, complexity),
    }

def clamp_int(value, low, high):
    return int(max(int(low), min(int(high), int(value))))

def clamp_float(value, low, high):
    return float(max(float(low), min(float(high), float(value))))

def set_live_move_priority(game_id, active: bool):
    with LIVE_MOVE_LOCK:
        state = GAME_STATE.get(game_id)
        if state is not None:
            state["live_move_active"] = bool(active)

def live_move_priority_active():
    with LIVE_MOVE_LOCK:
        try:
            return any(
                bool(state.get("live_move_active", False))
                for gid, state in GAME_STATE.items()
                if not str(gid).startswith(SELF_PLAY_PREFIX)
            )
        except Exception:
            return False

LIVE_PAST_GAME_TRAIN_INTERVAL = 2
MAX_LIVE_VIRTUAL_LINES = 18
MAX_LIVE_VIRTUAL_LINE_PLIES = 6
MAX_LIVE_TRACKING_MS = 40
MAX_SAFETY_ALTERNATIVES = 5
MAX_ROOT_SEARCH_MS = 8000
MAX_LIVE_MOVE_CANDIDATES = 12
MAX_LOW_TIME_CANDIDATES = 3
QSEARCH_CAPTURE_CAP = 8
QSEARCH_EVASION_CAP = 12
QSEARCH_MAX_PLY = 4
SEARCH_FAST_EVAL = True
PRE_SEND_ENGINE_CHECK = True
LIVE_LEARN_ASYNC = True
BACKGROUND_TRAIN_SLEEP_WHEN_LIVE_S = 0.01
SELF_PLAY_ENABLED = False
SELF_PLAY_PARALLEL_GAMES = 3
SELF_PLAY_PREFIX = "selfplay:"
SELF_PLAY_BASE_CLOCK_MS = 100000
SELF_PLAY_MAX_PLIES = 20
SELF_PLAY_IDLE_MOVE_CAP_MS = 5
SELF_PLAY_BUSY_MOVE_CAP_MS = 24
SELF_PLAY_MAX_DEPTH = 10
SELF_PLAY_SAVE_EVERY_GAMES = 1
SELF_PLAY_IDLE_YIELD_S = 0.015
SELF_PLAY_BUSY_YIELD_S = 0.08

def adaptive_nn_lr(input_dim, hidden_dim):
    scale = math.sqrt(max(1.0, float(input_dim + hidden_dim)))
    return clamp_float(0.02 / scale, 2e-4, 1.5e-3)

def replay_line_estimate():
    try:
        if not REPLAY_FILE.exists():
            return 0
        return int(max(0, REPLAY_FILE.stat().st_size) / 700)
    except Exception:
        return 0

def replay_capacity():
    size = replay_line_estimate()
    return clamp_int(size * 3 + 50000, 100000, 10000000)

def replay_batch_size():
    size = replay_line_estimate()
    return clamp_int(math.sqrt(max(1, size)) * 22, 128, 4096)

def replay_train_interval():
    size = replay_line_estimate()
    return clamp_float(1.8 - min(1.4, math.log1p(size) / 12.0), 0.25, 2.0)

def replay_bulk_interval():
    size = replay_line_estimate()
    return clamp_float(1200.0 / max(1.0, math.log1p(size)), 90.0, 900.0)

def replay_bulk_steps():
    size = replay_line_estimate()
    return clamp_int(math.log1p(size) / 3.0, 1, 8)

def learned_position_uncertainty(game_id, board: chess.Board):
    uncertainty = 0.0
    try:
        nn_cp = NN.predict(extract_features(board)) * 1000.0
        hand_cp = handcrafted_eval(board)
        uncertainty += min(2.0, abs(nn_cp - hand_cp) / 650.0)
    except Exception:
        pass

    state = GAME_STATE.get(game_id) if game_id is not None else None
    if state:
        try:
            recent = list(state.get("live_calculations", []))[-8:]
            if recent:
                avg_gap = sum(abs(float(x.get("gap_to_best", 0.0))) for x in recent) / len(recent)
                avg_reward = sum(abs(float(x.get("reward_mover", 0.0))) for x in recent) / len(recent)
                uncertainty += min(1.5, avg_gap / 450.0)
                uncertainty += min(1.0, avg_reward / 900.0)
        except Exception:
            pass
    return max(0.0, float(uncertainty))

def discount_factor(board: chess.Board = None):
    if board is None:
        return 0.995
    profile = position_complexity_profile(board)
    gamma = 0.985 + min(0.0145, profile["piece_count"] / 2200.0)
    if profile["endgame"]:
        gamma += 0.003
    if profile["in_check"]:
        gamma -= 0.004
    return clamp_float(gamma, 0.96, 0.9997)

def trace_decay_factor(game_id=None):
    state = GAME_STATE.get(game_id) if game_id is not None else None
    recent_len = len(state.get("recent_phis", [])) if state else 0
    return clamp_float(0.86 + math.log1p(recent_len) / 45.0, 0.86, 0.995)

def minimum_think_ms(board: chess.Board = None):
    if board is None:
        return 10
    profile = position_complexity_profile(board)
    return clamp_int(8 + profile["legal_count"] / 3.0 + profile["tactical_count"] * 0.5, 12, 55)

def critical_clock_ms(board: chess.Board = None):
    complexity = position_complexity_profile(board)["complexity"] if board is not None else 32
    return clamp_int(1100 + complexity * 22, 1600, 3600)

def emergency_clock_ms(board: chess.Board = None):
    profile = position_complexity_profile(board) if board is not None else None
    legal_count = profile["legal_count"] if profile else 30
    return clamp_int(critical_clock_ms(board) + 3200 + legal_count * 65, 4500, 13000)

def low_time_clock_ms(board: chess.Board = None):
    profile = position_complexity_profile(board) if board is not None else None
    complexity = profile["complexity"] if profile else 36
    return clamp_int(emergency_clock_ms(board) + 14000 + complexity * 150, 18000, 55000)

def emergency_move_cap_ms(my_time_ms, board: chess.Board = None):
    complexity = position_complexity_profile(board)["complexity"] if board is not None else 28
    return clamp_int(normalize_clock_ms(my_time_ms) * 0.12 + complexity * 2, 80, 420)

def book_think_ms(board: chess.Board = None):
    return max(1, minimum_think_ms(board) // 12)

def dynamic_tt_capacity():
    return clamp_int(250000 + len(TT) * 0.35 + max(0, len(GAME_STATE)) * 100000, 250000, 3000000)

def dynamic_eval_cache_capacity():
    return clamp_int(60000 + len(EVAL_CACHE) * 0.4 + max(0, len(GAME_STATE)) * 40000, 60000, 600000)

def opening_book_enabled(board: chess.Board):
    return bool(board is not None and not board.is_game_over())

def opening_book_ply_limit(board: chess.Board):
    profile = position_complexity_profile(board)
    developed = sum(
        1 for sq, p in board.piece_map().items()
        if p.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(sq) not in (0, 7)
    )
    return clamp_int(8 + developed + (2 if profile["legal_count"] <= 24 else 0), 6, 22)

def opening_history_window(board: chess.Board):
    return clamp_int(3 + math.sqrt(max(1, len(board.move_stack))), 3, 10)

def opening_repetition_penalty(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(25.0 + profile["legal_count"] * 1.8 + profile["tactical_count"] * 4.0, 30.0, 180.0)

def is_opening_book_reason(reason):
    return bool(reason == "book" or str(reason or "").startswith("polyglot"))

def opening_book_locked(board: chess.Board, reason):
    return bool(is_opening_book_reason(reason) and len(board.move_stack) < opening_book_ply_limit(board))

def edge_pawn_restriction_active(board: chess.Board, move: chess.Move):
    piece = board.piece_at(move.from_square)
    if not piece or piece.piece_type != chess.PAWN:
        return False
    if board.is_capture(move) or move.promotion is not None or board.is_castling(move):
        return False
    if chess.square_file(move.from_square) not in (0, 1, 6, 7):
        return False
    own_back_rank = 0 if board.turn == chess.WHITE else 7
    undeveloped = sum(
        1 for sq, p in board.piece_map().items()
        if p.color == board.turn and p.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(sq) == own_back_rank
    )
    dynamic_limit = clamp_int(3 + undeveloped * 2 + int(position_complexity_profile(board)["legal_count"] > 30), 3, 9)
    return board.fullmove_number <= dynamic_limit

def min_safe_see(board: chess.Board, move: chess.Move = None):
    profile = position_complexity_profile(board)
    margin = -max(15.0, 80.0 - profile["tactical_count"] * 4.0)
    if move is not None and board.is_capture(move):
        margin -= min(40.0, abs(material_delta_for_move(board, move)) / 12.0)
    return float(margin)

def null_move_reduction(board: chess.Board, depth):
    profile = position_complexity_profile(board)
    reduction = 1 + int(depth >= 4) + int(depth >= 7)
    if profile["endgame"] or profile["in_check"]:
        reduction -= 1
    if profile["legal_count"] > 36:
        reduction += 1
    return max(1, reduction)

def lmr_reduction(board: chess.Board, depth, move_count, is_capture, gives_check, is_promotion=False, is_pv=False):
    if is_pv or is_capture or gives_check or is_promotion or depth <= 2 or move_count <= 2:
        return 0
    profile = position_complexity_profile(board)
    if profile["in_check"]:
        return 0
    reduction = int(0.35 + (math.log(max(2.0, float(depth))) * math.log(max(2.0, float(move_count)))) / 2.15)
    if profile["tactical_count"] > max(2, profile["legal_count"] // 5):
        reduction -= 1
    if profile["legal_count"] > 38 and move_count >= 6:
        reduction += 1
    return clamp_int(reduction, 0, max(1, depth - 2))

def aspiration_window(board: chess.Board, depth, best_score=None):
    profile = position_complexity_profile(board)
    window = 24.0 + profile["tactical_count"] * 8.0 + depth * 4.0
    if best_score is not None:
        window += min(80.0, abs(float(best_score)) / 30.0)
    return clamp_float(window, 24.0, 260.0)

def search_nn_clamp_cp(board: chess.Board):
    material_total = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values())
    return clamp_float(material_total * 1.4, 1800.0, 12000.0)

def search_eval_clamp_cp(board: chess.Board):
    material_total = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values())
    return clamp_float(material_total * 4.0, 8000.0, 100000.0)

def material_reward_scale(board: chess.Board = None):
    if board is None:
        return 1.0
    profile = position_complexity_profile(board)
    scale = 1.1 + (0.45 if profile["endgame"] else 0.0) + min(0.35, profile["tactical_count"] / 30.0)
    return clamp_float(scale, 0.9, 2.2)

def free_capture_base_penalty(board: chess.Board, moved_value):
    profile = position_complexity_profile(board)
    return clamp_float(moved_value * 0.18 + profile["tactical_count"] * 10.0, 60.0, 320.0)

def attacker_defender_imbalance_penalty(board: chess.Board, moved_value):
    profile = position_complexity_profile(board)
    return clamp_float(moved_value * 0.16 + profile["legal_count"] * 3.0, 45.0, 280.0)

def destination_see_penalty_scale(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(0.75 + profile["tactical_count"] / max(8.0, profile["legal_count"]), 0.75, 1.8)

def recapture_defender_weight(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(1.0 + profile["tactical_count"] / max(12.0, profile["legal_count"] * 2.0), 1.0, 1.6)

def piece_eval_capture_scale(board: chess.Board, move: chess.Move):
    profile = position_complexity_profile(board)
    return clamp_float(0.95 + profile["tactical_count"] / max(20.0, profile["legal_count"] * 2.0), 0.9, 1.7)

def piece_eval_value_gain_scale(board: chess.Board, move: chess.Move):
    return clamp_float(0.45 + (0.25 if is_endgame_phase(board) else 0.0) + abs(material_delta_for_move(board, move)) / 4000.0, 0.45, 1.25)

def protected_capture_bonus(board: chess.Board, captured_value):
    return clamp_float(captured_value * 0.18 + position_complexity_profile(board)["tactical_count"] * 6.0, 40.0, 420.0)

def protected_queen_capture_bonus(board: chess.Board, defenders):
    base = PIECE_VALUES[chess.QUEEN] * (0.25 if defenders else 0.14)
    return clamp_float(base, 120.0, 520.0)

def piece_eval_score_weight(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(0.25 + profile["tactical_count"] / max(20.0, profile["legal_count"] * 2.0), 0.2, 0.75)

def piece_eval_reward_limit(board: chess.Board, move: chess.Move = None):
    material_total = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values())
    return clamp_float(material_total * 0.35, 1200.0, 9000.0)

def piece_eval_train_steps(board: chess.Board, reward_cp=0.0):
    profile = position_complexity_profile(board)
    return clamp_int(1 + abs(float(reward_cp)) / 220.0 + profile["tactical_count"] / 3.0, 1, 32)

def live_calc_enabled(board: chess.Board, my_time_ms):
    return normalize_clock_ms(my_time_ms, 0) >= emergency_clock_ms(board)

def live_calc_reply_time_ms(board: chess.Board, remaining_ms):
    if remaining_ms <= emergency_clock_ms(board):
        return 0
    profile = position_complexity_profile(board)
    return clamp_int(remaining_ms * 0.006 + profile["tactical_count"], 0, max(0, int(remaining_ms * 0.04)))

def live_calc_min_reward_cp(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(15.0 + profile["legal_count"] * 0.6, 20.0, 90.0)

def live_calc_reward_limit_cp(board: chess.Board):
    material_total = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values())
    return clamp_float(material_total * 0.55, 1800.0, 12000.0)

def live_calc_track_capacity(game_id=None):
    state = GAME_STATE.get(game_id) if game_id is not None else None
    recent = len(state.get("recent_phis", [])) if state else 0
    return clamp_int(64 + recent * 2 + len(GAME_STATE) * 16, 64, 1024)

def live_calc_relative_weight(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(0.35 + profile["tactical_count"] / max(18.0, profile["legal_count"] * 2.0), 0.35, 0.9)

def live_calc_best_bonus_cp(board: chess.Board, spread):
    return clamp_float(spread * 0.18 + position_complexity_profile(board)["tactical_count"] * 4.0, 20.0, 180.0)

def live_calc_missed_best_weight(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(0.25 + profile["legal_count"] / 160.0, 0.25, 0.75)

def live_calc_target_relative_weight(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(0.2 + profile["tactical_count"] / max(30.0, profile["legal_count"] * 3.0), 0.2, 0.6)

def live_calc_softmax_temp_cp(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(180.0 + profile["legal_count"] * 6.0 + profile["tactical_count"] * 12.0, 180.0, 900.0)

def live_past_game_train_interval():
    return clamp_float(1800.0 / max(1.0, math.log1p(replay_line_estimate())), 180.0, 1200.0)

def phase_penalty_multiplier(board: chess.Board):
    profile = position_complexity_profile(board)
    if profile["endgame"]:
        return clamp_float(1.4 + (24 - min(24, profile["piece_count"])) / 14.0, 1.4, 3.0)
    if is_opening_phase(board):
        return clamp_float(0.65 + profile["tactical_count"] / max(30.0, profile["legal_count"] * 2.0), 0.65, 1.05)
    return clamp_float(1.0 + profile["tactical_count"] / max(18.0, profile["legal_count"]), 1.0, 1.8)

def mate_reward_cp(board: chess.Board = None):
    material_total = sum(PIECE_VALUES.get(p.piece_type, 0) for p in board.piece_map().values()) if board is not None else sum(PIECE_VALUES.values())
    return clamp_float(material_total * 5.0, 50000.0, 150000.0)

def gradient_clip(error):
    return clamp_float(1.0 + abs(float(error)) * 0.35, 1.0, 12.0)

def castling_bonus(board: chess.Board):
    profile = position_complexity_profile(board)
    return clamp_float(120.0 + profile["legal_count"] * 4.0 + (80.0 if is_opening_phase(board) else 0.0), 120.0, 520.0)

def blunder_threshold_cp(board: chess.Board = None, game_id=None):
    if board is None:
        return 75.0
    profile = position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    threshold = 45.0 + profile["legal_count"] * 0.9 + uncertainty * 18.0
    if profile["endgame"]:
        threshold *= 0.8
    return clamp_float(threshold, 35.0, 160.0)

def blunder_value_limit_cp(board: chess.Board = None):
    if board is None:
        return 12000.0
    try:
        limit = live_calc_reward_limit_cp(board) * 1.35
    except Exception:
        limit = 12000.0
    return clamp_float(limit, 3000.0, 18000.0)

def bounded_value_cp(value_cp, board: chess.Board = None):
    limit = blunder_value_limit_cp(board)
    return clamp_float(float(value_cp), -limit, limit)

def bounded_nn_value_cp(phi, board: chess.Board = None):
    try:
        return bounded_value_cp(NN.predict(phi) * 1000.0, board)
    except Exception:
        return 0.0

def effective_blunder_severity_cp(drop_cp, board: chess.Board = None):
    return clamp_float(abs(float(drop_cp)), 0.0, blunder_value_limit_cp(board))

def replay_priority_cap():
    return 50000.0

def blunder_replay_priority(severity_cp, repeat=0, reason=None):
    base = 800.0 + float(severity_cp) * 2.0 + math.log1p(max(0, int(repeat))) * 900.0
    if reason and reason != "unknown":
        base *= 1.15
    return clamp_float(base, 800.0, replay_priority_cap())

def blunder_replay_copies(severity_cp, repeat=0):
    return clamp_int(2 + math.sqrt(max(0.0, float(severity_cp))) / 45.0 + math.log1p(max(0, int(repeat))), 2, 10)

def blunder_corrective_steps(drop_cp, repeat, board: chess.Board = None, game_id=None):
    severity = effective_blunder_severity_cp(drop_cp, board)
    uncertainty = learned_position_uncertainty(game_id, board) if board is not None else 0.0
    return clamp_int(2 + math.sqrt(max(0.0, severity)) / 5.0 + math.log1p(max(0, repeat)) * (3.0 + uncertainty), 2, 64)

def recent_games_capacity():
    return clamp_int(4 + math.sqrt(max(1, replay_line_estimate())) / 5.0, 5, 40)

def buffer_corrective_scale(game_count):
    return clamp_float(1.0 + math.log1p(max(0, game_count)) / 2.8, 1.0, 4.0)

def should_train_recent_buffer():
    return bool(replay_line_estimate() > 0 or RECENT_GAMES_FILE.exists())

def exploration_rate(game_id, board: chess.Board, state):
    profile = position_complexity_profile(board)
    visits = int(state.get("exploration_visits", 0)) if state else 0
    uncertainty = learned_position_uncertainty(game_id, board)
    base = 0.03 + uncertainty * 0.04 + profile["tactical_count"] / max(250.0, profile["legal_count"] * 20.0)
    decay = 1.0 / math.sqrt(max(1, visits + 1))
    return clamp_float(base * decay, 0.005, 0.28)

def prioritize_live_candidates(board: chess.Board, moves, max_candidates=None):
    moves = list(moves)
    if not moves:
        return []
    if max_candidates is None:
        max_candidates = MAX_LIVE_MOVE_CANDIDATES
    max_candidates = clamp_int(max_candidates, 1, len(moves))

    forced = []
    quiet = []
    for mv in moves:
        try:
            urgent = board.is_capture(mv) or board.gives_check(mv) or mv.promotion is not None or board.is_castling(mv)
        except Exception:
            urgent = False
        (forced if urgent else quiet).append(mv)

    ordered = sorted(forced, key=lambda m: move_order_key(board, m, None), reverse=True)
    ordered.extend(sorted(quiet, key=lambda m: move_order_key(board, m, None), reverse=True))
    return ordered[:max_candidates]

def bot_search_depth_ceiling(my_time_ms, board: chess.Board, game_id=None, profile=None):
    my_time_ms = normalize_clock_ms(my_time_ms)
    profile = profile or position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    legal_count = profile["legal_count"]
    complexity = profile["complexity"]

    if my_time_ms < minimum_think_ms(board) * 24:
        depth = 1
    elif my_time_ms < critical_clock_ms(board):
        depth = 1 + int(profile["in_check"] or legal_count <= 6)
    elif my_time_ms < emergency_clock_ms(board):
        depth = 2 + int(profile["in_check"] or profile["promotion_count"])
    else:
        time_factor = math.log2(max(2.0, my_time_ms / 1000.0 + 1.0))
        depth = 2 + int(time_factor * 1.15)
        if profile["in_check"]:
            depth += 1
        if my_time_ms >= low_time_clock_ms(board) and profile["tactical_count"] >= max(3, legal_count // 4):
            depth += 1
        if profile["promotion_count"]:
            depth += 1
        if profile["endgame"] and legal_count <= 24:
            depth += 1
        if legal_count <= 10:
            depth += 1
        if legal_count > 38:
            depth -= 1
        if complexity > 75:
            depth -= 1
        if my_time_ms >= low_time_clock_ms(board):
            depth += int(min(2.0, uncertainty))

    if my_time_ms < emergency_clock_ms(board):
        max_depth = 2 + int(profile["in_check"] or profile["promotion_count"] or legal_count <= 6)
    elif my_time_ms < low_time_clock_ms(board):
        max_depth = 4 + int(profile["in_check"] or profile["promotion_count"])
    elif my_time_ms < 60000:
        max_depth = 5 + int(profile["in_check"] or profile["promotion_count"])
    elif my_time_ms < 180000:
        max_depth = 6 + int(profile["in_check"] or profile["promotion_count"])
    elif my_time_ms < 600000:
        max_depth = 7 + int(profile["in_check"] or profile["promotion_count"] or (profile["endgame"] and legal_count <= 18))
    else:
        max_depth = 8 + int(profile["in_check"] or profile["promotion_count"] or (profile["endgame"] and legal_count <= 18))
    if legal_count > 38 or complexity > 75:
        max_depth -= 1
    return clamp_int(depth, 1, max(1, max_depth))

def root_search_hard_cap_ms(my_time_ms, board: chess.Board, profile=None):
    my_time_ms = normalize_clock_ms(my_time_ms)
    profile = profile or position_complexity_profile(board)
    cap = 260 + math.sqrt(max(1, my_time_ms)) * 5.2 + profile["complexity"] * 2.4
    if my_time_ms < low_time_clock_ms(board):
        cap = min(cap, 260)
    elif my_time_ms < 60000:
        cap = min(cap, 650)
    elif my_time_ms < 180000:
        cap = min(cap, 1100)
    elif my_time_ms < 600000:
        cap = min(cap, 2200)
    else:
        cap = min(cap, MAX_ROOT_SEARCH_MS)
    if profile["in_check"] or profile["promotion_count"]:
        cap += 140
    return clamp_int(cap, minimum_think_ms(board), MAX_ROOT_SEARCH_MS)

def bot_think_time_ms(my_time_ms, board: chess.Board, game_id=None, profile=None):
    my_time_ms = normalize_clock_ms(my_time_ms)
    profile = profile or position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    legal_count = profile["legal_count"]
    complexity = profile["complexity"]

    min_think = minimum_think_ms(board)
    if my_time_ms < min_think * 24:
        return min_think
    if my_time_ms < critical_clock_ms(board):
        return clamp_int(my_time_ms * 0.025, min_think, max(min_think, int(my_time_ms * 0.10)))
    if my_time_ms < emergency_clock_ms(board):
        return clamp_int(my_time_ms * (0.014 + min(0.012, complexity / 4500.0)), min_think, emergency_move_cap_ms(my_time_ms, board))

    phase_fraction = 0.0085
    phase_fraction += min(0.018, complexity / 6500.0)
    phase_fraction += min(0.006, uncertainty / 500.0)
    if profile["in_check"]:
        phase_fraction += 0.004
    if profile["endgame"] and legal_count <= 20:
        phase_fraction += 0.003
    if my_time_ms < low_time_clock_ms(board):
        phase_fraction *= 0.62

    reserve_ms = max(250, int(math.sqrt(max(1, my_time_ms)) * 55))
    spend_ceiling = max(min_think, my_time_ms - reserve_ms)
    hard_cap = root_search_hard_cap_ms(my_time_ms, board, profile=profile)
    return clamp_int(my_time_ms * phase_fraction, min_think, min(spend_ceiling, hard_cap))

def compute_time_depth_budget(my_time_ms, board: chess.Board, book_move=None, game_id=None):
    if book_move is not None:
        return book_think_ms(board), 1
    my_time_ms = normalize_clock_ms(my_time_ms)
    profile = position_complexity_profile(board)
    think = bot_think_time_ms(my_time_ms, board, game_id=game_id, profile=profile)
    depth = bot_search_depth_ceiling(my_time_ms, board, game_id=game_id, profile=profile)
    return think, depth

def bot_tactical_probe_depth(my_time_ms, board: chess.Board, move: chess.Move, profile=None):
    my_time_ms = normalize_clock_ms(my_time_ms)
    if my_time_ms < low_time_clock_ms(board):
        return 0
    profile = profile or position_complexity_profile(board)
    depth = 1 + int(math.log2(max(2.0, my_time_ms / 45000.0 + 1.0)))
    try:
        if my_time_ms >= 180000 and (board.is_capture(move) or board.gives_check(move) or move.promotion is not None):
            depth += 1
    except Exception:
        pass
    if profile["in_check"]:
        depth += 1
    if profile["legal_count"] > 38:
        depth = max(1, depth - 1)
    return clamp_int(depth, 1, 3)

def bot_candidate_response_settings(my_time_ms, board: chess.Board, move: chess.Move, profile=None):
    my_time_ms = normalize_clock_ms(my_time_ms)
    if my_time_ms < low_time_clock_ms(board) * 1.4:
        return 0, 0
    profile = profile or position_complexity_profile(board)
    think = bot_think_time_ms(my_time_ms, board, profile=profile)
    budget_ms = clamp_int(think * 0.008, 3, max(3, think // 16))
    depth = 1
    try:
        if my_time_ms >= 180000 and (board.is_capture(move) or board.gives_check(move) or move.promotion is not None):
            depth += 1
    except Exception:
        pass
    if my_time_ms >= 420000 and profile["tactical_count"] > max(4, profile["legal_count"] // 4):
        depth += 1
    return clamp_int(depth, 1, 2), budget_ms

def eval_bit_count(mask):
    return int(mask).bit_count()

def eval_attack_mobility(board: chess.Board, color: bool) -> int:
    own_occ = board.occupied_co[color]
    weights = {
        chess.KNIGHT: 4,
        chess.BISHOP: 4,
        chess.ROOK: 2,
        chess.QUEEN: 1,
    }
    total = 0
    for piece_type, weight in weights.items():
        for sq in board.pieces(piece_type, color):
            total += eval_bit_count(board.attacks(sq) & ~own_occ) * weight
    return total

def eval_pawns_on_file(board: chess.Board, color: bool, file_index: int):
    return [sq for sq in board.pieces(chess.PAWN, color) if chess.square_file(sq) == file_index]

def eval_is_passed_pawn(board: chess.Board, square: int, color: bool) -> bool:
    file_index = chess.square_file(square)
    rank = chess.square_rank(square)
    enemy = not color
    ranks = range(rank + 1, 8) if color == chess.WHITE else range(rank - 1, -1, -1)
    for f in (file_index - 1, file_index, file_index + 1):
        if f < 0 or f > 7:
            continue
        for r in ranks:
            piece = board.piece_at(chess.square(f, r))
            if piece and piece.color == enemy and piece.piece_type == chess.PAWN:
                return False
    return True

def eval_pawn_structure(board: chess.Board, color: bool) -> int:
    pawns = list(board.pieces(chess.PAWN, color))
    pawn_files = {chess.square_file(sq) for sq in pawns}
    score = 0
    for file_index in range(8):
        count = sum(1 for sq in pawns if chess.square_file(sq) == file_index)
        if count > 1:
            score -= 12 * (count - 1)
    for sq in pawns:
        file_index = chess.square_file(sq)
        rank = chess.square_rank(sq)
        if file_index - 1 not in pawn_files and file_index + 1 not in pawn_files:
            score -= 10
        if eval_is_passed_pawn(board, sq, color):
            advancement = rank if color == chess.WHITE else 7 - rank
            score += 18 + advancement * advancement * 3
            next_rank = rank + (1 if color == chess.WHITE else -1)
            if 0 <= next_rank < 8 and board.piece_at(chess.square(file_index, next_rank)) is None:
                score += 6 + advancement * 2
    return score

def eval_rook_file_activity(board: chess.Board, color: bool) -> int:
    score = 0
    enemy = not color
    for sq in board.pieces(chess.ROOK, color):
        file_index = chess.square_file(sq)
        own_pawns = eval_pawns_on_file(board, color, file_index)
        enemy_pawns = eval_pawns_on_file(board, enemy, file_index)
        if not own_pawns and not enemy_pawns:
            score += 22
        elif not own_pawns:
            score += 12
        rank = chess.square_rank(sq)
        if (color == chess.WHITE and rank == 6) or (color == chess.BLACK and rank == 1):
            score += 18
    return score

def eval_center_control(board: chess.Board, color: bool) -> int:
    score = 0
    for sq in (chess.D4, chess.E4, chess.D5, chess.E5):
        if board.is_attacked_by(color, sq):
            score += 10
        piece = board.piece_at(sq)
        if piece and piece.color == color:
            score += 16
    return score

def eval_king_safety(board: chess.Board, color: bool) -> int:
    king_sq = board.king(color)
    if king_sq is None:
        return -99999
    enemy = not color
    score = 0
    file_index = chess.square_file(king_sq)
    rank = chess.square_rank(king_sq)
    shield_rank = rank + (1 if color == chess.WHITE else -1)
    if 0 <= shield_rank < 8:
        for df in (-1, 0, 1):
            f = file_index + df
            if 0 <= f < 8:
                piece = board.piece_at(chess.square(f, shield_rank))
                score += 12 if piece and piece.color == color and piece.piece_type == chess.PAWN else -16
    pressure = 0
    for df in (-1, 0, 1):
        for dr in (-1, 0, 1):
            if df == 0 and dr == 0:
                continue
            f = file_index + df
            r = rank + dr
            if 0 <= f < 8 and 0 <= r < 8 and board.is_attacked_by(enemy, chess.square(f, r)):
                pressure += 1
    score -= pressure * (18 if not is_endgame_phase(board) else 8)
    for f in (file_index - 1, file_index, file_index + 1):
        if 0 <= f < 8 and not eval_pawns_on_file(board, color, f):
            score -= 10 if eval_pawns_on_file(board, enemy, f) else 18
    return score

def eval_development(board: chess.Board, color: bool) -> int:
    if not is_opening_phase(board):
        return 0
    score = 0
    home_rank = 0 if color == chess.WHITE else 7
    home_knights = (chess.B1, chess.G1) if color == chess.WHITE else (chess.B8, chess.G8)
    home_bishops = (chess.C1, chess.F1) if color == chess.WHITE else (chess.C8, chess.F8)
    for sq in home_knights:
        piece = board.piece_at(sq)
        if piece and piece.color == color and piece.piece_type == chess.KNIGHT:
            score -= 18
    for sq in home_bishops:
        piece = board.piece_at(sq)
        if piece and piece.color == color and piece.piece_type == chess.BISHOP:
            score -= 14
    queen_start = chess.D1 if color == chess.WHITE else chess.D8
    if board.piece_at(queen_start) is None:
        developed_minors = 0
        for sq, piece in board.piece_map().items():
            if piece.color == color and piece.piece_type in (chess.KNIGHT, chess.BISHOP) and chess.square_rank(sq) != home_rank:
                developed_minors += 1
        if developed_minors < 2:
            score -= 18
    return score

def opening_heuristics(board: chess.Board) -> float:
    score = 0.0
    if not is_opening_phase(board):
        return 0.0
    # Encourage castling and piece development, discourage early rook/pawn edge pushes
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if not p:
            continue
        rank = chess.square_rank(sq)
        if p.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            if p.color == chess.WHITE and rank == 0:
                score -= 20
            if p.color == chess.BLACK and rank == 7:
                score += 20
    # Discourage pushing edge pawns early (a,b,g,h)
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.PAWN:
            file = chess.square_file(sq)
            home_rank = 1 if p.color == chess.WHITE else 6
            if file in (0, 1, 6, 7) and chess.square_rank(sq) != home_rank:
                score -= 18 if p.color == chess.WHITE else -18
    # Knight on rim is dim
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p and p.piece_type == chess.KNIGHT:
            file = chess.square_file(sq)
            rank = chess.square_rank(sq)
            if file == 0 or file == 7 or rank == 0 or rank == 7:
                score -= 25 if p.color == chess.WHITE else -25
    # Center control
    center_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
    for sq in center_squares:
        if board.is_attacked_by(chess.WHITE, sq):
            score += 5
        if board.is_attacked_by(chess.BLACK, sq):
            score -= 5
        p = board.piece_at(sq)
        if p:
            score += 30 if p.color == chess.WHITE else -30
    # Encourage actual castling, not random king walks.
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    if wk in (chess.G1, chess.C1):
        score += 55
    elif wk is not None and wk != chess.E1 and chess.square_rank(wk) == 0:
        score += 8
    elif wk == chess.E1 and not board.has_castling_rights(chess.WHITE):
        score -= 30
    if bk in (chess.G8, chess.C8):
        score -= 55
    elif bk is not None and bk != chess.E8 and chess.square_rank(bk) == 7:
        score -= 8
    elif bk == chess.E8 and not board.has_castling_rights(chess.BLACK):
        score += 30
    return float(score)

def handcrafted_eval(board: chess.Board) -> float:
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    material = 0
    pst = 0
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece:
            val = PIECE_VALUES.get(piece.piece_type, 0)
            sign = 1 if piece.color == chess.WHITE else -1
            material += sign * val
            pst += sign * pst_value(piece.piece_type, sq, piece.color)

    strategic = 0
    for color in (chess.WHITE, chess.BLACK):
        sign = 1 if color == chess.WHITE else -1
        strategic += sign * eval_attack_mobility(board, color)
        strategic += sign * eval_pawn_structure(board, color)
        strategic += sign * eval_rook_file_activity(board, color)
        strategic += sign * eval_center_control(board, color)
        strategic += sign * eval_king_safety(board, color)
        strategic += sign * eval_development(board, color)

    white_bishops = len(board.pieces(chess.BISHOP, chess.WHITE))
    black_bishops = len(board.pieces(chess.BISHOP, chess.BLACK))
    bishop_pair = (34 if white_bishops >= 2 else 0) - (34 if black_bishops >= 2 else 0)
    tempo = 8 if board.turn == chess.WHITE else -8

    base_score = material + pst + strategic + bishop_pair + tempo
    base_score += opening_heuristics(board)

    if is_endgame_phase(board):
        for sq in chess.SQUARES:
            p = board.piece_at(sq)
            if p and p.piece_type == chess.PAWN:
                file = chess.square_file(sq)
                rank = chess.square_rank(sq)
                passed = True
                if p.color == chess.WHITE:
                    for r in range(rank+1, 8):
                        q = board.piece_at(chess.square(file, r))
                        if q and q.piece_type == chess.PAWN and q.color == chess.BLACK:
                            passed = False
                else:
                    for r in range(rank-1, -1, -1):
                        q = board.piece_at(chess.square(file, r))
                        if q and q.piece_type == chess.PAWN and q.color == chess.WHITE:
                            passed = False
                if passed:
                    base_score += 50 if p.color == chess.WHITE else -50

    moves = [m.uci() for m in board.move_stack[:opening_history_window(board)]]
    if moves:
        key = tuple(moves)
        with OPENING_LOCK:
            count = OPENING_FREQ.get(key, 0)
        base_score -= count * opening_repetition_penalty(board)

    return float(base_score)

def fast_search_eval_white(board: chess.Board) -> float:
    if board.is_checkmate():
        return -99999 if board.turn == chess.WHITE else 99999
    if board.is_stalemate() or board.is_insufficient_material():
        return 0.0

    score = 0
    white_bishops = 0
    black_bishops = 0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES.get(piece.piece_type, 0)
        pst = pst_value(piece.piece_type, sq, piece.color)
        if piece.color == chess.WHITE:
            score += val + pst
            if piece.piece_type == chess.BISHOP:
                white_bishops += 1
        else:
            score -= val + pst
            if piece.piece_type == chess.BISHOP:
                black_bishops += 1

    if white_bishops >= 2:
        score += 28
    if black_bishops >= 2:
        score -= 28
    score += 6 if board.turn == chess.WHITE else -6

    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    if wk in (chess.G1, chess.C1):
        score += 35
    elif wk == chess.E1 and not board.has_castling_rights(chess.WHITE):
        score -= 20
    if bk in (chess.G8, chess.C8):
        score -= 35
    elif bk == chess.E8 and not board.has_castling_rights(chess.BLACK):
        score += 20
    return float(score)

# -------------------------
# Feature extraction
# -------------------------
def extract_features(board: chess.Board):
    feats = []
    material = 0
    pst_sum = 0
    piece_counts = {('w', chess.PAWN):0, ('w', chess.KNIGHT):0, ('w', chess.BISHOP):0,
                    ('w', chess.ROOK):0, ('w', chess.QUEEN):0,
                    ('b', chess.PAWN):0, ('b', chess.KNIGHT):0, ('b', chess.BISHOP):0,
                    ('b', chess.ROOK):0, ('b', chess.QUEEN):0}
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            val = PIECE_VALUES.get(p.piece_type, 0)
            sign = 1 if p.color == chess.WHITE else -1
            material += sign * val
            pst_sum += sign * pst_value(p.piece_type, sq, p.color)
            key = ('w' if p.color == chess.WHITE else 'b', p.piece_type)
            if key in piece_counts:
                piece_counts[key] += 1

    try:
        my_moves = len(list(board.legal_moves))
        board.push(chess.Move.null())
        opp_moves = len(list(board.legal_moves))
        board.pop()
        mobility = my_moves - opp_moves
    except Exception:
        mobility = 0

    def king_shield_score(color):
        king_sq = board.king(color)
        if king_sq is None:
            return 0
        pawns = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                f = chess.square_file(king_sq) + dx
                r = chess.square_rank(king_sq) + dy
                if 0 <= f < 8 and 0 <= r < 8:
                    sq = chess.square(f, r)
                    p = board.piece_at(sq)
                    if p and p.piece_type == chess.PAWN and p.color == color:
                        pawns += 1
        return pawns

    king_safety = king_shield_score(chess.WHITE) - king_shield_score(chess.BLACK)

    feats.append(1.0)
    feats.append(float(material) / 1000.0)
    feats.append(float(pst_sum) / 1000.0)
    feats.append(float(mobility) * 0.01)
    feats.append(float(king_safety) * 0.01)

    for color_prefix, piece_type in [('w', chess.PAWN), ('w', chess.KNIGHT), ('w', chess.BISHOP),
                                    ('w', chess.ROOK), ('w', chess.QUEEN),
                                    ('b', chess.PAWN), ('b', chess.KNIGHT), ('b', chess.BISHOP),
                                    ('b', chess.ROOK), ('b', chess.QUEEN)]:
        key = (color_prefix, piece_type)
        feats.append(float(piece_counts.get(key, 0)) / 8.0)

    center_squares = [chess.D4, chess.E4, chess.D5, chess.E5]
    for sq in center_squares:
        feats.append(1.0 if board.is_attacked_by(chess.WHITE, sq) else 0.0)
        feats.append(1.0 if board.is_attacked_by(chess.BLACK, sq) else 0.0)

    feats.append(1.0 if board.has_kingside_castling_rights(chess.WHITE) else 0.0)
    feats.append(1.0 if board.has_queenside_castling_rights(chess.WHITE) else 0.0)
    feats.append(1.0 if board.has_kingside_castling_rights(chess.BLACK) else 0.0)
    feats.append(1.0 if board.has_queenside_castling_rights(chess.BLACK) else 0.0)

    weak_squares_white = 0
    weak_squares_black = 0
    attackers_minus_defenders_sum_white = 0
    attackers_minus_defenders_sum_black = 0
    for sq in chess.SQUARES:
        atk_w = len(list(board.attackers(chess.WHITE, sq)))
        atk_b = len(list(board.attackers(chess.BLACK, sq)))
        imbalance_w = atk_w - atk_b
        imbalance_b = atk_b - atk_w
        if imbalance_w < -1:
            weak_squares_white += 1
        if imbalance_b < -1:
            weak_squares_black += 1
        attackers_minus_defenders_sum_white += imbalance_w
        attackers_minus_defenders_sum_black += imbalance_b

    feats.append(float(weak_squares_white) / 64.0)
    feats.append(float(weak_squares_black) / 64.0)
    feats.append(float(attackers_minus_defenders_sum_white) / 64.0)
    feats.append(float(attackers_minus_defenders_sum_black) / 64.0)

    return np.array(feats, dtype=np.float32)

# -------------------------
# Small MLP value network
# -------------------------
class SmallMLP:
    def __init__(self, input_dim, hidden_dim=96, lr=None, momentum=0.9):
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.lr = float(adaptive_nn_lr(self.input_dim, self.hidden_dim) if lr is None else lr)
        self.momentum = float(momentum)
        self.W1 = (np.random.randn(self.hidden_dim, self.input_dim).astype(np.float32)
                   * np.sqrt(2.0 / (self.input_dim + self.hidden_dim)))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float32)
        self.W2 = (np.random.randn(1, self.hidden_dim).astype(np.float32)
                   * np.sqrt(2.0 / (self.hidden_dim + 1)))
        self.b2 = np.zeros(1, dtype=np.float32)
        self.vW1 = np.zeros_like(self.W1)
        self.vb1 = np.zeros_like(self.b1)
        self.vW2 = np.zeros_like(self.W2)
        self.vb2 = np.zeros_like(self.b2)
        self.load()

    def save(self):
        with WEIGHTS_LOCK:
            try:
                np.savez_compressed(NN_WEIGHTS_FILE, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2)
            except Exception as e:
                print("[NN] Save failed:", e)

    def load(self):
        with WEIGHTS_LOCK:
            if NN_WEIGHTS_FILE.exists():
                try:
                    data = np.load(NN_WEIGHTS_FILE)
                    if "W1" in data and data["W1"].shape == self.W1.shape:
                        self.W1 = data["W1"].astype(np.float32)
                    if "b1" in data and data["b1"].shape == self.b1.shape:
                        self.b1 = data["b1"].astype(np.float32)
                    if "W2" in data and data["W2"].shape == self.W2.shape:
                        self.W2 = data["W2"].astype(np.float32)
                    if "b2" in data and data["b2"].shape == self.b2.shape:
                        self.b2 = data["b2"].astype(np.float32)
                    print("[NN] Loaded weights from disk (when shapes matched).")
                except Exception:
                    pass

    def forward(self, x):
        with WEIGHTS_LOCK:
            arr = np.asarray(x, dtype=np.float32)
            if arr.ndim == 1:
                if arr.shape[0] != self.input_dim:
                    raise ValueError(f"[NN] Input feature length {arr.shape[0]} does not match network input_dim {self.input_dim}.")
                x_vec = arr.copy()
            elif arr.ndim == 2 and arr.shape[0] == 1:
                if arr.shape[1] != self.input_dim:
                    raise ValueError(f"[NN] Input feature length {arr.shape[1]} does not match network input_dim {self.input_dim}.")
                x_vec = arr.reshape(-1).copy()
            else:
                flat = arr.ravel()
                if flat.shape[0] != self.input_dim:
                    raise ValueError(f"[NN] Flattened input length {flat.shape[0]} does not match network input_dim {self.input_dim}.")
                x_vec = flat.copy()

            z1 = np.dot(self.W1, x_vec) + self.b1
            a1 = np.tanh(z1)
            z2 = np.dot(self.W2, a1) + self.b2
            out = float(z2[0])
            cache = (x_vec, z1, a1, z2)
            return out, cache

    def predict(self, x):
        with WEIGHTS_LOCK:
            v, _ = self.forward(x)
            return v

    def train_step(self, x, target):
        with WEIGHTS_LOCK:
            pred, cache = self.forward(x)
            target_value = clamp_float(float(target), -150.0, 150.0)
            error = pred - target_value
            grad_out = float(error)
            x_vec, z1, a1, z2 = cache
            dW2 = grad_out * a1.reshape(1, -1)
            db2 = np.array([grad_out], dtype=np.float32)
            da1 = grad_out * self.W2.reshape(-1)
            dz1 = da1 * (1.0 - a1 * a1)
            dW1 = np.outer(dz1, x_vec)
            db1 = dz1
            clip = gradient_clip(error)
            dW2 = np.clip(dW2, -clip, clip)
            db2 = np.clip(db2, -clip, clip)
            dW1 = np.clip(dW1, -clip, clip)
            db1 = np.clip(db1, -clip, clip)
            self.vW2 = self.momentum * self.vW2 - self.lr * dW2
            self.W2 += self.vW2
            self.vb2 = self.momentum * self.vb2 - self.lr * db2
            self.b2 += self.vb2
            self.vW1 = self.momentum * self.vW1 - self.lr * dW1
            self.W1 += self.vW1
            self.vb1 = self.momentum * self.vb1 - self.lr * db1
            self.b1 += self.vb1
            return pred, error

_dummy_phi = extract_features(chess.Board())
if not isinstance(_dummy_phi, np.ndarray):
    _dummy_phi = np.asarray(_dummy_phi, dtype=np.float32)
print(f"[NN INIT] feature vector length = {_dummy_phi.shape[0]}")
NN = SmallMLP(input_dim=_dummy_phi.shape[0], hidden_dim=96)

# -------------------------
# Replay helpers (prioritized + augmentation)
# -------------------------
def mirror_phi(phi):
    p = np.array(phi, dtype=np.float32)
    if p.shape[0] < 31:
        p2 = p.copy()
        if p2.shape[0] > 1:
            p2[1] = -p2[1]
        if p2.shape[0] > 2:
            p2[2] = -p2[2]
        return p2
    q = p.copy()
    q[1] = -p[1]
    q[2] = -p[2]
    q[3] = -p[3]
    q[4] = -p[4]
    q[5:10] = p[10:15]
    q[10:15] = p[5:10]
    for i in range(4):
        wi = 15 + i*2
        bi = wi + 1
        q[wi] = p[bi]
        q[bi] = p[wi]
    q[23] = p[25]
    q[24] = p[26]
    q[25] = p[23]
    q[26] = p[24]
    q[27] = p[28]
    q[28] = p[27]
    q[29] = -p[30]
    q[30] = -p[29]
    return q

def compute_td_error(phi_s, phi_s_next, reward_cp):
    try:
        v_s = NN.predict(np.array(phi_s, dtype=np.float32))
        v_next = NN.predict(np.array(phi_s_next, dtype=np.float32))
        td = (reward_cp / 1000.0) + discount_factor() * v_next - v_s
        return abs(float(td))
    except Exception:
        return 1.0

_last_replay_trim = 0.0

def append_replay(sample, augment_mirror=True):
    global _last_replay_trim
    try:
        phi_s = np.array(sample["phi_s"], dtype=np.float32)
        reward = float(sample.get("reward", 0.0))
        priority = float(sample.get("priority", 0.0))
        if priority <= 0.0:
            if "target" in sample:
                target = float(sample.get("target", 0.0))
                priority = max(1.0, abs(target - NN.predict(phi_s)) * 200.0)
            else:
                phi_s_next = np.array(sample["phi_s_next"], dtype=np.float32)
                td_err = compute_td_error(phi_s, phi_s_next, reward)
                priority = max(1.0, td_err * 100.0)
        sample["priority"] = clamp_float(priority, 1.0, replay_priority_cap())
    except Exception:
        sample["priority"] = clamp_float(float(sample.get("priority", 1.0)), 1.0, replay_priority_cap())

    with REPLAY_LOCK:
        try:
            with open(REPLAY_FILE, "a", encoding="utf-8") as f:
                f.write(json.dumps(sample) + "\n")
        except Exception:
            pass

        if augment_mirror:
            try:
                phi_s_m = mirror_phi(np.array(sample["phi_s"], dtype=np.float32)).tolist()
                mirrored = dict(sample)
                mirrored["phi_s"] = phi_s_m
                if "phi_s_next" in sample:
                    mirrored["phi_s_next"] = mirror_phi(np.array(sample["phi_s_next"], dtype=np.float32)).tolist()
                if "reward" in sample:
                    mirrored["reward"] = -float(sample.get("reward", 0.0))
                if "target" in sample:
                    mirrored["target"] = -float(sample.get("target", 0.0))
                mirrored["priority"] = clamp_float(float(sample.get("priority", 1.0)), 1.0, replay_priority_cap())
                mirrored["mirrored"] = True
                with open(REPLAY_FILE, "a", encoding="utf-8") as f:
                    f.write(json.dumps(mirrored) + "\n")
            except Exception:
                pass

        try:
            now = time.time()
            if live_move_priority_active() or now - _last_replay_trim < 30.0:
                return
            _last_replay_trim = now
            lines = open(REPLAY_FILE, "r", encoding="utf-8").read().splitlines()
            capacity = replay_capacity()
            if len(lines) > capacity:
                with open(REPLAY_FILE, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines[-capacity:]) + "\n")
        except Exception:
            pass

def sample_replay(batch_size):
    if live_move_priority_active():
        return []
    with REPLAY_LOCK:
        if not REPLAY_FILE.exists():
            return []
        lines = open(REPLAY_FILE, "r", encoding="utf-8").read().splitlines()
    if live_move_priority_active():
        return []
    if not lines:
        return []
    parsed = []
    for idx, L in enumerate(lines):
        if idx % 2048 == 0 and live_move_priority_active():
            return []
        try:
            parsed.append(json.loads(L))
        except Exception:
            continue
    if not parsed:
        return []

    def weighted_pick(pool, count):
        if not pool or count <= 0:
            return []
        count = min(count, len(pool))
        priorities = np.array([clamp_float(float(p.get("priority", 1.0)), 1e-6, replay_priority_cap()) for p in pool], dtype=np.float32)
        probs = priorities / priorities.sum()
        idx = np.random.choice(len(pool), size=count, replace=False, p=probs)
        return [pool[i] for i in idx]

    batch_size = min(int(batch_size), len(parsed))
    blunder_pool = [
        p for p in parsed
        if "blunder" in str(p.get("reason", "")) or p.get("blunder_reason") is not None or p.get("effective_drop_cp") is not None
    ]
    blunder_quota = min(len(blunder_pool), max(1, batch_size // 3)) if blunder_pool else 0
    chosen = weighted_pick(blunder_pool, blunder_quota)
    chosen_ids = {id(p) for p in chosen}
    remaining_pool = [p for p in parsed if id(p) not in chosen_ids]
    chosen.extend(weighted_pick(remaining_pool, batch_size - len(chosen)))
    return chosen

def replay_train_step():
    batch = sample_replay(replay_batch_size())
    if not batch:
        return
    for sample in batch:
        try:
            phi_s = np.array(sample["phi_s"], dtype=np.float32)
            if "target" in sample:
                target = float(sample.get("target", 0.0))
            else:
                phi_s_next = np.array(sample["phi_s_next"], dtype=np.float32)
                reward = sample.get("reward", 0.0)
                terminal = sample.get("terminal", False)
                if terminal:
                    target = reward / 1000.0
                else:
                    v_next = NN.predict(phi_s_next)
                    target = reward / 1000.0 + discount_factor() * v_next
            NN.train_step(phi_s, target)
        except Exception:
            continue
    NN.save()

_last_bulk_train = time.time()

def replay_training_loop():
    global _last_bulk_train
    while TRAIN_THREAD_RUNNING:
        try:
            if live_move_priority_active():
                time.sleep(BACKGROUND_TRAIN_SLEEP_WHEN_LIVE_S)
                continue
            replay_train_step()
            if time.time() - _last_bulk_train > replay_bulk_interval():
                for _ in range(replay_bulk_steps()):
                    replay_train_step()
                _last_bulk_train = time.time()
        except Exception as e:
            print("[REPLAY] training error:", e)
        time.sleep(replay_train_interval())

_replay_thread = threading.Thread(target=replay_training_loop, daemon=True)
_replay_thread.start()

_last_live_past_game_train = 0.0

# -------------------------
# Blunder logging
# -------------------------
def log_blunder(game_id, ply_index, move_uci, value_before, value_after):
    entry = {
        "time": time.time(),
        "game_id": game_id,
        "ply": ply_index,
        "move": move_uci,
        "value_before": value_before,
        "value_after": value_after,
        "drop": value_after - value_before
    }
    try:
        with open(BLUNDER_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        print("[LEARN] Failed to log blunder:", e)

# -------------------------
# Transposition table helpers
# -------------------------
class TTEntry:
    def __init__(self, depth, value, flag, move, pv=None):
        self.depth = depth
        self.value = value
        self.flag = flag
        self.move = move
        self.pv = pv or []
        self.time = time.time()

def tt_get(key):
    return TT.get(key)

def tt_put(key, depth, value, flag, move):
    capacity = dynamic_tt_capacity()
    if len(TT) > capacity:
        keys = sorted(TT.items(), key=lambda kv: kv[1].time)
        for k, _ in keys[:max(1, len(keys)//10)]:
            TT.pop(k, None)
    TT[key] = TTEntry(depth, value, flag, move)

def board_key(board: chess.Board):
    return fast_position_key(board)

def eval_cache_key(board: chess.Board):
    return fast_position_key(board)

def cached_static_eval_white(board: chess.Board) -> float:
    key = eval_cache_key(board)
    cached = EVAL_CACHE.get(key)
    if cached is not None:
        return cached
    if SEARCH_FAST_EVAL:
        try:
            val = fast_search_eval_white(board)
        except Exception:
            val = 0.0
        if len(EVAL_CACHE) > dynamic_eval_cache_capacity():
            EVAL_CACHE.clear()
        EVAL_CACHE[key] = val
        return val
    if board.is_checkmate() or board.is_stalemate() or board.is_insufficient_material():
        val = float(handcrafted_eval(board))
        EVAL_CACHE[key] = val
        return val
    try:
        nn_val = NN.predict(extract_features(board)) * 1000.0
        nn_clamp = search_nn_clamp_cp(board)
        nn_val = max(-nn_clamp, min(nn_clamp, nn_val))
    except Exception:
        nn_val = 0.0
    try:
        handcrafted = handcrafted_eval(board)
    except Exception:
        handcrafted = 0.0
    val = float(0.2 * nn_val + 0.8 * handcrafted)
    eval_clamp = search_eval_clamp_cp(board)
    val = max(-eval_clamp, min(eval_clamp, val))
    if len(EVAL_CACHE) > dynamic_eval_cache_capacity():
        EVAL_CACHE.clear()
    EVAL_CACHE[key] = val
    return val

# -------------------------
# Static Exchange Evaluation (SEE)
# -------------------------
def see(board: chess.Board, move: chess.Move) -> int:
    if not board.is_capture(move):
        return 0
    to_sq = move.to_square
    captured_piece = board.piece_at(to_sq)
    if captured_piece is None and board.is_en_passant(move):
        cap_sq = to_sq + (8 if board.turn == chess.BLACK else -8)
        captured_piece = board.piece_at(cap_sq)
    captured_value = PIECE_VALUES.get(captured_piece.piece_type, 0) if captured_piece else 0
    b = board.copy(stack=False)
    try:
        b.push(move)
    except Exception:
        return -999999
    gains = [captured_value]
    side = not board.turn
    while True:
        attackers = list(b.attackers(side, to_sq))
        if not attackers:
            break
        best_attacker_sq = None
        best_attacker_value = 10**9
        for a in attackers:
            p = b.piece_at(a)
            if p:
                v = PIECE_VALUES.get(p.piece_type, 0)
                if v < best_attacker_value:
                    best_attacker_value = v
                    best_attacker_sq = a
        if best_attacker_sq is None:
            break
        attacker_piece = b.piece_at(best_attacker_sq)
        attacker_type = attacker_piece.piece_type if attacker_piece else chess.PAWN
        attacker_color = attacker_piece.color if attacker_piece else side
        b.remove_piece_at(best_attacker_sq)
        b.set_piece_at(to_sq, chess.Piece(attacker_type, attacker_color))
        gains.append(best_attacker_value)
        side = not side
    net = 0
    for i in range(len(gains)-1, -1, -1):
        if i == len(gains)-1:
            net = gains[i]
        else:
            net = gains[i] - max(0, net)
    return int(net)

def quick_capture_order_score(board: chess.Board, move: chess.Move):
    captured_piece = board.piece_at(move.to_square)
    if captured_piece is None and board.is_en_passant(move):
        captured_piece = chess.Piece(chess.PAWN, not board.turn)
    moving_piece = board.piece_at(move.from_square)
    captured_value = PIECE_VALUES.get(captured_piece.piece_type, 0) if captured_piece else 0
    moving_value = PIECE_VALUES.get(moving_piece.piece_type, 100) if moving_piece else 100
    promo_value = PIECE_VALUES.get(move.promotion, 0) if move.promotion else 0
    return captured_value * 16 - moving_value + promo_value * 8

# -------------------------
# Quiescence
# -------------------------
def quiescence(board: chess.Board, alpha: float, beta: float, color_sign: int, time_limit: float, stats, qply=0):
    if time.time() > time_limit:
        raise TimeoutError()
    stats.nodes += 1
    if qply >= QSEARCH_MAX_PLY:
        return color_sign * cached_static_eval_white(board)
    if board.is_check():
        best = -1e9
        evasions = sorted(list(board.legal_moves), key=lambda m: move_order_key(board, m, None), reverse=True)
        if len(evasions) > QSEARCH_EVASION_CAP:
            evasions = evasions[:QSEARCH_EVASION_CAP]
        if not evasions:
            return -99999.0
        for mv in evasions:
            board.push(mv)
            try:
                score = -quiescence(board, -beta, -alpha, -color_sign, time_limit, stats, qply=qply + 1)
            except TimeoutError:
                board.pop()
                raise
            board.pop()
            if score > best:
                best = score
            if score >= beta:
                return score
            if score > alpha:
                alpha = score
        return best
    stand_pat = color_sign * cached_static_eval_white(board)
    if stand_pat >= beta:
        return stand_pat
    if alpha < stand_pat:
        alpha = stand_pat
    caps = []
    for m in board.legal_moves:
        if not board.is_capture(m) and m.promotion is None:
            continue
        try:
            see_val = quick_capture_order_score(board, m) if board.is_capture(m) else PIECE_VALUES.get(m.promotion, 0)
        except Exception:
            see_val = 0
        if see_val >= -220:
            caps.append((see_val, m))
    caps_sorted = [m for _, m in sorted(caps, key=lambda item: item[0], reverse=True)[:QSEARCH_CAPTURE_CAP]]
    for mv in caps_sorted:
        board.push(mv)
        try:
            score = -quiescence(board, -beta, -alpha, -color_sign, time_limit, stats, qply=qply + 1)
        except TimeoutError:
            board.pop()
            raise
        board.pop()
        if score >= beta:
            return score
        if score > alpha:
            alpha = score
    return alpha

# -------------------------
# Search: negamax with alpha-beta, null-move, LMR, killer/history
# -------------------------
class SearchStats:
    def __init__(self):
        self.nodes = 0

def can_null_move(board, depth):
    if depth <= 2:
        return False
    if board.is_check():
        return False
    pieces = [p for p in board.piece_map().values() if p.piece_type != chess.PAWN]
    reduction = null_move_reduction(board, depth)
    return len(pieces) >= 2 and depth > reduction + 1

def move_order_key(board, move, pv_move=None, check_quiets=True):
    if pv_move is not None and move == pv_move:
        return 1000000
    promotion_bonus = PIECE_VALUES.get(move.promotion, 0) if move.promotion else 0
    if board.is_capture(move):
        try:
            s = quick_capture_order_score(board, move)
        except Exception:
            s = 0
        if s >= 0:
            return 900000 + promotion_bonus * 12 + s
        return 500 + promotion_bonus * 12 + s
    if move.promotion:
        return 850000 + promotion_bonus * 12
    check_bonus = 0
    if check_quiets:
        try:
            if board.gives_check(move):
                check_bonus = 60000
        except Exception:
            check_bonus = 0
    castle_bonus_order = 25000 if board.is_castling(move) else 0
    depth = len(board.move_stack)
    k1 = KILLER1.get(depth)
    k2 = KILLER2.get(depth)
    if k1 and move == k1:
        return 800000 + check_bonus + castle_bonus_order
    if k2 and move == k2:
        return 700000 + check_bonus + castle_bonus_order
    key = (move.from_square, move.to_square)
    hist = HISTORY_HEUR.get(key, 0)
    return 1000 + check_bonus + castle_bonus_order + hist

def negamax_ab(board: chess.Board, depth: int, alpha: float, beta: float, color_sign: int, stats: SearchStats, time_limit: float, pv_move=None):
    if time.time() > time_limit:
        raise TimeoutError()
    stats.nodes += 1
    key = board_key(board)
    alpha_orig = alpha
    beta_orig = beta
    tt_move = pv_move
    tt_entry = tt_get(key)
    if tt_entry:
        if tt_entry.move is not None and tt_move is None:
            tt_move = tt_entry.move
        if tt_entry.depth >= depth:
            if tt_entry.flag == "EXACT":
                return tt_entry.value, tt_entry.pv
            elif tt_entry.flag == "LOWER":
                alpha = max(alpha, tt_entry.value)
            elif tt_entry.flag == "UPPER":
                beta = min(beta, tt_entry.value)
            if alpha >= beta:
                return tt_entry.value, tt_entry.pv

    if depth <= 0 or board.is_game_over():
        val = quiescence(board, alpha, beta, color_sign, time_limit, stats)
        return val, []

    if can_null_move(board, depth):
        try:
            board.push(chess.Move.null())
            reduction = null_move_reduction(board, depth)
            val_null, _ = negamax_ab(board, depth - 1 - reduction, -beta, -beta + 1, -color_sign, stats, time_limit, pv_move=None)
            board.pop()
            if -val_null >= beta:
                return beta, []
        except TimeoutError:
            if board.move_stack and board.move_stack[-1].uci() == "0000":
                board.pop()
            raise

    best_val = -1e9
    best_move = None
    best_pv = []

    moves = list(board.legal_moves)
    ordered = sorted(moves, key=lambda m: move_order_key(board, m, tt_move, check_quiets=(depth <= 2)), reverse=True)

    move_count = 0
    for mv in ordered:
        move_count += 1
        is_capture = board.is_capture(mv)
        gives_check = board.gives_check(mv)
        board.push(mv)
        reduction = 0
        try:
            reduction = lmr_reduction(
                board,
                depth,
                move_count,
                is_capture,
                gives_check,
                is_promotion=mv.promotion is not None,
                is_pv=(move_count == 1 or (tt_move is not None and mv == tt_move)),
            )
            if reduction:
                val, pv = negamax_ab(board, depth - 1 - reduction, -alpha - 1, -alpha, -color_sign, stats, time_limit, pv_move=None)
                val = -val
                if val > alpha and val < beta:
                    val, pv = negamax_ab(board, depth - 1, -beta, -alpha, -color_sign, stats, time_limit, pv_move=None)
                    val = -val
            else:
                if move_count == 1:
                    val, pv = negamax_ab(board, depth - 1, -beta, -alpha, -color_sign, stats, time_limit, pv_move=None)
                    val = -val
                else:
                    val, pv = negamax_ab(board, depth - 1, -alpha - 1, -alpha, -color_sign, stats, time_limit, pv_move=None)
                    val = -val
                    if alpha < val < beta:
                        val, pv = negamax_ab(board, depth - 1, -beta, -alpha, -color_sign, stats, time_limit, pv_move=None)
                        val = -val
        except TimeoutError:
            board.pop()
            raise
        board.pop()

        if val > best_val:
            best_val = val
            best_move = mv
            best_pv = [mv] + pv

        if val > alpha:
            alpha = val
            d = len(board.move_stack)
            if not board.is_capture(mv):
                keyh = (mv.from_square, mv.to_square)
                HISTORY_HEUR[keyh] = HISTORY_HEUR.get(keyh, 0) + (1 << max(0, depth))
                if KILLER1.get(d) != mv:
                    KILLER2[d] = KILLER1.get(d)
                    KILLER1[d] = mv

        if alpha >= beta:
            break

    flag = "EXACT"
    if best_val <= alpha_orig:
        flag = "UPPER"
    elif best_val >= beta_orig:
        flag = "LOWER"
    tt_put(key, depth, best_val, flag, best_move)
    entry = tt_get(key)
    if entry:
        entry.pv = best_pv
    return best_val, best_pv

def root_depth_one_fallback(board: chess.Board, moves, color_sign: int):
    ordered = sorted(moves, key=lambda m: move_order_key(board, m, None), reverse=True)
    best_move = None
    best_score = -1e9
    root_scores = {}
    nodes = 0

    for mv in ordered:
        pushed = False
        try:
            board.push(mv)
            pushed = True
            score = color_sign * cached_static_eval_white(board)
        except Exception:
            score = float(move_order_key(board, mv, None)) / 1000.0
        finally:
            if pushed:
                try:
                    board.pop()
                except Exception:
                    pass

        try:
            score += float(material_delta_for_move(board, mv)) * 0.08
        except Exception:
            pass
        try:
            if board.is_capture(mv):
                score += float(see(board, mv)) * 0.04
        except Exception:
            pass
        try:
            if board.gives_check(mv):
                score += 25.0
            if board.is_castling(mv):
                score += castling_bonus(board) * 0.4
            if is_forbidden_early_edge_pawn_push(board, mv):
                score -= 500.0
        except Exception:
            pass

        nodes += 1
        root_scores[mv.uci()] = score
        if score > best_score:
            best_score = score
            best_move = mv

    if best_move is None and ordered:
        best_move = ordered[0]
        best_score = 0.0
        nodes = max(1, nodes)
        root_scores[best_move.uci()] = best_score
    return best_move, best_score, nodes, root_scores

def root_search_width(board: chess.Board, depth, ordered_moves, max_time_ms):
    legal_count = len(ordered_moves)
    if legal_count <= 1:
        return legal_count
    try:
        if board.is_check():
            return legal_count
    except Exception:
        pass
    if legal_count <= 10:
        return legal_count

    forced_count = 0
    for mv in ordered_moves:
        try:
            if board.is_capture(mv) or board.gives_check(mv) or mv.promotion is not None:
                forced_count += 1
        except Exception:
            continue

    if depth <= 2:
        if max_time_ms < 500:
            width = 4
        elif max_time_ms < 900:
            width = 6
        elif max_time_ms < 1500:
            width = 8
        else:
            width = 10
    elif depth == 3:
        width = 5 if max_time_ms < 900 else 7
    elif depth == 4:
        width = 4 if max_time_ms < 1500 else 5
    else:
        width = 3 if max_time_ms < 1500 else 4

    if max_time_ms >= 3500:
        width += 1
    if max_time_ms >= 6500:
        width += 2

    width = max(width, forced_count + 2)
    return clamp_int(width, 1, legal_count)

def search_best_move_full_per_move(board: chess.Board, max_time_ms: int, depth_ceiling=None):
    moves = list(board.legal_moves)
    if not moves:
        return None, 0.0, 0, 0
    EVAL_CACHE.clear()
    start = time.time()
    time_limit = start + max_time_ms / 1000.0
    stats = SearchStats()
    color_sign = 1 if board.turn == chess.WHITE else -1

    best_move, best_score, fallback_nodes, root_scores = root_depth_one_fallback(board, moves, color_sign)
    stats.nodes += fallback_nodes
    depth_reached = 1 if best_move is not None else 0

    max_depth = max(1, int(depth_ceiling)) if depth_ceiling is not None else 64
    if max_depth <= 1:
        return best_move, best_score, depth_reached, stats.nodes

    depth = 2
    while True:
        if depth > max_depth:
            break
        if time.time() > time_limit:
            break
        window = aspiration_window(board, depth, best_score)
        low = best_score - window if best_move is not None else -1e9
        high = best_score + window if best_move is not None else 1e9
        local_best_move = None
        local_best_score = -1e9
        searched_any = False
        ordered_all = sorted(
            moves,
            key=lambda m: (
                1 if best_move is not None and m == best_move else 0,
                root_scores.get(m.uci(), -1e9),
                move_order_key(board, m, best_move)
            ),
            reverse=True
        )
        width = root_search_width(board, depth, ordered_all, max_time_ms)
        ordered = ordered_all[:width]

        searched_count = 0
        timed_out = False
        for move_index, mv in enumerate(ordered):
            if time.time() > time_limit:
                timed_out = True
                break
            board.push(mv)
            try:
                val, pv = negamax_ab(board, depth - 1, -high, -low, -color_sign, stats, time_limit, pv_move=None)
                val = -val
                if (val <= low or val >= high) and time.time() < time_limit and (depth <= 3 or move_index < 4 or mv == best_move):
                    val, pv = negamax_ab(board, depth - 1, -1e9, 1e9, -color_sign, stats, time_limit, pv_move=None)
                    val = -val
            except TimeoutError:
                board.pop()
                timed_out = True
                break
            board.pop()
            searched_any = True
            searched_count += 1
            try:
                if board.is_capture(mv):
                    val += see(board, mv) * 0.01
            except Exception:
                pass
            root_scores[mv.uci()] = val
            if val > local_best_score:
                local_best_score = val
                local_best_move = mv
        if not searched_any:
            break
        usable_partial = searched_count >= max(1, min(3, len(ordered)))
        if local_best_move is not None and (not timed_out or usable_partial):
            best_move = local_best_move
            best_score = local_best_score
            depth_reached = depth
        if timed_out:
            break
        depth += 1

    nodes = stats.nodes
    return best_move, best_score, depth_reached, nodes

# -------------------------
# Tactical helpers & analysis
# -------------------------
def shallow_tactical_probe(board: chess.Board, move: chess.Move, depth: int = 1):
    b = board.copy(stack=False)
    try:
        b.push(move)
    except Exception:
        return -999999
    def probe_minimax(bb, d, side):
        if d == 0 or bb.is_game_over():
            return 0
        best = -999999 if side == 1 else 999999
        moves = [m for m in bb.legal_moves if bb.is_capture(m)]
        if not moves:
            return 0
        for m in moves:
            captured = 0
            if bb.is_capture(m):
                to_sq = m.to_square
                captured_piece = bb.piece_at(to_sq)
                if captured_piece:
                    captured = PIECE_VALUES.get(captured_piece.piece_type, 0)
            bb.push(m)
            val = probe_minimax(bb, d - 1, -side)
            bb.pop()
            score = (captured if side == 1 else -captured) + val
            if side == 1:
                best = max(best, score)
            else:
                best = min(best, score)
        return best
    mover = 1
    res = probe_minimax(b, depth, mover)
    return res

def is_piece_hanging_after_move(board: chess.Board, move: chess.Move):
    b = board.copy(stack=False)
    try:
        b.push(move)
    except Exception:
        return True, 999999
    my_color = not b.turn
    worst_loss = 0
    for sq in chess.SQUARES:
        p = b.piece_at(sq)
        if not p or p.color != my_color or p.piece_type == chess.KING:
            continue
        attackers = list(b.attackers(not my_color, sq))
        if not attackers:
            continue
        defenders = list(b.attackers(my_color, sq))
        capture_move, best_capture_see = best_legal_capture_on_square(b, sq)
        if capture_move is None:
            continue
        attacker_vals = [PIECE_VALUES.get(b.piece_at(a).piece_type, 0) for a in attackers if b.piece_at(a)]
        min_attacker = min(attacker_vals) if attacker_vals else 0
        piece_val = PIECE_VALUES.get(p.piece_type, 0)
        count_loss = max(0, piece_val - min_attacker) if len(attackers) > len(defenders) else 0
        free_loss = piece_val if not defenders else 0
        loss = max(float(best_capture_see), float(count_loss), float(free_loss))
        if loss > 0:
            worst_loss = max(worst_loss, loss)
    return (worst_loss > 0), worst_loss

def attackers_defenders_count(board: chess.Board, square: int):
    attackers_white = len(list(board.attackers(chess.WHITE, square)))
    attackers_black = len(list(board.attackers(chess.BLACK, square)))
    defenders_white = len(list(board.attackers(chess.WHITE, square)))
    defenders_black = len(list(board.attackers(chess.BLACK, square)))
    return attackers_white, attackers_black, defenders_white, defenders_black

def opponent_best_response_score(board: chess.Board, depth=None, time_ms=None):
    b = board.copy(stack=False)
    try:
        profile = position_complexity_profile(b)
        if time_ms is None:
            synthetic_clock = low_time_clock_ms(b)
            time_ms = bot_think_time_ms(synthetic_clock, b, profile=profile)
        if depth is None:
            depth = bot_search_depth_ceiling(low_time_clock_ms(b), b, profile=profile)
        mv, score, d, nodes = search_best_move_full_per_move(b, max_time_ms=max(10, int(time_ms)), depth_ceiling=max(1, int(depth)))
        return score
    except Exception:
        return 0.0

def analyze_move_effects(board: chess.Board, move: chess.Move):
    res = {}
    b = board.copy(stack=False)
    try:
        b.push(move)
    except Exception:
        return {"error": "illegal"}
    attacked = []
    creates_threats = []
    weak_spots = []
    for sq in chess.SQUARES:
        p = b.piece_at(sq)
        if p and p.color != board.turn:
            if b.is_attacked_by(board.turn, sq):
                attacked.append((sq, p.piece_type))
                creates_threats.append((sq, p.piece_type))
    for sq in chess.SQUARES:
        attackers = len(list(b.attackers(not board.turn, sq)))
        defenders = len(list(b.attackers(board.turn, sq)))
        if attackers > defenders + 1:
            weak_spots.append((sq, attackers, defenders))
    hanging, worst_loss = is_piece_hanging_after_move(board, move)
    opp_score = opponent_best_response_score(b)
    atk_w, atk_b, def_w, def_b = attackers_defenders_count(b, move.to_square)
    res["attacks"] = attacked
    res["creates_threats"] = creates_threats
    res["weak_spots"] = weak_spots
    res["hanging"] = hanging
    res["worst_loss"] = worst_loss
    res["opp_best_reply_score"] = opp_score
    res["atk_def"] = (atk_w, atk_b, def_w, def_b)
    return res

# -------------------------
# Engine integration helpers
# -------------------------
def find_engine_path():
    p = shutil.which("stockfish")
    if p:
        return p
    for path in ENGINE_PATHS:
        if os.path.exists(path):
            return path
    return None

def init_engine(path=None, threads=1, hash_mb=16):
    global ENGINE, ENGINE_AVAILABLE
    with ENGINE_LOCK:
        if ENGINE is not None:
            return True
        engine_path = path or find_engine_path()
        if not engine_path or not chess_engine_available:
            ENGINE_AVAILABLE = False
            return False
        try:
            ENGINE = chess.engine.SimpleEngine.popen_uci(engine_path)
            try:
                ENGINE.configure({"Threads": threads, "Hash": hash_mb})
            except Exception:
                pass
            ENGINE_AVAILABLE = True
            print(f"[ENGINE] Started engine at {engine_path}")
            return True
        except Exception as e:
            print(f"[ENGINE] Failed to start engine: {e}")
            ENGINE = None
            ENGINE_AVAILABLE = False
            return False

def close_engine():
    global ENGINE, ENGINE_AVAILABLE
    with ENGINE_LOCK:
        if ENGINE is not None:
            try:
                ENGINE.quit()
            except Exception:
                pass
            ENGINE = None
        ENGINE_AVAILABLE = False

def dynamic_engine_analysis_depth(board: chess.Board, game_id=None, severity_cp=0.0):
    profile = position_complexity_profile(board)
    synthetic_clock = low_time_clock_ms(board) + int(abs(float(severity_cp)) * 25.0)
    depth = bot_search_depth_ceiling(synthetic_clock, board, game_id=game_id, profile=profile)
    if profile["endgame"]:
        depth += 1
    if profile["promotion_count"]:
        depth += 1
    return max(1, depth)

def evaluate_with_engine(board: chess.Board, depth: int = None, time_limit_s: float = None):
    global ENGINE, ENGINE_AVAILABLE
    if not chess_engine_available:
        return None
    if not ENGINE_AVAILABLE:
        ok = init_engine()
        if not ok:
            return None
    with ENGINE_LOCK:
        try:
            if depth is None and time_limit_s is None:
                depth = dynamic_engine_analysis_depth(board)
            if depth is not None:
                limit = chess.engine.Limit(depth=int(depth))
            elif time_limit_s is not None:
                limit = chess.engine.Limit(time=float(time_limit_s))
            else:
                limit = chess.engine.Limit(depth=dynamic_engine_analysis_depth(board))
            info = ENGINE.analyse(board, limit)
            score = info.get("score")
            if score is None:
                return None
            if score.is_mate():
                mate_in = score.white().mate()
                cp = 100000 if mate_in > 0 else -100000
            else:
                cp = score.white().score(mate_score=100000)
            return float(cp)
        except Exception as e:
            print(f"[ENGINE] evaluation error: {e}")
            try:
                close_engine()
            except Exception:
                pass
            return None

def analyze_move_effects_with_engine(board: chess.Board, move: chess.Move, engine_depth=None):
    base = analyze_move_effects(board, move)
    try:
        bcopy = board.copy(stack=False)
        if engine_depth is None:
            engine_depth = dynamic_engine_analysis_depth(bcopy)
        eval_before = evaluate_with_engine(bcopy, depth=engine_depth)
        try:
            bcopy.push(move)
            eval_after = evaluate_with_engine(bcopy, depth=engine_depth)
        except Exception:
            eval_after = None
        base["engine_before"] = eval_before
        base["engine_after"] = eval_after
        if board.is_capture(move) or (eval_before is not None and eval_after is not None):
            if eval_before is None or eval_after is None:
                base["trade_advice"] = "unknown"
            else:
                delta = eval_after - eval_before
                mover = board.turn
                mover_delta = delta if mover == chess.WHITE else -delta
                if mover_delta > 30:
                    base["trade_advice"] = "good"
                elif mover_delta < -30:
                    base["trade_advice"] = "bad"
                else:
                    base["trade_advice"] = "equal"
        else:
            base["trade_advice"] = "not_trade"
    except Exception:
        base["engine_before"] = None
        base["engine_after"] = None
        base["trade_advice"] = "unknown"
    return base

def training_eval_white_cp(board: chess.Board, engine_depth=None, game_id=None, severity_cp=0.0):
    try:
        if engine_depth is None:
            engine_depth = dynamic_engine_analysis_depth(board, game_id=game_id, severity_cp=severity_cp)
        engine_eval = evaluate_with_engine(board, depth=engine_depth)
        if engine_eval is not None:
            return bounded_value_cp(engine_eval, board), "engine"
    except Exception:
        pass
    try:
        nn_cp = bounded_nn_value_cp(extract_features(board), board)
    except Exception:
        nn_cp = 0.0
    try:
        hand_cp = handcrafted_eval(board)
    except Exception:
        hand_cp = 0.0
    return bounded_value_cp(0.65 * hand_cp + 0.35 * nn_cp, board), "hybrid"

def append_blunder_replay(sample, severity_cp, repeat=0, reason=None, copies=None, augment_mirror=True):
    sample = dict(sample)
    sample["priority"] = blunder_replay_priority(severity_cp, repeat=repeat, reason=reason)
    sample["reason"] = sample.get("reason", "blunder_corrective")
    if copies is None:
        copies = blunder_replay_copies(severity_cp, repeat=repeat)
    for copy_index in range(max(1, int(copies))):
        enriched = dict(sample)
        enriched["blunder_copy"] = copy_index
        append_replay(enriched, augment_mirror=augment_mirror)

def find_blunder_safe_alternatives(board_before: chess.Board, bad_move: chess.Move, max_alts=3):
    alternatives = []
    seen = {bad_move.uci()}
    try:
        scored = score_live_move_candidates(
            board_before.copy(stack=True),
            low_time_clock_ms(board_before) * 4,
            pre_book_move=None,
            fast_book_mode=False,
            critical_move_mode=False,
            emergency_move_mode=False,
            low_time_move_mode=False,
        )
    except Exception:
        scored = []

    if not scored:
        scored = [(move_order_key(board_before, mv, None), mv, {}) for mv in board_before.legal_moves]
        scored.sort(key=lambda item: item[0], reverse=True)

    for _, mv, meta in scored:
        if len(alternatives) >= max_alts:
            break
        uci = mv.uci()
        if uci in seen:
            continue
        seen.add(uci)
        try:
            if is_forbidden_early_edge_pawn_push(board_before, mv):
                continue
            if meta and meta.get("reason") in ("error", "unsafe_capture", "free_capture_square"):
                continue
            if not destination_safety_is_acceptable(board_before, mv, meta or {}):
                continue
            b_alt = board_before.copy(stack=False)
            b_alt.push(mv)
            phi_alt = extract_features(b_alt)
            eval_alt, source = training_eval_white_cp(b_alt)
            alternatives.append({
                "move": mv,
                "board_after": b_alt,
                "phi_after": phi_alt,
                "eval_white_cp": eval_alt,
                "source": source,
                "meta": meta or {},
            })
        except Exception:
            continue
    return alternatives

def corrective_training_on_blunder(
    game_id,
    phi_before,
    phi_after,
    board_after,
    uci_move,
    drop_cp,
    engine_depth=None,
    corrective_steps=None,
    board_before=None,
    repeat=0,
    reason=None,
):
    mover = not board_after.turn
    severity_cp = effective_blunder_severity_cp(drop_cp, board_after)
    reward_cp = -severity_cp if mover == chess.WHITE else severity_cp
    engine_eval, eval_source = training_eval_white_cp(board_after, engine_depth=engine_depth, game_id=game_id, severity_cp=severity_cp)
    target = engine_eval / 1000.0
    print(f"[BLUNDER-LEARN] target={engine_eval:.1f}cp source={eval_source} move={uci_move} raw_drop={drop_cp:.1f}cp effective={severity_cp:.1f}cp")
    if corrective_steps is None:
        corrective_steps = blunder_corrective_steps(severity_cp, repeat, board_after, game_id=game_id)
    steps = max(1, corrective_steps)
    # Train the bad resulting position directly; search compares candidate after-states.
    for _ in range(steps):
        try:
            NN.train_step(phi_after, target)
        except Exception:
            break

    # Train the parent state lightly toward the bad transition target, without
    # erasing that the original position may still have good alternatives.
    try:
        current_pre = NN.predict(phi_before)
        parent_target = current_pre * 0.55 + target * 0.45
    except Exception:
        parent_target = target
    for _ in range(max(1, steps // 3)):
        try:
            NN.train_step(phi_before, parent_target)
        except Exception:
            break

    append_blunder_replay({
        "phi_s": phi_before.tolist(),
        "phi_s_next": phi_after.tolist(),
        "reward": reward_cp,
        "target": target,
        "terminal": False,
        "move": uci_move,
        "reason": "blunder_bad_move",
        "raw_drop_cp": float(drop_cp),
        "effective_drop_cp": float(severity_cp),
        "blunder_reason": reason or "unknown",
    }, severity_cp, repeat=repeat, reason=reason, augment_mirror=True)

    if board_before is not None:
        try:
            bad_move = chess.Move.from_uci(uci_move)
            mover_sign = 1 if board_before.turn == chess.WHITE else -1
            before_eval, _ = training_eval_white_cp(board_before, game_id=game_id, severity_cp=severity_cp)
            safe_alts = find_blunder_safe_alternatives(board_before, bad_move, max_alts=3)
            trained_alts = 0
            for alt in safe_alts:
                alt_eval = float(alt["eval_white_cp"])
                if mover_sign * (alt_eval - engine_eval) < max(80.0, severity_cp * 0.10):
                    continue
                alt_target = alt_eval / 1000.0
                alt_steps = clamp_int(1 + severity_cp / 900.0, 1, max(2, steps // 2))
                for _ in range(alt_steps):
                    try:
                        NN.train_step(alt["phi_after"], alt_target)
                    except Exception:
                        break
                alt_reward_white = alt_eval - before_eval
                append_blunder_replay({
                    "phi_s": phi_before.tolist(),
                    "phi_s_next": alt["phi_after"].tolist(),
                    "reward": alt_reward_white,
                    "target": alt_target,
                    "terminal": alt["board_after"].is_game_over(),
                    "move": alt["move"].uci(),
                    "avoids": uci_move,
                    "reason": "blunder_safe_alternative",
                    "bad_eval_white_cp": float(engine_eval),
                    "alt_eval_white_cp": float(alt_eval),
                    "effective_drop_cp": float(severity_cp),
                    "blunder_reason": reason or "unknown",
                }, severity_cp, repeat=repeat, reason=reason, copies=max(1, blunder_replay_copies(severity_cp, repeat=repeat) // 2), augment_mirror=True)
                trained_alts += 1
            if trained_alts:
                print(f"[BLUNDER-LEARN] trained {trained_alts} safer alternative(s) for {uci_move}")
        except Exception as e:
            print(f"[BLUNDER-LEARN] contrast alternatives failed for {uci_move}: {e}")

    try:
        td_lambda_update(game_id, reward_cp=reward_cp)
    except Exception:
        pass

# -------------------------
# Rematch helper (auto-rematch after game end) - improved handling for missing scope
# -------------------------
def attempt_auto_rematch(game_id, delay_s=3):
    """
    Try to request a rematch for the finished game after delay_s seconds.
    Improved handling for 403 Missing scope: board:play and clearer logging.
    Returns True on success, False on failure.
    """
    try:
        time.sleep(max(0.0, float(delay_s)))
    except Exception:
        time.sleep(3.0)

    # Try berserk client helpers first (best-effort; may not exist)
    try:
        if hasattr(client.bots, "rematch"):
            try:
                resp = client.bots.rematch(game_id)
                print(f"[REMATCH] client.bots.rematch response: {resp}")
                return True
            except Exception as e:
                print("[REMATCH] client.bots.rematch failed:", e)
        if hasattr(client.games, "rematch"):
            try:
                resp = client.games.rematch(game_id)
                print(f"[REMATCH] client.games.rematch response: {resp}")
                return True
            except Exception as e:
                print("[REMATCH] client.games.rematch failed:", e)
    except Exception:
        pass

    # Fallback: direct HTTP POST to Lichess rematch endpoint
    try:
        url = f"https://lichess.org/api/board/game/{game_id}/rematch"
        headers = {"Authorization": f"Bearer {TOKEN}"}
        r = requests.post(url, headers=headers, timeout=8.0)
        if r.status_code in (200, 201, 202):
            print(f"[REMATCH] Rematch request accepted (HTTP {r.status_code}).")
            return True
        else:
            # Log full response for debugging
            text = r.text if r.text is not None else "<no body>"
            print(f"[REMATCH] Rematch HTTP request returned {r.status_code}: {text}")

            # Specific helpful guidance for the common 403 / missing scope case
            try:
                body = r.json()
            except Exception:
                body = None

            if r.status_code == 403 or (isinstance(body, dict) and "error" in body and "Missing scope" in str(body.get("error"))):
                print("[REMATCH] Permission error: your bot token is missing the required scope 'board:play'.")
                print("[REMATCH] Fix: create or replace the bot token with the 'board:play' permission and update TOKEN in your config.")
                print("[REMATCH] After updating the token, restart the bot so the new token is used.")
            return False
    except Exception as e:
        print("[REMATCH] HTTP rematch attempt failed:", e)

    print("[REMATCH] All rematch attempts failed for game", game_id)
    return False

# -------------------------
# Material-aware helpers
# -------------------------
def material_balance(board: chess.Board) -> int:
    mat = 0
    for sq in chess.SQUARES:
        p = board.piece_at(sq)
        if p:
            val = PIECE_VALUES.get(p.piece_type, 0)
            mat += val if p.color == chess.WHITE else -val
    return int(mat)

def material_delta_for_move(board: chess.Board, move: chess.Move) -> int:
    b = board.copy(stack=False)
    before = material_balance(b)
    try:
        b.push(move)
    except Exception:
        return 0
    after = material_balance(b)
    delta = after - before
    if board.turn == chess.BLACK:
        delta = -delta
    return int(delta)

def captured_piece_for_move(board: chess.Board, move: chess.Move):
    if not board.is_capture(move):
        return None
    if board.is_en_passant(move):
        cap_sq = move.to_square + (8 if board.turn == chess.BLACK else -8)
        return board.piece_at(cap_sq)
    return board.piece_at(move.to_square)

def best_legal_capture_on_square(board_after: chess.Board, square: int):
    """
    board_after must be the position after our candidate move, with the opponent to move.
    Returns the opponent's best legal capture of the piece on square, measured by SEE.
    """
    best_move = None
    best_see = None
    for reply in board_after.legal_moves:
        captures_square = reply.to_square == square
        if board_after.is_en_passant(reply):
            cap_sq = reply.to_square + (8 if board_after.turn == chess.BLACK else -8)
            captures_square = cap_sq == square
        if not captures_square or not board_after.is_capture(reply):
            continue
        try:
            see_val = see(board_after, reply)
        except Exception:
            captured = board_after.piece_at(square)
            see_val = PIECE_VALUES.get(captured.piece_type, 0) if captured else 0
        if best_see is None or see_val > best_see:
            best_see = see_val
            best_move = reply
    return best_move, float(best_see if best_see is not None else 0.0)

def destination_safety_after_move(board: chess.Board, move: chess.Move):
    """
    Evaluate whether the moved piece lands on a square where the opponent can win it.
    This uses both raw attacker/defender counts and legal capture SEE, so pinned
    attackers do not create false positives.
    """
    details = {
        "attackers": 0,
        "defenders": 0,
        "legal_capture": None,
        "legal_capture_see": 0.0,
        "moved_value": 0,
        "penalty_cp": 0.0,
        "unsafe": False,
        "free_capture": False,
        "imbalance": 0,
    }
    try:
        b = board.copy(stack=False)
        mover = b.turn
        b.push(move)
    except Exception:
        details["unsafe"] = True
        details["free_capture"] = True
        details["penalty_cp"] = -100000.0
        return details

    square = move.to_square
    opponent = b.turn
    moved_piece = b.piece_at(square)
    if moved_piece is None or moved_piece.color != mover or moved_piece.piece_type == chess.KING:
        return details

    attackers = list(b.attackers(opponent, square))
    defenders = list(b.attackers(mover, square))
    attackers_count = len(attackers)
    defenders_count = len(defenders)
    legal_capture, legal_capture_see = best_legal_capture_on_square(b, square)
    legal_capture_exists = legal_capture is not None
    moved_value = PIECE_VALUES.get(moved_piece.piece_type, 0)
    imbalance = max(0, attackers_count - defenders_count)

    details.update({
        "attackers": attackers_count,
        "defenders": defenders_count,
        "legal_capture": legal_capture.uci() if legal_capture else None,
        "legal_capture_see": float(legal_capture_see),
        "moved_value": moved_value,
        "imbalance": imbalance,
    })

    if not legal_capture_exists:
        return details

    free_capture = defenders_count == 0
    unfavorable_trade = imbalance > 0 and legal_capture_see >= min_safe_see(board, move)
    see_loses_material = legal_capture_see > 0
    unsafe = free_capture or unfavorable_trade or see_loses_material

    penalty = 0.0
    if free_capture:
        penalty += moved_value + free_capture_base_penalty(board, moved_value)
    if imbalance > 0:
        penalty += imbalance * attacker_defender_imbalance_penalty(board, moved_value)
        penalty += min(float(moved_value), float(moved_value) * 0.35 * imbalance)
    if legal_capture_see > 0:
        penalty += legal_capture_see * destination_see_penalty_scale(board)

    details["unsafe"] = bool(unsafe)
    details["free_capture"] = bool(free_capture)
    details["penalty_cp"] = -float(penalty) if unsafe else 0.0
    return details

def destination_safety_is_acceptable(board: chess.Board, move: chess.Move, meta=None) -> bool:
    details = None
    mat_delta = None
    if isinstance(meta, dict):
        details = meta.get("destination_safety")
        mat_delta = meta.get("mat_delta")
    if details is None:
        details = destination_safety_after_move(board, move)
    if not bool(details.get("unsafe", False)):
        return True
    return is_favorable_protected_capture(board, move, details, mat_delta=mat_delta)

def attackers_vs_defenders_after_move(board: chess.Board, move: chess.Move, square: int):
    b = board.copy(stack=False)
    try:
        b.push(move)
    except Exception:
        return 0, 0
    mover = board.turn
    opponent = not mover
    attackers = len(list(b.attackers(opponent, square)))
    defenders = len(list(b.attackers(mover, square)))
    return attackers, defenders

def piece_evaluation_reward_for_move(board: chess.Board, move: chess.Move, destination_safety=None):
    """
    Mover-perspective reward that teaches concrete piece values aggressively.
    Example: BxQ with a knight defending scores as a very strong positive pattern.
    """
    details = {
        "reward_mover": 0.0,
        "captured_value": 0,
        "moving_value": 0,
        "value_gain": 0,
        "defended": False,
        "queen_capture": False,
        "favorable_protected_capture": False,
    }
    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return details

    captured_piece = captured_piece_for_move(board, move)
    moving_value = PIECE_VALUES.get(moving_piece.piece_type, 0)
    captured_value = PIECE_VALUES.get(captured_piece.piece_type, 0) if captured_piece else 0
    destination_safety = destination_safety or destination_safety_after_move(board, move)
    defenders = int(destination_safety.get("defenders", 0))
    penalty_abs = abs(float(destination_safety.get("penalty_cp", 0.0)))
    value_gain = max(0, captured_value - moving_value)
    mat_delta = material_delta_for_move(board, move)

    reward = 0.0
    if captured_value > 0:
        reward += captured_value * piece_eval_capture_scale(board, move)
        reward += value_gain * piece_eval_value_gain_scale(board, move)
        if defenders > 0:
            reward += protected_capture_bonus(board, captured_value)
        if captured_piece and captured_piece.piece_type == chess.QUEEN:
            reward += protected_queen_capture_bonus(board, defenders)

    if mat_delta < 0:
        reward += mat_delta * 2.0

    favorable_protected_capture = (
        captured_value > moving_value
        and defenders > 0
        and mat_delta > penalty_abs + 100.0
    )

    details.update({
        "reward_mover": float(max(-piece_eval_reward_limit(board, move), min(piece_eval_reward_limit(board, move), reward))),
        "captured_value": captured_value,
        "moving_value": moving_value,
        "value_gain": value_gain,
        "defended": defenders > 0,
        "queen_capture": bool(captured_piece and captured_piece.piece_type == chess.QUEEN),
        "favorable_protected_capture": favorable_protected_capture,
    })
    return details

def is_favorable_protected_capture(board: chess.Board, move: chess.Move, destination_safety=None, mat_delta=None):
    details = piece_evaluation_reward_for_move(board, move, destination_safety)
    if mat_delta is not None:
        penalty_abs = abs(float((destination_safety or {}).get("penalty_cp", 0.0)))
        return bool(details["favorable_protected_capture"] or (details["defended"] and mat_delta > penalty_abs + 100.0 and details["value_gain"] > 0))
    return bool(details["favorable_protected_capture"])

def is_capture_safe(board: chess.Board, move: chess.Move) -> (bool, float):
    if not board.is_capture(move):
        return True, 0.0
    to_sq = move.to_square
    try:
        net = see(board, move)
    except Exception:
        net = 0
    destination_safety = destination_safety_after_move(board, move)
    attackers = destination_safety.get("attackers", 0)
    defenders = destination_safety.get("defenders", 0)
    legal_capture_see = destination_safety.get("legal_capture_see", 0.0)
    risky = attackers > (defenders * recapture_defender_weight(board))
    safety_score = net - (attackers - defenders) * 50 - max(0.0, legal_capture_see)
    safe = (not risky) and (net >= min_safe_see(board, move)) and not destination_safety.get("free_capture", False)
    return bool(safe), float(safety_score)

def instant_candidate_score(board: chess.Board, move: chess.Move):
    if is_forbidden_early_edge_pawn_push(board, move):
        return -999999.0, {"reason": "forbidden_early_edge_pawn"}
    try:
        mat_delta = material_delta_for_move(board, move)
        destination_safety = destination_safety_after_move(board, move)
        piece_eval = piece_evaluation_reward_for_move(board, move, destination_safety)
        favorable = piece_eval.get("favorable_protected_capture", False)

        score = float(mat_delta) * 1.4
        score += float(piece_eval.get("reward_mover", 0.0)) * 0.3
        score += float(destination_safety.get("penalty_cp", 0.0))
        if destination_safety.get("unsafe", False) and not favorable:
            score -= 700.0
        if board.is_capture(move):
            try:
                score += max(0, see(board, move)) * 0.6
            except Exception:
                pass
        if board.gives_check(move):
            score += 60.0
        if board.is_castling(move):
            score += castling_bonus(board)

        return score, {
            "reason": "instant_time_score",
            "mat_delta": mat_delta,
            "safe": not destination_safety.get("unsafe", False),
            "attackers_after": destination_safety.get("attackers", 0),
            "defenders_after": destination_safety.get("defenders", 0),
            "trade_ok": favorable or mat_delta >= 0,
            "destination_safety": destination_safety,
            "piece_eval": piece_eval,
            "hanging": bool(destination_safety.get("unsafe", False)),
        }
    except Exception:
        return -999999.0, {"reason": "error"}

# -------------------------
# Learning helpers: online TD and TD(lambda)
# -------------------------
def append_recent_phi(game_id, phi):
    state = GAME_STATE.get(game_id)
    if state is None:
        return
    recent = state.setdefault("recent_phis", collections.deque(maxlen=256))
    recent.append(phi)

def game_phase_multiplier(board: chess.Board) -> float:
    return phase_penalty_multiplier(board)

def online_td_update(
    game_id,
    phi_before,
    phi_after,
    reward=0.0,
    material_reward=0.0,
    safety_penalty=0.0,
    piece_reward=0.0,
    board_before: chess.Board = None,
    board_after: chess.Board = None,
    terminal=False,
    inline_replay=True,
    save_weights=True,
    local_steps=None,
):
    try:
        if phi_before is None or phi_after is None:
            return
        phase_board = board_after if board_after is not None else board_before
        phase_mult = game_phase_multiplier(phase_board) if phase_board is not None else 1.0

        scale = material_reward_scale(phase_board)
        total_reward_cp = float(reward) + float(material_reward) * scale + float(safety_penalty) + float(piece_reward)

        if float(material_reward) < 0:
            total_reward_cp = float(reward) + (float(material_reward) * scale * phase_mult) + float(safety_penalty) + float(piece_reward)

        reward_limit_cp = live_calc_reward_limit_cp(phase_board) if phase_board is not None else 12000.0
        total_reward_cp = clamp_float(total_reward_cp, -reward_limit_cp, reward_limit_cp)

        if terminal and phase_board is not None and phase_board.is_checkmate():
            winner_is_white = not phase_board.turn
            mate_cp = mate_reward_cp(phase_board)
            supervised_cp = mate_cp if winner_is_white else -mate_cp
            supervised_target = supervised_cp / 1000.0
            terminal_steps = 12 if local_steps is None else clamp_int(local_steps * 4, 1, 12)
            for _ in range(terminal_steps):
                try:
                    NN.train_step(phi_before, supervised_target)
                except Exception:
                    break
            try:
                td_lambda_update(game_id, reward_cp=mate_cp if winner_is_white else -mate_cp, terminal=True)
            except Exception:
                pass
            append_replay({"phi_s": phi_before.tolist(), "phi_s_next": phi_after.tolist(), "reward": supervised_cp, "priority": 10000.0, "terminal": True}, augment_mirror=True)
            if save_weights:
                NN.save()
            return

        v_next = NN.predict(phi_after)
        gamma = discount_factor(phase_board)
        reward_target = total_reward_cp / 1000.0
        bootstrap_target = reward_target if terminal else reward_target + gamma * v_next
        if terminal:
            target = reward_target
        else:
            signal_confidence = clamp_float(abs(total_reward_cp) / max(250.0, reward_limit_cp * 0.12), 0.08, 0.72)
            if phase_board is not None and phase_board.is_check():
                signal_confidence = min(0.85, signal_confidence + 0.10)
            target = bootstrap_target * (1.0 - signal_confidence) + reward_target * signal_confidence
        target = clamp_float(target, -reward_limit_cp / 1000.0, reward_limit_cp / 1000.0)

        train_steps = 3 if local_steps is None else max(1, int(local_steps))
        train_steps += int(min(4.0, abs(total_reward_cp) / 900.0))
        if terminal:
            train_steps += 2
        for _ in range(train_steps):
            NN.train_step(phi_before, target)

        td_err = compute_td_error(phi_before, phi_after, total_reward_cp)
        priority = max(1.0, td_err * 200.0)
        append_replay({
            "phi_s": phi_before.tolist(),
            "phi_s_next": phi_after.tolist(),
            "reward": total_reward_cp,
            "priority": priority,
            "terminal": terminal
        }, augment_mirror=True)

        if inline_replay:
            try:
                small_batch = sample_replay(max(16, replay_batch_size() // 8))
                for sample in small_batch:
                    try:
                        phi_s = np.array(sample["phi_s"], dtype=np.float32)
                        if "target" in sample:
                            tgt = float(sample.get("target", 0.0))
                        else:
                            phi_s_next = np.array(sample["phi_s_next"], dtype=np.float32)
                            reward = sample.get("reward", 0.0)
                            terminal_s = sample.get("terminal", False)
                            if terminal_s:
                                tgt = reward / 1000.0
                            else:
                                v_n = NN.predict(phi_s_next)
                                tgt = reward / 1000.0 + discount_factor() * v_n
                        NN.train_step(phi_s, tgt)
                    except Exception:
                        continue
            except Exception:
                pass

            try:
                for _ in range(2):
                    replay_train_step()
            except Exception:
                pass

        if save_weights:
            NN.save()
    except Exception as e:
        print("[LEARN] online_td_update failed:", e)

def td_lambda_update(game_id, reward_cp, terminal=False, trace_len=None, lam=None):
    state = GAME_STATE.get(game_id)
    if not state:
        return
    recent = state.setdefault("recent_phis", collections.deque(maxlen=256))
    if not recent:
        return
    if trace_len is None:
        trace_len = clamp_int(math.sqrt(max(1, len(recent))) * 3, 4, len(recent))
    if lam is None:
        lam = trace_decay_factor(game_id)
    r = reward_cp / 1000.0
    v_next = NN.predict(recent[-1])
    gamma = discount_factor()
    G = r + gamma * v_next
    start = max(0, len(recent) - int(trace_len))
    for i in range(len(recent)-1, start - 1, -1):
        phi = recent[i]
        try:
            NN.train_step(phi, G)
        except Exception:
            pass
        G = (1 - lam) * G + lam * (r + gamma * G)
    NN.save()

# -------------------------
# PGN / FEN helpers
# -------------------------
def init_pgn_for_game(game_id, white_name="White", black_name="Black"):
    game = chess.pgn.Game()
    game.headers["Event"] = f"lichess-bot game {game_id}"
    game.headers["Site"] = "https://lichess.org/"
    game.headers["Date"] = time.strftime("%Y.%m.%d")
    game.headers["Round"] = "1"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    return game

def save_pgn_and_fen(game_id):
    state = GAME_STATE.get(game_id)
    if not state:
        return
    pgn_game = state.get("pgn_game")
    if pgn_game:
        try:
            pgn_text = str(pgn_game)
            filename = os.path.join(PGN_SAVE_DIR, f"{game_id}.pgn")
            with open(filename, "w", encoding="utf-8") as f:
                f.write(pgn_text)
        except Exception as e:
            print(f"[ERROR] Saving PGN failed: {e}")
            traceback.print_exc()
    fen_list = state.get("fen_history", [])
    if fen_list:
        try:
            fen_file = os.path.join(PGN_SAVE_DIR, f"{game_id}_fens.txt")
            with open(fen_file, "w", encoding="utf-8") as f:
                for i, fen in enumerate(fen_list):
                    f.write(f"{i+1}: {fen}\n")
        except Exception as e:
            print(f"[ERROR] Saving FEN history failed: {e}")
            traceback.print_exc()

# -------------------------
# Anti-blunder helpers
# -------------------------
def game_clock_for_board(game_id, board: chess.Board, default=None):
    if default is None:
        default = low_time_clock_ms(board)
    state = GAME_STATE.get(game_id) if game_id is not None else None
    if not state:
        return default
    key = "wtime" if board.turn == chess.WHITE else "btime"
    return normalize_clock_ms(state.get(key), default=default)

def dynamic_safety_probe_settings(board: chess.Board, game_id=None):
    clock_ms = game_clock_for_board(game_id, board)
    profile = position_complexity_profile(board)
    depth = bot_search_depth_ceiling(clock_ms, board, game_id=game_id, profile=profile)
    time_ms = bot_think_time_ms(clock_ms, board, game_id=game_id, profile=profile)
    return clamp_int(depth, 1, 3), max(12, int(time_ms * 0.20))

def dynamic_safety_thresholds(board: chess.Board, game_id=None):
    profile = position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    base = 120.0 + profile["tactical_count"] * 8.0 + min(160.0, uncertainty * 70.0)
    if profile["in_check"]:
        base *= 0.75
    if profile["endgame"]:
        base *= 0.85
    strict = base * (1.75 + min(0.75, uncertainty * 0.2))
    return float(base), float(strict)

def dynamic_safety_alternative_limit(board: chess.Board, scored_sorted, game_id=None):
    profile = position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    limit = int(math.sqrt(max(1, len(scored_sorted))) + uncertainty)
    if profile["in_check"]:
        limit += 1
    return clamp_int(limit, 1, MAX_SAFETY_ALTERNATIVES)

def deep_safety_probe(board: chess.Board, mv: chess.Move, opp_depth=None, time_ms=None, game_id=None):
    try:
        bcopy = board.copy(stack=False)
        mover = bcopy.turn
        if opp_depth is None or time_ms is None:
            dyn_depth, dyn_time = dynamic_safety_probe_settings(board, game_id=game_id)
            opp_depth = dyn_depth if opp_depth is None else opp_depth
            time_ms = dyn_time if time_ms is None else time_ms
        phi_before = extract_features(bcopy)
        v_before = NN.predict(phi_before) * 1000.0
        hand_before = handcrafted_eval(bcopy)
        hybrid_before = 0.7 * v_before + 0.3 * hand_before

        bcopy.push(mv)

        if board.is_capture(mv):
            try:
                see_val = see(board, mv)
            except Exception:
                see_val = 0
            if see_val < min_safe_see(board, mv) * 4:
                return -999999.0

        try:
            opp_depth = clamp_int(opp_depth, 1, 1)
            opp_time_ms = clamp_int(time_ms // 5, 6, min(18, max(6, int(time_ms))))
            opp_move, opp_score, d, nodes = search_best_move_full_per_move(
                bcopy,
                max_time_ms=opp_time_ms,
                depth_ceiling=opp_depth
            )
        except Exception:
            opp_move = None
            opp_score = 0.0

        phi_after = extract_features(bcopy)
        v_after = NN.predict(phi_after) * 1000.0
        hand_after = handcrafted_eval(bcopy)
        hybrid_after = 0.7 * v_after + 0.3 * hand_after

        delta = hybrid_after - hybrid_before
        if mover == chess.BLACK:
            delta = -delta

        if opp_move is not None:
            try:
                btmp = bcopy.copy(stack=False)
                btmp.push(opp_move)
                phi_after_opp = extract_features(btmp)
                v_after_opp = NN.predict(phi_after_opp) * 1000.0
                hand_after_opp = handcrafted_eval(btmp)
                hybrid_after_opp = 0.7 * v_after_opp + 0.3 * hand_after_opp
                delta = hybrid_after_opp - hybrid_before
                if mover == chess.BLACK:
                    delta = -delta
            except Exception:
                pass

        return float(delta)
    except Exception:
        return -999999.0

def is_recapture_candidate(base_board, mv):
    try:
        if not base_board.move_stack:
            return False
        last_move = base_board.move_stack[-1]
        if last_move is None:
            return False
        return last_move.to_square == mv.to_square
    except Exception:
        return False

def try_safe_move_selection(board: chess.Board, best_move, scored_sorted, game_id, phi_before_our_move):
    best_destination = destination_safety_after_move(board, best_move)
    drop_threshold, strict_threshold = dynamic_safety_thresholds(board, game_id=game_id)
    alternative_limit = dynamic_safety_alternative_limit(board, scored_sorted, game_id=game_id)

    if destination_safety_is_acceptable(board, best_move, {"destination_safety": best_destination}):
        return best_move, {"chosen": best_move, "delta": 0.0, "reason": "fast_destination_ok"}

    try:
        delta_best = deep_safety_probe(board, best_move, game_id=game_id)
    except Exception:
        delta_best = -999999.0

    if destination_safety_is_acceptable(board, best_move, {"destination_safety": best_destination}) and delta_best >= -drop_threshold:
        return best_move, {"chosen": best_move, "delta": delta_best, "reason": "best_ok"}

    tried = 0
    fallback = None
    fallback_info = None
    for score, mv, meta in scored_sorted:
        if mv == best_move:
            continue
        if meta.get("reason") == "unsafe_capture" and not (board.is_capture(mv) and is_recapture_candidate(board, mv)):
            continue
        if meta.get("hanging", False):
            continue
        if not destination_safety_is_acceptable(board, mv, meta):
            continue
        if tried >= alternative_limit:
            break
        tried += 1
        try:
            delta = deep_safety_probe(board, mv, game_id=game_id)
        except Exception:
            delta = -999999.0
        if delta >= -drop_threshold:
            return mv, {"chosen": mv, "delta": delta, "reason": "safe_alternative"}
        if fallback is None or delta > fallback_info.get("delta", -1e9):
            fallback = mv
            fallback_info = {"chosen": mv, "delta": delta, "reason": "least_bad"}
    if fallback is not None and fallback_info and fallback_info["delta"] > -strict_threshold:
        return fallback, fallback_info
    return best_move, {"chosen": best_move, "delta": delta_best, "reason": "no_safe_found", "destination_safety": best_destination}

# -------------------------
# Undefended/hanging detection & immediate punishment helpers
# -------------------------
def detect_undefended_pieces(board: chess.Board, color: bool = None):
    """
    Return a list of tuples (square, piece, attackers, defenders, value)
    for any piece of 'color' that currently has more attackers than defenders.
    If color is None, use board.turn's opponent (i.e., pieces belonging to the side
    that just moved into the position are checked by caller).
    """
    if color is None:
        color = not board.turn
    results = []
    for sq, piece in board.piece_map().items():
        if piece.color != color:
            continue
        attackers = len(list(board.attackers(not color, sq)))
        defenders = len(list(board.attackers(color, sq)))
        if attackers > defenders:
            val = PIECE_VALUES.get(piece.piece_type, 0)
            results.append((sq, piece, attackers, defenders, val))
    return results

def immediate_punish_for_undefended(game_id: str, board: chess.Board, undef_list, reason_prefix="undefended"):
    """
    For each undefended piece found, immediately apply a negative learning signal:
     - compute a punishment proportional to piece value and number of attackers
     - perform a few immediate NN.train_step updates and append high-priority replay entries
     - this runs synchronously so learning affects subsequent move selection
    """
    if not undef_list:
        return
    for (sq, piece, attackers, defenders, val) in undef_list:
        phase_mult = game_phase_multiplier(board)
        imbalance = max(1, attackers - defenders)
        severity_cp = - float(val) * (0.75 + 0.5 * imbalance) * phase_mult
        try:
            phi_now = extract_features(board)
            current_v = NN.predict(phi_now)
            white_severity_cp = severity_cp if piece.color == chess.WHITE else -severity_cp
            target = current_v + (white_severity_cp / 1000.0)
            for _ in range(4):
                try:
                    NN.train_step(phi_now, target)
                except Exception:
                    break
            sample = {
                "phi_s": phi_now.tolist(),
                "phi_s_next": phi_now.tolist(),
                "reward": white_severity_cp,
                "priority": max(100.0, abs(white_severity_cp) / 10.0),
                "terminal": False
            }
            append_replay(sample, augment_mirror=True)
        except Exception:
            continue

def virtual_move_hang_check(board: chess.Board, move: chess.Move):
    """
    Simulate move on a virtual board and determine if the moved piece can be captured
    by the opponent without adequate recapture (attackers > defenders) or if SEE indicates
    a net loss. Returns (is_hang:bool, severity_cp:float, details:dict)
    """
    details = destination_safety_after_move(board, move)
    if details.get("penalty_cp") == -100000.0:
        return True, -100000.0, {"error": "illegal_move"}

    try:
        move_see = see(board, move) if board.is_capture(move) else 0
    except Exception:
        move_see = 0
    details["see"] = move_see

    severity_cp = float(details.get("penalty_cp", 0.0))
    is_hang = bool(details.get("unsafe", False))
    return is_hang, severity_cp, details

def punish_for_hanging_move(game_id: str, board_before: chess.Board, move: chess.Move, severity_cp: float):
    """
    Immediately apply punishment to the network for selecting a move that leaves a piece hangable.
    """
    try:
        phi_before = extract_features(board_before)
        current_v = NN.predict(phi_before)
        white_severity_cp = severity_cp if board_before.turn == chess.WHITE else -severity_cp
        target = current_v + (white_severity_cp / 1000.0)
        steps = 6
        for _ in range(steps):
            try:
                NN.train_step(phi_before, target)
            except Exception:
                break
        sample = {
            "phi_s": phi_before.tolist(),
            "phi_s_next": phi_before.tolist(),
            "reward": white_severity_cp,
            "priority": max(500.0, abs(white_severity_cp) / 5.0),
            "terminal": False
        }
        append_replay(sample, augment_mirror=True)
    except Exception:
        pass

def reinforce_piece_evaluation_move(game_id: str, phi_before, phi_after, board_before: chess.Board, move: chess.Move, piece_reward_cp: float, details: dict):
    if phi_before is None or phi_after is None or abs(piece_reward_cp) < 1.0:
        return
    try:
        v_after = NN.predict(phi_after)
        target = (float(piece_reward_cp) / 1000.0) + discount_factor(board_before) * v_after
        steps = piece_eval_train_steps(board_before, piece_reward_cp)
        if details.get("queen_capture", False):
            steps *= 2
        if details.get("favorable_protected_capture", False):
            steps += piece_eval_train_steps(board_before, piece_reward_cp)
        for _ in range(max(1, steps)):
            try:
                NN.train_step(phi_before, target)
            except Exception:
                break
        append_replay({
            "phi_s": phi_before.tolist(),
            "phi_s_next": phi_after.tolist(),
            "reward": float(piece_reward_cp),
            "priority": max(500.0, abs(float(piece_reward_cp)) * 2.0),
            "terminal": False,
            "reason": "piece_evaluation",
            "move": move.uci(),
            "piece_eval": details,
        }, augment_mirror=True)
        try:
            td_lambda_update(game_id, reward_cp=float(piece_reward_cp))
        except Exception:
            pass
        print(f"[PIECE-LEARN] Reinforced {move.uci()} reward={piece_reward_cp:.1f}cp details={details}")
    except Exception as e:
        print("[PIECE-LEARN] reinforcement failed:", e)

def hybrid_eval_white_cp(board: chess.Board) -> float:
    try:
        nn_val = NN.predict(extract_features(board)) * 1000.0
    except Exception:
        nn_val = 0.0
    try:
        hand_val = handcrafted_eval(board)
    except Exception:
        hand_val = 0.0
    return float(0.55 * hand_val + 0.45 * nn_val)

def select_fast_virtual_move(board: chess.Board, deadline=None):
    book_move, _ = select_exact_opening_book_move(board)
    if book_move is not None:
        return book_move

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None

    reply_time_ms = live_calc_reply_time_ms(board, 999999 if deadline is None else int(max(0.0, (deadline - time.time()) * 1000.0)))
    if reply_time_ms >= 12:
        try:
            remaining_ms = 999999
            if deadline is not None:
                remaining_ms = int(max(0.0, (deadline - time.time()) * 1000.0))
            if remaining_ms >= max(24, reply_time_ms * 2):
                budget_ms = clamp_int(min(int(reply_time_ms), max(6, remaining_ms // 6)), 6, 25)
                reply_depth = clamp_int(bot_search_depth_ceiling(max(remaining_ms, budget_ms), board), 1, 2)
                mv, _, _, _ = search_best_move_full_per_move(
                    board.copy(stack=True),
                    max_time_ms=budget_ms,
                    depth_ceiling=reply_depth
                )
                if mv is not None:
                    return mv
        except Exception:
            pass

    mover_sign = 1 if board.turn == chess.WHITE else -1
    best_move = None
    best_score = -1e9
    for mv in legal_moves:
        try:
            if is_forbidden_early_edge_pawn_push(board, mv):
                continue
            destination_safety = destination_safety_after_move(board, mv)
            if destination_safety.get("unsafe", False) and not is_favorable_protected_capture(board, mv, destination_safety):
                continue
            piece_eval = piece_evaluation_reward_for_move(board, mv, destination_safety)
            mat_delta = material_delta_for_move(board, mv)
            b = board.copy(stack=False)
            b.push(mv)
            score = mover_sign * hybrid_eval_white_cp(b)
            score += mat_delta * 0.8
            score += piece_eval.get("reward_mover", 0.0) * 0.35
            score += float(destination_safety.get("penalty_cp", 0.0))
            if board.is_capture(mv):
                score += max(0, see(board, mv)) * 0.4
            if board.gives_check(mv):
                score += 25.0
            if board.is_castling(mv):
                score += castling_bonus(board) * 0.35
            if score > best_score:
                best_score = score
                best_move = mv
        except Exception:
            continue
    return best_move or legal_moves[0]

def build_virtual_calculation_line(board: chess.Board, first_move: chess.Move, line_plies=None, deadline=None):
    virtual_board = board.copy(stack=True)
    line = []
    if line_plies is None:
        line_plies = clamp_int(bot_search_depth_ceiling(low_time_clock_ms(board), board), 2, MAX_LIVE_VIRTUAL_LINE_PLIES)
    try:
        virtual_board.push(first_move)
        line.append(first_move)
    except Exception:
        return None, []

    for _ in range(max(0, int(line_plies) - 1)):
        if deadline is not None and time.time() >= deadline:
            break
        if virtual_board.is_game_over():
            break
        try:
            mv = select_fast_virtual_move(virtual_board, deadline=deadline)
        except Exception:
            mv = None
        if mv is None:
            break
        try:
            virtual_board.push(mv)
            line.append(mv)
        except Exception:
            break
    return virtual_board, line

def clamp_live_cp(value, limit=None):
    try:
        value = float(value)
    except Exception:
        value = 0.0
    if limit is None:
        limit = live_calc_reward_limit_cp(chess.Board())
    return max(-float(limit), min(float(limit), value))

def softmax_weights_cp(values, temperature_cp=None):
    if not values:
        return []
    temp = max(1.0, float(temperature_cp if temperature_cp is not None else 350.0))
    arr = np.array([float(v) for v in values], dtype=np.float64) / temp
    arr -= np.max(arr)
    exp = np.exp(np.clip(arr, -50.0, 50.0))
    total = float(np.sum(exp))
    if total <= 0.0 or not np.isfinite(total):
        return [1.0 / len(values)] * len(values)
    return (exp / total).astype(np.float64).tolist()

def live_calc_budget_from_clock(my_time_ms, board: chess.Board, game_id=None):
    my_time_ms = normalize_clock_ms(my_time_ms, default=999999)
    profile = position_complexity_profile(board)
    uncertainty = learned_position_uncertainty(game_id, board)
    legal_count = profile["legal_count"]

    time_factor = math.log2(max(2.0, my_time_ms / 5000.0 + 1.0))
    max_candidates = 1 + int(time_factor)
    max_candidates += int(profile["tactical_count"] >= max(2, legal_count // 5))
    max_candidates += int(profile["in_check"])
    max_candidates += int(uncertainty >= 1.0)
    max_candidates = clamp_int(max_candidates, 1, min(legal_count, MAX_LIVE_VIRTUAL_LINES))

    line_plies = clamp_int(
        bot_search_depth_ceiling(my_time_ms, board, game_id=game_id, profile=profile),
        2,
        MAX_LIVE_VIRTUAL_LINE_PLIES
    )
    if profile["endgame"]:
        line_plies = min(MAX_LIVE_VIRTUAL_LINE_PLIES, line_plies + 1)
    if legal_count > 40:
        line_plies = max(2, line_plies - 1)

    turn_budget = bot_think_time_ms(my_time_ms, board, game_id=game_id, profile=profile)
    wall_ms = int(turn_budget * (0.055 + min(0.055, uncertainty * 0.02)))
    wall_ms += profile["tactical_count"]
    wall_ms = clamp_int(wall_ms, 12, min(max(12, turn_budget // 5), MAX_LIVE_TRACKING_MS))
    return max_candidates, line_plies, wall_ms

def collect_live_candidate_items(board: chess.Board, scored_sorted, forced_moves=None, max_candidates=None):
    legal_by_uci = {mv.uci(): mv for mv in board.legal_moves}
    if max_candidates is None:
        max_candidates = max(1, int(math.sqrt(max(1, len(legal_by_uci)))))
    max_candidates = clamp_int(max_candidates, 1, min(max(1, len(legal_by_uci)), MAX_LIVE_VIRTUAL_LINES))
    candidate_items = []
    seen = set()

    def add_candidate(score, mv, meta=None, forced=False):
        if mv is None:
            return
        uci = mv.uci()
        if uci in seen or uci not in legal_by_uci:
            return
        candidate_items.append((score, legal_by_uci[uci], meta or {}, bool(forced)))
        seen.add(uci)

    for mv in forced_moves or []:
        add_candidate(None, mv, {"reason": "forced_live_candidate"}, forced=True)
        if len(candidate_items) >= max_candidates:
            return candidate_items[:max_candidates]

    for score, mv, meta in scored_sorted or []:
        if len(candidate_items) >= max_candidates:
            break
        meta = meta if isinstance(meta, dict) else {}
        if meta.get("reason") in ("error", "free_capture_square", "unsafe_capture") and not destination_safety_is_acceptable(board, mv, meta):
            continue
        add_candidate(score, mv, meta, forced=False)

    if len(candidate_items) < max_candidates:
        fallback_moves = sorted(
            list(board.legal_moves),
            key=lambda m: move_order_key(board, m, None),
            reverse=True
        )
        for mv in fallback_moves:
            if len(candidate_items) >= max_candidates:
                break
            if is_forbidden_early_edge_pawn_push(board, mv):
                continue
            add_candidate(0.0, mv, {"reason": "live_fallback"}, forced=False)

    return candidate_items[:max_candidates]

def evaluate_live_virtual_candidate(board: chess.Board, first_move: chess.Move, meta, root_eval, root_color, line_plies, deadline=None):
    virtual_final, line = build_virtual_calculation_line(board, first_move, line_plies=line_plies, deadline=deadline)
    if virtual_final is None or not line:
        return None

    first_after = board.copy(stack=True)
    first_after.push(first_move)

    first_after_phi = extract_features(first_after)
    first_after_eval = hybrid_eval_white_cp(first_after)
    final_phi = extract_features(virtual_final)
    final_eval = hybrid_eval_white_cp(virtual_final)
    color_sign = 1 if root_color == chess.WHITE else -1

    material_mover = material_delta_for_move(board, first_move)
    destination_safety = meta.get("destination_safety") if isinstance(meta, dict) else None
    if destination_safety is None:
        destination_safety = destination_safety_after_move(board, first_move)
    safety_mover = float(destination_safety.get("penalty_cp", 0.0))
    piece_eval = meta.get("piece_eval") if isinstance(meta, dict) else None
    if piece_eval is None:
        piece_eval = piece_evaluation_reward_for_move(board, first_move, destination_safety)
    piece_mover = float(piece_eval.get("reward_mover", 0.0))

    first_step_mover = material_mover * material_reward_scale(board) + safety_mover + piece_mover
    full_line_delta_mover = color_sign * (final_eval - root_eval)
    raw_reward_mover = clamp_live_cp(full_line_delta_mover + first_step_mover, live_calc_reward_limit_cp(board))

    return {
        "first_move": first_move,
        "meta": meta if isinstance(meta, dict) else {},
        "line": line,
        "first_after_phi": first_after_phi,
        "first_after_eval_white": float(first_after_eval),
        "final_phi": final_phi,
        "final_eval_white": float(final_eval),
        "raw_reward_mover": float(raw_reward_mover),
        "first_step_mover": float(first_step_mover),
        "material_mover": float(material_mover),
        "safety_mover": float(safety_mover),
        "piece_mover": float(piece_mover),
        "destination_safety": destination_safety,
        "piece_eval": piece_eval,
        "terminal": virtual_final.is_game_over(),
    }

def live_tracking_self_learning(game_id: str, board: chess.Board, scored_sorted, forced_moves=None, my_time_ms=None, save_weights=True, quiet=False):
    if live_move_priority_active():
        wait_until = time.time() + 1.0
        while TRAIN_THREAD_RUNNING and live_move_priority_active() and time.time() < wait_until:
            time.sleep(BACKGROUND_TRAIN_SLEEP_WHEN_LIVE_S)
        if live_move_priority_active():
            return []
    state = GAME_STATE.get(game_id)
    if state is None:
        return []
    try:
        my_time_ms = int(my_time_ms) if my_time_ms is not None else 999999
    except Exception:
        my_time_ms = 999999
    if not live_calc_enabled(board, my_time_ms):
        return []

    max_candidates, line_plies, wall_ms = live_calc_budget_from_clock(my_time_ms, board, game_id=game_id)
    deadline = time.time() + wall_ms / 1000.0

    root_phi = extract_features(board)
    root_eval = hybrid_eval_white_cp(board)
    root_color = board.turn

    candidate_items = collect_live_candidate_items(
        board,
        scored_sorted,
        forced_moves=forced_moves,
        max_candidates=max_candidates
    )
    tracked = state.setdefault("live_calculations", collections.deque(maxlen=live_calc_track_capacity(game_id)))
    outcomes = []
    for _, first_move, meta, forced in candidate_items:
        if time.time() >= deadline:
            break
        try:
            outcome = evaluate_live_virtual_candidate(
                board,
                first_move,
                meta,
                root_eval=root_eval,
                root_color=root_color,
                line_plies=line_plies,
                deadline=deadline
            )
            if outcome is None:
                continue
            outcome["forced"] = bool(forced)
            outcomes.append(outcome)
        except Exception as e:
            print(f"[LIVE-LEARN] virtual line failed for {first_move}: {e}")
            continue

    if not outcomes:
        return []

    raw_rewards = [float(o["raw_reward_mover"]) for o in outcomes]
    mean_reward = sum(raw_rewards) / max(1, len(raw_rewards))
    best_raw = max(raw_rewards)
    worst_raw = min(raw_rewards)
    spread = best_raw - worst_raw
    color_sign = 1 if root_color == chess.WHITE else -1

    trainable = []
    for outcome in outcomes:
        raw_reward = float(outcome["raw_reward_mover"])
        relative_reward = raw_reward - mean_reward
        gap_to_best = max(0.0, best_raw - raw_reward)
        min_reward_cp = live_calc_min_reward_cp(board)
        adjusted_reward = raw_reward + live_calc_relative_weight(board) * relative_reward
        if spread >= min_reward_cp:
            if gap_to_best <= 1e-6:
                adjusted_reward += min(live_calc_best_bonus_cp(board, spread), spread * 0.25)
            else:
                adjusted_reward -= gap_to_best * live_calc_missed_best_weight(board)
        adjusted_reward = clamp_live_cp(adjusted_reward, live_calc_reward_limit_cp(board))

        reward_white = adjusted_reward if root_color == chess.WHITE else -adjusted_reward
        relative_white = color_sign * relative_reward
        target_white_cp = clamp_live_cp(
            float(outcome["final_eval_white"]) + live_calc_target_relative_weight(board) * relative_white,
            live_calc_reward_limit_cp(board)
        )

        outcome["relative_reward_mover"] = float(relative_reward)
        outcome["adjusted_reward_mover"] = float(adjusted_reward)
        outcome["reward_white"] = float(reward_white)
        outcome["target_white_cp"] = float(target_white_cp)
        outcome["gap_to_best"] = float(gap_to_best)

        if abs(adjusted_reward) >= min_reward_cp or gap_to_best <= 1e-6 or spread >= min_reward_cp:
            trainable.append(outcome)

    if not trainable:
        return []

    weights = softmax_weights_cp(
        [o["adjusted_reward_mover"] for o in outcomes],
        temperature_cp=live_calc_softmax_temp_cp(board)
    )
    bundle_target = 0.0
    for weight, outcome in zip(weights, outcomes):
        bundle_target += float(weight) * (float(outcome["target_white_cp"]) / 1000.0)

    root_train_steps = max(1, int(1 + len(outcomes) / 3.0 + min(3.0, spread / 700.0)))
    for _ in range(root_train_steps):
        try:
            NN.train_step(root_phi, bundle_target)
        except Exception:
            break

    best = max(outcomes, key=lambda r: r["adjusted_reward_mover"])
    append_replay({
        "phi_s": root_phi.tolist(),
        "phi_s_next": best["first_after_phi"].tolist(),
        "reward": float(best["reward_white"]),
        "target": float(bundle_target),
        "priority": max(300.0, abs(float(best["reward_white"])), spread),
        "terminal": bool(best["terminal"]),
        "reason": "live_virtual_bundle",
        "line_count": len(outcomes),
        "best_line": [m.uci() for m in best["line"]],
        "lines": [
            {
                "line": [m.uci() for m in o["line"]],
                "raw_reward_mover": float(o["raw_reward_mover"]),
                "adjusted_reward_mover": float(o["adjusted_reward_mover"]),
                "target_white_cp": float(o["target_white_cp"]),
                "forced": bool(o.get("forced", False)),
            }
            for o in outcomes
        ],
    }, augment_mirror=True)

    results = []
    for outcome in trainable:
        target = float(outcome["target_white_cp"]) / 1000.0
        steps = max(1, int(1 + math.log1p(abs(float(outcome["adjusted_reward_mover"]))) / math.log(4.0)))
        if outcome["gap_to_best"] <= 1e-6:
            steps += max(1, int(1 + spread / 900.0))
        if outcome["piece_eval"].get("queen_capture", False):
            steps += max(2, int(math.log1p(abs(float(outcome["piece_mover"]))) / math.log(2.5)))
        if outcome["gap_to_best"] >= 300.0:
            steps += max(1, int(outcome["gap_to_best"] / 700.0))
        for _ in range(max(1, steps)):
            try:
                NN.train_step(outcome["first_after_phi"], target)
            except Exception:
                break

        continuation_reward_white = float(outcome["final_eval_white"]) - float(outcome["first_after_eval_white"])
        append_replay({
            "phi_s": outcome["first_after_phi"].tolist(),
            "phi_s_next": outcome["final_phi"].tolist(),
            "reward": continuation_reward_white,
            "target": target,
            "priority": max(250.0, abs(float(outcome["reward_white"])), abs(continuation_reward_white), outcome["gap_to_best"]),
            "terminal": bool(outcome["terminal"]),
            "reason": "live_virtual_line_value",
            "line": [m.uci() for m in outcome["line"]],
            "raw_reward_mover": float(outcome["raw_reward_mover"]),
            "adjusted_reward_mover": float(outcome["adjusted_reward_mover"]),
            "piece_eval": outcome["piece_eval"],
        }, augment_mirror=True)

        calc = {
            "time": time.time(),
            "fen": board.fen(),
            "line": [m.uci() for m in outcome["line"]],
            "raw_reward_mover": float(outcome["raw_reward_mover"]),
            "relative_reward_mover": float(outcome["relative_reward_mover"]),
            "reward_mover": float(outcome["adjusted_reward_mover"]),
            "target_white_cp": float(outcome["target_white_cp"]),
            "final_eval_white": float(outcome["final_eval_white"]),
            "root_eval_white": float(root_eval),
            "gap_to_best": float(outcome["gap_to_best"]),
            "forced": bool(outcome.get("forced", False)),
            "piece_eval": outcome["piece_eval"],
            "destination_safety": outcome["destination_safety"],
        }
        tracked.append(calc)
        results.append(calc)

    if results:
        if save_weights:
            NN.save()
        best_calc = max(results, key=lambda r: r["reward_mover"])
        if not quiet:
            print(
                f"[LIVE-LEARN] trained bundle {len(results)}/{len(outcomes)} line(s); "
                f"best={best_calc['line']} reward={best_calc['reward_mover']:.1f}cp spread={spread:.1f}cp"
            )
    return results

def maybe_train_past_games_live():
    global _last_live_past_game_train
    now = time.time()
    if now - _last_live_past_game_train < LIVE_PAST_GAME_TRAIN_INTERVAL:
        return
    _last_live_past_game_train = now
    try:
        if RECENT_GAMES_FILE.exists():
            print("[LIVE-LEARN] scheduling recent-game buffer analysis")
            train_on_recent_buffer(async_run=True)
    except Exception as e:
        print("[LIVE-LEARN] recent-game buffer analysis scheduling failed:", e)

# -------------------------
# Postgame learning utilities (Option B) - integrated functions
# -------------------------
def load_blunder_reasons():
    try:
        if BLUNDER_REASONS_FILE.exists():
            with open(BLUNDER_REASONS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return {}

BLUNDER_REASONS = load_blunder_reasons()

def save_blunder_reasons():
    try:
        with open(BLUNDER_REASONS_FILE, "w", encoding="utf-8") as f:
            json.dump(BLUNDER_REASONS, f, indent=2)
    except Exception:
        pass

def learned_blunder_reason_count(reason):
    try:
        return int(BLUNDER_REASONS.get(reason, {}).get("count", 0))
    except Exception:
        return 0

def remember_blunder_reason(reason, uci, drop, fen):
    reason = reason or "unknown"
    try:
        record = BLUNDER_REASONS.setdefault(reason, {"count": 0, "examples": []})
        record["count"] = int(record.get("count", 0)) + 1
        examples = record.setdefault("examples", [])
        if len(examples) < 40:
            examples.append({"uci": uci, "drop": float(drop), "fen": fen})
        save_blunder_reasons()
    except Exception:
        pass

def infer_move_blunder_reason(board: chess.Board, move: chess.Move, meta=None):
    meta = meta or {}
    try:
        if is_forbidden_early_edge_pawn_push(board, move):
            return "edge_pawn_early"
        destination_safety = meta.get("destination_safety")
        if destination_safety is None:
            destination_safety = destination_safety_after_move(board, move)
        if destination_safety.get("free_capture", False):
            return "moved_to_free_capture_square"
        if destination_safety.get("unsafe", False):
            return "moved_to_underdefended_square"
        if board.is_capture(move):
            try:
                if see(board, move) < min_safe_see(board, move):
                    return "unsafe_trade_or_lost_material"
            except Exception:
                pass
        if meta.get("hanging", False):
            return "tactical_oversight"
    except Exception:
        pass
    return None

def learned_blunder_penalty(board: chess.Board, move: chess.Move, meta=None):
    reason = infer_move_blunder_reason(board, move, meta=meta)
    if not reason:
        return 0.0, None
    count = learned_blunder_reason_count(reason)
    if count <= 0:
        return 0.0, reason
    profile = position_complexity_profile(board)
    penalty = 18.0 * math.log1p(count) + profile["tactical_count"] * 1.5
    if reason in ("moved_to_free_capture_square", "moved_to_underdefended_square", "unsafe_trade_or_lost_material"):
        penalty *= 1.45
    return clamp_float(penalty, 0.0, 420.0), reason

def record_move_metadata(game_id, board_before, move):
    """
    Record minimal metadata for postgame analysis.
    Call this AFTER best_move is chosen and BEFORE sending it to the server.
    """
    state = GAME_STATE.get(game_id)
    if state is None:
        return
    meta_list = state.setdefault("move_meta", [])
    try:
        phi_before = extract_features(board_before)
        destination_safety = destination_safety_after_move(board_before, move)
        piece_eval = piece_evaluation_reward_for_move(board_before, move, destination_safety)
        meta = {
            "uci": move.uci(),
            "fen_before": board_before.fen(),
            "phi_before": phi_before.tolist(),
            "fullmove_number": board_before.fullmove_number,
            "side_to_move": "w" if board_before.turn == chess.WHITE else "b",
            "destination_safety": destination_safety,
            "piece_eval": piece_eval
        }
        meta_list.append(meta)
    except Exception:
        # best-effort; do not break the game loop
        try:
            meta_list.append({"uci": move.uci(), "fen_before": board_before.fen()})
        except Exception:
            pass

def virtual_top_lines_eval(board, move, top_k=None, depth=None):
    """
    Build up to top_k virtual reply lines after 'move' and evaluate each final position.
    Returns list of tuples: ([uci_moves...], eval_cp)
    Uses NN if engine unavailable.
    """
    lines = []
    try:
        b0 = board.copy(stack=False)
        b0.push(move)
    except Exception:
        return []
    profile = position_complexity_profile(b0)
    if top_k is None:
        top_k = max(1, int(math.sqrt(max(1, profile["legal_count"])) + profile["tactical_count"] / max(1, profile["legal_count"])))
    top_k = clamp_int(top_k, 1, MAX_LIVE_VIRTUAL_LINES)
    if depth is None:
        depth = bot_search_depth_ceiling(low_time_clock_ms(b0) * 4, b0, profile=profile)
    depth = clamp_int(depth, 1, MAX_LIVE_VIRTUAL_LINE_PLIES)

    excluded_first_replies = set()
    for _ in range(top_k):
        cur = b0.copy(stack=False)
        # score replies by NN quick eval
        replies = list(cur.legal_moves)
        scored_replies = []
        for r in replies:
            try:
                cur.push(r)
                phi = extract_features(cur)
                v = NN.predict(phi) * 1000.0
                cur.pop()
                scored_replies.append((v, r))
            except Exception:
                try:
                    cur.pop()
                except Exception:
                    pass
                continue
        scored_replies.sort(reverse=(cur.turn == chess.WHITE), key=lambda x: x[0])
        chosen = None
        for _, r in scored_replies:
            if r.uci() not in excluded_first_replies:
                chosen = r
                break
        if chosen is None:
            break
        line_moves = [chosen]
        try:
            cur.push(chosen)
        except Exception:
            pass
        # extend greedily
        for _ in range(depth - 1):
            try:
                line_time = bot_think_time_ms(low_time_clock_ms(cur), cur)
                line_depth = bot_search_depth_ceiling(low_time_clock_ms(cur), cur)
                line_time = clamp_int(line_time, 8, 45)
                line_depth = clamp_int(line_depth, 1, MAX_LIVE_VIRTUAL_LINE_PLIES)
                mv, sc, dr, nodes = search_best_move_full_per_move(cur, max_time_ms=line_time, depth_ceiling=line_depth)
            except Exception:
                mv = None
            if mv is None:
                break
            line_moves.append(mv)
            try:
                cur.push(mv)
            except Exception:
                break
        # evaluate final position
        try:
            eval_cp = evaluate_with_engine(cur)
            if eval_cp is None:
                eval_cp = NN.predict(extract_features(cur)) * 1000.0
        except Exception:
            try:
                eval_cp = NN.predict(extract_features(cur)) * 1000.0
            except Exception:
                eval_cp = 0.0
        lines.append(([m.uci() for m in line_moves], float(eval_cp)))
        excluded_first_replies.add(chosen.uci())
    return lines

def classify_blunder_reason(board_before, move, board_after, eval_before_cp, eval_after_cp):
    """
    Heuristic classification of why a move was bad.
    Returns (reason_string, severity_cp)
    """
    reason = None
    severity = abs(eval_after_cp - eval_before_cp)
    mover_sign = 1 if board_before.turn == chess.WHITE else -1
    try:
        # Edge pawn early
        if board_before.piece_at(move.from_square) and board_before.piece_at(move.from_square).piece_type == chess.PAWN:
            file = chess.square_file(move.from_square)
            if file in (0,1,6,7) and edge_pawn_restriction_active(board_before, move):
                return "edge_pawn_early", severity
        # Moved to hang / left hanging
        destination_safety = destination_safety_after_move(board_before, move)
        if destination_safety.get("free_capture", False):
            return "moved_to_free_capture_square", max(severity, abs(destination_safety.get("penalty_cp", 0.0)))
        if destination_safety.get("unsafe", False):
            return "moved_to_underdefended_square", max(severity, abs(destination_safety.get("penalty_cp", 0.0)))
        # SEE-based lost material
        try:
            see_val = see(board_before, move)
            if see_val < -min_safe_see(board_before, move):
                return "unsafe_trade_or_lost_material", severity
        except Exception:
            pass
        # King safety loss
        try:
            before_ks = handcrafted_eval(board_before)
            after_ks = handcrafted_eval(board_after)
            if mover_sign * (after_ks - before_ks) < -100:
                return "king_safety_loss", severity
        except Exception:
            pass
        # Tactical oversight via virtual lines
        try:
            lines = virtual_top_lines_eval(board_before, move)
            for _, eval_cp in lines:
                if mover_sign * (eval_cp - eval_before_cp) < -150:
                    return "tactical_oversight", severity
        except Exception:
            pass
    except Exception:
        pass
    return "unknown", severity

def apply_corrective_training_for_entry(game_id, entry, severity_cp):
    """
    Use stored phi_before and engine/NN targets to apply corrective training.
    """
    try:
        phi_before = np.array(entry["phi_before"], dtype=np.float32)
    except Exception:
        return
    try:
        b_before = chess.Board(entry["fen_before"])
        mv = chess.Move.from_uci(entry["uci"])
        b_after = b_before.copy(stack=False)
        b_after.push(mv)
        phi_after = extract_features(b_after)
        corrective_training_on_blunder(
            game_id,
            phi_before,
            phi_after,
            b_after,
            entry["uci"],
            -abs(float(severity_cp)),
            corrective_steps=blunder_corrective_steps(severity_cp, 0, b_before, game_id=game_id),
            board_before=b_before,
            repeat=0,
            reason=entry.get("reason", "postgame"),
        )
    except Exception:
        pass

def apply_piece_eval_training_for_meta(game_id, meta):
    try:
        if "uci" not in meta or "fen_before" not in meta:
            return
        board_before = chess.Board(meta["fen_before"])
        move = chess.Move.from_uci(meta["uci"])
        phi_before = np.array(meta.get("phi_before", extract_features(board_before)), dtype=np.float32)
        if phi_before.shape[0] != NN.input_dim:
            return
        destination_safety = destination_safety_after_move(board_before, move)
        piece_eval = piece_evaluation_reward_for_move(board_before, move, destination_safety)
        reward_mover = float(piece_eval.get("reward_mover", 0.0))
        if abs(reward_mover) < 150.0:
            return
        reward_cp = reward_mover if board_before.turn == chess.WHITE else -reward_mover
        board_after = board_before.copy(stack=False)
        board_after.push(move)
        phi_after = extract_features(board_after)
        v_after = NN.predict(phi_after)
        target = reward_cp / 1000.0 + discount_factor(board_after) * v_after
        steps = piece_eval_train_steps(board_before, reward_cp)
        if piece_eval.get("queen_capture", False):
            steps *= 2
        for _ in range(max(1, steps)):
            try:
                NN.train_step(phi_before, target)
            except Exception:
                break
        append_replay({
            "phi_s": phi_before.tolist(),
            "phi_s_next": phi_after.tolist(),
            "reward": reward_cp,
            "priority": max(400.0, abs(reward_cp) * 1.5),
            "terminal": False,
            "reason": "postgame_piece_evaluation",
            "move": move.uci(),
            "piece_eval": piece_eval,
        }, augment_mirror=True)
    except Exception:
        pass

def postgame_analysis_and_learning(game_id):
    """
    Main postgame pass. Call this once at game end.
    """
    state = GAME_STATE.get(game_id)
    if not state:
        return
    move_meta = state.get("move_meta", [])
    blunder_entries = []
    for i, meta in enumerate(move_meta):
        try:
            apply_piece_eval_training_for_meta(game_id, meta)
            mv = chess.Move.from_uci(meta["uci"])
            fen_before = meta["fen_before"]
            b_before = chess.Board(fen_before)
            try:
                b_before.push(mv)
            except Exception:
                pass
            fen_after = b_before.fen()
            # engine preferred evaluation
            try:
                eval_before = evaluate_with_engine(chess.Board(meta["fen_before"]))
            except Exception:
                eval_before = None
            try:
                eval_after = evaluate_with_engine(chess.Board(fen_after))
            except Exception:
                eval_after = None
            if eval_before is None:
                try:
                    eval_before = bounded_nn_value_cp(np.array(meta["phi_before"], dtype=np.float32), chess.Board(meta["fen_before"]))
                except Exception:
                    eval_before = 0.0
            if eval_after is None:
                try:
                    after_board = chess.Board(fen_after)
                    eval_after = bounded_nn_value_cp(extract_features(after_board), after_board)
                except Exception:
                    eval_after = 0.0
            mover_sign = 1 if meta.get("side_to_move", "w") == "w" else -1
            drop = mover_sign * (eval_after - eval_before)
            reason, severity = classify_blunder_reason(chess.Board(meta["fen_before"]), mv, chess.Board(fen_after), eval_before, eval_after)
            entry = {
                "index": i,
                "uci": meta["uci"],
                "fen_before": meta["fen_before"],
                "phi_before": meta.get("phi_before", []),
                "side_to_move": meta.get("side_to_move", "w"),
                "eval_before": float(eval_before),
                "eval_after": float(eval_after),
                "drop": float(drop),
                "reason": reason,
                "severity": float(severity)
            }
            if drop < -blunder_threshold_cp(chess.Board(meta["fen_before"]), game_id=game_id):
                blunder_entries.append(entry)
        except Exception:
            continue
    blunder_entries.sort(key=lambda e: e["drop"])
    for entry in blunder_entries:
        severity_cp = abs(entry["drop"])
        apply_corrective_training_for_entry(game_id, entry, severity_cp)
        remember_blunder_reason(entry["reason"], entry["uci"], entry["drop"], entry["fen_before"])
    save_blunder_reasons()

# -------------------------
# Recent-games rolling buffer helpers (Leela-like small dataset)
# -------------------------
def load_recent_games():
    """Return list of parsed JSON objects (oldest first)."""
    with RECENT_GAMES_LOCK:
        if not RECENT_GAMES_FILE.exists():
            return []
        try:
            lines = RECENT_GAMES_FILE.read_text(encoding="utf-8").splitlines()
            parsed = []
            for L in lines:
                try:
                    parsed.append(json.loads(L))
                except Exception:
                    continue
            return parsed
        except Exception:
            return []

def save_recent_games(games_list):
    """Overwrite the recent games file with the provided list (oldest first)."""
    with RECENT_GAMES_LOCK:
        try:
            with open(RECENT_GAMES_FILE, "w", encoding="utf-8") as f:
                cap = recent_games_capacity()
                for g in games_list[-cap:]:
                    f.write(json.dumps(g) + "\n")
        except Exception:
            pass

def append_game_to_recent_buffer(game_record):
    """
    game_record should be a dict with keys:
      - pgn (string)
      - move_meta (list of per-move meta dicts as recorded by record_move_metadata)
      - result (string like '1-0','0-1','1/2-1/2' or None)
      - timestamp (float)
    """
    try:
        games = load_recent_games()
        games.append(game_record)
        cap = recent_games_capacity()
        if len(games) > cap:
            games = games[-cap:]
        save_recent_games(games)
    except Exception:
        pass

def analyze_move_meta_list(move_meta):
    """
    Reusable analyzer: given a move_meta list (same format as record_move_metadata stores),
    return blunder_entries (list) and also apply corrective training for each blunder entry.
    """
    blunder_entries = []
    for i, meta in enumerate(move_meta):
        try:
            apply_piece_eval_training_for_meta("buffer", meta)
            if "uci" not in meta or "fen_before" not in meta:
                continue
            mv = chess.Move.from_uci(meta["uci"])
            fen_before = meta["fen_before"]
            b_before = chess.Board(fen_before)
            try:
                b_before.push(mv)
            except Exception:
                pass
            fen_after = b_before.fen()
            # engine preferred evaluation
            try:
                eval_before = evaluate_with_engine(chess.Board(meta["fen_before"]))
            except Exception:
                eval_before = None
            try:
                eval_after = evaluate_with_engine(chess.Board(fen_after))
            except Exception:
                eval_after = None
            if eval_before is None:
                try:
                    eval_before = bounded_nn_value_cp(np.array(meta.get("phi_before", []), dtype=np.float32), chess.Board(meta["fen_before"]))
                except Exception:
                    eval_before = 0.0
            if eval_after is None:
                try:
                    after_board = chess.Board(fen_after)
                    eval_after = bounded_nn_value_cp(extract_features(after_board), after_board)
                except Exception:
                    eval_after = 0.0
            mover_sign = 1 if meta.get("side_to_move", "w") == "w" else -1
            drop = mover_sign * (eval_after - eval_before)
            reason, severity = classify_blunder_reason(chess.Board(meta["fen_before"]), mv, chess.Board(fen_after), eval_before, eval_after)
            entry = {
                "index": i,
                "uci": meta["uci"],
                "fen_before": meta["fen_before"],
                "phi_before": meta.get("phi_before", []),
                "side_to_move": meta.get("side_to_move", "w"),
                "eval_before": float(eval_before),
                "eval_after": float(eval_after),
                "drop": float(drop),
                "reason": reason,
                "severity": float(severity)
            }
            if drop < -blunder_threshold_cp(chess.Board(meta["fen_before"]), game_id="buffer"):
                blunder_entries.append(entry)
        except Exception:
            continue

    # sort and apply corrective training for each severe blunder
    blunder_entries.sort(key=lambda e: e["drop"])
    for entry in blunder_entries:
        try:
            severity_cp = abs(entry["drop"])
            apply_corrective_training_for_entry("buffer", entry, severity_cp)
            remember_blunder_reason(entry["reason"], entry["uci"], entry["drop"], entry["fen_before"])
        except Exception:
            continue
    save_blunder_reasons()
    return blunder_entries

def train_on_recent_buffer(async_run=True):
    """
    Iterate over the recent-games buffer and run analyze_move_meta_list on each stored game's move_meta.
    If async_run is True, run in a background thread so it doesn't block the game loop.
    """
    def _worker():
        try:
            games = load_recent_games()
            for g in games:
                try:
                    while TRAIN_THREAD_RUNNING and live_move_priority_active():
                        time.sleep(BACKGROUND_TRAIN_SLEEP_WHEN_LIVE_S)
                    move_meta = g.get("move_meta", [])
                    if not move_meta:
                        continue
                    analyze_move_meta_list(move_meta)
                except Exception:
                    continue
        except Exception as e:
            print("[BUFFER-TRAIN] error:", e)

    if async_run:
        try:
            threading.Thread(target=_worker, daemon=True).start()
        except Exception:
            _worker()
    else:
        _worker()

# -------------------------
# Background self-play training
# -------------------------
SELF_PLAY_COMPLETED_GAMES = 0
SELF_PLAY_COMPLETED_LOCK = threading.Lock()
SELF_PLAY_THREADS = []

def lichess_live_game_count():
    try:
        return sum(1 for gid in list(GAME_STATE.keys()) if not str(gid).startswith(SELF_PLAY_PREFIX))
    except Exception:
        return 0

def self_play_clock_ms(board: chess.Board):
    profile = position_complexity_profile(board)
    ply = len(board.move_stack)
    remaining = SELF_PLAY_BASE_CLOCK_MS - ply * 240 + random.randint(-900, 900)
    if profile["in_check"] or profile["promotion_count"]:
        remaining += 3500
    if profile["tactical_count"] >= max(3, profile["legal_count"] // 4):
        remaining += 1800
    if lichess_live_game_count() > 0:
        remaining = min(remaining, emergency_clock_ms(board) + 1200)
    return clamp_int(remaining, minimum_think_ms(board) * 24, SELF_PLAY_BASE_CLOCK_MS)

def self_play_game_over(board: chess.Board, ply_count=None):
    try:
        if board.is_game_over(claim_draw=True):
            return True
    except TypeError:
        if board.is_game_over():
            return True
    except Exception:
        pass
    if ply_count is None:
        ply_count = len(board.move_stack)
    return int(ply_count) >= SELF_PLAY_MAX_PLIES

def self_play_result_string(board: chess.Board, forced_draw=False):
    if forced_draw:
        return "1/2-1/2"
    try:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            return outcome.result()
    except TypeError:
        try:
            outcome = board.outcome()
            if outcome is not None:
                return outcome.result()
        except Exception:
            pass
    except Exception:
        pass
    return "1/2-1/2"

def self_play_terminal_reward_white_cp(board: chess.Board, forced_draw=False):
    if forced_draw:
        return 0.0
    try:
        if board.is_checkmate():
            winner_is_white = not board.turn
            return mate_reward_cp(board) if winner_is_white else -mate_reward_cp(board)
        outcome = board.outcome(claim_draw=True)
        if outcome is not None and outcome.winner is not None:
            return 10000.0 if outcome.winner == chess.WHITE else -10000.0
    except Exception:
        pass
    return 0.0

def self_play_scored_candidates(board: chess.Board):
    scored = []
    mover_sign = 1 if board.turn == chess.WHITE else -1
    legal_moves = list(board.legal_moves)
    for mv in legal_moves:
        try:
            score, meta = instant_candidate_score(board, mv)
            if meta.get("reason") == "forbidden_early_edge_pawn":
                continue
            b = board.copy(stack=False)
            b.push(mv)
            score += mover_sign * hybrid_eval_white_cp(b) * 0.18
            if board.is_capture(mv):
                try:
                    score += max(0.0, see(board, mv)) * 0.35
                except Exception:
                    pass
            if board.gives_check(mv):
                score += 25.0
            if board.is_castling(mv):
                score += castling_bonus(board) * 0.4
            learned_penalty, learned_reason = learned_blunder_penalty(board, mv, meta)
            if learned_penalty:
                score -= learned_penalty
                meta["learned_blunder_penalty"] = learned_penalty
                meta["learned_blunder_reason"] = learned_reason
            score += random.uniform(-10.0, 10.0)
            scored.append((float(score), mv, meta))
        except Exception:
            scored.append((-999999.0, mv, {"reason": "self_play_error"}))

    if not scored:
        for mv in legal_moves:
            scored.append((0.0, mv, {"reason": "self_play_fallback"}))
    return sorted(scored, key=lambda x: x[0], reverse=True)

def select_self_play_move(game_id: str, board: chess.Board):
    scored_sorted = self_play_scored_candidates(board)
    if not scored_sorted:
        return None, scored_sorted, 0, 0

    live_priority = live_move_priority_active()
    busy_with_lichess = lichess_live_game_count() > 0
    virtual_clock = self_play_clock_ms(board)
    think_ms, depth_ceiling = compute_time_depth_budget(virtual_clock, board, game_id=game_id)
    think_cap = SELF_PLAY_BUSY_MOVE_CAP_MS if busy_with_lichess else SELF_PLAY_IDLE_MOVE_CAP_MS
    depth_cap = 1 if busy_with_lichess else SELF_PLAY_MAX_DEPTH
    think_ms = clamp_int(think_ms, minimum_think_ms(board), think_cap)
    depth_ceiling = clamp_int(depth_ceiling, 1, depth_cap)

    book_move, book_reason = select_exact_opening_book_move(board)
    best_move = None
    best_score = None
    if book_move is not None and random.random() < 0.20:
        best_move = book_move
        best_score = 0.0
    else:
        try:
            best_move, best_score, _, _ = search_best_move_full_per_move(
                board.copy(stack=True),
                max_time_ms=think_ms,
                depth_ceiling=depth_ceiling
            )
        except Exception:
            best_move = None

    if best_move is None:
        best_score, best_move, _ = scored_sorted[0]

    if is_forbidden_early_edge_pawn_push(board, best_move):
        for _, mv, meta in scored_sorted:
            if not is_forbidden_early_edge_pawn_push(board, mv) and meta.get("reason") != "self_play_error":
                best_move = mv
                break

    try:
        if not busy_with_lichess:
            chosen, _ = try_safe_move_selection(board, best_move, scored_sorted, game_id, extract_features(board))
            best_move = chosen
    except Exception:
        pass

    try:
        if not busy_with_lichess or random.random() < 0.20:
            is_hang, _, _ = virtual_move_hang_check(board, best_move)
            if is_hang:
                for _, mv, meta in scored_sorted:
                    if meta.get("hanging", False) or not destination_safety_is_acceptable(board, mv, meta):
                        continue
                    alt_hang, _, _ = virtual_move_hang_check(board, mv)
                    if not alt_hang:
                        best_move = mv
                        break
    except Exception:
        pass

    try:
        if random.random() < exploration_rate(game_id, board, GAME_STATE.get(game_id, {})):
            safe_pool = [
                mv for _, mv, meta in scored_sorted[:max(3, MAX_SAFETY_ALTERNATIVES * 2)]
                if not meta.get("hanging", False) and destination_safety_is_acceptable(board, mv, meta)
            ]
            if safe_pool:
                best_move = random.choice(safe_pool)
    except Exception:
        pass

    if not live_priority:
        try:
            live_tracking_self_learning(
                game_id,
                board.copy(stack=True),
                scored_sorted,
                forced_moves=[best_move],
                my_time_ms=virtual_clock,
                save_weights=False,
                quiet=True
            )
        except Exception:
            pass

    return best_move, scored_sorted, think_ms, depth_ceiling

def apply_self_play_move_learning(game_id: str, board_before: chess.Board, board_after: chess.Board, move: chess.Move, terminal=False, forced_draw=False):
    try:
        phi_before = extract_features(board_before)
        phi_after = extract_features(board_after)
        reward = handcrafted_eval(board_after) - handcrafted_eval(board_before)
        if terminal:
            reward += self_play_terminal_reward_white_cp(board_after, forced_draw=forced_draw)

        try:
            mat_delta_mover = material_delta_for_move(board_before, move)
            material_reward = mat_delta_mover if board_before.turn == chess.WHITE else -mat_delta_mover
        except Exception:
            material_reward = 0.0

        try:
            destination_safety = destination_safety_after_move(board_before, move)
        except Exception:
            destination_safety = {"unsafe": False, "penalty_cp": 0.0}

        try:
            piece_eval = piece_evaluation_reward_for_move(board_before, move, destination_safety)
        except Exception:
            piece_eval = {"reward_mover": 0.0}

        safety_penalty_mover = float(destination_safety.get("penalty_cp", 0.0))
        safety_penalty = safety_penalty_mover if board_before.turn == chess.WHITE else -safety_penalty_mover
        piece_reward_mover = float(piece_eval.get("reward_mover", 0.0))
        piece_reward = piece_reward_mover if board_before.turn == chess.WHITE else -piece_reward_mover

        if live_move_priority_active():
            deferred_reward = reward + material_reward * material_reward_scale(board_after) + safety_penalty + piece_reward
            append_replay({
                "phi_s": phi_before.tolist(),
                "phi_s_next": phi_after.tolist(),
                "reward": float(deferred_reward),
                "priority": max(100.0, abs(float(deferred_reward))),
                "terminal": bool(terminal),
                "reason": "self_play_deferred_live_priority",
                "move": move.uci(),
                "piece_eval": piece_eval,
            }, augment_mirror=True)
            append_recent_phi(game_id, phi_after.copy())
            return

        online_td_update(
            game_id,
            phi_before,
            phi_after,
            reward=reward,
            material_reward=material_reward,
            safety_penalty=safety_penalty,
            piece_reward=piece_reward,
            board_before=board_before,
            board_after=board_after,
            terminal=terminal,
            inline_replay=False,
            save_weights=False,
            local_steps=1
        )
        append_recent_phi(game_id, phi_after.copy())

        if abs(piece_reward) >= 35.0:
            try:
                reinforce_piece_evaluation_move(game_id, phi_before, phi_after, board_before, move, piece_reward, piece_eval)
            except Exception:
                pass

        try:
            v_before_cp = bounded_nn_value_cp(phi_before, board_before)
            v_after_cp = bounded_nn_value_cp(phi_after, board_after)
            mover_sign = 1 if board_before.turn == chess.WHITE else -1
            drop = mover_sign * (v_after_cp - v_before_cp)
            threshold = blunder_threshold_cp(board_before, game_id=game_id)
            if drop < -threshold:
                log_blunder(game_id, len(board_after.move_stack), move.uci(), mover_sign * v_before_cp, mover_sign * v_after_cp)
                effective_drop = effective_blunder_severity_cp(drop, board_before)
                reason, _ = classify_blunder_reason(board_before.copy(stack=False), move, board_after.copy(stack=False), v_before_cp, v_after_cp)
                remember_blunder_reason(reason, move.uci(), drop, board_before.fen())
                append_blunder_replay({
                    "phi_s": phi_before.tolist(),
                    "phi_s_next": phi_after.tolist(),
                    "reward": -effective_drop if board_before.turn == chess.WHITE else effective_drop,
                    "terminal": bool(terminal),
                    "reason": "self_play_blunder",
                    "move": move.uci(),
                    "blunder_reason": reason,
                    "effective_drop_cp": effective_drop,
                }, effective_drop, repeat=0, reason=reason, augment_mirror=True)
                if drop < -threshold * 2.0:
                    corrective_training_on_blunder(
                        game_id,
                        phi_before,
                        phi_after,
                        board_after.copy(stack=False),
                        move.uci(),
                        drop,
                        corrective_steps=clamp_int(effective_drop / 600.0, 1, 8),
                        board_before=board_before.copy(stack=False),
                        repeat=0,
                        reason=reason,
                    )
        except Exception:
            pass
    except Exception as e:
        print(f"[SELF-PLAY] learning failed for {game_id}: {e}")

def run_self_play_game(worker_index: int, game_number: int):
    game_id = f"{SELF_PLAY_PREFIX}{worker_index}:{game_number}:{int(time.time() * 1000)}"
    board = chess.Board()
    GAME_STATE[game_id] = {
        "board": board,
        "my_color": None,
        "moves_str": "",
        "wtime": SELF_PLAY_BASE_CLOCK_MS,
        "btime": SELF_PLAY_BASE_CLOCK_MS,
        "pgn_game": init_pgn_for_game(game_id, f"SelfPlay-{worker_index}-W", f"SelfPlay-{worker_index}-B"),
        "pgn_node": None,
        "fen_history": [board.fen()],
        "prev_moves_count": 0,
        "last_phi": extract_features(board),
        "phi_before_our_move": None,
        "blunder_counts": {},
        "move_meta": [],
        "recent_phis": collections.deque(maxlen=256),
        "live_calculations": collections.deque(maxlen=live_calc_track_capacity(game_id)),
        "self_play": True,
    }
    GAME_STATE[game_id]["pgn_node"] = GAME_STATE[game_id]["pgn_game"]
    append_recent_phi(game_id, GAME_STATE[game_id]["last_phi"].copy())

    forced_draw = False
    try:
        while TRAIN_THREAD_RUNNING and not self_play_game_over(board):
            if live_move_priority_active():
                time.sleep(BACKGROUND_TRAIN_SLEEP_WHEN_LIVE_S)
                continue
            board_before = board.copy(stack=True)
            move, _, think_ms, depth_ceiling = select_self_play_move(game_id, board)
            if move is None:
                break

            try:
                record_move_metadata(game_id, board_before.copy(stack=True), move)
            except Exception:
                pass

            try:
                board.push(move)
            except Exception:
                break

            try:
                node = GAME_STATE[game_id].get("pgn_node")
                if node is not None:
                    GAME_STATE[game_id]["pgn_node"] = node.add_variation(move)
            except Exception:
                pass

            GAME_STATE[game_id]["board"] = board
            GAME_STATE[game_id]["moves_str"] = " ".join(m.uci() for m in board.move_stack)
            GAME_STATE[game_id]["prev_moves_count"] = len(board.move_stack)
            GAME_STATE[game_id]["fen_history"].append(board.fen())
            clock_key = "wtime" if board_before.turn == chess.WHITE else "btime"
            GAME_STATE[game_id][clock_key] = max(0, int(GAME_STATE[game_id].get(clock_key, SELF_PLAY_BASE_CLOCK_MS)) - think_ms)

            terminal = self_play_game_over(board)
            forced_draw = terminal and len(board.move_stack) >= SELF_PLAY_MAX_PLIES
            apply_self_play_move_learning(game_id, board_before, board.copy(stack=True), move, terminal=terminal, forced_draw=forced_draw)

            if terminal:
                break
            time.sleep(SELF_PLAY_BUSY_YIELD_S if lichess_live_game_count() > 0 else SELF_PLAY_IDLE_YIELD_S)

        result = self_play_result_string(board, forced_draw=forced_draw)
        GAME_STATE[game_id]["result"] = result
        try:
            GAME_STATE[game_id]["pgn_game"].headers["Result"] = result
        except Exception:
            pass

        try:
            terminal_reward = self_play_terminal_reward_white_cp(board, forced_draw=forced_draw)
            if terminal_reward:
                td_lambda_update(game_id, terminal_reward, terminal=True)
        except Exception:
            pass

        try:
            append_game_to_recent_buffer({
                "pgn": str(GAME_STATE[game_id].get("pgn_game", "")),
                "move_meta": GAME_STATE[game_id].get("move_meta", []),
                "result": result,
                "timestamp": time.time(),
                "source": "self_play",
            })
        except Exception:
            pass

        global SELF_PLAY_COMPLETED_GAMES
        with SELF_PLAY_COMPLETED_LOCK:
            SELF_PLAY_COMPLETED_GAMES += 1
            completed = SELF_PLAY_COMPLETED_GAMES
        if completed % SELF_PLAY_SAVE_EVERY_GAMES == 0:
            try:
                NN.save()
                print(f"[SELF-PLAY] completed {completed} virtual games; latest={result} plies={len(board.move_stack)}")
            except Exception:
                pass
    finally:
        try:
            GAME_STATE.pop(game_id, None)
        except Exception:
            pass

def self_play_worker(worker_index: int):
    game_number = 0
    while TRAIN_THREAD_RUNNING and SELF_PLAY_ENABLED:
        game_number += 1
        try:
            run_self_play_game(worker_index, game_number)
        except Exception as e:
            print(f"[SELF-PLAY] worker {worker_index} error: {e}")
            traceback.print_exc()
        time.sleep(SELF_PLAY_BUSY_YIELD_S if lichess_live_game_count() > 0 else 0.05)

def start_self_play_training():
    if not SELF_PLAY_ENABLED or SELF_PLAY_PARALLEL_GAMES <= 0:
        return []
    threads = []
    for idx in range(int(SELF_PLAY_PARALLEL_GAMES)):
        t = threading.Thread(target=self_play_worker, args=(idx + 1,), daemon=True)
        t.start()
        threads.append(t)
    print(f"[SELF-PLAY] started {len(threads)} background virtual game worker(s)")
    return threads

def score_live_move_candidates(
    board: chess.Board,
    my_time_ms,
    pre_book_move=None,
    fast_book_mode=False,
    critical_move_mode=False,
    emergency_move_mode=False,
    low_time_move_mode=False,
):
    scored = []
    if fast_book_mode and pre_book_move is not None:
        destination_safety = {"unsafe": False, "penalty_cp": 0.0, "attackers": 0, "defenders": 0}
        piece_eval = {
            "reward_mover": 0.0,
            "captured_value": 0,
            "moving_value": 0,
            "value_gain": 0,
            "defended": False,
            "queen_capture": False,
            "favorable_protected_capture": False,
        }
        return [(1e9, pre_book_move, {
            "reason": "opening_book_fast",
            "mat_delta": 0,
            "safe": True,
            "attackers_after": 0,
            "defenders_after": 0,
            "trade_ok": True,
            "destination_safety": destination_safety,
            "piece_eval": piece_eval,
        })]

    decision_profile = position_complexity_profile(board)
    candidate_cap = MAX_LOW_TIME_CANDIDATES if low_time_move_mode or emergency_move_mode else MAX_LIVE_MOVE_CANDIDATES
    candidates = prioritize_live_candidates(board, board.legal_moves, max_candidates=candidate_cap)
    for mv in candidates:
        pushed_candidate = False
        try:
            if critical_move_mode:
                score, meta = instant_candidate_score(board, mv)
                if meta.get("reason") in ("forbidden_early_edge_pawn", "error"):
                    continue
                learned_penalty, learned_reason = learned_blunder_penalty(board, mv, meta)
                if learned_penalty:
                    score -= learned_penalty
                    meta["learned_blunder_penalty"] = learned_penalty
                    meta["learned_blunder_reason"] = learned_reason
                scored.append((score, mv, meta))
                continue

            # Dynamic opening discipline: edge-pawn pushes wait until development justifies them.
            if is_forbidden_early_edge_pawn_push(board, mv):
                continue

            mat_delta = material_delta_for_move(board, mv)
            destination_safety = destination_safety_after_move(board, mv)
            piece_eval = piece_evaluation_reward_for_move(board, mv, destination_safety)
            safe_capture, safety_score = is_capture_safe(board, mv)
            attackers_after = destination_safety.get("attackers", 0)
            defenders_after = destination_safety.get("defenders", 0)
            attackers_over_defenders = attackers_after - defenders_after

            trade_ok = True
            effects = None
            if board.is_capture(mv):
                try:
                    see_val = see(board, mv)
                except Exception:
                    see_val = 0
                if see_val < 0 and not piece_eval.get("favorable_protected_capture", False):
                    trade_ok = False

            if board.is_capture(mv) and not safe_capture and not trade_ok and not piece_eval.get("favorable_protected_capture", False):
                moved_piece = board.piece_at(mv.from_square)
                moved_value = PIECE_VALUES.get(moved_piece.piece_type, 100) if moved_piece else 100
                base_score = -free_capture_base_penalty(board, moved_value) + safety_score
                scored.append((base_score, mv, {
                    "reason": "unsafe_capture",
                    "see": safety_score,
                    "mat_delta": mat_delta,
                    "attackers_after": attackers_after,
                    "defenders_after": defenders_after,
                    "destination_safety": destination_safety,
                    "piece_eval": piece_eval,
                }))
                continue

            if destination_safety.get("free_capture", False) and not piece_eval.get("favorable_protected_capture", False) and not (board.is_capture(mv) and mat_delta > abs(destination_safety.get("penalty_cp", 0.0))):
                base_score = destination_safety.get("penalty_cp", 0.0) - 2000.0
                scored.append((base_score, mv, {
                    "reason": "free_capture_square",
                    "mat_delta": mat_delta,
                    "attackers_after": attackers_after,
                    "defenders_after": defenders_after,
                    "destination_safety": destination_safety,
                    "piece_eval": piece_eval,
                }))
                continue

            if destination_safety.get("unsafe", False) and not piece_eval.get("favorable_protected_capture", False):
                base_penalty = float(destination_safety.get("penalty_cp", 0.0))
            elif attackers_over_defenders > 0:
                moved_piece = board.piece_at(mv.from_square)
                moved_value = PIECE_VALUES.get(moved_piece.piece_type, 100) if moved_piece else 100
                base_penalty = -attackers_over_defenders * attacker_defender_imbalance_penalty(board, moved_value)
                if board.is_capture(mv) and mat_delta > 0 and trade_ok:
                    base_penalty *= 0.45
            else:
                base_penalty = 0

            mover_sign = 1 if board.turn == chess.WHITE else -1
            if emergency_move_mode:
                probe = 0
                hanging = False
                worst_loss = 0
                tactical_candidate = False
            else:
                probe_depth = bot_tactical_probe_depth(my_time_ms, board, mv, profile=decision_profile)
                probe = shallow_tactical_probe(board, mv, depth=probe_depth) if probe_depth > 0 else 0
                if probe <= -900000:
                    probe = 0
                hanging, worst_loss = is_piece_hanging_after_move(board, mv)
                tactical_candidate = board.is_capture(mv) or board.gives_check(mv) or hanging or destination_safety.get("unsafe", False)
            board.push(mv)
            pushed_candidate = True
            phi = extract_features(board)
            nn_val = NN.predict(phi) * 1000.0
            handcrafted = handcrafted_eval(board)
            hybrid = mover_sign * (0.7 * nn_val + 0.3 * handcrafted)
            opp_depth, opp_time = bot_candidate_response_settings(my_time_ms, board, mv, profile=decision_profile)
            opp_score = opponent_best_response_score(board, depth=opp_depth, time_ms=opp_time) if tactical_candidate and opp_depth > 0 and opp_time > 0 else 0.0
            atk_w, atk_b, def_w, def_b = attackers_defenders_count(board, mv.to_square)
            board.pop()
            pushed_candidate = False

            score = hybrid - probe - (worst_loss * 0.6) - (opp_score * 0.15) + base_penalty
            score += piece_eval.get("reward_mover", 0.0) * piece_eval_score_weight(board)

            if board.is_castling(mv):
                score += castling_bonus(board)

            try:
                king_sq = board.king(not board.turn)
                if king_sq is not None:
                    before_attacks = len(list(board.attackers(board.turn, king_sq)))
                    btmp = board.copy(stack=False)
                    btmp.push(mv)
                    after_attacks = len(list(btmp.attackers(board.turn, king_sq)))
                    if after_attacks < before_attacks:
                        score += 30.0
            except Exception:
                pass

            if board.turn == chess.WHITE:
                score += (atk_w - def_b) * 12
            else:
                score += (atk_b - def_w) * 12

            if mat_delta > 0:
                score += mat_delta * (0.5 if safe_capture else 0.1) + (protected_capture_bonus(board, mat_delta) if safe_capture else 0)

            learned_penalty, learned_reason = learned_blunder_penalty(board, mv, {
                "destination_safety": destination_safety,
                "hanging": hanging,
            })
            if learned_penalty:
                score -= learned_penalty
                learned_meta = {
                    "penalty": learned_penalty,
                    "reason": learned_reason,
                    "count": learned_blunder_reason_count(learned_reason),
                }
            else:
                learned_meta = None

            scored.append((score, mv, {
                "nn": nn_val,
                "hand": handcrafted,
                "probe": probe,
                "hanging": hanging,
                "worst_loss": worst_loss,
                "opp": opp_score,
                "effects": effects,
                "mat_delta": mat_delta,
                "safe": safe_capture,
                "attackers_after": attackers_after,
                "defenders_after": defenders_after,
                "trade_ok": trade_ok,
                "destination_safety": destination_safety,
                "piece_eval": piece_eval,
                "learned_blunder": learned_meta,
            }))
        except Exception:
            if pushed_candidate:
                try:
                    board.pop()
                except Exception:
                    pass
            scored.append((-999999.0, mv, {"reason": "error"}))

    if not scored:
        for mv in prioritize_live_candidates(board, board.legal_moves, max_candidates=MAX_LOW_TIME_CANDIDATES):
            try:
                score, meta = instant_candidate_score(board, mv)
                if meta.get("reason") != "error":
                    scored.append((score, mv, meta))
            except Exception:
                scored.append((0.0, mv, {"reason": "fallback"}))
    return sorted(scored, key=lambda x: x[0], reverse=True)

def _presearch_worker(game_id, board_snapshot: chess.Board, key, my_time_ms, think_ms, depth_ceiling):
    started = time.time()
    job = None
    try:
        with PRESEARCH_LOCK:
            job = PRESEARCH_JOBS.get(game_id)
        if not job or job.get("key") != key:
            return

        pre_book_move, pre_book_reason = select_exact_opening_book_move(board_snapshot)
        fast_book_mode = bool(pre_book_move is not None and is_opening_book_reason(pre_book_reason))
        critical_mode = is_critical_time_pressure(my_time_ms, board_snapshot)
        emergency_mode = is_emergency_time_pressure(my_time_ms, board_snapshot)
        low_time_mode = normalize_clock_ms(my_time_ms) < low_time_clock_ms(board_snapshot)

        scored_sorted = score_live_move_candidates(
            board_snapshot,
            my_time_ms,
            pre_book_move=pre_book_move,
            fast_book_mode=fast_book_mode,
            critical_move_mode=critical_mode,
            emergency_move_mode=emergency_mode,
            low_time_move_mode=low_time_mode,
        )

        if fast_book_mode:
            best_move = pre_book_move
            best_score = 0.0
            depth_reached = 0
            nodes = 0
        elif critical_mode and scored_sorted:
            best_score, best_move, _ = scored_sorted[0]
            depth_reached = 0
            nodes = 0
        else:
            best_move, best_score, depth_reached, nodes = search_best_move_full_per_move(
                board_snapshot,
                max_time_ms=think_ms,
                depth_ceiling=depth_ceiling,
            )
            if best_move is None and scored_sorted:
                best_score, best_move, _ = scored_sorted[0]

        elapsed_ms = int((time.time() - started) * 1000)
        with PRESEARCH_LOCK:
            job = PRESEARCH_JOBS.get(game_id)
            if job and job.get("key") == key:
                job.update({
                    "done": True,
                    "best_move": best_move,
                    "best_score": best_score,
                    "depth_reached": depth_reached,
                    "nodes": nodes,
                    "scored_sorted": scored_sorted,
                    "book_move": pre_book_move,
                    "book_reason": pre_book_reason,
                    "fast_book_mode": fast_book_mode,
                    "elapsed_ms": elapsed_ms,
                })
                try:
                    job["event"].set()
                except Exception:
                    pass
        if best_move is not None:
            print(f"[PRESEARCH] {game_id} ready {best_move.uci()} depth={depth_reached} nodes={nodes} elapsed={elapsed_ms}ms")
    except Exception as e:
        with PRESEARCH_LOCK:
            job = PRESEARCH_JOBS.get(game_id)
            if job and job.get("key") == key:
                job["done"] = True
                job["error"] = str(e)
                try:
                    job["event"].set()
                except Exception:
                    pass
        print(f"[PRESEARCH] {game_id} failed: {e}")

def maybe_start_turn_presearch(
    game_id,
    board: chess.Board,
    my_time_ms,
    source_key=None,
    label="turn",
    predicted_move=None,
    think_ms_override=None,
    depth_ceiling_override=None,
):
    if board is None or board.is_game_over() or not any(True for _ in board.legal_moves):
        return
    key = board_zobrist_key(board)
    with PRESEARCH_LOCK:
        existing = PRESEARCH_JOBS.get(game_id)
        if existing and existing.get("key") == key:
            return
        if source_key is not None and existing and existing.get("source_key") == source_key and existing.get("label") == label:
            return
        event = threading.Event()
        PRESEARCH_JOBS[game_id] = {
            "key": key,
            "source_key": source_key,
            "label": label,
            "predicted_move": predicted_move,
            "event": event,
            "done": False,
            "started": time.time(),
        }

    profile = position_complexity_profile(board)
    pre_book_move, pre_book_reason = select_exact_opening_book_move(board)
    if think_ms_override is None or depth_ceiling_override is None:
        think_ms, depth_ceiling = compute_time_depth_budget(
            my_time_ms,
            board,
            book_move=pre_book_move if is_opening_book_reason(pre_book_reason) else None,
            game_id=game_id,
        )
    else:
        think_ms = int(think_ms_override)
        depth_ceiling = int(depth_ceiling_override)
    # The stream handler will still run final safety filters before sending.
    set_live_move_priority(game_id, True)
    suffix = f" predicted={predicted_move}" if predicted_move else ""
    print(f"[PRESEARCH] {game_id} start label={label}{suffix} key={key} think={think_ms}ms depth={depth_ceiling} legal={profile['legal_count']}")
    t = threading.Thread(
        target=_presearch_worker,
        args=(game_id, board.copy(stack=True), key, my_time_ms, think_ms, depth_ceiling),
        daemon=True,
    )
    with PRESEARCH_LOCK:
        job = PRESEARCH_JOBS.get(game_id)
        if job and job.get("key") == key:
            job["thread"] = t
    t.start()

def get_turn_presearch_result(game_id, board: chess.Board, wait_ms=0):
    key = board_zobrist_key(board)
    with PRESEARCH_LOCK:
        job = PRESEARCH_JOBS.get(game_id)
    if not job or job.get("key") != key:
        return None
    try:
        if wait_ms and not job.get("done", False):
            job["event"].wait(max(0.0, wait_ms / 1000.0))
    except Exception:
        pass
    with PRESEARCH_LOCK:
        job = PRESEARCH_JOBS.get(game_id)
        if not job or job.get("key") != key or not job.get("done"):
            return None
        best_move = job.get("best_move")
        if best_move is None or best_move not in set(board.legal_moves):
            return None
        return dict(job)

def clear_presearch(game_id):
    with PRESEARCH_LOCK:
        PRESEARCH_JOBS.pop(game_id, None)

def select_ponder_opponent_move(board: chess.Board):
    if board is None or board.is_game_over():
        return None
    try:
        book_move, _ = select_exact_opening_book_move(board)
        if book_move is not None:
            return book_move
    except Exception:
        pass

    legal_moves = list(board.legal_moves)
    if not legal_moves:
        return None
    candidates = prioritize_live_candidates(board, legal_moves, max_candidates=min(8, len(legal_moves)))
    mover_sign = 1 if board.turn == chess.WHITE else -1
    best_move = None
    best_score = -1e18
    for mv in candidates:
        try:
            b = board.copy(stack=False)
            b.push(mv)
            score = move_order_key(board, mv, None)
            score += mover_sign * fast_search_eval_white(b) * 0.08
            if board.is_capture(mv):
                score += quick_capture_order_score(board, mv) * 0.25
            if score > best_score:
                best_score = score
                best_move = mv
        except Exception:
            continue
    return best_move or legal_moves[0]

def maybe_start_ponder_presearch(game_id, board: chess.Board, my_color, my_time_ms):
    if board is None or my_color is None or board.is_game_over() or board.turn == my_color:
        return
    source_key = board_zobrist_key(board)
    predicted = select_ponder_opponent_move(board)
    if predicted is None:
        return
    future = board.copy(stack=True)
    try:
        future.push(predicted)
    except Exception:
        return
    if future.turn != my_color or future.is_game_over():
        return

    profile = position_complexity_profile(future)
    base_budget = bot_think_time_ms(my_time_ms, future, game_id=game_id, profile=profile)
    ponder_budget = clamp_int(base_budget * 0.75, minimum_think_ms(future), min(MAX_ROOT_SEARCH_MS, max(120, base_budget)))
    depth_ceiling = bot_search_depth_ceiling(my_time_ms, future, game_id=game_id, profile=profile)
    maybe_start_turn_presearch(
        game_id,
        future,
        my_time_ms,
        source_key=source_key,
        label="ponder",
        predicted_move=predicted.uci(),
        think_ms_override=ponder_budget,
        depth_ceiling_override=depth_ceiling,
    )

def maybe_start_continuous_thinking(game_id, board: chess.Board, my_color):
    if board is None or my_color is None or board.is_game_over():
        return
    my_time_ms = clock_for_color(game_id, my_color, default=low_time_clock_ms(board))
    if board.turn == my_color:
        maybe_start_turn_presearch(game_id, board.copy(stack=True), my_time_ms, label="turn")
    else:
        maybe_start_ponder_presearch(game_id, board.copy(stack=True), my_color, my_time_ms)

# -------------------------
# Main game handler
# -------------------------
def handle_game(game_id):
    print(f"[GAME] Starting game {game_id}")
    GAME_STATE[game_id] = {
        "board": chess.Board(),
        "my_color": None,
        "moves_str": "",
        "wtime": None,
        "btime": None,
        "pgn_game": None,
        "pgn_node": None,
        "fen_history": [],
        "prev_moves_count": 0,
        "last_phi": None,
        "phi_before_our_move": None,
        "blunder_counts": {},
        "move_meta": []
    }

    stream = client.bots.stream_game_state(game_id)

    for event in stream:
        try:
            print(f"[EVENT] {game_id} -> {event}")
            set_live_move_priority(game_id, False)
            white_id, black_id, my_color = update_game_color_from_event(game_id, event)
            update_game_clocks_from_event(game_id, event)

            moves_str = None
            if "moves" in event and isinstance(event["moves"], str):
                moves_str = event["moves"]
            elif "state" in event and isinstance(event["state"], dict):
                moves_str = event["state"].get("moves")

            if moves_str is not None:
                prev_count = GAME_STATE[game_id]["prev_moves_count"]
                moves_list = moves_str.split() if moves_str else []
                new_count = len(moves_list)
                if new_count != prev_count:
                    board = chess.Board()
                    GAME_STATE[game_id]["board"] = board
                    if GAME_STATE[game_id]["pgn_game"] is None:
                        white_name = "White"
                        black_name = "Black"
                        if isinstance(event.get("white"), dict):
                            white_name = event["white"].get("id") or event["white"].get("name") or white_name
                        if isinstance(event.get("black"), dict):
                            black_name = event["black"].get("id") or event["black"].get("name") or black_name
                        GAME_STATE[game_id]["pgn_game"] = init_pgn_for_game(game_id, white_name, black_name)
                        GAME_STATE[game_id]["pgn_node"] = GAME_STATE[game_id]["pgn_game"]

                    for i, m in enumerate(moves_list):
                        try:
                            board.push_uci(m)
                        except Exception as e:
                            print(f"[WARN] Could not push move {m}: {e}")
                        if i >= prev_count:
                            try:
                                move_obj = chess.Move.from_uci(m)
                                node = GAME_STATE[game_id]["pgn_node"]
                                node = node.add_variation(move_obj)
                                GAME_STATE[game_id]["pgn_node"] = node
                            except Exception as e:
                                print(f"[WARN] Could not add move {m} to PGN: {e}")

                    GAME_STATE[game_id]["fen_history"].append(board.fen())
                    GAME_STATE[game_id]["prev_moves_count"] = new_count
                    GAME_STATE[game_id]["board"] = board

                    if my_color is not None and not board.is_game_over():
                        try:
                            maybe_start_continuous_thinking(game_id, board.copy(stack=True), my_color)
                        except Exception as e:
                            print(f"[PRESEARCH] continuous thinking could not start for {game_id}: {e}")

                    curr_phi = extract_features(board)
                    prev_phi = GAME_STATE[game_id].get("last_phi")
                    reward = 0.0
                    material_reward = 0.0
                    piece_reward = 0.0
                    if prev_phi is not None:
                        try:
                            bcopy = board.copy(stack=True)
                            try:
                                bcopy.pop()
                                prev_eval = handcrafted_eval(bcopy)
                            except Exception:
                                prev_eval = handcrafted_eval(board)
                            after_eval = handcrafted_eval(board)
                            reward = after_eval - prev_eval
                        except Exception:
                            reward = 0.0
                        try:
                            prev_board = board.copy(stack=True)
                            last_move = None
                            try:
                                last_move = prev_board.pop()
                            except Exception:
                                last_move = None
                            if last_move is not None:
                                mat_delta_mover = material_delta_for_move(prev_board, last_move)
                                material_reward = mat_delta_mover if prev_board.turn == chess.WHITE else -mat_delta_mover
                                piece_eval = piece_evaluation_reward_for_move(prev_board, last_move)
                                piece_reward_mover = piece_eval.get("reward_mover", 0.0)
                                piece_reward = piece_reward_mover if prev_board.turn == chess.WHITE else -piece_reward_mover
                            else:
                                material_reward = 0.0
                                piece_reward = 0.0
                        except Exception:
                            material_reward = 0.0
                            piece_reward = 0.0

                        try:
                            online_td_update(game_id, prev_phi, curr_phi, reward=reward, material_reward=material_reward, piece_reward=piece_reward, board_before=None, board_after=board, terminal=False)
                        except Exception as e:
                            print("[LEARN] TD update failed:", e)

                    GAME_STATE[game_id]["last_phi"] = curr_phi.copy()
                    append_recent_phi(game_id, curr_phi.copy())

                    # Immediate detection & punishment for undefended pieces after opponent move
                    try:
                        our_color = GAME_STATE[game_id].get("my_color")
                        if our_color is None:
                            our_color = not board.turn
                        undef = detect_undefended_pieces(board, color=our_color)
                        if undef:
                            immediate_punish_for_undefended(game_id, board, undef, reason_prefix="post_opponent_move_undefended")
                    except Exception:
                        pass

                    save_pgn_and_fen(game_id)

            update_game_clocks_from_event(game_id, event)
            print(f"[CLOCK] White: {ms_to_clock(GAME_STATE[game_id].get('wtime'))} | Black: {ms_to_clock(GAME_STATE[game_id].get('btime'))}")

            white_id, black_id, my_color = update_game_color_from_event(game_id, event)

            moves_count = GAME_STATE[game_id]["prev_moves_count"]
            is_my_turn = False
            if event.get("isMyTurn") is not None:
                is_my_turn = bool(event.get("isMyTurn"))
            elif "state" in event and isinstance(event["state"], dict) and event["state"].get("isMyTurn") is not None:
                is_my_turn = bool(event["state"].get("isMyTurn"))
            else:
                if my_color is not None:
                    if (my_color == chess.WHITE and moves_count % 2 == 0) or (my_color == chess.BLACK and moves_count % 2 == 1):
                        is_my_turn = True
                    else:
                        is_my_turn = False
                else:
                    is_my_turn = False

            color_str = "UNKNOWN"
            if my_color == chess.WHITE:
                color_str = "WHITE"
            elif my_color == chess.BLACK:
                color_str = "BLACK"
            print(f"[DETECT] BOT_ID={BOT_ID} | white_id={white_id} | black_id={black_id} | my_color={color_str}")
            print(f"[DETECT] moves_count={moves_count} | is_my_turn(parsed)={is_my_turn}")
            print(f"[STATE] Board FEN: {GAME_STATE[game_id]['board'].fen()}")
            if my_color is not None:
                try:
                    maybe_start_continuous_thinking(game_id, GAME_STATE[game_id]["board"].copy(stack=True), my_color)
                except Exception as e:
                    print(f"[PRESEARCH] continuous thinking skipped for {game_id}: {e}")

            if is_my_turn:
                set_live_move_priority(game_id, True)
                board = GAME_STATE[game_id]["board"]
                legal_list = [mv.uci() for mv in board.legal_moves]
                print(f"[TURN] It's our turn in game {game_id}. Legal moves count: {len(legal_list)}")

                if not legal_list:
                    print(f"[SKIP] No legal moves available for game {game_id}.")
                else:
                    my_time_ms = GAME_STATE[game_id].get("wtime") if my_color == chess.WHITE else GAME_STATE[game_id].get("btime")
                    if not isinstance(my_time_ms, (int, float)):
                        my_time_ms = 1000
                    pre_book_move, pre_book_reason = select_exact_opening_book_move(board)
                    fast_book_mode = bool(pre_book_move is not None and is_opening_book_reason(pre_book_reason))
                    if fast_book_mode:
                        GAME_STATE[game_id]["phi_before_our_move"] = None
                    else:
                        GAME_STATE[game_id]["phi_before_our_move"] = extract_features(board).copy()
                    think_ms, depth_ceiling = compute_time_depth_budget(
                        my_time_ms,
                        board,
                        book_move=pre_book_move if is_opening_book_reason(pre_book_reason) else None,
                        game_id=game_id
                    )
                    critical_move_mode = is_critical_time_pressure(my_time_ms, board)
                    emergency_move_mode = is_emergency_time_pressure(my_time_ms, board)
                    low_time_move_mode = normalize_clock_ms(my_time_ms) < low_time_clock_ms(board)

                    time_mode = "critical" if critical_move_mode else ("emergency" if emergency_move_mode else ("low" if low_time_move_mode else "normal"))
                    print(f"[SEARCH] Allocating {think_ms}ms for search (depth_ceiling={depth_ceiling}, mode={time_mode})")

                    # Candidate generation + per-candidate shallow evaluation. Prefer the
                    # background presearch result if it already analyzed this exact Zobrist key.
                    presearch_wait_ms = 0 if fast_book_mode else clamp_int(think_ms * 0.20, 0, 80)
                    presearch_result = get_turn_presearch_result(game_id, board, wait_ms=presearch_wait_ms)
                    presearched_best = None
                    if presearch_result is not None:
                        presearched_best = presearch_result.get("best_move")
                        scored_sorted = presearch_result.get("scored_sorted") or []
                        if presearch_result.get("book_move") is not None:
                            pre_book_move = presearch_result.get("book_move")
                            pre_book_reason = presearch_result.get("book_reason")
                            fast_book_mode = bool(pre_book_move is not None and is_opening_book_reason(pre_book_reason))
                        print(
                            f"[PRESEARCH] Reusing {presearched_best.uci() if presearched_best else None} "
                            f"depth={presearch_result.get('depth_reached')} nodes={presearch_result.get('nodes')} "
                            f"elapsed={presearch_result.get('elapsed_ms')}ms"
                        )
                    else:
                        scored_sorted = score_live_move_candidates(
                            board,
                            my_time_ms,
                            pre_book_move=pre_book_move,
                            fast_book_mode=fast_book_mode,
                            critical_move_mode=critical_move_mode,
                            emergency_move_mode=emergency_move_mode,
                            low_time_move_mode=low_time_move_mode,
                        )

                    if not scored_sorted:
                        scored_sorted = score_live_move_candidates(
                            board,
                            my_time_ms,
                            pre_book_move=pre_book_move,
                            fast_book_mode=fast_book_mode,
                            critical_move_mode=critical_move_mode,
                            emergency_move_mode=emergency_move_mode,
                            low_time_move_mode=low_time_move_mode,
                        )

                    if fast_book_mode:
                        book_move, book_reason = pre_book_move, pre_book_reason
                    else:
                        book_move, book_reason = None, None
                    book_locked = False
                    if book_move is not None:
                        best_move = book_move
                        best_score = 0.0
                        depth_reached = 0
                        nodes = 0
                        book_locked = bool(fast_book_mode or opening_book_locked(board, book_reason))
                        print(f"[OPENING] Using {book_reason} opening move {best_move.uci()} (locked={book_locked})")
                    elif presearched_best is not None:
                        best_move = presearched_best
                        best_score = presearch_result.get("best_score", 0.0)
                        depth_reached = presearch_result.get("depth_reached", 0)
                        nodes = presearch_result.get("nodes", 0)
                        print(f"[SEARCH] Presearch best {best_move.uci()} depth={depth_reached} nodes={nodes} score={best_score}")
                    elif critical_move_mode and scored_sorted:
                        best_score, best_move, _ = scored_sorted[0]
                        depth_reached = 0
                        nodes = 0
                        print(f"[SEARCH] Critical clock: using fastest scored move {best_move.uci()} score={best_score}")
                    else:
                        # Run full per-move iterative deepening search across legal moves.
                        best_move, best_score, depth_reached, nodes = search_best_move_full_per_move(board, think_ms, depth_ceiling=depth_ceiling)
                        print(f"[SEARCH] depth={depth_reached} nodes={nodes} score={best_score} best_move={best_move}")
                    if best_move is None:
                        best_move = next(iter(board.legal_moves))

                    if (not fast_book_mode) and is_forbidden_early_edge_pawn_push(board, best_move):
                        replacement = None
                        for _, mv, meta in scored_sorted:
                            if not is_forbidden_early_edge_pawn_push(board, mv) and meta.get("reason") != "error":
                                replacement = mv
                                break
                        if replacement is not None:
                            print(f"[OPENING] Blocking early edge-pawn move {best_move.uci()}; using {replacement.uci()} instead")
                            best_move = replacement
                            book_locked = False

                    if (not emergency_move_mode) and (not fast_book_mode):
                        try:
                            if LIVE_LEARN_ASYNC:
                                threading.Thread(
                                    target=live_tracking_self_learning,
                                    args=(game_id, board.copy(stack=True), scored_sorted),
                                    kwargs={"forced_moves": [best_move], "my_time_ms": my_time_ms},
                                    daemon=True
                                ).start()
                            else:
                                live_tracking_self_learning(game_id, board.copy(stack=True), scored_sorted, forced_moves=[best_move], my_time_ms=my_time_ms)
                            maybe_train_past_games_live()
                        except Exception as e:
                            print("[LIVE-LEARN] live tracking pass failed:", e)

                    # Final pre-send safety check: simulate the chosen move and ensure it won't be trivially lost
                    if not fast_book_mode:
                        try:
                            destination_safety = destination_safety_after_move(board, best_move)
                            unsafe_final = bool(destination_safety.get("unsafe", False)) and not is_favorable_protected_capture(board, best_move, destination_safety)

                            if unsafe_final:
                                alt = None
                                alt_safety = None
                                for _, mv, meta in scored_sorted[:MAX_LOW_TIME_CANDIDATES]:
                                    try:
                                        if meta.get("hanging", False) or meta.get("reason") in ("unsafe_capture", "free_capture_square"):
                                            continue
                                        mv_safety = meta.get("destination_safety") or destination_safety_after_move(board, mv)
                                        if not mv_safety.get("unsafe", False):
                                            alt = mv
                                            alt_safety = mv_safety
                                            break
                                    except Exception:
                                        continue
                                if alt is not None and alt != best_move:
                                    print(f"[SAFETY] Replacing unsafe chosen move {best_move.uci()} with safer alternative {alt.uci()} ({destination_safety} -> {alt_safety})")
                                    best_move = alt
                                    book_locked = False
                        except Exception:
                            print("[SAFETY] Final safety simulation failed; proceeding with chosen move.")

                    # --- Probabilistic protection requirement with recapture allowance ---
                    require_one_defender = False if fast_book_mode else (random.random() < 0.80)
                    require_two_defenders = False
                    if require_one_defender:
                        require_two_defenders = (random.random() < 0.35)

                    def defenders_after_for_move(base_board, mv):
                        try:
                            return destination_safety_after_move(base_board, mv).get("defenders", 0)
                        except Exception:
                            return 0

                    if fast_book_mode:
                        destination_final = {"unsafe": False}
                        defenders_final = 0
                        attackers_final = 0
                    else:
                        try:
                            destination_final = destination_safety_after_move(board, best_move)
                            defenders_final = destination_final.get("defenders", 0)
                            attackers_final = destination_final.get("attackers", 0)
                        except Exception:
                            destination_final = {"unsafe": False}
                            defenders_final = 0
                            attackers_final = 0

                    protection_ok = True
                    if book_locked:
                        protection_ok = True
                    elif destination_final.get("unsafe", False):
                        protection_ok = False
                    elif attackers_final == 0:
                        protection_ok = True
                    elif board.is_capture(best_move) and is_recapture_candidate(board, best_move):
                        protection_ok = True
                    else:
                        if require_one_defender:
                            if defenders_final < 1:
                                protection_ok = False
                        if protection_ok and require_two_defenders:
                            if defenders_final < 2:
                                protection_ok = False

                    if not protection_ok:
                        alt_move = None
                        for _, mv, meta in scored_sorted:
                            try:
                                if meta.get("hanging", False):
                                    continue
                                if not destination_safety_is_acceptable(board, mv, meta):
                                    continue
                                mv_safety = meta.get("destination_safety") or destination_safety_after_move(board, mv)
                                defs = defenders_after_for_move(board, mv)
                                if mv_safety.get("attackers", 0) > 0 and require_one_defender and defs < 1:
                                    continue
                                if mv_safety.get("attackers", 0) > 0 and require_two_defenders and defs < 2:
                                    continue
                                if meta.get("reason") == "unsafe_capture":
                                    continue
                                alt_move = mv
                                break
                            except Exception:
                                continue
                        if alt_move is not None:
                            print(f"[PROTECT] Protection requirement failed for {best_move.uci()}; switching to alternative {alt_move.uci()} (req1={require_one_defender}, req2={require_two_defenders})")
                            best_move = alt_move
                            book_locked = False
                        else:
                            relaxed_alt = None
                            for _, mv, meta in scored_sorted:
                                try:
                                    if meta.get("hanging", False):
                                        continue
                                    if not destination_safety_is_acceptable(board, mv, meta):
                                        continue
                                    mv_safety = meta.get("destination_safety") or destination_safety_after_move(board, mv)
                                    defs = defenders_after_for_move(board, mv)
                                    if defs >= 1 or mv_safety.get("attackers", 0) == 0:
                                        relaxed_alt = mv
                                        break
                                except Exception:
                                    continue
                            if relaxed_alt is not None:
                                print(f"[PROTECT] No strict alternative found; relaxing and using {relaxed_alt.uci()}")
                                best_move = relaxed_alt
                                book_locked = False
                            else:
                                print(f"[PROTECT] No alternative satisfies protection; proceeding with original {best_move.uci()}")

                    # --- Anti-blunder deep safety selection ---
                    try:
                        phi_before = GAME_STATE[game_id].get("phi_before_our_move")
                        if fast_book_mode:
                            print(f"[OPENING] Fast book path: sending {best_move.uci()} without pre-send search/probes")
                        elif not book_locked and not emergency_move_mode:
                            chosen_move, safety_info = try_safe_move_selection(board, best_move, scored_sorted, game_id, phi_before)
                            if chosen_move != best_move:
                                print(f"[ANTI-BLUNDER] Replaced {best_move.uci()} -> {chosen_move.uci()} due to safety: {safety_info}")
                            best_move = chosen_move
                        elif book_locked:
                            print(f"[OPENING] Locked book move {best_move.uci()} past learned anti-blunder/exploration filters")
                        else:
                            print("[TIME] Emergency clock: skipping deep anti-blunder probes before move.")

                        try:
                            btmp = board.copy(stack=False)
                            btmp.push(best_move)
                            engine_eval = None
                            try:
                                use_engine_verify = PRE_SEND_ENGINE_CHECK and (presearch_result is None or normalize_clock_ms(my_time_ms) >= 180000)
                                if use_engine_verify and (not emergency_move_mode) and (not fast_book_mode) and (not book_locked):
                                    engine_depth = bot_search_depth_ceiling(game_clock_for_board(game_id, board), btmp, game_id=game_id)
                                    engine_eval = evaluate_with_engine(btmp, depth=engine_depth)
                            except Exception:
                                engine_eval = None
                            if engine_eval is not None:
                                mover = board.turn
                                mover_eval = engine_eval if mover == chess.WHITE else -engine_eval
                                _, strict_threshold = dynamic_safety_thresholds(board, game_id=game_id)
                                if not book_locked and mover_eval < -strict_threshold:
                                    alt_move, alt_info = try_safe_move_selection(board, best_move, scored_sorted, game_id, phi_before)
                                    if alt_move != best_move:
                                        print(f"[ANTI-BLUNDER-ENGINE] Engine flagged {best_move.uci()} as bad ({mover_eval} cp); switching to {alt_move.uci()}")
                                        best_move = alt_move
                        except Exception:
                            pass

                        eps = 0.0
                        if not fast_book_mode:
                            with EPSILON_LOCK:
                                state = GAME_STATE.get(game_id, {})
                                eps = exploration_rate(game_id, board, state)
                                state["exploration_visits"] = int(state.get("exploration_visits", 0)) + 1
                        if (not book_locked) and (not emergency_move_mode) and random.random() < eps:
                            explore_threshold, _ = dynamic_safety_thresholds(board, game_id=game_id)
                            top_candidates = [
                                m for _, m, meta in scored_sorted[:dynamic_safety_alternative_limit(board, scored_sorted, game_id=game_id) * 3]
                                if not meta.get("hanging", False) and destination_safety_is_acceptable(board, m, meta)
                            ]
                            random.shuffle(top_candidates)
                            for cand in top_candidates:
                                try:
                                    delta_c = deep_safety_probe(board, cand, game_id=game_id)
                                except Exception:
                                    delta_c = -999999.0
                                if delta_c >= -explore_threshold:
                                    print(f"[EXPLORE-SAFE] Epsilon exploration choosing safe candidate {cand.uci()} (delta {delta_c})")
                                    best_move = cand
                                    break

                        # -------------------------
                        # Virtual hang check BEFORE sending move; immediate punishment if hang detected
                        # -------------------------
                        try:
                            if fast_book_mode:
                                is_hang, severity_cp, hang_details = False, 0, {}
                            else:
                                is_hang, severity_cp, hang_details = virtual_move_hang_check(board, best_move)
                            if is_hang and not book_locked and not emergency_move_mode:
                                print(f"[HANG-DETECT] Move {best_move.uci()} appears hangable: severity {severity_cp}, details {hang_details}")
                                punish_for_hanging_move(game_id, board.copy(stack=False), best_move, severity_cp)
                                # try to find safer alternative
                                alt = None
                                for _, mv, meta in scored_sorted[:MAX_LOW_TIME_CANDIDATES]:
                                    try:
                                        if meta.get("hanging", False) or meta.get("reason") == "unsafe_capture":
                                            continue
                                        if not destination_safety_is_acceptable(board, mv, meta):
                                            continue
                                        alt_hang, alt_sev, _ = virtual_move_hang_check(board, mv)
                                        if not alt_hang:
                                            alt = mv
                                            break
                                    except Exception:
                                        continue
                                if alt is not None:
                                    print(f"[HANG-AVOID] Replacing hanging move {best_move.uci()} -> {alt.uci()} (severity {severity_cp})")
                                    best_move = alt
                                else:
                                    print(f"[HANG-AVOID] No safe alternative found; proceeding but punished (severity {severity_cp})")
                        except Exception:
                            pass

                        uci = best_move.uci()
                        if uci not in legal_list:
                            print(f"[ERROR] Selected illegal move {uci}. Legal moves: {legal_list}")
                        else:
                            try:
                                if fast_book_mode:
                                    print(f"[OPENING] Fast book submit {uci}: API call before post-move learning metadata")
                                else:
                                    print(f"[MOVE] Submit finalized move {uci}: API call before post-move learning metadata")
                                resp = client.bots.make_move(game_id, uci)
                                print(f"[API] make_move response: {resp}")
                                clear_presearch(game_id)
                                set_live_move_priority(game_id, False)
                            except Exception as e:
                                set_live_move_priority(game_id, False)
                                print(f"[ERROR] Failed to send move {uci} for game {game_id}: {e}")
                                traceback.print_exc()
                            else:
                                board_before_send = board.copy(stack=False)
                                post_state_ready = False
                                try:
                                    board.push(best_move)
                                    GAME_STATE[game_id]["board"] = board
                                    GAME_STATE[game_id]["moves_str"] = " ".join([m.uci() for m in board.move_stack])
                                    GAME_STATE[game_id]["prev_moves_count"] = len(board.move_stack)

                                    if GAME_STATE[game_id]["pgn_game"] is None:
                                        white_name = white_id or "White"
                                        black_name = black_id or "Black"
                                        GAME_STATE[game_id]["pgn_game"] = init_pgn_for_game(game_id, white_name, black_name)
                                        GAME_STATE[game_id]["pgn_node"] = GAME_STATE[game_id]["pgn_game"]
                                    try:
                                        node = GAME_STATE[game_id]["pgn_node"]
                                        node = node.add_variation(best_move)
                                        GAME_STATE[game_id]["pgn_node"] = node
                                    except Exception:
                                        pass
                                    GAME_STATE[game_id]["fen_history"].append(board.fen())
                                    save_pgn_and_fen(game_id)
                                    post_state_ready = True
                                    if my_color is not None and not board.is_game_over():
                                        try:
                                            maybe_start_continuous_thinking(game_id, board.copy(stack=True), my_color)
                                        except Exception as e:
                                            print(f"[PRESEARCH] post-move pondering could not start for {game_id}: {e}")
                                except Exception as e:
                                    print(f"[STATE] Move {uci} was sent, but local board/PGN update failed:", e)
                                    traceback.print_exc()

                                if post_state_ready:
                                    try:
                                        phi_before_send = GAME_STATE[game_id].get("phi_before_our_move")
                                        if phi_before_send is None:
                                            phi_before_send = extract_features(board_before_send)
                                        try:
                                            destination_safety_send = destination_safety_after_move(board_before_send, best_move)
                                        except Exception:
                                            destination_safety_send = {"unsafe": False, "penalty_cp": 0.0, "attackers": 0, "defenders": 0}
                                        try:
                                            piece_eval_send = piece_evaluation_reward_for_move(board_before_send, best_move, destination_safety_send)
                                        except Exception:
                                            piece_eval_send = {
                                                "reward_mover": 0.0,
                                                "captured_value": 0,
                                                "moving_value": 0,
                                                "value_gain": 0,
                                                "defended": False,
                                                "queen_capture": False,
                                                "favorable_protected_capture": False,
                                            }
                                        phi_after_send = extract_features(board)

                                        try:
                                            record_move_metadata(game_id, board_before_send.copy(stack=False), best_move)
                                        except Exception:
                                            pass

                                        prev_eval = handcrafted_eval(board_before_send)
                                        after_eval = handcrafted_eval(board)
                                        reward = after_eval - prev_eval

                                        try:
                                            mat_delta_mover = material_delta_for_move(board_before_send, best_move)
                                            mat_delta = mat_delta_mover if board_before_send.turn == chess.WHITE else -mat_delta_mover
                                        except Exception:
                                            mat_delta = 0.0

                                        try:
                                            safety_penalty_mover = destination_safety_send.get("penalty_cp", 0.0)
                                            safety_penalty = safety_penalty_mover if board_before_send.turn == chess.WHITE else -safety_penalty_mover
                                            piece_reward = piece_eval_send.get("reward_mover", 0.0)
                                            piece_reward = piece_reward if board_before_send.turn == chess.WHITE else -piece_reward
                                            online_td_update(game_id, phi_before_send, phi_after_send, reward=reward, material_reward=mat_delta, safety_penalty=safety_penalty, piece_reward=piece_reward, board_before=board_before_send, board_after=board, terminal=False)
                                        except Exception as e:
                                            print("[LEARN] TD update after our move failed:", e)

                                        append_recent_phi(game_id, phi_after_send.copy())

                                        v_before_cp = bounded_nn_value_cp(phi_before_send, board_before_send)
                                        v_after_cp = bounded_nn_value_cp(phi_after_send, board)
                                        move_sign = 1 if board_before_send.turn == chess.WHITE else -1
                                        drop = move_sign * (v_after_cp - v_before_cp)

                                        piece_reward = piece_eval_send.get("reward_mover", 0.0)
                                        piece_reward = piece_reward if board_before_send.turn == chess.WHITE else -piece_reward
                                        sample_reward = reward + mat_delta + (destination_safety_send.get("penalty_cp", 0.0) if board_before_send.turn == chess.WHITE else -destination_safety_send.get("penalty_cp", 0.0)) + piece_reward
                                        sample = {"phi_s": phi_before_send.tolist(), "phi_s_next": phi_after_send.tolist(), "reward": sample_reward, "priority": max(1.0, abs(sample_reward)/50.0), "piece_eval": piece_eval_send}
                                        append_replay(sample, augment_mirror=True)
                                        reinforce_piece_evaluation_move(game_id, phi_before_send, phi_after_send, board_before_send, best_move, piece_reward, piece_eval_send)

                                        if drop < -blunder_threshold_cp(board_before_send, game_id=game_id):
                                            print(f"[BLUNDER] Detected blunder in game {game_id} ply {GAME_STATE[game_id]['prev_moves_count']}: drop {drop} cp")
                                            log_blunder(game_id, GAME_STATE[game_id]["prev_moves_count"], uci, move_sign * v_before_cp, move_sign * v_after_cp)
                                            bc = GAME_STATE[game_id]["blunder_counts"]
                                            bc[uci] = bc.get(uci, 0) + 1
                                            repeat = bc[uci]
                                            repeat_steps = blunder_corrective_steps(drop, repeat, board_before_send, game_id=game_id)
                                            reason, _ = classify_blunder_reason(board_before_send.copy(stack=False), best_move, board.copy(stack=False), v_before_cp, v_after_cp)
                                            remember_blunder_reason(reason, uci, drop, board_before_send.fen())
                                            try:
                                                corrective_training_on_blunder(
                                                    game_id,
                                                    phi_before_send,
                                                    phi_after_send,
                                                    board.copy(stack=False),
                                                    uci,
                                                    drop,
                                                    corrective_steps=repeat_steps,
                                                    board_before=board_before_send.copy(stack=False),
                                                    repeat=repeat,
                                                    reason=reason,
                                                )
                                            except Exception:
                                                for _ in range(repeat_steps):
                                                    try:
                                                        v_after_local = NN.predict(phi_after_send)
                                                        NN.train_step(phi_before_send, discount_factor(board_before_send) * v_after_local)
                                                    except Exception:
                                                        break
                                            effective_drop = effective_blunder_severity_cp(drop, board_before_send)
                                            append_blunder_replay({
                                                "phi_s": phi_before_send.tolist(),
                                                "phi_s_next": phi_after_send.tolist(),
                                                "reward": -effective_drop if board_before_send.turn == chess.WHITE else effective_drop,
                                                "terminal": False,
                                                "move": uci,
                                                "reason": "live_blunder_extra",
                                                "blunder_reason": reason,
                                                "effective_drop_cp": effective_drop,
                                            }, effective_drop, repeat=repeat, reason=reason, copies=2, augment_mirror=True)
                                        NN.save()
                                    except Exception as e:
                                        print(f"[POST-MOVE] Move {uci} was sent, but post-send learning failed:", e)
                                        traceback.print_exc()
                            # end try send move
                    except Exception as e:
                        print("[ANTI-BLUNDER] Safety selection failed; proceeding with original best_move. Error:", e)
                        traceback.print_exc()
                        try:
                            uci = best_move.uci()
                            resp = client.bots.make_move(game_id, uci)
                            print(f"[API] make_move response (fallback): {resp}")
                            clear_presearch(game_id)
                            set_live_move_priority(game_id, False)
                        except Exception as e2:
                            set_live_move_priority(game_id, False)
                            print("[ERROR] Fallback make_move failed:", e2)

                try:
                    post_turn_board = GAME_STATE[game_id]["board"]
                    if my_color is not None and not post_turn_board.is_game_over() and post_turn_board.turn != my_color:
                        maybe_start_continuous_thinking(game_id, post_turn_board.copy(stack=True), my_color)
                    else:
                        set_live_move_priority(game_id, False)
                except Exception:
                    set_live_move_priority(game_id, False)
            else:
                print(f"[SKIP] Not our turn in game {game_id} (is_my_turn=False).")

            status = event.get("status")
            if not status and "state" in event and isinstance(event["state"], dict):
                status = event["state"].get("status")

            if status in ("mate", "resign", "draw", "timeout", "aborted"):
                print(f"[GAME] Finished: {status}")
                clear_presearch(game_id)
                try:
                    pgn = client.games.export(game_id)
                    last_phi = GAME_STATE[game_id].get("last_phi")
                    if last_phi is not None:
                        result = None
                        try:
                            g = chess.pgn.read_game(io.StringIO(pgn))
                            result = g.headers.get("Result")
                        except Exception:
                            pass
                        if result == "1-0":
                            reward = 10000.0
                        elif result == "0-1":
                            reward = -10000.0
                        else:
                            reward = 0.0
                        try:
                            NN.train_step(last_phi, reward / 1000.0)
                            NN.save()
                        except Exception:
                            pass
                except Exception as e:
                    print("[ERROR] Could not fetch PGN:", e)
                    traceback.print_exc()

                try:
                    opening_board = GAME_STATE[game_id]["board"]
                    opening_key = tuple([m.uci() for m in opening_board.move_stack[:opening_history_window(opening_board)]])
                    if opening_key:
                        with OPENING_LOCK:
                            OPENING_FREQ[opening_key] = OPENING_FREQ.get(opening_key, 0) + 1
                except Exception:
                    pass

                save_pgn_and_fen(game_id)

                # Run postgame analysis and corrective learning (Option B)
                try:
                    postgame_analysis_and_learning(game_id)
                except Exception as e:
                    print("[POSTGAME] postgame_analysis_and_learning failed:", e)

                # Append to rolling recent-games buffer and optionally train on buffer
                try:
                    state = GAME_STATE.get(game_id, {})
                    move_meta = state.get("move_meta", [])
                    pgn_text = ""
                    try:
                        if state.get("pgn_game") is not None:
                            pgn_text = str(state["pgn_game"])
                    except Exception:
                        pgn_text = ""
                    record = {
                        "pgn": pgn_text,
                        "move_meta": move_meta,
                        "result": state.get("result", None),
                        "timestamp": time.time()
                    }
                    append_game_to_recent_buffer(record)
                    if should_train_recent_buffer():
                        train_on_recent_buffer(async_run=True)
                except Exception as e:
                    print("[BUFFER] append/train failed:", e)

                # Auto-rematch (non-blocking)
                try:
                    threading.Thread(target=attempt_auto_rematch, args=(game_id, 3), daemon=True).start()
                except Exception as e:
                    print("[REMATCH] Failed to start rematch thread:", e)

                if game_id in GAME_STATE:
                    del GAME_STATE[game_id]
                break

        except Exception as e:
            set_live_move_priority(game_id, False)
            print("[ERROR] Game loop outer exception:", e)
            traceback.print_exc()

# -------------------------
# Main event loop
# -------------------------
def challenge_get(challenge, key, default=None):
    try:
        return challenge.get(key, default)
    except Exception:
        return default

def challenge_variant_key(challenge):
    variant = challenge_get(challenge, "variant", {})
    if isinstance(variant, dict):
        return str(variant.get("key", "")).lower()
    return ""

def challenge_mode(challenge):
    return "rated" if bool(challenge_get(challenge, "rated", False)) else "casual"

def challenge_is_from_bot(challenge):
    challenger = challenge_get(challenge, "challenger", {})
    if not isinstance(challenger, dict):
        return False
    title = str(challenger.get("title", "") or challenger.get("flair", "")).upper()
    return bool(challenger.get("bot", False) or title == "BOT")

def challenge_time_control(challenge):
    tc = challenge_get(challenge, "timeControl", {})
    return tc if isinstance(tc, dict) else {}

def classify_clock_speed(limit_s, increment_s):
    try:
        estimated = float(limit_s) + float(increment_s) * 40.0
    except Exception:
        return None
    if estimated < 180:
        return "bullet"
    if estimated < 480:
        return "blitz"
    if estimated < 1500:
        return "rapid"
    return "classical"

def challenge_speed(challenge):
    speed = challenge_get(challenge, "speed")
    if speed:
        return str(speed).lower()
    perf = challenge_get(challenge, "perf", {})
    if isinstance(perf, dict):
        perf_key = perf.get("key") or perf.get("name")
        if perf_key:
            lowered = str(perf_key).lower()
            if lowered in ("ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"):
                return lowered
    tc = challenge_time_control(challenge)
    tc_type = str(tc.get("type", "")).lower()
    if tc_type == "correspondence" or tc.get("daysPerTurn") is not None:
        return "correspondence"
    limit_s = tc.get("limit", tc.get("initial"))
    increment_s = tc.get("increment", 0)
    return classify_clock_speed(limit_s, increment_s)

def challenge_clock_values(challenge):
    tc = challenge_time_control(challenge)
    return normalize_time(tc.get("limit", tc.get("initial"))), normalize_time(tc.get("increment", 0))

def challenge_days_per_turn(challenge):
    tc = challenge_time_control(challenge)
    try:
        days = tc.get("daysPerTurn")
        return int(days) if days is not None else None
    except Exception:
        return None

def should_accept_challenge(challenge):
    cfg = BOT_SETTINGS.get("challenge", {})
    allowed_variants = {str(x).lower() for x in cfg.get("variants", ["standard"])}
    allowed_speeds = {str(x).lower() for x in cfg.get("time_controls", ["rapid", "classical"])}
    allowed_modes = {str(x).lower() for x in cfg.get("modes", ["casual", "rated"])}

    variant = challenge_variant_key(challenge)
    if variant not in allowed_variants:
        return False, f"variant {variant or 'unknown'} not in config {sorted(allowed_variants)}"

    speed = challenge_speed(challenge)
    if speed not in allowed_speeds:
        return False, f"time control {speed or 'unknown'} not in config {sorted(allowed_speeds)}"

    mode = challenge_mode(challenge)
    if mode not in allowed_modes:
        return False, f"mode {mode} not in config {sorted(allowed_modes)}"

    from_bot = challenge_is_from_bot(challenge)
    if from_bot and not bool(cfg.get("accept_bot", True)):
        return False, "bot challenges disabled by config"
    if bool(cfg.get("only_bot", False)) and not from_bot:
        return False, "only_bot enabled by config"

    base_s, inc_s = challenge_clock_values(challenge)
    if speed in ("rapid", "classical") and base_s is not None:
        min_base = int(cfg.get("min_base", 0))
        max_base = int(cfg.get("max_base", 10**9))
        min_inc = int(cfg.get("min_increment", 0))
        max_inc = int(cfg.get("max_increment", 10**9))
        if not (min_base <= int(base_s) <= max_base):
            return False, f"base {base_s}s outside config range {min_base}-{max_base}s"
        if inc_s is not None and not (min_inc <= int(inc_s) <= max_inc):
            return False, f"increment {inc_s}s outside config range {min_inc}-{max_inc}s"

    days = challenge_days_per_turn(challenge)
    if days is not None:
        min_days = int(cfg.get("min_days", 1))
        max_days = int(cfg.get("max_days", 14))
        if not (min_days <= days <= max_days):
            return False, f"daysPerTurn {days} outside config range {min_days}-{max_days}"

    return True, f"accepted by config: variant={variant}, speed={speed}, mode={mode}"

def start_bot():
    challenge_cfg = BOT_SETTINGS.get("challenge", {})
    print(
        "[BOT] Listening for events... "
        f"challenge variants={challenge_cfg.get('variants')} "
        f"time_controls={challenge_cfg.get('time_controls')} "
        f"modes={challenge_cfg.get('modes')}"
    )
    for event in client.bots.stream_incoming_events():
        try:
            t = event.get("type")
            if t == "challenge":
                ch = event["challenge"]
                accept, reason = should_accept_challenge(ch)
                if accept:
                    try:
                        client.bots.accept_challenge(ch["id"])
                        print(f"[CHALLENGE] Accepted {ch.get('id')}: {reason}")
                    except Exception as e:
                        print("[ERROR] Failed to accept challenge:", e)
                else:
                    try:
                        client.bots.decline_challenge(ch["id"])
                        print(f"[CHALLENGE] Declined {ch.get('id')}: {reason}")
                    except Exception as e:
                        print("[ERROR] Failed to decline challenge:", e)
            elif t == "gameStart":
                game_id = event["game"]["id"]
                threading.Thread(target=handle_game, args=(game_id,), daemon=True).start()
            else:
                pass
        except Exception as e:
            print("[ERROR] Event loop exception:", e)
            traceback.print_exc()

if __name__ == "__main__":
    try:
        SELF_PLAY_THREADS.extend(start_self_play_training())
        start_bot()
    finally:
        TRAIN_THREAD_RUNNING = False
        try:
            for t in SELF_PLAY_THREADS:
                t.join(timeout=1)
        except Exception:
            pass
        try:
            _replay_thread.join(timeout=2)
        except Exception:
            pass
        try:
            close_engine()
        except Exception:
            pass
        try:
            close_polyglot_books()
        except Exception:
            pass
        NN.save()

