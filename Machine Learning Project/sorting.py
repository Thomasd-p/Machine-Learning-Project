import glob
import json
import os
from collections import deque

import pandas as pd

FOLDER = "archive"
TARGET_SIZE = 13
CHECKPOINTS = [30, 60, 90] 
OUTPUT_CSV = f"go_{TARGET_SIZE}x{TARGET_SIZE}_features.csv"


def read_grid(state):
    """Turn board_grid (rows of {"A13": "B"} dicts) into a 2D list of 'B', 'W', '.'."""
    return [[list(cell.values())[0] for cell in row] for row in state["board_grid"]]


def count_territory(grid):
    """Empty areas surrounded by only one colour = that colour's territory."""
    size = len(grid)
    seen = set()
    territory = {"B": 0, "W": 0}
    for r in range(size):
        for c in range(size):
            if grid[r][c] != "." or (r, c) in seen:
                continue
            
            area, borders = 0, set()
            queue = deque([(r, c)])
            seen.add((r, c))
            while queue:
                y, x = queue.popleft()
                area += 1
                for ny, nx in [(y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)]:
                    if 0 <= ny < size and 0 <= nx < size:
                        if grid[ny][nx] == ".":
                            if (ny, nx) not in seen:
                                seen.add((ny, nx))
                                queue.append((ny, nx))
                        else:
                            borders.add(grid[ny][nx])
            if len(borders) == 1:
                territory[borders.pop()] += area
    return territory["B"], territory["W"]


def board_features(state, komi, suffix):
    """Stones, captures and territory estimate for one state of the game."""
    grid = read_grid(state)
    b_stones = sum(row.count("B") for row in grid)
    w_stones = sum(row.count("W") for row in grid)

    
    history = state["move_history"]
    b_placed = sum(1 for m in history if m.startswith("B") and "PASS" not in m)
    w_placed = sum(1 for m in history if m.startswith("W") and "PASS" not in m)

    
    b_captures = w_placed - w_stones  
    w_captures = b_placed - b_stones 

    b_terr, w_terr = count_territory(grid)
    score_diff = (b_stones + b_terr) - (w_stones + w_terr + komi)

    return {
        f"b_stones_{suffix}": b_stones,
        f"w_stones_{suffix}": w_stones,
        f"stone_diff_{suffix}": b_stones - w_stones,
        f"b_captures_{suffix}": b_captures,
        f"w_captures_{suffix}": w_captures,
        f"capture_diff_{suffix}": b_captures - w_captures,
        f"b_territory_{suffix}": b_terr,
        f"w_territory_{suffix}": w_terr,
        f"score_diff_{suffix}": score_diff,
    }


def load_state(raw):
    return json.loads(raw) if isinstance(raw, str) else raw


rows = []
stats = {"files": 0, "other_size": 0, "draw_or_no_result": 0, "errors": 0}
files = glob.glob(os.path.join(FOLDER, "*.json"))
print("JSON files found :", len(files))

for i, path in enumerate(files, start=1):
    if i % 1000 == 0:
        print(f"  {i}/{len(files)} files read...")
    stats["files"] += 1
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            g = json.load(f)

        params = g["configuration"]["openSpielGameParameters"]
        if params["board_size"] != TARGET_SIZE:
            stats["other_size"] += 1
            continue

        
        rewards = g.get("rewards") or [None, None]
        if rewards[0] is None or rewards[1] is None or rewards[0] == rewards[1]:
            stats["draw_or_no_result"] += 1
            continue
        winner = "B" if rewards[0] > rewards[1] else "W"

        info = g["info"]
        komi = params["komi"]
        raw_states = info["stateHistory"]  
        last_state = load_state(raw_states[-1])

        row = {
            "file": os.path.basename(path),
            "black_agent": info["TeamNames"][0],
            "white_agent": info["TeamNames"][1],
            "board_size": params["board_size"],
            "komi": komi,
            "handicap": params.get("handicap", 0),
            
            "nb_moves": len(info["actionHistory"]),
            "ended_by_scoring": int("scoring" in last_state),
        }

        
        for k in CHECKPOINTS:
            if k < len(raw_states):
                row.update(board_features(load_state(raw_states[k]), komi, f"m{k}"))

        
        row.update(board_features(last_state, komi, "final"))

        row["winner"] = winner
        rows.append(row)

    except Exception as e:
        stats["errors"] += 1
        print(f"Error on {path} : {e}")

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)

print("\n===== SUMMARY =====")
print(stats)
print("Games kept :", len(df))
print(df["winner"].value_counts())
print("Missing values per checkpoint (games too short):")
print(df[[f"b_stones_m{k}" for k in CHECKPOINTS]].isna().sum())
print("Saved to", OUTPUT_CSV)
