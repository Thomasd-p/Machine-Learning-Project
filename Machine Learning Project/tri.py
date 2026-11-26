import glob
import json
import os
import pandas as pd

folder = "archive"
lines = []


def extract_size(state: dict):
  if not isinstance(state, dict):
    return None
  if state.get("board_size") is not None:
    return state.get("board_size")
  grid = state.get("board_grid")
  if isinstance(grid, list) and len(grid) > 0:
    return len(grid)
  return None


def extract_winner(data: dict, last_state: dict):
  info = data.get("info", {}) if isinstance(data.get("info"), dict) else {}

  for candidate in [
      data.get("winner"),
      info.get("winner"),
      last_state.get("winner") if isinstance(last_state, dict) else None,
  ]:
    if candidate is not None:
      return candidate

  rewards = info.get("rewards") or data.get("rewards")
  if isinstance(rewards, list) and len(rewards) == 2:
    if rewards[0] > rewards[1]:
      return "B"
    elif rewards[1] > rewards[0]:
      return "W"
  return None


for path in glob.glob(os.path.join(folder, "*.json")):
  try:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
      g = json.load(f)

    info = g.get("info", {}) if isinstance(g.get("info"), dict) else {}

    raw_states = info.get("stateHistory", [])
    states = []
    for s in raw_states:
      if isinstance(s, str):
        states.append(json.loads(s))
      elif isinstance(s, dict):
        states.append(s)

    last_state = states[-1] if states else {}

    size = (
        g.get("board_size")
        or g.get("size")
        or info.get("board_size")
        or extract_size(last_state)
    )

    komi = g.get("komi")
    if komi is None:
      komi = info.get("komi")
    if komi is None and isinstance(last_state, dict):
      komi = last_state.get("komi")

    moves = g.get("moves")
    if isinstance(moves, list):
      nb_moves = len(moves)
    elif isinstance(info.get("actionHistory"), list):
      nb_moves = len(info["actionHistory"])
    elif isinstance(last_state, dict) and isinstance(
        last_state.get("move_history"), list
    ):
      nb_moves = len(last_state["move_history"])
    else:
      nb_moves = g.get("num_moves")

    winner = extract_winner(g, last_state)

    lines.append({
        "file": os.path.basename(path),
        "board_size": size,
        "komi": komi,
        "nb_moves": nb_moves,
        "winner": winner,
    })
  except Exception as e:
    print(f"Error on {path} : {e}")
    continue

df = pd.DataFrame(lines)
print("Total extract :", len(df))
print(df["board_size"].value_counts(dropna=False))

# Change 9 en 13 (ou 19) si tu veux une autre taille de plateau
target_size = 13
df_filter = df[df["board_size"] == target_size].dropna(
    subset=["winner", "nb_moves"]
)
output_csv = f"go_{target_size}x{target_size}_resume.csv"
df_filter.to_csv(output_csv, index=False)
print("Retained lines :", len(df_filter))