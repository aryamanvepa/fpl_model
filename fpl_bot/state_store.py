"""The bot's *decisions* -- what each team holds, the approval queue, which
gameweeks the digest already ran for, and your own saved squad -- kept in a
small JSON file committed to the repo (fpl_bot/state/state.json).

Everything else in the SQLite database (players, fixtures, historical
gameweeks) is re-downloadable, so the backend rebuilds it from scratch on
every run. These rows aren't: they're the memory of what the system decided
and what you approved. Keeping them in git is what lets a fresh GitHub
Actions runner pick up exactly where the last run -- or your local
dashboard -- left off.

    python -m fpl_bot.state_store export   # local DB -> state.json
    python -m fpl_bot.state_store import   # state.json -> local DB (replaces those tables)
    python -m fpl_bot.state_store merge    # combine both, write the result to each
    python -m fpl_bot.state_store merge-file OTHER.json  # fold another copy into state.json (CI push retries)

Rows are matched on natural keys, never on SQLite's autoincrement ids (which
collide between machines), so the same queue edited in two places merges
cleanly -- see merge_states().
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from fpl_bot import db

STATE_PATH = Path(__file__).parent / "state" / "state.json"
STATE_VERSION = 1


def _empty_state() -> dict:
    return {"version": STATE_VERSION, "team_state": [], "pending_approvals": [], "digest_runs": []}


def _sorted(state: dict) -> dict:
    """Deterministic ordering, so an unchanged state re-exports byte-identically
    and git only ever sees real changes."""
    return {
        "version": STATE_VERSION,
        "team_state": sorted(state["team_state"], key=lambda r: r["team_key"]),
        "pending_approvals": sorted(
            state["pending_approvals"], key=lambda r: (r["created_at"], r["team_key"], r["kind"], r["gw"] or 0)
        ),
        "digest_runs": sorted(state["digest_runs"], key=lambda r: r["gw"]),
    }


# ------------------------------------------------------------------ DB side

def read_db_state() -> dict:
    db.init_db()
    conn = db.get_connection()
    try:
        team_state = [
            {
                "team_key": r[0], "gw": r[1], "squad": json.loads(r[2]), "starting": json.loads(r[3]),
                "captain_id": r[4], "vice_captain_id": r[5], "updated_at": r[6],
            }
            for r in conn.execute(
                "SELECT team_key, gw, squad_json, starting_json, captain_id, vice_captain_id, updated_at FROM team_state"
            )
        ]
        approvals = [
            {
                "team_key": r[0], "gw": r[1], "kind": r[2], "payload": json.loads(r[3]),
                "status": r[4], "created_at": r[5], "resolved_at": r[6],
            }
            for r in conn.execute(
                "SELECT team_key, gw, kind, payload_json, status, created_at, resolved_at FROM pending_approvals ORDER BY id"
            )
        ]
        runs = [{"gw": r[0], "run_at": r[1]} for r in conn.execute("SELECT gw, run_at FROM digest_runs")]
    finally:
        conn.close()
    return _sorted({"team_state": team_state, "pending_approvals": approvals, "digest_runs": runs})


def write_db_state(state: dict) -> None:
    """Replace the three stateful tables with `state`. Leaves players,
    fixtures and historical data untouched."""
    state = _sorted(state)
    db.init_db()
    conn = db.get_connection()
    try:
        conn.execute("DELETE FROM team_state")
        conn.execute("DELETE FROM pending_approvals")
        conn.execute("DELETE FROM digest_runs")
        conn.executemany(
            "INSERT INTO team_state (team_key, gw, squad_json, starting_json, captain_id, vice_captain_id, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (r["team_key"], r["gw"], json.dumps(r["squad"]), json.dumps(r["starting"]),
                 r["captain_id"], r["vice_captain_id"], r["updated_at"])
                for r in state["team_state"]
            ],
        )
        conn.executemany(
            "INSERT INTO pending_approvals (team_key, gw, kind, payload_json, status, created_at, resolved_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (r["team_key"], r["gw"], r["kind"], json.dumps(r["payload"]), r["status"], r["created_at"], r["resolved_at"])
                for r in state["pending_approvals"]
            ],
        )
        conn.executemany("INSERT INTO digest_runs (gw, run_at) VALUES (?, ?)",
                         [(r["gw"], r["run_at"]) for r in state["digest_runs"]])
        conn.commit()
    finally:
        conn.close()


# ---------------------------------------------------------------- file side

def read_file_state(path: Path = STATE_PATH) -> dict:
    if not path.exists():
        return _empty_state()
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != STATE_VERSION:
        raise RuntimeError(f"{path} is state version {data.get('version')}, this code reads version {STATE_VERSION}.")
    return _sorted({k: data.get(k, []) for k in ("team_state", "pending_approvals", "digest_runs")})


def write_file_state(state: dict, path: Path = STATE_PATH) -> bool:
    """Write state.json; returns True if its contents actually changed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_sorted(state), indent=2, sort_keys=True) + "\n"
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


# -------------------------------------------------------------------- merge

def _approval_key(r: dict) -> tuple:
    return (r["team_key"], r["gw"], r["kind"], r["created_at"])


def merge_states(a: dict, b: dict) -> dict:
    """Combine two copies of the state that may each have moved on since they
    last matched (e.g. you approved a transfer locally while the backend
    queued a new one):

    - team_state: per team, whichever copy was updated most recently wins
    - approvals: union; for the same item, a resolved copy beats a pending
      one, and between two resolved copies the later decision wins
    - digest_runs: union; per gameweek the earliest run is kept
    """
    teams: dict[str, dict] = {}
    for r in a["team_state"] + b["team_state"]:
        cur = teams.get(r["team_key"])
        if cur is None or (r["updated_at"] or "") > (cur["updated_at"] or ""):
            teams[r["team_key"]] = r

    approvals: dict[tuple, dict] = {}
    for r in a["pending_approvals"] + b["pending_approvals"]:
        k = _approval_key(r)
        cur = approvals.get(k)
        if cur is None:
            approvals[k] = r
        elif cur["status"] == "pending" and r["status"] != "pending":
            approvals[k] = r
        elif cur["status"] != "pending" and r["status"] != "pending" and (r["resolved_at"] or "") > (cur["resolved_at"] or ""):
            approvals[k] = r

    runs: dict[int, dict] = {}
    for r in a["digest_runs"] + b["digest_runs"]:
        cur = runs.get(r["gw"])
        if cur is None or r["run_at"] < cur["run_at"]:
            runs[r["gw"]] = r

    return _sorted({"team_state": list(teams.values()), "pending_approvals": list(approvals.values()),
                    "digest_runs": list(runs.values())})


# ------------------------------------------------------------ entry points

def export_state(path: Path = STATE_PATH) -> bool:
    return write_file_state(read_db_state(), path)


def import_state(path: Path = STATE_PATH) -> dict:
    state = read_file_state(path)
    write_db_state(state)
    return state


def sync_state(path: Path = STATE_PATH) -> bool:
    """Merge the local DB and state.json, then write the merged result to
    both. Returns True if state.json changed."""
    merged = merge_states(read_db_state(), read_file_state(path))
    write_db_state(merged)
    return write_file_state(merged, path)


def merge_file_into_state(other: Path, path: Path = STATE_PATH) -> bool:
    """Fold another copy of state.json into `path`, without touching the DB."""
    return write_file_state(merge_states(read_file_state(path), read_file_state(other)), path)


def summary(state: dict) -> str:
    pending = sum(1 for r in state["pending_approvals"] if r["status"] == "pending")
    teams = ", ".join(r["team_key"] for r in state["team_state"]) or "none"
    return f"teams held: {teams}; {pending} approval(s) pending; digest ran for {len(state['digest_runs'])} gameweek(s)"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "export":
        changed = export_state()
        print(f"{'Wrote' if changed else 'Unchanged:'} {STATE_PATH} -- {summary(read_file_state())}")
    elif cmd == "import":
        print(f"Loaded {STATE_PATH} into the local database -- {summary(import_state())}")
    elif cmd == "merge":
        changed = sync_state()
        print(f"Merged local DB + {STATE_PATH}{'' if changed else ' (file unchanged)'} -- {summary(read_file_state())}")
    elif cmd == "merge-file" and len(sys.argv) > 2:
        changed = merge_file_into_state(Path(sys.argv[2]))
        print(f"Merged {sys.argv[2]} into {STATE_PATH}{'' if changed else ' (unchanged)'} -- {summary(read_file_state())}")
    else:
        print(__doc__)
        sys.exit(1)
