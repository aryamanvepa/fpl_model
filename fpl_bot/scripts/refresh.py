"""The two actions behind the dashboard's sidebar refresh buttons, also
runnable from the command line.

    python -m fpl_bot.scripts.refresh         # pull the latest FPL data into the local DB
    python -m fpl_bot.scripts.refresh --sync  # ...then sync decisions with the GitHub backend

The public website itself is rebuilt by the backend (GitHub Actions, see
fpl_bot/scripts/backend_refresh.py), not from this machine.

Refreshing data is all the models need: none of them cache scores on disk,
so every model rescores from the fresh tables on its next run. Models 1 and
2 keep their trained weights -- retraining is a separate, much slower step
(train_model1 / statistical_predictor) and isn't needed week to week.
"""

import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def refresh_data() -> str:
    """Re-pull players, fixtures (incl. results) and gameweeks from the FPL API."""
    from fpl_bot import db
    from fpl_bot.ingest import ingest_bootstrap

    ingest_bootstrap.run()
    conn = db.get_connection()
    try:
        gw = conn.execute("SELECT id, deadline_time FROM gameweeks WHERE is_next = 1").fetchone()
        played = conn.execute("SELECT COUNT(*) FROM fixtures WHERE finished = 1").fetchone()[0]
    finally:
        conn.close()
    next_gw = f"GW{gw[0]} (deadline {gw[1]})" if gw else "none"
    return f"Data refreshed: {played} matches played so far, next gameweek {next_gw}."


def _run(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8")


def _git(*args: str) -> str:
    res = _run(["git", *args])
    if res.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed:\n{(res.stderr or res.stdout)[-2000:]}")
    return res.stdout


def sync_with_backend() -> str:
    """Two-way sync of the bot's decisions with the GitHub backend.

    Pulls the latest state.json (which carries anything the backend queued),
    merges it with this machine's database (your approvals, your saved squad),
    and pushes the merged file back. Pushing state.json triggers the
    refresh-data workflow, which rebuilds and redeploys the website -- so the
    site is never rebuilt from this machine, and its commits never collide
    with the backend's.

    Only fpl_bot/state/state.json is committed; other work in progress in
    the repo is never swept into the push."""
    from fpl_bot import state_store

    rel = state_store.STATE_PATH.relative_to(REPO_ROOT).as_posix()
    if _run(["git", "diff", "--quiet", "--", rel]).returncode != 0:
        _git("checkout", "--", rel)  # only ever written by this function; the DB holds the real local state
    _git("pull", "--rebase", "--autostash")

    changed = state_store.sync_state()  # local DB + freshly pulled file -> both
    summary = state_store.summary(state_store.read_file_state())
    if not changed:
        return f"Already in sync with the backend ({summary})."

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    _git("add", "--", rel)
    _git("commit", "-m", f"Sync bot state from dashboard ({stamp})", "--", rel)
    try:
        _git("push")
    except RuntimeError:
        # the backend committed in the meantime: replay our one commit on top and retry once
        _git("pull", "--rebase", "--autostash")
        _git("push")
    return f"Synced and pushed ({summary}). The backend is rebuilding the website -- live in a few minutes."


if __name__ == "__main__":
    print(refresh_data())
    if "--sync" in sys.argv or "--publish" in sys.argv:
        print(sync_with_backend())
