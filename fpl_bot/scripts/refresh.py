"""The two actions behind the dashboard's sidebar refresh buttons, also
runnable from the command line.

    python -m fpl_bot.scripts.refresh            # pull the latest FPL data
    python -m fpl_bot.scripts.refresh --publish  # ...then rebuild + push the website snapshot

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


def publish_snapshot() -> str:
    """Regenerate ./snapshot from the current data and push it, which
    redeploys the GitHub Pages site. Only the snapshot folder is committed,
    so unrelated work-in-progress in the repo is never swept into the push."""
    export = _run([sys.executable, "-m", "fpl_bot.scripts.export_static_site"])
    if export.returncode != 0:
        raise RuntimeError(f"Snapshot export failed:\n{export.stderr[-2000:]}")

    _run(["git", "add", "snapshot"])
    if _run(["git", "diff", "--cached", "--quiet", "--", "snapshot"]).returncode == 0:
        return "Snapshot rebuilt -- nothing changed since the last publish, so nothing was pushed."

    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    commit = _run(["git", "commit", "-m", f"Refresh dashboard snapshot ({stamp})", "--", "snapshot"])
    if commit.returncode != 0:
        raise RuntimeError(f"git commit failed:\n{commit.stderr or commit.stdout}")
    push = _run(["git", "push"])
    if push.returncode != 0:
        raise RuntimeError(f"git push failed:\n{push.stderr}")
    return "Snapshot rebuilt and pushed -- the website updates in about a minute."


if __name__ == "__main__":
    print(refresh_data())
    if "--publish" in sys.argv:
        print(publish_snapshot())
