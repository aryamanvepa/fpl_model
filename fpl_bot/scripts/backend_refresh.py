"""The backend data refresh: rebuild everything from a blank checkout and
regenerate the website. This is what the GitHub Actions workflow
(.github/workflows/refresh-data.yml) runs on a schedule, so the public
snapshot stays current without any machine of yours being switched on.

    python -m fpl_bot.scripts.backend_refresh              # what CI runs
    python -m fpl_bot.scripts.backend_refresh --digest     # also run the deadline-aware digest
    python -m fpl_bot.scripts.backend_refresh --retrain    # force-retrain Models 1 and 2

Steps, each safe to repeat:
  1. load the bot's decisions (team squads, approval queue, your saved
     squad) from fpl_bot/state/state.json into the database
  2. pull live players / fixtures / gameweeks from the FPL API
  3. pull historical gameweek data if it isn't loaded yet
  4. train Model 2 and Model 1 if their trained files are missing (or --retrain)
  5. optionally run the weekly digest (only acts inside the pre-deadline
     window, once per gameweek -- same rules as scheduled_run)
  6. rebuild ./snapshot
  7. write the (possibly updated) decisions back to state.json

Committing snapshot/ and state.json is left to the caller (the workflow),
so this can also be run locally as a dry run without touching git.
"""

import argparse
import io
import sys
import time
import warnings

warnings.filterwarnings("ignore")


def _step(title: str):
    print(f"\n=== {title}", flush=True)
    return time.monotonic()


def _done(t0: float, msg: str = "") -> None:
    print(f"    {msg + ' ' if msg else ''}({time.monotonic() - t0:.0f}s)", flush=True)


def _historical_rows() -> int:
    from fpl_bot import db

    conn = db.get_connection()
    try:
        return conn.execute("SELECT COUNT(*) FROM historical_gw").fetchone()[0]
    finally:
        conn.close()


def run(digest: bool = False, retrain: bool = False, qualitative_backend: str | None = None) -> dict:
    from fpl_bot import db, state_store
    from fpl_bot.qualitative.llm_backends import resolve_backend

    report: dict = {}
    db.init_db()

    t = _step("1/7 Loading saved decisions from state.json")
    state = state_store.import_state()
    _done(t, state_store.summary(state))

    t = _step("2/7 Pulling live data from the FPL API")
    from fpl_bot.scripts.refresh import refresh_data

    report["data"] = refresh_data()
    _done(t, report["data"])

    t = _step("3/7 Historical training data")
    if retrain or _historical_rows() == 0:
        from fpl_bot.ingest import ingest_historical

        ingest_historical.run()
        _done(t)
    else:
        _done(t, f"already loaded ({_historical_rows():,} rows)")

    t = _step("4/7 Trained models")
    from fpl_bot.models import statistical_predictor
    from fpl_bot.scripts import train_model1

    if retrain or not statistical_predictor.MODEL_PATH.exists():
        res = statistical_predictor.train_and_backtest()
        print(f"    Model 2 trained: MAE {res['model_mae']:.3f} vs naive {res['naive_mae']:.3f}")
    else:
        print("    Model 2: using cached trained model")
    if retrain or not train_model1.MODEL_PATH.exists():
        print("    Model 1: evolving (takes a few minutes)...", flush=True)
        train_model1.run()
    else:
        print("    Model 1: using cached evolved genome")
    _done(t)

    backend = resolve_backend(qualitative_backend)
    print(f"\n    Model 4 LLM backend: {backend or 'none available (falls back to Model 3 scores)'}")

    t = _step("5/7 Weekly digest")
    if digest:
        from fpl_bot.scripts.scheduled_run import run as scheduled_run

        report["digest"] = scheduled_run(refresh=False, qualitative_backend=backend)
    else:
        report["digest"] = "not requested (pass --digest, or set the FPL_RUN_DIGEST repo variable in CI)"
    _done(t, report["digest"])

    t = _step("6/7 Rebuilding the website snapshot")
    from fpl_bot.scripts import export_static_site

    export_static_site.run(qualitative_backend=backend or "none")
    _done(t)

    t = _step("7/7 Saving decisions to state.json")
    report["state_changed"] = state_store.export_state()
    _done(t, ("updated -- " if report["state_changed"] else "unchanged -- ") + state_store.summary(state_store.read_file_state()))

    return report


def main() -> None:
    if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--digest", action="store_true", help="also run the deadline-aware weekly digest")
    parser.add_argument("--retrain", action="store_true", help="re-download historical data and retrain Models 1 and 2")
    parser.add_argument("--backend", choices=["auto", "anthropic", "ollama", "none"], default=None,
                        help="Model 4's LLM backend (default: FPL_LLM_BACKEND env var, else auto)")
    args = parser.parse_args()
    report = run(digest=args.digest, retrain=args.retrain, qualitative_backend=args.backend)
    print("\nBackend refresh complete.")
    print(f"  {report['data']}")
    print(f"  Digest: {report['digest']}")


if __name__ == "__main__":
    main()
