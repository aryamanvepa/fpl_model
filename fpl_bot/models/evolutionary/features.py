"""Feature prep for Model 1's genome scoring.

Reuses Model 2's leakage-free pre-gameweek features (rolling form, team/
opponent scoring rates, price, home/away) and adds per-gameweek,
per-position min-max normalization so a genome's weights are comparable
across features of very different natural scale.
"""

import warnings

warnings.filterwarnings("ignore")

from fpl_bot.models.statistical_predictor import build_features, load_historical_df

NUMERIC_FEATURES = [
    "was_home",
    "price",
    "rolling_points_3",
    "rolling_minutes_3",
    "team_goals_for_rate",
    "team_goals_against_rate",
    "opp_goals_for_rate",
    "opp_goals_against_rate",
    "future_opp_goals_for_rate",
    "future_opp_goals_against_rate",
    "future_fixtures_count",
]


GROUP_KEYS = ["season", "round", "position"]


def build_normalized_features(seasons: list[str]):
    raw = load_historical_df()
    raw = raw[raw["season"].isin(seasons)]
    feats = build_features(raw)
    # Per-(season, round, position) min-max scaling. Done with transform
    # rather than groupby().apply(): pandas 3 no longer passes the grouping
    # columns into apply, which silently dropped `season`/`round`/`position`.
    grp = feats.groupby(GROUP_KEYS)
    for col in NUMERIC_FEATURES:
        lo = grp[col].transform("min")
        hi = grp[col].transform("max")
        span = hi - lo
        feats[f"n_{col}"] = ((feats[col] - lo) / span).where(span != 0, 0.5)
    return feats
