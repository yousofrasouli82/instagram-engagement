"""Generate correlated, fictitious activity counts with an explicit score formula."""

import numpy as np
import pandas as pd

COLUMNS = [
    "daily_active_minutes_instagram",
    "sessions_per_day",
    "posts_created_per_week",
    "reels_watched_per_day",
    "stories_viewed_per_day",
    "likes_given_per_day",
    "comments_written_per_day",
    "dms_sent_per_week",
    "ads_clicked_per_day",
    "age",
    "sleep_hours_per_night",
    "exercise_hours_per_week",
    "user_engagement_score",
]


def generate(n=6000, seed=42):
    rng = np.random.default_rng(seed)
    rate = rng.gamma(2, 1, n)
    counts = [rng.poisson(rate * k) for k in (35, 4, 2, 15, 6, 10, 2, 14, 1)]
    minutes, _, posts, reels, _, likes, *_ = counts
    score = (
        np.log1p(likes)
        + np.sqrt(posts)
        + 0.02 * reels
        + 0.005 * minutes
        + rng.normal(0, 0.6, n)
    )
    return pd.DataFrame(
        dict(
            zip(
                COLUMNS,
                [
                    *counts,
                    rng.integers(18, 80, n),
                    rng.uniform(4, 10, n),
                    rng.uniform(0, 12, n),
                    score,
                ],
                strict=True,
            )
        )
    )
