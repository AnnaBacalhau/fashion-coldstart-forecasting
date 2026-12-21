"""Step 3 - Time-based split by season, with leakage checks.

Why by season and not at random: in real life, we forecast a new collection
using only collections that were already sold. A random split would let the
model learn from products launched AFTER the one it predicts: that is data
leakage (fuite de données), and it makes results look better than they are.

Three parts, in time order:
    train       - older seasons, used to fit the models
    calibration - the last season before test, used to size the prediction
                  intervals (conformal prediction, step 7)
    test        - the most recent season(s), never seen during development
"""

from dataclasses import dataclass

import pandas as pd

from fashion_coldstart.config import HORIZON_WEEKS
from fashion_coldstart.schema import season_key


@dataclass(frozen=True)
class SeasonSplit:
    """Seasons of each part, plus date cut-offs that make the split strictly time-ordered.

    Real collections overlap: a few products of an older season launch very late,
    a few of a newer season very early. With cut-offs, each part keeps only:
        train: launched before calib_cutoff
        calib: launched in [calib_cutoff, test_cutoff)
        test:  launched on or after test_cutoff
    Products outside these windows are EXCLUDED (counted by `excluded`).
    A cut-off of None disables the date rule for that boundary.
    """

    train_seasons: list[str]
    calib_seasons: list[str]
    test_seasons: list[str]
    calib_cutoff: pd.Timestamp | None = None
    test_cutoff: pd.Timestamp | None = None

    def _masks(self, products: pd.DataFrame) -> dict[str, pd.Series]:
        d = products["release_date"]
        far_past, far_future = pd.Timestamp.min, pd.Timestamp.max
        c1 = self.calib_cutoff if self.calib_cutoff is not None else far_future
        c2 = self.test_cutoff if self.test_cutoff is not None else far_future
        c1_lo = self.calib_cutoff if self.calib_cutoff is not None else far_past
        c2_lo = self.test_cutoff if self.test_cutoff is not None else far_past
        return {
            "train": products["season"].isin(self.train_seasons) & (d < c1),
            "calib": products["season"].isin(self.calib_seasons) & (d >= c1_lo) & (d < c2),
            "test": products["season"].isin(self.test_seasons) & (d >= c2_lo),
        }

    def ids(self, products: pd.DataFrame) -> dict[str, pd.Index]:
        """Product ids of each part."""
        return {
            k: pd.Index(products.loc[m, "product_id"]) for k, m in self._masks(products).items()
        }

    def excluded(self, products: pd.DataFrame) -> dict[str, int]:
        """Number of products of each part's seasons removed by the date cut-offs."""
        masks = self._masks(products)
        seasons = {
            "train": self.train_seasons,
            "calib": self.calib_seasons,
            "test": self.test_seasons,
        }
        return {k: int((products["season"].isin(v) & ~masks[k]).sum()) for k, v in seasons.items()}


def _week_floor(d: pd.Timestamp) -> pd.Timestamp:
    return (d - pd.Timedelta(days=d.weekday())).normalize()  # Monday of the week


def make_season_split(
    products: pd.DataFrame, n_test: int = 1, n_calib: int = 1, cutoff_quantile: float | None = 0.05
) -> SeasonSplit:
    """Sort seasons chronologically: last `n_test` = test, previous `n_calib` = calibration.

    cutoff_quantile: each boundary date = this quantile of the launch dates of the
    later part (default 5 %: the date by which 5 % of its products had launched).
    None = split by season label only.
    """
    seasons = sorted(products["season"].unique(), key=season_key)
    if len(seasons) < n_test + n_calib + 1:
        raise ValueError(f"Need at least {n_test + n_calib + 1} seasons, got {seasons}")
    train_s, calib_s, test_s = (
        seasons[: -(n_test + n_calib)],
        seasons[-(n_test + n_calib) : -n_test],
        seasons[-n_test:],
    )
    cutoffs = [None, None]
    if cutoff_quantile is not None:
        for i, part in enumerate((calib_s, test_s)):
            dates = products.loc[products["season"].isin(part), "release_date"]
            cutoffs[i] = _week_floor(dates.quantile(cutoff_quantile))
    return SeasonSplit(train_s, calib_s, test_s, *cutoffs)


def leakage_report(products: pd.DataFrame, split: SeasonSplit) -> list[str]:
    """Return a list of leakage warnings (empty list = no leakage found).

    Checks:
    1. no product appears in two parts;
    2. every earlier part launches before the next part (by release date);
    3. the sales window of earlier products (launch + 12 weeks) ends before
       the next part launches - otherwise a model could see the same weeks
       of demand (e.g. a heat wave, a crisis) that it then predicts.
    """
    warnings = []
    ids = split.ids(products)
    for a, b in (("train", "calib"), ("calib", "test"), ("train", "test")):
        both = ids[a].intersection(ids[b])
        if len(both):
            warnings.append(f"{len(both)} products are in both {a} and {b}")

    dates = products.set_index("product_id")["release_date"]
    for earlier, later in (("train", "calib"), ("calib", "test")):
        if not len(ids[earlier]) or not len(ids[later]):
            continue
        last_launch = dates[ids[earlier]].max()
        first_launch = dates[ids[later]].min()
        if last_launch >= first_launch:
            warnings.append(
                f"{earlier} has a product launched {last_launch.date()} on or after the first "
                f"{later} launch {first_launch.date()}"
            )
        window_end = last_launch + pd.Timedelta(weeks=HORIZON_WEEKS)
        if window_end > first_launch:
            n_overlap = int(
                (dates[ids[earlier]] + pd.Timedelta(weeks=HORIZON_WEEKS) > first_launch).sum()
            )
            warnings.append(
                f"OVERLAP (soft leakage): {n_overlap} {earlier} products are still selling when "
                f"{later} starts ({window_end.date()} > {first_launch.date()}). Their late weeks "
                "share calendar time with the first weeks of the next part."
            )
    return warnings
