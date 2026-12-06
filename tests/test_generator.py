"""Tests of the rules the generated panel must follow.

Each data test runs on two panels: the default parameters, and one with every optional term and
selection rule switched on. A test that looks for an event (a pair start, a pushed-out manager)
also checks that the event happened, so it cannot pass on a panel where it never occurs.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest

from employee_productivity.multi import config, generator, params


N_STORES = 1000
SEED = 3

SCENARIOS: dict[str, dict[str, dict[str, float]]] = {
    "default": {},
    "all_terms": {
        "effects": {"sd_store_trend": 0.01},
        "errors": {"manager_noise_fraction": 0.3, "manager_noise_autocorr": 0.1, "sd_log_noise_sd": 0.25},
        "part_time": {"share_weight_exponent": 0.4, "rank_bend": 1.0, "sd_part_time_ability": 0.1},
        "sharing": {
            "sharer_fraction": 0.4,
            "first_store_past_result_strength": 1.0,
            "second_store_past_result_strength": -1.0,
            "pair_end_result_change_strength": -1.0,
        },
    },
}

Case = tuple[params.GeneratorParams, pd.DataFrame]
Months = dict[int, frozenset[str]]


@pytest.fixture(scope="module", params=list(SCENARIOS))
def case(request: pytest.FixtureRequest) -> Case:
    p = params.GeneratorParams.model_validate({"scale": {"n_stores": N_STORES}, **SCENARIOS[request.param]})
    return p, generator.generate(p, seed=SEED)


def _filled(d: pd.DataFrame) -> pd.DataFrame:
    return d.loc[d["manager"] != config.VACANT_MANAGER]


def _months_by_manager(d: pd.DataFrame) -> dict[str, Months]:
    """Return, for every manager, the stores he runs in each month he works."""
    out: dict[str, Months] = {}
    for (mgr, t), stores in _filled(d).groupby(["manager", "period"])["store"]:
        out.setdefault(mgr, {})[int(t)] = frozenset(stores)
    return out


def _sharing_runs(months: Months) -> list[tuple[int, int]]:
    """Return the (first, last) months of each unbroken run of months at two stores."""
    two = sorted(t for t, stores in months.items() if len(stores) == 2)
    runs: list[tuple[int, int]] = []
    for t in two:
        if runs and runs[-1][1] == t - 1:
            runs[-1] = (runs[-1][0], t)
        else:
            runs.append((t, t))
    return runs


def _components(stores: np.ndarray, store: np.ndarray, manager: np.ndarray) -> pd.Series:
    """Label the stores linked by shared managers, with a union-find independent of `graphs`."""
    parent = {s: s for s in stores}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, group in pd.DataFrame({"store": store, "manager": manager}).groupby("manager")["store"]:
        root = find(group.iloc[0])
        for s in group.unique()[1:]:
            parent[find(s)] = root
            root = find(root)
    return pd.Series({s: find(s) for s in stores})


def _same_partition(a: pd.Series, b: pd.Series) -> bool:
    """Check that two labellings of the same index group the items in the same way."""
    pairs = pd.DataFrame({"a": a, "b": b.reindex(a.index)}).drop_duplicates()
    return bool(pairs["a"].is_unique and pairs["b"].is_unique)


def _distance(d: pd.DataFrame) -> dict[str, np.ndarray]:
    return {s: np.array(xy) for s, xy in d.groupby("store")[["store_x_km", "store_y_km"]].first().iterrows()}


# layout


def test_one_row_per_store_and_month(case: Case) -> None:
    p, d = case
    n, t = p.scale.n_stores, p.scale.n_periods
    assert len(d) == n * t
    assert d["store"].nunique() == n
    assert not d.duplicated(["store", "period"]).any()
    # rows are sorted by store, then by month
    assert (d["period"].to_numpy().reshape(n, t) == np.arange(t)).all()
    assert (d["store"].to_numpy().reshape(n, t) == d["store"].to_numpy().reshape(n, t)[:, :1]).all()
    assert config.VACANT_MANAGER not in set(d["store"])


def test_store_and_month_values_are_fixed(case: Case) -> None:
    _, d = case
    fixed = ["store_x_km", "store_y_km", "true_store_fe", "true_store_trend", "true_noise_sd"]
    assert (d.groupby("store")[fixed].nunique() == 1).all().all()
    assert (d.groupby("period")["true_period_fe"].nunique() == 1).all()
    assert (d.loc[d["period"] == 0, "true_period_fe"] == 0.0).all()


def test_manager_values_are_fixed(case: Case) -> None:
    _, d = case
    assert (_filled(d).groupby("manager")[["true_manager_fe", "true_manager_ability"]].nunique() == 1).all().all()


# output formula


def test_y_is_signal_plus_noise(case: Case) -> None:
    _, d = case
    np.testing.assert_allclose(d["y"], d["y_signal"] + d["true_noise"], rtol=0.0, atol=1e-12)


def test_signal_is_sum_of_true_columns(case: Case) -> None:
    _, d = case
    total = (
        d["true_store_fe"]
        + d["true_store_trend"] * d["period"]
        + d["true_period_fe"]
        + d["true_share_weight"] * d["true_manager_fe"]
        + d["true_share_effect"]
        + (1.0 - d["share"]) * d["true_manager_ability"]
        + d["true_bend"]
    )
    np.testing.assert_allclose(d["y_signal"], total, rtol=0.0, atol=1e-12)


def test_share_columns_follow_the_parameters(case: Case) -> None:
    p, d = case
    f = _filled(d)
    s = f["share"].to_numpy()
    z = (f["true_manager_fe"].to_numpy() - p.effects.mean_manager_effect) / p.effects.sd_manager_effect
    np.testing.assert_allclose(f["true_share_weight"], s**p.part_time.share_weight_exponent, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f["true_share_effect"], [p.delta(x) for x in s], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(f["true_bend"], p.bend(s, z), rtol=0.0, atol=1e-12)
    full = f.loc[f["share"] == 1.0]
    assert (full["true_share_weight"] == 1.0).all()
    assert (full["true_share_effect"] == 0.0).all()
    assert (full["true_bend"] == 0.0).all()


def test_vacant_rows(case: Case) -> None:
    p, d = case
    v = d.loc[d["manager"] == config.VACANT_MANAGER]
    assert len(v) > 0
    assert (v["share"] == 1.0).all()
    np.testing.assert_allclose(v["true_manager_fe"], p.effects.mean_manager_effect - p.part_time.vacancy_gap)
    assert (v["true_share_weight"] == 1.0).all()
    assert (v[["true_share_effect", "true_manager_ability", "true_bend"]] == 0.0).all().all()
    assert (v["fulltime_connected_set"] == -1).all()


def test_noise_has_the_set_sd_and_autocorrelation(case: Case) -> None:
    p, d = case
    e = (d["true_noise"] / d["true_noise_sd"]).to_numpy().reshape(p.scale.n_stores, p.scale.n_periods)
    manager = d["manager"].to_numpy().reshape(p.scale.n_stores, p.scale.n_periods)
    # a store that keeps its manager mixes the store's memory and the manager part's memory
    same = (manager[:, 1:] == manager[:, :-1]) & (manager[:, 1:] != config.VACANT_MANAGER)
    lag1 = np.corrcoef(e[:, 1:][same], e[:, :-1][same])[0, 1]
    f = p.errors.manager_noise_fraction
    expected = (1.0 - f) * p.errors.store_noise_autocorr + f * p.errors.manager_noise_autocorr
    assert abs(e.std() - 1.0) < 0.03
    assert abs(lag1 - expected) < 0.03


def test_noise_sd_spreads_across_stores_as_set(case: Case) -> None:
    p, d = case
    sd = d.groupby("store")["true_noise_sd"].first().to_numpy()
    assert np.isclose(np.median(sd), p.errors.sd_noise)
    assert abs(np.log(sd).std() - p.errors.sd_log_noise_sd) < 0.03


def test_noise_of_a_managers_two_stores_shares_the_set_fraction(case: Case) -> None:
    p, d = case
    f = _filled(d).assign(e=d["true_noise"] / d["true_noise_sd"])
    g = f.groupby(["manager", "period"])["e"]
    two = f.loc[g.transform("size") == 2].sort_values(["manager", "period", "store"])
    pairs = two["e"].to_numpy().reshape(-1, 2)
    assert len(pairs) > 100
    corr = np.corrcoef(pairs[:, 0], pairs[:, 1])[0, 1]
    assert abs(corr - p.errors.manager_noise_fraction) < 0.05


# managers and shares


def test_manager_has_at_most_two_stores_and_shares_sum_to_one(case: Case) -> None:
    _, d = case
    g = _filled(d).groupby(["manager", "period"])["share"]
    assert (g.size() <= 2).all()
    np.testing.assert_allclose(g.sum(), 1.0, rtol=0.0, atol=1e-12)


def test_part_time_shares_are_allowed_splits(case: Case) -> None:
    p, d = case
    allowed = {tuple(sorted((s, 1.0 - s))) for s in p.sharing.time_splits}
    g = _filled(d).groupby(["manager", "period"])["share"]
    pairs = g.agg(lambda s: tuple(sorted(s)))[g.size() == 2]
    assert len(pairs) > 0
    assert set(pairs) <= allowed


def test_manager_works_one_unbroken_spell(case: Case) -> None:
    """A manager who leaves the chain never comes back."""
    _, d = case
    span = _filled(d).groupby("manager")["period"].agg(["min", "max", "nunique"])
    assert (span["max"] - span["min"] + 1 == span["nunique"]).all()


def test_no_sharing_before_start_period(case: Case) -> None:
    p, d = case
    assert (d.loc[d["share"] < 1.0, "period"] >= p.sharing.start_period).all()


def test_number_of_pairs_stays_below_target(case: Case) -> None:
    p, d = case
    f = p.sharing.sharer_fraction
    target = round(f * p.scale.n_stores / (1.0 + f))
    pairs = (_filled(d).groupby(["period", "manager"]).size() == 2).groupby("period").sum()
    assert pairs.max() <= target
    assert pairs.iloc[-1] > 0.8 * target


@pytest.mark.parametrize("seed", range(30))
def test_some_store_is_in_no_pair_before_the_last_period(seed: int) -> None:
    n_stores = 20
    p = params.GeneratorParams.model_validate(
        {
            "scale": {"n_stores": n_stores, "n_periods": 60},
            "sharing": {"sharer_fraction": 1.0, "second_store_max_km": 200.0, "min_full_time_periods": 0},
        }
    )
    d = generator.generate(p, seed=seed)
    stores_in_pairs = (d["share"] < 1.0).groupby(d["period"]).sum()
    assert stores_in_pairs.max() > 0
    assert (stores_in_pairs.iloc[:-1] < n_stores).all()


def test_sharer_stores_are_near(case: Case) -> None:
    p, d = case
    xy = _distance(d)
    gaps = [
        float(np.linalg.norm(xy[a] - xy[b]))
        for months in _months_by_manager(d).values()
        for stores in months.values()
        if len(stores) == 2
        for a, b in [tuple(stores)]
    ]
    assert len(gaps) > 0
    assert max(gaps) <= p.sharing.second_store_max_km + 1e-9


def test_sharer_was_full_time_long_enough(case: Case) -> None:
    p, d = case
    f = _filled(d)
    first = f.loc[f["share"] < 1.0].groupby("manager")["period"].min()
    full = f.loc[f["share"] == 1.0, ["manager", "period"]].merge(first.rename("first"), on="manager")
    before = (full["period"] < full["first"]).groupby(full["manager"]).sum().reindex(first.index, fill_value=0)
    assert len(first) > 0
    assert (before >= p.sharing.min_full_time_periods).all()


def test_sharer_keeps_first_store(case: Case) -> None:
    """The store a manager ran before sharing stays his through the pair and after it ends."""
    _, d = case
    n_ended = 0
    for months in _months_by_manager(d).values():
        for first, last in _sharing_runs(months):
            before = months.get(first - 1)
            assert before is not None
            assert len(before) == 1
            (first_store,) = before
            assert all(first_store in months[t] for t in range(first, last + 1))
            after = months.get(last + 1)
            if after is not None:
                assert after == {first_store}
                n_ended += 1
    assert n_ended > 0


def test_dropped_second_store_stands_vacant(case: Case) -> None:
    """A second store left at an end or a switch is vacant in the month it is left."""
    _, d = case
    vacant = set(map(tuple, d.loc[d["manager"] == config.VACANT_MANAGER, ["store", "period"]].to_numpy()))
    n_dropped = 0
    for months in _months_by_manager(d).values():
        for first, last in _sharing_runs(months):
            (first_store,) = months[first - 1]
            for t in range(first, last + 1):
                nxt = months.get(t + 1)
                if nxt is None:
                    continue  # the manager left the chain
                for s in months[t] - {first_store} - nxt:
                    assert (s, t + 1) in vacant
                    n_dropped += 1
    assert n_dropped > 0


def test_pushed_out_manager_moves_near_or_leaves(case: Case) -> None:
    """The manager of a new second store moves to a nearby vacant store, or leaves (C20)."""
    p, d = case
    holder = dict(zip(zip(d["store"], d["period"], strict=True), d["manager"], strict=True))
    xy = _distance(d)
    by_mgr = _months_by_manager(d)
    n_moved = 0
    for months in by_mgr.values():
        for t, stores in months.items():
            if len(stores) < 2:
                continue
            for b in stores - months.get(t - 1, frozenset()):
                x = holder[(b, t - 1)]
                if x == config.VACANT_MANAGER:
                    continue
                assert by_mgr[x][t - 1] == {b}
                now = by_mgr[x].get(t)
                if now is None:
                    continue  # no vacant store nearby: he left
                assert len(now) == 1
                (k,) = now
                assert holder[(k, t - 1)] == config.VACANT_MANAGER
                assert np.linalg.norm(xy[k] - xy[b]) <= p.mobility.move_scale_km + 1e-9
                n_moved += 1
    assert n_moved > 0


# connected sets


def test_connected_sets(case: Case) -> None:
    _, d = case
    f = _filled(d)
    stores = d["store"].unique()
    label = d.groupby("store")["connected_set"].agg(["first", "nunique"])
    assert (label["nunique"] == 1).all()
    assert _same_partition(label["first"], _components(stores, f["store"].to_numpy(), f["manager"].to_numpy()))
    size = label["first"].value_counts()
    assert size.loc[0] == size.max()


def test_fulltime_connected_sets(case: Case) -> None:
    _, d = case
    ft_row = (d["manager"] != config.VACANT_MANAGER) & (d["share"] == 1.0)
    assert (d.loc[~ft_row, "fulltime_connected_set"] == -1).all()
    ft = d.loc[ft_row]
    assert (ft["fulltime_connected_set"] >= 0).all()
    label = ft.groupby("store")["fulltime_connected_set"].agg(["first", "nunique"])
    assert (label["nunique"] == 1).all()
    stores = ft["store"].unique()
    assert _same_partition(label["first"], _components(stores, ft["store"].to_numpy(), ft["manager"].to_numpy()))


# determinism


def test_same_seed_gives_same_panel() -> None:
    p = params.GeneratorParams.model_validate({"scale": {"n_stores": 300}})
    pd.testing.assert_frame_equal(generator.generate(p, seed=1), generator.generate(p, seed=1))
    assert not generator.generate(p, seed=1).equals(generator.generate(p, seed=2))


# parameters


@pytest.mark.parametrize("share", [0.25, 0.5, 0.75])
def test_bend_has_mean_zero_and_no_slope_in_z(share: float) -> None:
    p = params.GeneratorParams.model_validate({"part_time": {"rank_bend": 1.0}})
    z = np.random.default_rng(0).standard_normal(1_000_000)
    term = p.bend(np.full(z.size, share), z) / (share * (1.0 - share) * p.effects.sd_manager_effect)
    assert abs(term.mean()) < 3e-3
    assert abs(np.corrcoef(term, z)[0, 1]) < 3e-3


def test_bend_is_zero_at_full_time_and_when_off() -> None:
    z = np.linspace(-3.0, 3.0, 13)
    on = params.GeneratorParams.model_validate({"part_time": {"rank_bend": 1.0}})
    assert (on.bend(np.ones(z.size), z) == 0.0).all()
    assert (params.GeneratorParams().bend(np.full(z.size, 0.5), z) == 0.0).all()


def test_share_levels_and_delta() -> None:
    p = params.GeneratorParams()
    assert p.share_levels() == [0.25, 0.5, 0.75, 1.0]
    assert p.delta(1.0) == 0.0
    for s in (0.25, 0.5, 0.75):
        expected = p.part_time.vacancy_departure[s] + (1.0 - s**p.part_time.share_weight_exponent) * (
            p.effects.mean_manager_effect - p.part_time.vacancy_gap
        )
        assert math.isclose(p.delta(s), expected)


def test_reference_is_the_vacancy_model() -> None:
    # with vacancy_departure 0 the change of a manager as good as a vacancy is 0 at every share
    p = params.GeneratorParams()
    for s in (0.25, 0.5, 0.75):
        change = p.delta(s) - (1.0 - p.theta(s)) * p.vacancy_level()
        assert math.isclose(change, 0.0, abs_tol=1e-12)


def test_params_json_round_trip() -> None:
    p = params.GeneratorParams.model_validate(SCENARIOS["all_terms"])
    assert params.GeneratorParams.from_json(p.to_json()) == p
    assert json.loads(p.to_json())["sharing"]["sharer_fraction"] == 0.4


@pytest.mark.parametrize(
    "bad",
    [
        {"sharing": {"time_splits": {0.25: 1.0}}},  # the key is the larger share, so at least 0.5
        {"sharing": {"time_splits": {0.5: 0.0}}},  # probability weight must be positive
        {"sharing": {"time_splits": {0.6: 1.0}}},  # split share without vacancy_departure
        {"sharing": {"p_end": 0.6, "p_switch": 0.6}},  # one draw, so the two must not exceed one
        {"sharing": {"start_period": 36}},  # sharing would start after the panel
        {"part_time": {"vacancy_departure": {1.0: 0.0}}},  # full time is not entered
        {"sharing": {"no_such_field": 1.0}},  # a misspelt name fails instead of being ignored
    ],
)
def test_params_reject_bad_input(bad: dict[str, dict[str, object]]) -> None:
    with pytest.raises(ValueError):  # noqa: PT011
        params.GeneratorParams.model_validate(bad)
