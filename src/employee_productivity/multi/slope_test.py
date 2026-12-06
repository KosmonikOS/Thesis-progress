"""Split-sample sign-flip test of the proportional weight assumption `theta_s = s`.

Section 3.2.2 and Appendix A.2. The test of `theta_s = theta0` for one share `s < 1`:

1. Design-only steps (A.2, steps 1-5): blocks of stores linked by a manager in one period, a
   training/testing split of whole blocks, testing groups of whole blocks, one testing group per
   manager, and a gap of `gap` periods between a manager's training and testing store-periods.
   They use only who works where, when and at what share, never the log output.
2. Training: model (3.1) on the full-time and vacant training store-periods gives
   `alpha_hat_train`.
3. Testing: in each group `g` the weights `w_g` (3.10) are the part of `alpha_hat_train`, placed
   in the store-periods at the share `s`, that the columns of `X_g` (A.2, columns 1-6) cannot
   explain; the score is `S_g = w_g' y_g`.
4. The p-value (3.12) is the fraction of sign vectors whose statistic is at least the observed
   one. A value `theta0` is tested only if at least `min_groups` groups have `w_g != 0` (A.6);
   the tested values with `p > level` form the confidence set `C_s`.

The entry point is `run`. Only the columns `store`, `manager`, `period`, `share` and the outcome
of the panel are read.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math

import networkx as nx
import numpy as np
import pandas as pd
import pydantic
import scipy.linalg
from scipy import sparse

from employee_productivity.multi import config, graphs


logger = logging.getLogger(__name__)

__all__ = [
    "Design",
    "SlopeTestParams",
    "SlopeTestResult",
    "Split",
    "TrainingFit",
    "fit_training",
    "group_scores",
    "make_design",
    "make_split",
    "run",
    "sign_flip_p_value",
]

_RANK_TOL = 1e-9  # relative tolerance of the numerical rank (training fit and X_g)
_WEIGHT_TOL = 1e-8  # w_g counts as zero below this fraction of the length of alpha_hat_g


class SlopeTestParams(pydantic.BaseModel):
    """Settings of the test, all fixed before the log output is used.

    Attributes:
        shares:
            Shares `s < 1` to test; `None` = every share below one in the data.
        theta_step:
            Step of the grid of tested values `theta0` = step, 2 * step, ..., 1.
        level:
            Level `lambda` of the test.
        n_groups:
            Number of testing groups `n_G`; a power of two (recursive bisection).
        gap:
            Gap `m` in periods: training store-periods of a manager within `gap` periods of the
            manager's retained testing store-periods are deleted (A.2, step 5). 0 = none.
        balance:
            Allowed range of the fraction of the store-periods with a manager that goes to the
            testing part.
        seed:
            Seed of the split search and of the partition into groups.
        n_restarts:
            Restarts of the split search; the best split is kept.
        sweeps:
            Proposals per block in each restart of the split search.
        vacancy_per_full_set:
            True = the training fit has one vacancy per connected set of the whole data (Section
            3.1.2), so vacant spells link training stores that no training manager links. False =
            one vacancy per set built from the training store-periods with a manager, as Appendix
            A.2 states now. Both are design-only and keep the level; True gives fewer, larger
            training sets and so more groups with `w_g != 0`.
    """

    model_config = pydantic.ConfigDict(extra="forbid")

    shares: list[float] | None = None
    theta_step: float = pydantic.Field(0.05, gt=0.0, le=1.0)
    level: float = pydantic.Field(0.05, gt=0.0, lt=1.0)
    n_groups: int = pydantic.Field(8, ge=2, le=16)
    gap: int = pydantic.Field(0, ge=0)
    balance: tuple[float, float] = (0.45, 0.55)
    seed: int = 0
    n_restarts: int = pydantic.Field(3, ge=1)
    sweeps: int = pydantic.Field(60, ge=1)
    vacancy_per_full_set: bool = True

    @pydantic.model_validator(mode="after")
    def _valid(self) -> SlopeTestParams:
        """Check the number of groups, the shares and the balance range.

        Returns:
            The validated model.

        Raises:
            ValueError: If `n_groups` is not a power of two, a share is not in (0, 1) or the
                balance range is empty.
        """
        if self.n_groups & (self.n_groups - 1):
            raise ValueError("n_groups must be a power of two")
        if self.shares is not None and any(not 0.0 < s < 1.0 for s in self.shares):
            raise ValueError("shares must be strictly between 0 and 1")
        if not 0.0 < self.balance[0] < self.balance[1] < 1.0:
            raise ValueError("balance must be a range inside (0, 1)")
        return self

    def theta_grid(self) -> np.ndarray:
        """Return the tested values `theta0`: positive multiples of `theta_step` up to 1.

        Returns:
            The grid, ascending.
        """
        n = math.floor(1.0 / self.theta_step + config.TOL)
        return np.round(self.theta_step * np.arange(1, n + 1), 9)

    def min_groups(self) -> int:
        """Return the fewest groups with `w_g != 0` at which the test can reject, from (A.6).

        Returns:
            The smallest `n_w` with `2 ** (1 - n_w) <= level`.
        """
        return max(1, math.ceil(1.0 - math.log2(self.level) - config.TOL))


@dataclasses.dataclass(frozen=True)
class Design:
    """Identifiers of the panel as integer codes, one entry per store-period.

    The entries are sorted by store and period.

    Attributes:
        store:
            Store code.
        period:
            Period code (0 = first period).
        manager:
            Manager code, -1 for the vacancy.
        share:
            Share of the manager's time, 1 at full time and in vacant store-periods.
        connected_set:
            Connected set of model (3.4) of the store, from all store-periods with a manager.
        y:
            Log output.
        store_ids:
            Original store id of each store code.
        manager_ids:
            Original manager id of each manager code.
    """

    store: np.ndarray
    period: np.ndarray
    manager: np.ndarray
    share: np.ndarray
    connected_set: np.ndarray
    y: np.ndarray
    store_ids: np.ndarray
    manager_ids: np.ndarray

    @property
    def n_stores(self) -> int:
        """Number of stores."""
        return int(self.store_ids.size)

    @property
    def n_managers(self) -> int:
        """Number of managers other than the vacancy."""
        return int(self.manager_ids.size)

    @property
    def n_periods(self) -> int:
        """Number of periods."""
        return int(self.period.max()) + 1


@dataclasses.dataclass(frozen=True)
class Split:
    """Result of the design-only steps 1-5 of Appendix A.2.

    Attributes:
        block:
            Block of every store; blocks are numbered by their smallest store code.
        test_store:
            True for a store of the testing part.
        group:
            Testing group of every store, -1 for a training store.
        keep:
            Per store-period, False if deleted by the one-group rule (step 4) or the gap (step 5).
        test_fraction:
            Fraction of the store-periods with a manager that lies in the testing part.
    """

    block: np.ndarray
    test_store: np.ndarray
    group: np.ndarray
    keep: np.ndarray
    test_fraction: float


@dataclasses.dataclass(frozen=True)
class TrainingFit:
    """Model (3.1) estimated on the full-time and vacant training store-periods.

    Attributes:
        alpha:
            `alpha_hat_train` per manager code, NaN for a manager not seen in training.
        training_set:
            Training set per manager code, -1 for a manager not seen in training.
        rank:
            Numerical rank of the training design matrix.
        expected_rank:
            Its number of columns minus the number of training sets minus one (A.2).
        n_rows:
            Number of store-periods in the fit.
    """

    alpha: np.ndarray
    training_set: np.ndarray
    rank: int
    expected_rank: int
    n_rows: int

    @property
    def rank_ok(self) -> bool:
        """True if the estimates are determined up to one constant per training set."""
        return self.rank == self.expected_rank


@dataclasses.dataclass(frozen=True)
class SlopeTestResult:
    """Result of the test for every share and every tested value.

    Attributes:
        params:
            Settings of the test.
        split:
            The design-only split.
        fit:
            The training fit.
        grid:
            One row per share and value `theta0`: `share`, `theta0`, `n_weighted` (groups with
            `w_g != 0`), `p_value` (NaN if not tested), `tested`, `in_set`.
        summary:
            One row per share: usable managers, groups with a usable manager, whether `s` itself
            was tested, its p-value, whether the assumption is rejected, and the smallest and
            largest value of `C_s`.
        groups:
            One row per share and group at `theta0 = s`: usable managers, the most usable
            managers in one training set, whether `w_g != 0`, and the score `S_g`.
    """

    params: SlopeTestParams
    split: Split
    fit: TrainingFit
    grid: pd.DataFrame
    summary: pd.DataFrame
    groups: pd.DataFrame

    def confidence_set(self, share: float) -> np.ndarray:
        """Return the confidence set `C_s` of one share.

        Args:
            share: The share `s`.

        Returns:
            The tested values `theta0` with `p > level`, ascending; empty if none.
        """
        rows = self.grid[np.isclose(self.grid["share"], share) & self.grid["in_set"]]
        return rows["theta0"].to_numpy()


def make_design(panel: pd.DataFrame, outcome: str = "y") -> Design:
    """Convert the identifier columns of a panel to integer codes.

    Args:
        panel:
            Store-period panel with the columns `store`, `manager` (`config.VACANT_MANAGER` for a
            vacancy), `period`, `share` and the outcome column.
        outcome:
            Name of the log output column.

    Returns:
        The design, sorted by store and period.

    Raises:
        ValueError: If a store has two rows in one period, or the shares of a manager in a period
            do not sum to one.
    """
    df = panel[["store", "manager", "period", "share", outcome]].sort_values(["store", "period"])
    if df.duplicated(["store", "period"]).any():
        raise ValueError("a store has more than one row in a period")
    vacant = (df["manager"] == config.VACANT_MANAGER).to_numpy()
    store, store_ids = pd.factorize(df["store"], sort=True)
    manager_codes, manager_ids = pd.factorize(df["manager"][~vacant], sort=True)
    manager = np.full(len(df), -1, dtype=np.int64)
    manager[~vacant] = manager_codes
    period = df["period"].rank(method="dense").astype(np.int64).to_numpy() - 1
    share = np.where(vacant, 1.0, np.round(df["share"].to_numpy(dtype=float), 9))
    totals = pd.Series(share[~vacant]).groupby([manager[~vacant], period[~vacant]]).sum()
    if not np.allclose(totals.to_numpy(), 1.0, atol=1e-6):
        raise ValueError("the shares of a manager in a period must sum to one (3.2)")
    named = manager >= 0
    set_of_store, _ = graphs.connected_sets(
        store[named],
        manager[named],
        len(store_ids),
        max(len(manager_ids), 1),
    )
    return Design(
        store=store.astype(np.int64),
        period=period,
        manager=manager,
        share=share,
        connected_set=set_of_store[store].astype(np.int64),
        y=df[outcome].to_numpy(dtype=float),
        store_ids=np.asarray(store_ids),
        manager_ids=np.asarray(manager_ids),
    )


# Design-only steps (Appendix A.2, steps 1-5)


def make_blocks(design: Design) -> np.ndarray:
    """Label the blocks: stores joined when a manager works at both in one period (step 1).

    The vacancy does not join stores.

    Args:
        design: The design.

    Returns:
        Block of every store, numbered by the smallest store code of the block.
    """
    named = design.manager >= 0
    key = design.manager[named] * design.n_periods + design.period[named]
    stores = design.store[named]
    order = np.argsort(key, kind="stable")
    key, stores = key[order], stores[order]
    same = key[1:] == key[:-1]  # consecutive rows of one manager in one period: join their stores
    n = design.n_stores
    adj = sparse.coo_matrix((np.ones(int(same.sum())), (stores[1:][same], stores[:-1][same])), shape=(n, n))
    _, label = sparse.csgraph.connected_components(adj, directed=False)
    _, first = np.unique(label, return_index=True)  # first store code of each label
    rank = np.empty_like(first)
    rank[np.argsort(first)] = np.arange(first.size)
    return rank[label]


def _usable(n_ft_train: np.ndarray, n_ft_test: np.ndarray, n_s_test: np.ndarray) -> np.ndarray:
    """Return the usable flags: full time in training, full time and the share in testing.

    Args:
        n_ft_train: Full-time training store-periods per manager.
        n_ft_test: Full-time testing store-periods per manager.
        n_s_test: Testing store-periods per manager at each share, last axis over shares.

    Returns:
        Boolean array of the shape of `n_s_test`.
    """
    return (n_ft_train[..., None] > 0) & (n_ft_test[..., None] > 0) & (n_s_test > 0)


def _manager_counts(design: Design, unit: np.ndarray, shares: list[float]) -> pd.DataFrame:
    """Count each manager's store-periods at full time and at each share, per unit.

    Args:
        design: The design.
        unit: Unit (block or group) per store-period.
        shares: Tested shares.

    Returns:
        One row per unit and manager with the columns `unit`, `manager`, `ft`, and `s0`, `s1`,
        ... for the shares.
    """
    named = design.manager >= 0
    cols = {"unit": unit[named], "manager": design.manager[named], "ft": design.share[named] >= 1.0}
    for k, s in enumerate(shares):
        cols[f"s{k}"] = np.isclose(design.share[named], s)
    return pd.DataFrame(cols).groupby(["unit", "manager"], as_index=False).sum()


def search_split(
    design: Design,
    block: np.ndarray,
    shares: list[float],
    test_params: SlopeTestParams,
) -> np.ndarray:
    """Choose the testing blocks by simulated annealing (step 2). Design only.

    The objective is, in this order, the smallest number of usable managers over the shares,
    their total over the shares, and the closeness of the testing fraction to one half. Usable
    managers are counted before the groups are formed, since recomputing the groups at each
    proposal is too slow, so the chosen split need not be the best one.

    Args:
        design: The design.
        block: Block of every store.
        shares: Tested shares.
        test_params: Settings of the test.

    Returns:
        True for each testing block.

    Raises:
        ValueError: If no split within the balance range is found.
    """
    rng = np.random.default_rng(test_params.seed)
    lo, hi = test_params.balance
    row_block = block[design.store]
    counts = _manager_counts(design, row_block, shares)
    n_blocks, n_m, n_s = int(block.max()) + 1, design.n_managers, len(shares)
    share_cols = [f"s{k}" for k in range(n_s)]
    empty = (np.empty(0, np.int64), np.empty(0), np.empty((0, n_s)))
    entries = [empty] * n_blocks
    for _, g in counts.groupby("unit"):
        entries[int(g["unit"].iloc[0])] = (
            g["manager"].to_numpy(),
            g["ft"].to_numpy(float),
            g[share_cols].to_numpy(float),
        )
    size = np.bincount(row_block[design.manager >= 0], minlength=n_blocks).astype(float)
    total = size.sum()

    best: tuple[tuple[int, int, float], np.ndarray] | None = None
    for _ in range(test_params.n_restarts):
        test = rng.random(n_blocks) < 0.5
        for _ in range(100 * n_blocks):
            frac = size[test].sum() / total
            if lo <= frac <= hi:
                break
            test[rng.integers(n_blocks)] = frac < lo
        else:
            raise ValueError("no split within the balance range was found")
        ft_tr, ft_te, sh_te = np.zeros(n_m), np.zeros(n_m), np.zeros((n_m, n_s))
        for b in range(n_blocks):
            ms, ft, sh = entries[b]
            if test[b]:
                np.add.at(ft_te, ms, ft)
                np.add.at(sh_te, ms, sh)
            else:
                np.add.at(ft_tr, ms, ft)
        u = _usable(ft_tr, ft_te, sh_te).sum(axis=0)
        te_rows = size[test].sum()
        n_steps = test_params.sweeps * n_blocks
        temps = 3.0 * (0.05 / 3.0) ** (np.arange(n_steps) / n_steps)
        moves = rng.integers(n_blocks, size=n_steps)
        draws = rng.random(n_steps)
        for step in range(n_steps):
            b = moves[step]
            ms, ft, sh = entries[b]
            new_rows = te_rows + (-size[b] if test[b] else size[b])
            if ms.size == 0 or not lo <= new_rows / total <= hi:
                continue
            sign = -1.0 if test[b] else 1.0
            before = _usable(ft_tr[ms], ft_te[ms], sh_te[ms])
            np.add.at(ft_te, ms, sign * ft)
            np.add.at(sh_te, ms, sign * sh)
            np.add.at(ft_tr, ms, -sign * ft)
            u_new = u + (_usable(ft_tr[ms], ft_te[ms], sh_te[ms]).astype(int) - before).sum(axis=0)
            gain = 1000 * (u_new.min() - u.min()) + (u_new.sum() - u.sum())
            if gain >= 0 or draws[step] < np.exp(gain / temps[step]):
                test[b], u, te_rows = not test[b], u_new, new_rows
            else:
                np.add.at(ft_te, ms, -sign * ft)
                np.add.at(sh_te, ms, -sign * sh)
                np.add.at(ft_tr, ms, sign * ft)
        key = (int(u.min()), int(u.sum()), -abs(te_rows / total - 0.5))
        if best is None or key > best[0]:
            best = (key, test.copy())
    assert best is not None
    return best[1]


def make_groups(
    design: Design,
    block: np.ndarray,
    test_block: np.ndarray,
    test_params: SlopeTestParams,
) -> np.ndarray:
    """Divide the testing blocks into groups by seeded recursive Kernighan-Lin bisection (step 3).

    Each testing block is one node. Two blocks are joined with weight 1 for each manager who works
    at both in different periods, 5 if the manager has a store-period below full time, so that
    the cuts leave few managers in two groups. Design only.

    Args:
        design: The design.
        block: Block of every store.
        test_block: True for each testing block.
        test_params: Settings of the test.

    Returns:
        Group of every store, -1 for a training store; groups numbered by their smallest store.
    """
    row_block = block[design.store]
    rows = (design.manager >= 0) & test_block[row_block]
    df = pd.DataFrame({"m": design.manager[rows], "b": row_block[rows], "part": design.share[rows] < 1.0})
    graph: nx.Graph[int] = nx.Graph()
    graph.add_nodes_from(np.flatnonzero(test_block).tolist())
    for _, g in df.groupby("m"):
        blocks = np.unique(g["b"].to_numpy())
        weight = 5 if g["part"].any() else 1
        for x, z in itertools.combinations(blocks.tolist(), 2):
            old = graph.get_edge_data(x, z, {"weight": 0})["weight"]
            graph.add_edge(x, z, weight=old + weight)
    parts: list[set[int]] = [set(graph)]
    while len(parts) < test_params.n_groups:
        parts = [
            set(half)
            for p in parts
            for half in nx.algorithms.community.kernighan_lin_bisection(
                graph.subgraph(p),
                seed=test_params.seed,
                weight="weight",
            )
        ]
    group_of_block = np.full(test_block.size, -1)
    for label, p in enumerate(sorted(parts, key=min)):  # blocks are numbered by their smallest store
        group_of_block[list(p)] = label
    return group_of_block[block]


def one_group_per_manager(design: Design, group: np.ndarray, shares: list[float]) -> np.ndarray:
    """Keep each manager's testing store-periods in one group only (step 4).

    The kept group has the largest sum over the shares of min(full-time store-periods,
    store-periods at the share) of the manager; a tie goes to the lowest label. Vacant
    store-periods stay in the group of their store.

    Args:
        design: The design.
        group: Group of every store, -1 for a training store.
        shares: Tested shares.

    Returns:
        Per store-period, False for a testing store-period of a manager outside the kept group.
    """
    row_group = group[design.store]
    counts = _manager_counts(design, row_group, shares)
    counts = counts[counts["unit"] >= 0]
    counts["capacity"] = sum(np.minimum(counts["ft"], counts[f"s{k}"]) for k in range(len(shares)))
    ordered = counts.sort_values(["manager", "capacity", "unit"], ascending=[True, False, True])
    kept = ordered.groupby("manager")["unit"].first()
    kept_group = np.full(design.n_managers, -2)
    kept_group[kept.index.to_numpy()] = kept.to_numpy()
    m = design.manager
    return (row_group < 0) | (m < 0) | (kept_group[np.maximum(m, 0)] == row_group)


def apply_gap(design: Design, test_row: np.ndarray, keep: np.ndarray, gap: int) -> np.ndarray:
    """Delete training store-periods near the manager's retained testing store-periods (step 5).

    A training store-period of a manager is deleted if it lies within `gap` periods of any
    retained testing store-period of the same manager.

    Args:
        design: The design.
        test_row: True for a testing store-period.
        keep: Store-periods kept so far.
        gap: The gap `m` in periods.

    Returns:
        Updated `keep`.
    """
    if gap == 0:  # a manager at two stores in one period keeps both in one block: nothing to delete
        return keep
    named = design.manager >= 0
    tested = np.zeros((design.n_managers, design.n_periods), dtype=bool)
    sel = named & test_row & keep
    tested[design.manager[sel], design.period[sel]] = True
    near = tested.copy()
    for d in range(1, gap + 1):
        near[:, d:] |= tested[:, :-d]
        near[:, :-d] |= tested[:, d:]
    train = named & ~test_row
    drop = np.zeros_like(keep)
    drop[train] = near[design.manager[train], design.period[train]]
    return keep & ~drop


def make_split(design: Design, shares: list[float], test_params: SlopeTestParams) -> Split:
    """Run the design-only steps 1-5 of Appendix A.2.

    Args:
        design: The design.
        shares: Tested shares.
        test_params: Settings of the test.

    Returns:
        The split.
    """
    block = make_blocks(design)
    test_block = search_split(design, block, shares, test_params)
    group = make_groups(design, block, test_block, test_params)
    test_store = test_block[block]
    test_row = test_store[design.store]
    keep = np.where(test_row, one_group_per_manager(design, group, shares), True)
    keep = apply_gap(design, test_row, keep, test_params.gap)
    named = design.manager >= 0
    return Split(
        block=block,
        test_store=test_store,
        group=group,
        keep=keep,
        test_fraction=float((test_row & named).sum() / named.sum()),
    )


# Training fit


def _dense_codes(values: np.ndarray) -> np.ndarray:
    """Return the codes 0, 1, ... of the distinct values, in ascending order of the values.

    Args:
        values: Values to code.

    Returns:
        Code of every entry.
    """
    return np.unique(values, return_inverse=True)[1].reshape(-1)


def _indicator(codes: np.ndarray, values: np.ndarray | None = None) -> sparse.csr_matrix:
    """Return sparse indicator columns, one per distinct non-negative code.

    Args:
        codes: Code per row; rows with a negative code get no entry.
        values: Entry per row; 1 if None.

    Returns:
        Matrix with one row per code and one column per distinct non-negative code, ascending.
    """
    rows = np.flatnonzero(codes >= 0)
    col = _dense_codes(codes[rows])
    data = np.ones(rows.size) if values is None else values[rows]
    return sparse.csr_matrix((data, (rows, col)), shape=(codes.size, int(col.max(initial=-1)) + 1))


def fit_training(design: Design, split: Split, vacancy_per_full_set: bool = True) -> TrainingFit:
    """Estimate model (3.1) on the full-time and vacant store-periods of the training part.

    The training sets are the connected sets of the graph of training stores and units (managers
    and vacancies). The solver is fixed: the minimum-norm least-squares solution from the
    eigendecomposition of the normal matrix, which also gives the numerical rank.

    Args:
        design: The design.
        split: The split.
        vacancy_per_full_set: One vacancy per connected set of the whole data if True, else one
            per set built from the training store-periods with a manager.

    Returns:
        The training fit.
    """
    rows = ~split.test_store[design.store] & split.keep & (design.share >= 1.0)
    store, period, manager, y = design.store[rows], design.period[rows], design.manager[rows], design.y[rows]
    named = manager >= 0
    if vacancy_per_full_set:
        vacancy_set = design.connected_set[rows]
    else:
        manager_set_of_store, _ = graphs.connected_sets(
            store[named],
            manager[named],
            design.n_stores,
            max(design.n_managers, 1),
        )
        vacancy_set = manager_set_of_store[store]
    unit = np.where(named, manager, design.n_managers + vacancy_set)
    unit_codes = _dense_codes(unit)  # the same codes as the columns of `u_mat`
    set_of_store, set_of_unit = graphs.connected_sets(store, unit_codes, design.n_stores, int(unit_codes.max()) + 1)
    j_mat, t_mat, u_mat = _indicator(store), _indicator(period), _indicator(unit)
    x = sparse.hstack([j_mat, t_mat, u_mat]).tocsr()
    gram = (x.T @ x).toarray()
    eigval, eigvec = np.linalg.eigh(gram)
    nonzero = eigval > _RANK_TOL * eigval[-1]
    coef = eigvec[:, nonzero] @ ((eigvec[:, nonzero].T @ (x.T @ y)) / eigval[nonzero])
    alpha = np.full(design.n_managers, np.nan)
    alpha[manager[named]] = coef[j_mat.shape[1] + t_mat.shape[1] + unit_codes[named]]
    training_set = np.full(design.n_managers, -1)
    training_set[manager[named]] = set_of_unit[unit_codes[named]]
    return TrainingFit(
        alpha=alpha,
        training_set=training_set,
        rank=int(nonzero.sum()),
        expected_rank=x.shape[1] - np.unique(set_of_store[store]).size - 1,
        n_rows=int(rows.sum()),
    )


# Testing groups


def group_matrix(
    design: Design,
    rows: np.ndarray,
    share: float,
    theta0: float,
    training_set: np.ndarray,
) -> np.ndarray:
    """Build `X_g` of Appendix A.2 (columns 1-6) for the retained store-periods of one group.

    Args:
        design: The design.
        rows: Positions of the group's store-periods in the design.
        share: The tested share `s`.
        theta0: The tested value `theta0`.
        training_set: Training set per manager code, -1 if not seen in training.

    Returns:
        Dense matrix with one row per store-period of the group.
    """
    m, sh, k = design.manager[rows], design.share[rows], design.connected_set[rows]
    named = m >= 0
    at_s = named & np.isclose(sh, share)
    main = named & ((sh >= 1.0) | at_s)
    other = named & ~main
    seen_set = np.where(at_s, training_set[np.maximum(m, 0)], -1)
    other_key = np.where(other, m * 1000 + np.round(sh * 999).astype(np.int64), -1)
    cols = [
        _indicator(design.store[rows]),  # 1: stores
        _indicator(design.period[rows]),  # 1: periods
        _indicator(np.where(main, m, -1), np.where(at_s, theta0, 1.0)),  # 2: managers, theta0 at s
        _indicator(other_key),  # 3: a manager at another share
        _indicator(np.where(~named, k, -1)),  # 4: vacancy of each connected set
        _indicator(np.where(at_s, k, -1)),  # 5: share effect of each connected set
        _indicator(seen_set),  # 6: level of each training set
    ]
    return sparse.hstack(cols).toarray()


def _residual(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Return the part of `v` that the columns of `x` cannot explain, `v - x x^+ v`.

    Args:
        x: Matrix.
        v: Vector with one entry per row of `x`.

    Returns:
        The residual of the orthogonal projection.
    """
    if x.shape[1] == 0:
        return v
    q, r, _ = scipy.linalg.qr(x, mode="economic", pivoting=True)
    diag = np.abs(np.diag(r))
    q = q[:, : int((diag > _RANK_TOL * diag[0]).sum())]
    return v - q @ (q.T @ v)


def group_scores(
    design: Design,
    split: Split,
    fit: TrainingFit,
    share: float,
    theta0: float,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Return the scores `S_g = w_g' y_g` of every group, the flags `w_g != 0` and the weights.

    Args:
        design: The design.
        split: The split.
        fit: The training fit.
        share: The tested share `s`.
        theta0: The tested value `theta0`.

    Returns:
        Tuple (scores, nonzero flags, weights per group).
    """
    row_group = np.where(split.keep, split.group[design.store], -1)
    scores, nonzero, weights = [], [], []
    for g in range(split.group.max() + 1):
        rows = np.flatnonzero(row_group == g)
        m = design.manager[rows]
        alpha_g = np.where(
            (m >= 0) & np.isclose(design.share[rows], share),
            np.nan_to_num(fit.alpha[np.maximum(m, 0)]),
            0.0,
        )
        w = _residual(group_matrix(design, rows, share, theta0, fit.training_set), alpha_g)
        is_nonzero = bool(np.linalg.norm(w) > _WEIGHT_TOL * max(float(np.linalg.norm(alpha_g)), 1.0))
        weights.append(w)
        nonzero.append(is_nonzero)
        scores.append(float(w @ design.y[rows]) if is_nonzero else 0.0)
    return np.array(scores), np.array(nonzero), weights


def sign_flip_p_value(scores: np.ndarray) -> float:
    """Return the p-value (3.12) by going through all sign vectors.

    Args:
        scores: Group scores.

    Returns:
        The fraction of sign vectors whose statistic is at least the observed one.
    """
    signs = np.array(list(itertools.product((1.0, -1.0), repeat=scores.size)))
    values = np.abs(signs @ scores)
    # the same sum in another order can differ in the last bits: ties get a relative tolerance
    return float(np.mean(values >= abs(scores.sum()) - 1e-12 * np.abs(scores).sum()))


def _usable_by_group(design: Design, split: Split, fit: TrainingFit, share: float) -> pd.DataFrame:
    """Count the usable managers of every group at one share, and the most in one training set.

    Args:
        design: The design.
        split: The split.
        fit: The training fit.
        share: The tested share.

    Returns:
        One row per group with `usable` and `usable_one_set`.
    """
    row_group = np.where(split.keep, split.group[design.store], -1)
    sel = (row_group >= 0) & (design.manager >= 0)
    df = pd.DataFrame(
        {
            "group": row_group[sel],
            "manager": design.manager[sel],
            "ft": design.share[sel] >= 1.0,
            "at_s": np.isclose(design.share[sel], share),
        },
    )
    per = df.groupby(["group", "manager"], as_index=False)[["ft", "at_s"]].any()
    per = per.assign(training_set=fit.training_set[per["manager"].to_numpy()])
    per = per[per["ft"] & per["at_s"] & (per["training_set"] >= 0)]
    out = pd.DataFrame(index=pd.RangeIndex(split.group.max() + 1, name="group"))
    out["usable"] = per.groupby("group").size()
    out["usable_one_set"] = per.groupby(["group", "training_set"]).size().groupby(level="group").max()
    return out.fillna(0).astype(int)


def run(
    panel: pd.DataFrame,
    test_params: SlopeTestParams | None = None,
    outcome: str = "y",
) -> SlopeTestResult:
    """Run the whole test of `theta_s = theta0` for every share and every value of the grid.

    Args:
        panel:
            Store-period panel with the columns `store`, `manager`, `period`, `share` and the
            outcome.
        test_params:
            Settings of the test; the defaults if None.
        outcome:
            Name of the log output column.

    Returns:
        The result.
    """
    test_params = test_params or SlopeTestParams()
    design = make_design(panel, outcome)
    present = sorted({float(s) for s in np.unique(design.share) if s < 1.0})
    shares = present if test_params.shares is None else sorted(test_params.shares)
    split = make_split(design, shares, test_params)
    fit = fit_training(design, split, test_params.vacancy_per_full_set)
    if not fit.rank_ok:
        logger.warning(
            "training rank %d, expected %d: the p-value depends on the solver (A.2)",
            fit.rank,
            fit.expected_rank,
        )
    min_groups = test_params.min_groups()

    grid_rows: list[dict[str, float | int | bool]] = []
    summary_rows: list[dict[str, float | int | bool]] = []
    group_frames: list[pd.DataFrame] = []
    for s in shares:
        usable = _usable_by_group(design, split, fit, s)
        share_rows: list[dict[str, float | int | bool]] = []
        for theta0 in test_params.theta_grid():
            scores, nonzero, _ = group_scores(design, split, fit, s, float(theta0))
            n_w = int(nonzero.sum())
            tested = n_w >= min_groups
            p = sign_flip_p_value(scores[nonzero]) if tested else np.nan
            share_rows.append(
                {
                    "share": s,
                    "theta0": float(theta0),
                    "n_weighted": n_w,
                    "p_value": p,
                    "tested": tested,
                    "in_set": bool(tested and p > test_params.level),
                },
            )
            if math.isclose(theta0, s, abs_tol=config.TOL):
                group_frames.append(usable.assign(share=s, weighted=nonzero, score=scores).reset_index())
        grid_rows.extend(share_rows)
        at_s = pd.DataFrame(share_rows)
        null = at_s[np.isclose(at_s["theta0"], s)]
        if null.empty:
            logger.warning("the share %s is not on the grid of theta0, so it is not tested", s)
        in_set = at_s.loc[at_s["in_set"], "theta0"]
        s_tested = bool(len(null) and null["tested"].iloc[0])
        summary_rows.append(
            {
                "share": s,
                "usable_managers": int(usable["usable"].sum()),
                "groups_with_usable": int((usable["usable"] > 0).sum()),
                "s_tested": s_tested,
                "p_value_at_s": float(null["p_value"].iloc[0]) if s_tested else np.nan,
                "rejected": bool(s_tested and not null["in_set"].iloc[0]),
                "set_min": float(in_set.min()) if len(in_set) else np.nan,
                "set_max": float(in_set.max()) if len(in_set) else np.nan,
            },
        )

    return SlopeTestResult(
        params=test_params,
        split=split,
        fit=fit,
        grid=pd.DataFrame(grid_rows),
        summary=pd.DataFrame(summary_rows),
        groups=pd.concat(group_frames, ignore_index=True) if group_frames else pd.DataFrame(),
    )
