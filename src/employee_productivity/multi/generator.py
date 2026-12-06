"""Synthetic data generator."""

from __future__ import annotations

import copy
import logging
import uuid

import numpy as np
import pandas as pd

from employee_productivity.multi import config, data, graphs, params


logger = logging.getLogger(__name__)

_NONE = -1  # "no manager" and "no partner store" inside the simulation


def make_geography(generator_params: params.GeneratorParams, rng: np.random.Generator) -> data.GeographyData:
    """Draw towns and stores spread inside them.

    Steps:
        1. Compute number of towns such that mean number of stores is `mean_stores_per_town`.
        2. Draw town weights from log-normal distribution that determines radius of town
        and number of stores.
        3. Place each store at random town proportional to town's weight
        via multinomial distribution.
        4. Compute radius of each town `mean_town_radius_km * (size / mean_stores_per_town)
        ^ town_radius_exponent`. With an exponent below 0.5 larger towns are denser.
        5. Place the largest town at (0, 0). For each other town:
            - Pick a random town, a random direction and a random gap between towns
            - Place new town on chosen direction with chosen gap relative to chosen town
        6. Place each store inside its town:
            - Pick a random direction and a random distance from center
            - Place new store on chosen direction on a chosen distance relative to town's center.

    Args:
        generator_params:
            Generation parameters.
        rng:
            Random generator.

    Returns:
        The geography data.

    Raises:
        RuntimeError:
            If a town cannot be placed without touching an earlier one.
    """
    n_stores = generator_params.scale.n_stores
    n_towns = max(1, round(n_stores / generator_params.geography.mean_stores_per_town))

    weights = np.exp(rng.normal(0.0, generator_params.geography.sd_log_town_size, n_towns))
    size = rng.multinomial(n_stores, weights / weights.sum())
    size = size[size > 0]

    radius = (
        generator_params.geography.mean_town_radius_km
        * (size / generator_params.geography.mean_stores_per_town) ** generator_params.geography.town_radius_exponent
    )
    gap_logsd = float(
        np.sqrt(
            np.log1p((generator_params.geography.sd_town_gap_km / generator_params.geography.mean_town_gap_km) ** 2)
        )
    )
    gap_logmean = float(np.log(generator_params.geography.mean_town_gap_km) - 0.5 * gap_logsd**2)

    order = np.argsort(-radius)  # largest first, so the placed towns are order[:m]
    centre = np.zeros((size.size, 2))
    for m in range(1, size.size):
        k = order[m]
        placed = order[:m]
        for _ in range(10_000):
            parent = rng.choice(placed)
            gap = rng.lognormal(gap_logmean, gap_logsd)
            angle = rng.uniform(0.0, 2.0 * np.pi)
            step = (radius[parent] + radius[k] + gap) * np.array([np.cos(angle), np.sin(angle)])
            c = centre[parent] + step
            if np.all(np.linalg.norm(centre[placed] - c, axis=1) >= radius[placed] + radius[k]):
                centre[k] = c
                break
        else:
            raise RuntimeError("a town cannot be placed; raise mean_town_gap_km")

    centre -= (centre - radius[:, None]).min(axis=0)
    town = np.repeat(np.arange(size.size), size)
    direction = rng.uniform(0.0, 2.0 * np.pi, n_stores)
    dist = radius[town] * np.sqrt(rng.uniform(0.0, 1.0, n_stores))
    xy = centre[town] + dist[:, None] * np.column_stack([np.cos(direction), np.sin(direction)])

    return data.GeographyData(
        xy=xy,
        town=town,
        centre=centre,
        radius=radius,
        size=size,
    )


def draw_store_fixed_data(generator_params: params.GeneratorParams, rng: np.random.Generator) -> data.FixedData:
    """Draw the store effects, trends, month effects and errors.

    Args:
        generator_params:
            Generation parameters.
        rng:
            Random generator.

    Returns:
        The fixed store data.
    """
    n_stores = generator_params.scale.n_stores
    n_periods = generator_params.scale.n_periods

    psi = rng.normal(0.0, generator_params.effects.sd_store_effect, n_stores)
    tau = rng.normal(0.0, generator_params.effects.sd_period_effect, n_periods)
    tau = tau - tau[0]  # the first month is the reference

    trend = rng.normal(0.0, generator_params.effects.sd_store_trend, n_stores)
    log_spread = rng.standard_normal(n_stores)
    noise_sd = generator_params.errors.sd_noise * np.exp(
        generator_params.errors.sd_log_noise_sd * (log_spread - np.median(log_spread))
    )
    z = rng.standard_normal((n_periods, n_stores))
    e = np.empty_like(z)
    e[0] = z[0]
    for t in range(1, n_periods):
        e[t] = (
            generator_params.errors.store_noise_autocorr * e[t - 1]
            + np.sqrt(1.0 - generator_params.errors.store_noise_autocorr**2) * z[t]
        )
    return data.FixedData(psi=psi, trend=trend, tau=tau, noise_sd=noise_sd, e=e)


def part_time_terms(
    generator_params: params.GeneratorParams, share: np.ndarray, z: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the three part-time terms of every row: `theta_s`, `delta_s` and the bend.

    Args:
        generator_params:
            Generation parameters.
        share:
            Time share of each row, 1 at full time and on vacant rows.
        z:
            Standardised manager level of each row, `(m - m_bar) / sd_m`.

    Returns:
        `theta_s` (1 at full time), `delta_s` (0 at full time) and the bend (0 at full time).
    """
    theta = share**generator_params.part_time.share_weight_exponent
    delta = np.zeros_like(share)
    for level in np.unique(share[share < 1.0]):
        delta[np.isclose(share, level)] = generator_params.delta(float(level))
    return theta, delta, generator_params.bend(share, z)


class Simulation:
    """The forward simulation over months.

    Attributes:
        generator_params:
            Generation parameters.
        rng:
            Random generator.
        geography_data:
            The geography data.
        fixed_data:
            The fixed store data.
        managers:
            Manager of every store (-1 vacant).
        shares:
            Share of time of the manager at every store.
        partner:
            Second store of a sharing manager (-1 if the manager does not share).
        touched:
            Stores that had an event this month.
        first:
            The first store of each pair (the store the manager came from).
        joined:
            Month a store joined its current pair (-1 if not in a pair).
        before:
            Mean log output of a store, relative to all stores, over the `n_past_periods` months
            before it joined its current pair.
        m:
            Level `m` of every manager ever hired.
        zb:
            Standardised part-time ability of every manager ever hired; the ability is
            `b = sd_part_time_ability * zb`.
        full_time_rows:
            Full-time rows of every manager in the panel so far.
        n_managers:
            Number of managers hired so far.
        failed_pairs:
            Attempts to start or change a pair that found no free candidate store.
        shared_noise:
            Unit-variance noise part common to a manager's stores, with the month-to-month memory
            `manager_noise_autocorr`, for every manager ever hired.
        vacant_noise:
            The same part for a vacant row, one per store, with the store's memory
            `store_noise_autocorr`.
        managers_hist, shares_hist, y_hist, signals_hist, eps_hist:
            Histories, shape (n_period, n_store).
    """

    def __init__(
        self,
        generator_params: params.GeneratorParams,
        rng: np.random.Generator,
        geography_data: data.GeographyData,
        fixed_data: data.FixedData,
    ) -> None:
        """Initialize the state (nothing is drawn yet).

        Args:
            generator_params:
                Generation parameters.
            rng:
                Random generator.
            geography_data:
                The geography data.
            fixed_data:
                The fixed store data.
        """
        n_stores = generator_params.scale.n_stores
        n_periods = generator_params.scale.n_periods

        self.generator_params = generator_params
        self.rng = rng
        self.geography_data = geography_data
        self.fixed_data = fixed_data
        self._z_psi = (fixed_data.psi - fixed_data.psi.mean()) / fixed_data.psi.std()  # the store score
        cap = n_stores * (n_periods + 1)  # at most one hire per store and month
        self.m, self.zb = np.zeros(cap), np.zeros(cap)
        self.full_time_rows = np.zeros(cap, dtype=np.int64)
        self.n_managers = 0
        self.managers = np.full(n_stores, _NONE, dtype=np.int64)
        self.shares = np.ones(n_stores)
        self.partner = np.full(n_stores, _NONE, dtype=np.int64)
        self.touched = np.zeros(n_stores, dtype=bool)
        self.first = np.zeros(n_stores, dtype=bool)
        self.joined = np.full(n_stores, _NONE, dtype=np.int64)
        self.before = np.full(n_stores, np.nan)
        self.failed_pairs = 0
        self.shared_noise = np.zeros(cap)
        self.vacant_noise = np.zeros(n_stores)
        self._n_noise_managers = 0  # managers whose shared_noise has been drawn
        self.managers_hist = np.empty((n_periods, n_stores), dtype=np.int64)
        self.shares_hist = np.empty((n_periods, n_stores))
        self.y_hist = np.empty((n_periods, n_stores))
        self.signals_hist = np.empty((n_periods, n_stores))
        self.eps_hist = np.empty((n_periods, n_stores))

        c = generator_params.effects.store_manager_corr
        self._tilt = c / (1.0 - c**2)
        self._penalty = c**2 / (2.0 * (1.0 - c**2))
        self._target_pairs = round(
            generator_params.sharing.sharer_fraction * n_stores / (1.0 + generator_params.sharing.sharer_fraction)
        )
        self._split_shares = list(generator_params.sharing.time_splits)
        pw = np.array(list(generator_params.sharing.time_splits.values()))
        self._split_prob = pw / pw.sum()

    def _compute_z(self, manager_idx: np.ndarray | int) -> np.ndarray:
        """Return the standardised manager level `(m - m_bar) / sd_m`.

        Args:
            manager_idx:
                Manager index or array of manage indices.

        Returns:
            The standardized level.
        """
        return (
            self.m[manager_idx] - self.generator_params.effects.mean_manager_effect
        ) / self.generator_params.effects.sd_manager_effect

    def _hire(self, store_idx: int) -> int:
        """Hire a new manager from outside for a store.

        New hire's effect has correlation `store_manager_corr` with store effect.

        Args:
            store_idx:
                Store index that gets the manager.

        Returns:
            Index of the new manager.
        """
        c = self.generator_params.effects.store_manager_corr
        e = self.rng.standard_normal()
        z = c * self._z_psi[store_idx] + np.sqrt(1.0 - c**2) * e
        i = self.n_managers
        self.m[i] = (
            self.generator_params.effects.mean_manager_effect + self.generator_params.effects.sd_manager_effect * z
        )
        self.zb[i] = self.rng.standard_normal()
        self.n_managers += 1
        return i

    def _sorting_log_weight(self, z_given: np.ndarray | float, z_drawn: np.ndarray) -> np.ndarray:
        """Return the log weight that makes a drawn match follow `store_manager_corr`.

        The weight is the density of `z_drawn` under the hire rule `z = c * z_given + sqrt(1 - c^2) * e`
        divided by its density under a random pick (standard normal):
        `tilt * z_given * z_drawn - penalty * z_drawn ** 2`. The penalty is on the side that is drawn:
        the manager when a manager is drawn for a store, the store when a store is drawn for a manager.

        Args:
            z_given:
                Standardised value of the fixed side of the match.
            z_drawn:
                Standardised values of the candidates.

        Returns:
            Log weights of the candidates.
        """
        return self._tilt * z_given * z_drawn - self._penalty * z_drawn**2

    def _weighted_choice(self, candidates: np.ndarray, log_weight: np.ndarray) -> int:
        """Draw one candidate.

        Args:
            candidates:
                Candidate indices.
            log_weight:
                Log weights of the candidates.

        Returns:
            The chosen candidate.
        """
        w = np.exp(log_weight - log_weight.max())
        return int(candidates[self.rng.choice(candidates.size, p=w / w.sum())])

    def _compute_distance(self, store_idx: int, others_store_idx: np.ndarray) -> np.ndarray:
        """Return distances in km from a store to other stores.

        Args:
            store_idx:
                Index of a target store.
            others_store_idx:
                Indices to other stores.
        """
        return np.linalg.norm(self.geography_data.xy[others_store_idx] - self.geography_data.xy[store_idx], axis=1)

    def _arrive(self, store_idx: int) -> None:
        """Put an arriving manager at an empty store.

        With probability `p_internal_hire` put internal manager. Otherwise hire from outside.

        Args:
            store_idx:
                The store index.
        """
        if self.rng.random() < self.generator_params.mobility.p_internal_hire:
            pool = np.flatnonzero((self.managers >= 0) & (self.partner == _NONE) & ~self.touched)
            if pool.size:
                d = self._compute_distance(store_idx, pool)
                logw = -d / self.generator_params.mobility.move_scale_km + self._sorting_log_weight(
                    self._z_psi[store_idx], self._compute_z(self.managers[pool])
                )
                src = self._weighted_choice(pool, logw)
                self.managers[store_idx] = self.managers[src]
                self.managers[src] = _NONE
                self.touched[src] = True
                return
        self.managers[store_idx] = self._hire(store_idx)

    def _clear_pair(self, store_a_idx: int, store_b_idx: int) -> None:
        """Remove the link between the two stores of a pair.

        Args:
            store_a_idx:
                One store of the pair.
            store_b_idx:
                The other store of the pair.
        """
        self.partner[[store_a_idx, store_b_idx]] = _NONE
        self.shares[[store_a_idx, store_b_idx]] = 1.0
        self.first[[store_a_idx, store_b_idx]] = False
        self.joined[[store_a_idx, store_b_idx]] = _NONE
        self.before[[store_a_idx, store_b_idx]] = np.nan

    def _draw_time_share(self) -> tuple[float, float]:
        """Draw a time split and a coin for which store gets the larger part.

        Returns:
            A new time share.
        """
        s = self._split_shares[self.rng.choice(len(self._split_prob), p=self._split_prob)]
        return (s, 1.0 - s) if self.rng.random() < 0.5 else (1.0 - s, s)

    def _second_store(self, manager_idx: int, stay_store_idx: int, past_results: np.ndarray) -> int:
        """Draw the second store for a sharing manager among the stores near his first store.

        Args:
            manager_idx:
                The sharing manager index.
            stay_store_idx:
                The store he keeps.
            past_results:
                Standardized past results of all stores.

        Returns:
            The chosen store, or -1 if no candidate is free.
        """
        cand = np.flatnonzero((self.partner == _NONE) & ~self.touched)
        cand = cand[cand != stay_store_idx]
        cand = cand[self._compute_distance(stay_store_idx, cand) <= self.generator_params.sharing.second_store_max_km]
        if cand.size == 0:
            return _NONE

        logw = (
            np.where(self.managers[cand] < 0, np.log(self.generator_params.sharing.second_store_vacant_weight), 0.0)
            + self._sorting_log_weight(self._compute_z(manager_idx), self._z_psi[cand])
            + self.generator_params.sharing.second_store_past_result_strength * past_results[cand]
        )
        return self._weighted_choice(cand, logw)

    def _relocate(self, store_idx: int) -> None:
        """Move the manager of a store that becomes a second store to a vacant store nearby.

        Candidates are the vacant stores within `move_scale_km` with no event this month. The
        weight is that of an internal move. With no candidate the manager leaves the chain. The
        caller assigns `store_idx` afterwards.

        Args:
            store_idx:
                The store whose manager is pushed out.
        """
        cand = np.flatnonzero((self.managers < 0) & (self.partner == _NONE) & ~self.touched)
        d = self._compute_distance(store_idx, cand)
        near = d <= self.generator_params.mobility.move_scale_km
        cand, d = cand[near], d[near]
        if cand.size == 0:
            return

        k = self._weighted_choice(
            cand,
            -d / self.generator_params.mobility.move_scale_km
            + self._sorting_log_weight(self._compute_z(self.managers[store_idx]), self._z_psi[cand]),
        )
        self.managers[k] = self.managers[store_idx]
        self.touched[k] = True

    def _link(self, store_a_idx: int, store_b_idx: int, share_a: float, share_b: float, t: int) -> None:
        """Make the manager of store `a` also manage store `b`, as a sharing pair.

        The former manager of `b`, if any, moves to a vacant store (`_relocate`). Both stores are
        marked as touched, so no other event in this month changes them. Store `a` becomes the
        first store; both stores record month `t` and their log output before it.

        Args:
            store_a_idx:
                First store index (the store the manager came from).
            store_b_idx:
                Second store index.
            share_a:
                Time share of the manager at store `a`.
            share_b:
                Time share of the manager at store `b`.
            t:
                The month, at least 1.
        """
        pair = [store_a_idx, store_b_idx]
        if self.managers[store_b_idx] >= 0:
            self._relocate(store_b_idx)
        self.managers[store_b_idx] = self.managers[store_a_idx]
        self.shares[pair] = (share_a, share_b)
        self.partner[pair] = (store_b_idx, store_a_idx)
        self.touched[pair] = True
        self.first[pair] = (True, False)
        self.joined[pair] = t
        lo = max(0, t - self.generator_params.sharing.n_past_periods)
        self.before[pair] = self._relative_output(lo, t)[:, pair].mean(axis=0)

    def start(self) -> None:
        """Initialize the simulation with the first month data.

        Each store is vacant with probability `p_leave / (p_leave + p_fill)`, otherwise it
        gets a manager.
        """
        vacant = self.rng.random(self.generator_params.scale.n_stores) < self.generator_params.mobility.p_leave / (
            self.generator_params.mobility.p_leave + self.generator_params.mobility.p_fill
        )
        for j in np.flatnonzero(~vacant):
            self.managers[j] = self._hire(j)
        self.compute_output(0)

    def leave(self) -> None:
        """A filled store loses its manager with probability `p_leave` and stands vacant.

        A leave on either store of a sharer empties both.
        """
        gone = (self.managers >= 0) & (
            self.rng.random(self.generator_params.scale.n_stores) < self.generator_params.mobility.p_leave
        )
        self.touched |= gone  # a store with an event takes no other part this month

        for j in np.flatnonzero(gone):
            p = self.partner[j]
            self.managers[j] = _NONE
            if p != _NONE:
                self.managers[p] = _NONE
                self.touched[p] = True
                self._clear_pair(j, p)

    def replace(self) -> None:
        """A filled store gets a new manager at once with probability `p_replace`.

        Stores that left this month are not drawn, so the chance is `p_replace * (1 - p_leave)`
        per filled store. A replace on a sharer's store puts the new manager there and the other
        store goes vacant. If both stores of a sharer are replaced, the one that comes first in the
        random order of the events gets him, so each store has the same chance.
        """
        events = (
            (self.managers >= 0)
            & ~self.touched
            & (self.rng.random(self.generator_params.scale.n_stores) < self.generator_params.mobility.p_replace)
        )
        self.touched |= events

        done = np.zeros_like(events)
        for j in self.rng.permutation(np.flatnonzero(events)):
            if done[j]:
                continue

            p = self.partner[j]
            if p == _NONE:
                self.managers[j] = _NONE
                done[j] = True
                self._arrive(j)
                continue

            self.touched[p] = True
            done[[j, p]] = True
            self.managers[[j, p]] = _NONE
            self._clear_pair(j, p)
            self._arrive(j)

    def fill(self) -> None:
        """A vacant store gets a manager with probability `p_fill`."""
        vacant = np.flatnonzero((self.managers < 0) & ~self.touched)
        go = vacant[self.rng.random(vacant.size) < self.generator_params.mobility.p_fill]
        for j in self.rng.permutation(go):
            self.touched[j] = True
            self._arrive(j)

    def swap(self) -> None:
        """A filled store without sharing exchange managers with another
        with probability `p_swap`.
        """
        free = (self.managers >= 0) & (self.partner == _NONE) & ~self.touched

        start = np.flatnonzero(free)
        start = start[self.rng.random(start.size) < self.generator_params.mobility.p_swap]
        for j in self.rng.permutation(start):
            if self.touched[j]:
                continue

            pool = np.flatnonzero((self.managers >= 0) & (self.partner == _NONE) & ~self.touched)
            pool = pool[pool != j]
            if pool.size == 0:
                continue

            dz = (self._z_psi[j] - self._z_psi[pool]) * (
                self._compute_z(self.managers[j]) - self._compute_z(self.managers[pool])
            )
            k = self._weighted_choice(
                pool,
                -self._compute_distance(j, pool) / self.generator_params.mobility.move_scale_km - self._tilt * dz,
            )
            self.managers[[j, k]] = self.managers[[k, j]]
            self.touched[[j, k]] = True

    def past_results(self, t: int) -> np.ndarray:
        """Return the standardized past result of every store.

        Args:
            t: The month.

        Returns:
            Standardized past results.
        """
        lo = max(0, t - self.generator_params.sharing.n_past_periods)
        past = self.y_hist[lo:t].mean(
            axis=0,
        )  # the same months for every store, so tau drops out of the standardised value
        return (past - past.mean()) / (past.std() or 1.0)

    def _relative_output(self, lo: int, hi: int) -> np.ndarray:
        """Return log output of months `lo` to `hi - 1` minus the mean of all stores in each month.

        Args:
            lo:
                First month.
            hi:
                Month after the last one.

        Returns:
            Relative log output, shape (hi - lo, n_store).
        """
        # AICODE-NOTE: relative to all stores, as a company compares a store with the chain. It also
        # removes the month effects, which would otherwise differ between pairs started in other
        # months.
        y = self.y_hist[lo:hi]
        return y - y.mean(axis=1, keepdims=True)

    def result_changes(self, t: int) -> np.ndarray:
        """Return the result change at the first store of every judged pair.

        A pair is judged once it has run `min_sharing_periods` months. The change is the mean
        relative log output over its months (at most the last `n_past_periods`) minus the mean over
        the `n_past_periods` months before it started.

        Args:
            t: The month.

        Returns:
            The change at each judged first store, NaN at every other store.
        """
        sh = self.generator_params.sharing
        changes = np.full(self.managers.size, np.nan)
        judged = np.flatnonzero(self.first & (t - self.joined >= sh.min_sharing_periods))
        if judged.size == 0:
            return changes

        lo = max(0, t - sh.n_past_periods)
        rel = self._relative_output(lo, t)
        for j in judged:
            changes[j] = rel[max(self.joined[j], lo) - lo :, j].mean() - self.before[j]
        return changes

    def _pair_end_factors(self, t: int) -> np.ndarray:
        """Return the factor on `p_end` and `p_switch` at every store.

        Args:
            t: The month.

        Returns:
            `exp(strength * change / sd of the changes)` divided by its mean over the judged pairs at
            judged first stores, 1 elsewhere.
        """
        factors = np.ones(self.managers.size)
        strength = self.generator_params.sharing.pair_end_result_change_strength
        if strength == 0.0:
            return factors

        changes = self.result_changes(t)
        judged = ~np.isnan(changes)
        if judged.sum() < 2:
            return factors

        c = changes[judged]
        # no centring: a common factor exp(-strength * mean / sd) cancels in w / w.mean()
        w = np.exp(strength * c / (c.std() or 1.0))
        factors[judged] = w / w.mean()
        return factors

    def sharing(self, t: int) -> None:
        """Sharing events of month t.

        Args:
            t: The month. Nothing happens before `start_period`.
        """
        if self._target_pairs == 0 or t < self.generator_params.sharing.start_period:
            return

        sh = self.generator_params.sharing
        pz = self.past_results(t)
        factors = self._pair_end_factors(t)  # from the pairs as they stand at the start of the month
        for a in self.rng.permutation(np.flatnonzero(self.partner > np.arange(self.partner.size))):
            b = self.partner[a]  # each pair once: a is the store with the smaller index
            if self.touched[a] or self.touched[b]:
                continue

            f = factors[a if self.first[a] else b]
            p_end = min(1.0, sh.p_end * f)
            p_switch = min(1.0 - p_end, sh.p_switch * f)
            u = self.rng.random()
            if u >= p_end + p_switch:
                continue

            # an end and a switch both keep the first store, the store the manager came from and the
            # one the end is judged on (C18, C21)
            keep, drop = (a, b) if self.first[a] else (b, a)
            if u < p_end:
                self._clear_pair(a, b)
                self.managers[drop] = _NONE
                self.touched[[a, b]] = True
                continue

            s_keep, s_drop = self.shares[keep], self.shares[drop]
            new = self._second_store(self.managers[keep], keep, pz)
            if new == _NONE:
                self.failed_pairs += 1
                continue

            # the first store keeps the month and log output from when the pair started, so a
            # switch does not restart the judgement of the pair
            joined, before = self.joined[keep], self.before[keep]
            self._clear_pair(a, b)
            self.managers[drop] = _NONE
            self.touched[drop] = True
            self._link(keep, new, s_keep, s_drop, t)
            self.joined[keep], self.before[keep] = joined, before

        # rounded down, so the target reaches its final value only in the last period and some
        # stores are in no pair in every earlier one
        want = (
            self._target_pairs
            * (t - self.generator_params.sharing.start_period + 1)
            // (self.generator_params.scale.n_periods - self.generator_params.sharing.start_period)
        )
        for _ in range(max(0, want - int(np.sum(self.partner != _NONE)) // 2)):
            ok = (self.managers >= 0) & (self.partner == _NONE) & ~self.touched
            ok[ok] = self.full_time_rows[self.managers[ok]] >= self.generator_params.sharing.min_full_time_periods
            first = np.flatnonzero(ok)
            if first.size == 0:
                break
            j = self._weighted_choice(
                first,
                sh.first_store_past_result_strength * pz[first]
                + sh.first_store_ability_strength * self.zb[self.managers[first]],
            )
            k = self._second_store(self.managers[j], j, pz)
            if k == _NONE:
                self.failed_pairs += 1
                continue
            self._link(j, k, *self._draw_time_share(), t)

    def _update_shared_noise(self, t: int) -> None:
        """Move the shared noise parts one month on.

        A manager's part follows an AR(1) with the memory `manager_noise_autocorr`; a vacant
        store's part belongs to the store and has the store's memory `store_noise_autocorr`. A
        manager hired since the last month starts with a fresh draw.

        Args:
            t: The month.
        """
        rho_store = self.generator_params.errors.store_noise_autocorr
        rho = self.generator_params.errors.manager_noise_autocorr
        old = self._n_noise_managers
        z_managers = self.rng.standard_normal(self.n_managers)
        z_stores = self.rng.standard_normal(self.vacant_noise.size)
        if t == 0:
            self.vacant_noise = z_stores
        else:
            self.vacant_noise = rho_store * self.vacant_noise + np.sqrt(1.0 - rho_store**2) * z_stores
        self.shared_noise[:old] = rho * self.shared_noise[:old] + np.sqrt(1.0 - rho**2) * z_managers[:old]
        self.shared_noise[old : self.n_managers] = z_managers[old:]
        self._n_noise_managers = self.n_managers

    def compute_output(self, t: int) -> None:
        """Compute log output of month t and record the month.

        Args:
            t: The month.
        """
        filled = self.managers >= 0
        i = np.where(filled, self.managers, 0)
        share = np.where(filled, self.shares, 1.0)
        theta, delta, bend = part_time_terms(self.generator_params, share, self._compute_z(i))
        b = self.generator_params.part_time.sd_part_time_ability * self.zb[i]

        base = self.fixed_data.psi + self.fixed_data.trend * t + self.fixed_data.tau[t]
        signal = np.where(
            filled,
            base + theta * self.m[i] + delta + (1.0 - share) * b + bend,
            base + self.generator_params.vacancy_level(),
        )

        e = self.fixed_data.e[t]
        fraction = self.generator_params.errors.manager_noise_fraction
        if fraction > 0:
            self._update_shared_noise(t)
            # a vacant row has no manager: it takes its store's own part
            shared = np.where(filled, self.shared_noise[i], self.vacant_noise)
            e = np.sqrt(1.0 - fraction) * e + np.sqrt(fraction) * shared
        eps = self.fixed_data.noise_sd * e

        self.managers_hist[t] = self.managers
        self.shares_hist[t] = share
        self.signals_hist[t] = signal
        self.eps_hist[t] = eps
        self.y_hist[t] = signal + eps
        np.add.at(self.full_time_rows, self.managers[filled & (self.shares >= 1.0)], 1)

    def step(self, t: int) -> None:
        """Run month t: leave, replace, fill, swap, sharing events, output (a coding choice for
        the order).

        Args:
            t: The month, at least 1.
        """
        self.touched[:] = False
        self.leave()
        self.replace()
        self.fill()
        self.swap()
        self.sharing(t)
        self.compute_output(t)

    def run(self) -> None:
        """Run month 0 and all later months."""
        self.start()
        for t in range(1, self.generator_params.scale.n_periods):
            self.step(t)


def _uuids(n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw `n` version-4 UUID strings from the seeded generator.

    Args:
        n:
            Number of draws
        rng:
            Random generator
    Returns:
        Version-4 UUIDs.
    """
    raw = rng.bytes(16 * n)
    return np.array([str(uuid.UUID(bytes=raw[16 * k : 16 * k + 16], version=4)) for k in range(n)], dtype=object)


def build_panel(
    generator_params: params.GeneratorParams,
    rng: np.random.Generator,
    geography_data: data.GeographyData,
    fixed_data: data.FixedData,
    simulation: Simulation,
) -> pd.DataFrame:
    """Assemble the data frame from ran simulation.

    Args:
        generator_params:
            Generation parameters.
        rng:
            Random generator in the state after the simulation. It is not advanced.
        geography_data:
            Geography data.
        fixed_data:
            Fixed numbers data.
        simulation:
            A finished simulation.

    Returns:
        The panel dataframe.
    """
    n_stores = generator_params.scale.n_stores
    n_periods = generator_params.scale.n_periods

    # AICODE-NOTE: draw ids from a copy, so build_panel does not advance the caller's `rng` and a
    # repeated call (a re-run notebook cell) gives the same panel as `generate`
    rng = copy.deepcopy(rng)
    store_uuid = _uuids(n_stores, rng)
    manager_uuid = np.concatenate(
        [_uuids(simulation.n_managers, rng), [config.VACANT_MANAGER]],
    )  # index -1 is the vacant id
    mgr = simulation.managers_hist.T.ravel()  # store-major rows
    share = simulation.shares_hist.T.ravel()
    store = np.repeat(np.arange(n_stores), n_periods)
    period = np.tile(np.arange(n_periods), n_stores)
    filled = mgr >= 0
    i = np.where(filled, mgr, 0)
    theta, delta, bend = part_time_terms(generator_params, share, simulation._compute_z(i))
    n_m = max(simulation.n_managers, 1)
    cs_store, _ = graphs.connected_sets(store[filled], mgr[filled], n_stores, n_m)
    ft = filled & (share >= 1.0)
    ft_store, _ = graphs.connected_sets(store[ft], mgr[ft], n_stores, n_m)
    panel = pd.DataFrame(
        {
            "store": store_uuid[store],
            "manager": manager_uuid[mgr],  # the vacant rows have index -1
            "period": period.astype(np.int32),
            "share": share,
            "store_x_km": geography_data.xy[store, 0],
            "store_y_km": geography_data.xy[store, 1],
            "y": simulation.y_hist.T.ravel(),
            "y_signal": simulation.signals_hist.T.ravel(),
            "connected_set": cs_store[store],
            "fulltime_connected_set": np.where(ft, ft_store[store], -1).astype(np.int32),
            "true_store_fe": fixed_data.psi[store],
            "true_manager_fe": np.where(
                filled,
                simulation.m[i],
                generator_params.vacancy_level(),
            ),
            "true_period_fe": fixed_data.tau[period],
            "true_store_trend": fixed_data.trend[store],
            "true_manager_ability": np.where(
                filled, generator_params.part_time.sd_part_time_ability * simulation.zb[i], 0.0
            ),
            "true_share_weight": theta,
            "true_share_effect": delta,
            "true_bend": bend,
            "true_noise": simulation.eps_hist.T.ravel(),
            "true_noise_sd": fixed_data.noise_sd[store],
        },
    )
    return panel


def generate(generator_params: params.GeneratorParams, seed: int = 0) -> pd.DataFrame:
    """Generate a synthetic panel with known true effects.

    Args:
        generator_params:
            Generation parameters.
        seed:
            Seed of `numpy.random.default_rng`.

    Returns:
        The panel dataframe.
    """
    rng = np.random.default_rng(seed)
    geography_data = make_geography(generator_params, rng)
    fixed_data = draw_store_fixed_data(generator_params, rng)
    simulation = Simulation(generator_params, rng, geography_data, fixed_data)
    simulation.run()
    panel = build_panel(generator_params, rng, geography_data, fixed_data, simulation)
    logger.info(
        "generated %d rows, %d managers, %d failed pairs",
        len(panel),
        simulation.n_managers,
        simulation.failed_pairs,
    )
    return panel
