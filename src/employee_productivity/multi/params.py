"""Parameters of the synthetic data generator."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pydantic
from scipy import special

from employee_productivity.multi import config


class _Section(pydantic.BaseModel):
    """Base of every parameter model: unknown fields are an error."""

    # AICODE-NOTE: extra="forbid" so a config with a removed or renamed field (the rename of
    # 2026-11-21, C17) fails instead of silently falling back to the default.
    model_config = pydantic.ConfigDict(extra="forbid")


class ScaleParams(_Section):
    """Size of the panel.

    Attributes:
        n_stores:
            Number of stores; every store has a row in every period (balanced panel).
        n_periods:
            Number of periods (months).
    """

    n_stores: int = pydantic.Field(1000, ge=20, le=50_000)
    n_periods: int = pydantic.Field(36, ge=6, le=240)


class GeographyParams(_Section):
    """Towns and store positions.

    Attributes:
        mean_stores_per_town:
            Mean number of stores in a town.
        sd_log_town_size:
            Sd of the log town size (log-normal), which splits the stores between towns.
        mean_town_radius_km:
            Radius of a town with `mean_stores_per_town` stores; sets the scale of all radii.
        town_radius_exponent:
            Radius grows like size ** exponent, so density grows like size ** (1 - 2 * exponent).
            0 = all towns the same radius; below 0.5 bigger towns are denser.
        mean_town_gap_km:
            Mean empty gap between a town and the earlier town it is placed next to.
        sd_town_gap_km:
            Sd of that gap (log-normal).
    """

    mean_stores_per_town: float = pydantic.Field(100.0, ge=5.0, le=50_000.0)
    sd_log_town_size: float = pydantic.Field(1.0, ge=0.0, le=2.0)
    mean_town_radius_km: float = pydantic.Field(15.0, gt=0.0, le=500.0)
    town_radius_exponent: float = pydantic.Field(1.0 / 3.0, ge=0.0, le=1.0)
    mean_town_gap_km: float = pydantic.Field(40.0, gt=0.0, le=5_000.0)
    sd_town_gap_km: float = pydantic.Field(30.0, ge=0.0, le=5_000.0)


class EffectsParams(_Section):
    """Distribution of the true effects.

    Attributes:
        sd_store_effect:
            Sd of the store effects `psi` (normal, mean 0).
        sd_manager_effect:
            Sd of the manager effects `m` (normal).
        mean_manager_effect:
            Mean level `m_bar` of the manager effects. Only differences have meaning. Kept non-zero
            on purpose: at 0, `delta_s` almost equals the change of log output at the share and a
            forgotten conversion would go unnoticed.
        store_manager_corr:
            Correlation `c` between a store effect and the effect of a manager sent to it.
            0 = random assignment.
        sd_period_effect:
            Sd of the period effects `tau` (normal); `tau` = 0 in the first period.
        sd_store_trend:
            Sd of the store trends (normal). 0 = off.
    """

    sd_store_effect: float = pydantic.Field(0.35, gt=0.0, le=2.0)
    sd_manager_effect: float = pydantic.Field(0.33, gt=0.0, le=2.0)
    mean_manager_effect: float = pydantic.Field(10.0, ge=-100.0, le=100.0)
    store_manager_corr: float = pydantic.Field(-0.78, ge=-0.97, le=0.97)
    sd_period_effect: float = pydantic.Field(0.03, ge=0.0, le=1.0)
    sd_store_trend: float = pydantic.Field(0.0, ge=0.0, le=0.05)


class ErrorParams(_Section):
    """Distribution of the noise.

    Attributes:
        sd_noise:
            Noise sd `sd(eps)` of the median store.
        store_noise_autocorr:
            AR(1) coefficient of the store's own part of the noise. It stays with the store.
            0 = independent over periods.
        sd_log_noise_sd:
            Spread of the noise sd across stores: the sd of the log of a store's noise sd
            (log-normal around `sd_noise`). 0 = the same for all stores; 0.25 = the middle two
            thirds of stores lie at about 0.78 to 1.28 times the median store.
        manager_noise_fraction:
            Fraction of the noise variance common to all stores of one manager in one period.
            0 = off.
        manager_noise_autocorr:
            AR(1) coefficient of the part common to a manager's stores. It moves with the
            manager. Independent to the store's own memory `store_noise_autocorr`.
            0 = independent over periods.
    """

    sd_noise: float = pydantic.Field(0.15, ge=0.0, le=2.0)
    store_noise_autocorr: float = pydantic.Field(0.5, ge=0.0, le=0.95)
    sd_log_noise_sd: float = pydantic.Field(0.0, ge=0.0, le=1.0)
    manager_noise_fraction: float = pydantic.Field(0.0, ge=0.0, le=0.9)
    manager_noise_autocorr: float = pydantic.Field(0.5, ge=0.0, le=0.95)


class MobilityParams(_Section):
    """Monthly manager events. All probabilities are per store and period.

    Attributes:
        p_leave:
            A filled store loses its manager and stands vacant.
        p_replace:
            A filled store gets a new manager at once.
        p_fill:
            A vacant store gets a manager.
        p_swap:
            A store swaps its manager with another store.
        p_internal_hire:
            An arriving manager comes from another store (which becomes vacant); otherwise he is
            hired from outside.
        move_scale_km:
            Distance scale of moves: a store `d` km away has weight `exp(-d / move_scale_km)`.
            Also the farthest a manager pushed out of a second store moves.
    """

    p_leave: float = pydantic.Field(0.01, ge=0.0, le=0.5)
    p_replace: float = pydantic.Field(0.01, ge=0.0, le=0.5)
    p_fill: float = pydantic.Field(0.5, gt=0.0, le=1.0)
    p_swap: float = pydantic.Field(0.005, ge=0.0, le=0.5)
    p_internal_hire: float = pydantic.Field(0.6, ge=0.0, le=1.0)
    move_scale_km: float = pydantic.Field(40.0, gt=0.0, le=5000.0)


class SharingParams(_Section):
    """Managers who work at two stores. All probabilities are per pair and period.

    The first store is the store whose manager starts to share; the second store is the one he
    adds. The four `_strength` knobs weigh standardised scores, so 5 already makes the choice
    almost fixed.

    Attributes:
        sharer_fraction:
            Fraction of managers who share, reached by the last period.
        start_period:
            First period with sharing.
        time_splits:
            The larger share of a split, in [0.5, 1), mapped to its probability weight. The other
            store gets `1 - share`; a coin decides which store gets the larger share.
        n_past_periods:
            Length of the windows that the start and end choices look at.
        first_store_past_result_strength:
            Choice of the first store on its past result. 0 = off; positive = good stores share.
        first_store_ability_strength:
            Choice of the first store on the manager's part-time ability `b`. 0 = off; positive =
            managers who do well when shared. Stands for an assessment of the manager's ability
            to share.
        second_store_past_result_strength:
            Choice of the second store on its past result. 0 = off; negative = weak stores are
            taken.
        pair_end_result_change_strength:
            Choice of the pairs that end or switch on the change of the first store's result since
            the pair started. 0 = off; negative = worse pairs end. `p_end` and `p_switch` stay the
            average rates, except near -5, where the cap of a probability at 1 makes them a little
            lower.
        min_full_time_periods:
            Full-time periods a manager needs before he can share.
        min_sharing_periods:
            Periods a pair runs before `pair_end_result_change_strength` judges it.
        second_store_max_km:
            Largest distance between the two stores of a pair. Every free store within it is a
            candidate for the second store, with no weight on distance.
        second_store_vacant_weight:
            A vacant store is this many times likelier as second store. 1 = no preference.
        p_end:
            A pair ends: the sharer returns full time to the first store, the second store stands
            vacant.
        p_switch:
            A pair replaces its second store by a new one; the first store is always kept.
    """

    sharer_fraction: float = pydantic.Field(0.25, ge=0.0, le=1.0)
    start_period: int = pydantic.Field(12, ge=1)
    time_splits: dict[float, float] = pydantic.Field(default_factory=lambda: {0.5: 0.65, 0.75: 0.35}, min_length=1)
    n_past_periods: int = pydantic.Field(12, ge=1, le=36)
    first_store_past_result_strength: float = pydantic.Field(0.0, ge=0.0, le=5.0)
    first_store_ability_strength: float = pydantic.Field(0.0, ge=0.0, le=5.0)
    second_store_past_result_strength: float = pydantic.Field(0.0, ge=-5.0, le=0.0)
    pair_end_result_change_strength: float = pydantic.Field(0.0, ge=-5.0, le=0.0)
    min_full_time_periods: int = pydantic.Field(3, ge=0, le=36)
    min_sharing_periods: int = pydantic.Field(3, ge=1, le=36)
    second_store_max_km: float = pydantic.Field(5.0, gt=0.0, le=500.0)
    second_store_vacant_weight: float = pydantic.Field(20.0, ge=1.0, le=100.0)
    p_end: float = pydantic.Field(0.01, ge=0.0, le=0.5)
    p_switch: float = pydantic.Field(0.01, ge=0.0, le=0.5)

    @pydantic.model_validator(mode="after")
    def _time_splits_valid(self) -> SharingParams:
        """Check that every larger share is in [0.5, 1) and every probability weight is positive.

        Returns:
            The validated model.

        Raises:
            ValueError: If a share or a probability weight is out of range.
        """
        if any(not 0.5 <= s < 1.0 for s in self.time_splits) or any(w <= 0.0 for w in self.time_splits.values()):
            raise ValueError("time_splits needs larger shares in [0.5, 1) and positive probability weights")
        return self


class PartTimeParams(_Section):
    """Log output of a store at a share of its manager's time (the three assumptions).

    Attributes:
        share_weight_exponent:
            Assumption 1, `gamma` in `theta_s = s ** gamma`. 1 = the assumption holds; below 1 a
            sharer keeps more than his share of `m`.
        rank_bend:
            Assumption 2, `A`: the manager at rank `u` (0 worst, 1 best) keeps
            `theta_i = s + A * s * (1 - s) * (2u - 1)`. 0 = off; positive = strong managers keep
            more. `|A| <= 1` keeps `theta_i` in [0, 1].
        sd_part_time_ability:
            Assumption 3, sd of the personal part-time ability `b_i` (one draw per manager,
            unrelated to `m`). 0 = off.
        vacancy_departure:
            How far the share effect departs from the vacancy model, one value per share below one:
            `delta_s = (1 - theta_s) * v + vacancy_departure[s]`. 0 = the time away costs the store
            as much as a vacancy of the same length (the reference); negative = an extra cost of
            running two stores; positive = a smaller loss. The same for every manager.
        vacancy_gap:
            A store without a manager has level `v = mean_manager_effect - vacancy_gap`.
    """

    share_weight_exponent: float = pydantic.Field(1.0, ge=0.0, le=4.0)
    rank_bend: float = pydantic.Field(0.0, ge=-1.0, le=1.0)
    sd_part_time_ability: float = pydantic.Field(0.0, ge=0.0, le=1.0)
    vacancy_departure: dict[float, float] = pydantic.Field(
        default_factory=lambda: {0.75: 0.0, 0.5: 0.0, 0.25: 0.0},
    )
    vacancy_gap: float = pydantic.Field(0.33, ge=0.0, le=5.0)

    @pydantic.model_validator(mode="after")
    def _vacancy_departure_valid(self) -> PartTimeParams:
        """Check that the shares of `vacancy_departure` are strictly between 0 and 1.

        Returns:
            The validated model.

        Raises:
            ValueError:
                If a share is not in (0, 1); the change at full time is 0 and is not entered.
        """
        if any(not 0.0 < s < 1.0 for s in self.vacancy_departure):
            raise ValueError("vacancy_departure needs shares strictly between 0 and 1 (full time is not entered)")
        return self


class GeneratorParams(_Section):
    """All parameters of the generator.

    Attributes:
        scale:
            Size of the panel.
        geography:
            Towns and store positions.
        effects:
            Effect distributions.
        errors:
            Noise.
        mobility:
            Monthly manager events.
        sharing:
            Managers at two stores.
        part_time:
            Log output at a share of the manager's time.
    """

    scale: ScaleParams = pydantic.Field(default_factory=ScaleParams)
    geography: GeographyParams = pydantic.Field(default_factory=GeographyParams)
    effects: EffectsParams = pydantic.Field(default_factory=EffectsParams)
    part_time: PartTimeParams = pydantic.Field(default_factory=PartTimeParams)
    mobility: MobilityParams = pydantic.Field(default_factory=MobilityParams)
    sharing: SharingParams = pydantic.Field(default_factory=SharingParams)
    errors: ErrorParams = pydantic.Field(default_factory=ErrorParams)

    @pydantic.model_validator(mode="after")
    def _consistent(self) -> GeneratorParams:
        """Check the links between sections.

        Returns:
            The validated model.

        Raises:
            ValueError: If a split share has no `vacancy_departure`, sharing would start after the
                panel, or `p_end + p_switch`, which share one draw, exceeds one.
        """
        missing = [
            s
            for s in self.share_levels()
            if s < 1.0 - config.TOL and not any(math.isclose(s, k) for k in self.part_time.vacancy_departure)
        ]
        if missing:
            raise ValueError(f"vacancy_departure has no value for the shares {missing}")
        sh = self.sharing
        if sh.sharer_fraction > 0 and sh.start_period >= self.scale.n_periods:
            raise ValueError(
                f"sharing.start_period ({sh.start_period}) must be a period of the panel "
                f"(0 to {self.scale.n_periods - 1})",
            )
        if sh.p_end + sh.p_switch > 1.0:
            raise ValueError("p_end + p_switch must not exceed one")
        return self

    def share_levels(self) -> list[float]:
        """Return the shares that can occur, including 1, ascending.

        Returns:
            The sorted distinct shares of the time splits together with 1.
        """
        levels = {1.0}
        for s in self.sharing.time_splits:
            levels.update((round(s, 9), round(1.0 - s, 9)))
        return sorted(levels)

    def theta(self, share: float) -> float:
        """Return the weight `theta_s = s ** gamma` of the manager effect at a share.

        Args:
            share: Share of the manager's time, in (0, 1].

        Returns:
            `theta_s`; 1 at full time.
        """
        return float(share) ** self.part_time.share_weight_exponent

    def delta(self, share: float) -> float:
        """Return `delta_s = (1 - theta_s) * v + vacancy_departure[s]`, `v` the vacancy level.

        Args:
            share: Share of the manager's time, in (0, 1].

        Returns:
            `delta_s`; 0 at full time.

        Raises:
            ValueError: If the share has no `vacancy_departure`.
        """
        if share >= 1.0 - config.TOL:
            return 0.0
        for key, value in self.part_time.vacancy_departure.items():
            if math.isclose(key, share, abs_tol=config.TOL):
                return (1.0 - self.theta(share)) * self.vacancy_level() + value
        raise ValueError(f"vacancy_departure has no value for the share {share}")

    def vacancy_level(self) -> float:
        """Return the level `v = m_bar - vacancy_gap` of a store without a manager.

        Returns:
            The vacancy level `v` (`alpha_0` in the thesis).
        """
        return self.effects.mean_manager_effect - self.part_time.vacancy_gap

    def bend(self, share: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Return the assumption-2 term of log output, `x * (theta_i - s) - const`, `x = sd_m * z`.

        `theta_i = s + A * s * (1 - s) * (2 * Phi(z) - 1)` depends on the manager's rank
        `Phi(z)`. For `z` standard normal the constant `A * s * (1 - s) * sd_m / sqrt(pi)` makes
        the mean of the term 0, and the term is uncorrelated with `z`, so `delta_s` and `theta_s`
        keep their meaning.

        Args:
            share: Time share of each row, 1 at full time.
            z: Standardised manager level of each row, `(m - m_bar) / sd_m`.

        Returns:
            The term, 0 at full time and when `rank_bend` is 0.
        """
        # AICODE-NOTE: mean and slope are exactly 0 only for all managers drawn from the normal.
        # For the sharers actually present they drift a little; not measured yet.
        amp = self.part_time.rank_bend * share * (1.0 - share) * self.effects.sd_manager_effect
        return amp * (z * (2.0 * special.ndtr(z) - 1.0) - 1.0 / np.sqrt(np.pi))

    def to_json(self, path: Path | None = None) -> str:
        """Serialise the configuration to JSON.

        Args:
            path: If given, the JSON is also written to this file.

        Returns:
            The JSON text.
        """
        text = self.model_dump_json(indent=2)
        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    @classmethod
    def from_json(cls, source: str | Path) -> GeneratorParams:
        """Load a configuration from JSON text or from a file.

        Args:
            source: A `Path` to a JSON file, or a `str` holding the JSON text (a str is never
                read as a path).

        Returns:
            The validated configuration.
        """
        text = source.read_text(encoding="utf-8") if isinstance(source, Path) else source
        return cls.model_validate(json.loads(text))

    def with_updates(self, **sections: dict[str, object]) -> GeneratorParams:
        """Return a copy in which fields of the given sections are replaced.

        Args:
            **sections: `section_name={"field": value}` pairs, e.g.
                `sharing={"sharer_fraction": 0.4}`.

        Returns:
            A new validated configuration.
        """
        data = self.model_dump()
        for name, upd in sections.items():
            data[name].update(upd)
        return GeneratorParams.model_validate(data)
