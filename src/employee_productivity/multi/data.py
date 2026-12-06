"""Data schemas of synthetic data generator."""

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class GeographyData:
    """Data of K Towns and J stores.

    Attributes:
        xy:
            Store coordinates in km, shape (J, 2).
        town:
            Town of every store, shape (J,).
        centre:
            Town centres coordinates, shape (K, 2).
        radius:
            Town radii in km, shape (K,).
        size:
            Number of stores of every town, shape (K,).
    """

    xy: np.ndarray
    town: np.ndarray
    centre: np.ndarray
    radius: np.ndarray
    size: np.ndarray


@dataclasses.dataclass(frozen=True)
class FixedData:
    """The numbers that never change during the simulation.

    Attributes:
        psi:
            Store effects, shape (n_store,).
        trend:
            Store trends, shape (n_store,).
        tau:
            Month effects, shape (n_period,).
        noise_sd:
            Standard deviation of the error of every store, shape (n_store,).
        e:
            Unit-variance errors with within-store dependence, shape (n_period, n_store).
    """

    psi: np.ndarray
    trend: np.ndarray
    tau: np.ndarray
    noise_sd: np.ndarray
    e: np.ndarray
