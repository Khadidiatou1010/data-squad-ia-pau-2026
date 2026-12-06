"""Explainable physics-informed statistical models for Li-ion SoH forecasting.

Contains causal electrochemical feature extraction, cell-grouped evaluation
reproducing the official protocol, and three parametric/state-space estimators:
    1. PhysicsEBPower: Empirical Bayes shrinkage power-law model.
    2. MechanisticAdditiveMAP: Conjugate Bayesian calendar-cyclic-knee model.
    3. KalmanLogRateSS: Linear-Gaussian log-rate/exponent Kalman filter.
"""

from .physics_features import (
    FEATURE_NAMES,
    OPERANDO_FEATURE_NAMES,
    extract_causal_state,
    extract_cell_arrays,
    fit_huber_ridge,
)
from .model_eb_power import (
    fit as fit_eb_power,
    predict as predict_eb_power,
    predict_interval as predict_interval_eb_power,
    explain_prediction as explain_eb_power,
)
from .model_mechanistic_additive import (
    fit as fit_mechanistic_additive,
    predict as predict_mechanistic_additive,
    predict_interval as predict_interval_mechanistic_additive,
    explain_prediction as explain_mechanistic_additive,
)
from .model_kalman_lograte import (
    fit as fit_kalman_lograte,
    predict as predict_kalman_lograte,
    predict_interval as predict_interval_kalman_lograte,
    explain_prediction as explain_kalman_lograte,
)

__all__ = [
    "FEATURE_NAMES",
    "OPERANDO_FEATURE_NAMES",
    "extract_causal_state",
    "extract_cell_arrays",
    "fit_huber_ridge",
    "fit_eb_power",
    "predict_eb_power",
    "predict_interval_eb_power",
    "explain_eb_power",
    "fit_mechanistic_additive",
    "predict_mechanistic_additive",
    "predict_interval_mechanistic_additive",
    "explain_mechanistic_additive",
    "fit_kalman_lograte",
    "predict_kalman_lograte",
    "predict_interval_kalman_lograte",
    "explain_kalman_lograte",
]
