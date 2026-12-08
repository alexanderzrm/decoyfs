"""DecoyFS: decoy-referenced feature selection.

Quick start::

    from decoyfs import DecoySelector
    sel = DecoySelector().fit(X_train, y_train)
    X_small = sel.transform(X_test)
    sel.report_            # audit trail: votes and decoy comparison per feature
"""
from __future__ import annotations

from .bench.models import list_models, register_model, resolve_model, unregister_model
from .compare import compare_selectors
from .controls import list_controls, register_control, unregister_control
from .decoy import DecoySelector
from .metrics import list_metrics, register_metric, unregister_metric
from .policies import list_policies, register_policy, unregister_policy
from .preprocessing import list_preprocessors, register_preprocessor, unregister_preprocessor
from .rankers import list_rankers, register_ranker, unregister_ranker
from .selectors import (BorutaSelector, CVKSelector, ExternalSelector, FixedKSelector, NABFSSelector,
                        list_comparators, make_selector, register_comparator, unregister_comparator)
from .stages import (list_aggregators, list_confirmations, list_stabilities, register_aggregator,
                     register_confirmation, register_stability, unregister_aggregator, unregister_confirmation,
                     unregister_stability)
from .validation import DecoyInputError

__version__ = "0.2.0"


def list_modules():
    """Return ``{module: [registered methods]}`` for the nine pluggable modules of the pipeline."""
    return {
        "1_preprocessing": list_preprocessors(),
        "2_controls": list_controls(),
        "3_rankers": list_rankers(),
        "4_confirmation": list_confirmations(),
        "5_aggregation": list_aggregators(),
        "5b_stability_rule": list_stabilities(),
        "6_policy": list_policies(),
        "7_comparators": list_comparators(),
        "8_models": list_models(),
        "9_metrics": list_metrics(),
    }


__all__ = [
    "DecoySelector", "FixedKSelector", "CVKSelector", "BorutaSelector", "NABFSSelector", "ExternalSelector",
    "compare_selectors", "make_selector", "list_modules", "resolve_model",
    "register_preprocessor", "unregister_preprocessor", "list_preprocessors",
    "register_control", "unregister_control", "list_controls",
    "register_ranker", "unregister_ranker", "list_rankers",
    "register_confirmation", "unregister_confirmation", "list_confirmations",
    "register_aggregator", "unregister_aggregator", "list_aggregators",
    "register_stability", "unregister_stability", "list_stabilities",
    "register_policy", "unregister_policy", "list_policies",
    "register_comparator", "unregister_comparator", "list_comparators",
    "register_model", "unregister_model", "list_models",
    "register_metric", "unregister_metric", "list_metrics",
    "DecoyInputError", "__version__",
]
