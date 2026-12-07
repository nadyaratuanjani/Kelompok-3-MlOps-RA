"""Unit tests for K6 monitoring triggers and K7 promotion gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.monitoring.monitor import calculate_psi, evaluate_trigger_rules  # noqa: E402
from src.monitoring.retrain import should_promote_challenger  # noqa: E402


def test_calculate_psi_stable_vs_drifted() -> None:
    rng = np.random.default_rng(42)
    ref_num = pd.Series(rng.normal(38, 8, 2000))
    same_num = pd.Series(rng.normal(38, 8, 2000))
    shifted_num = pd.Series(rng.normal(25, 6, 2000))

    assert calculate_psi(ref_num, same_num) < 0.05
    assert calculate_psi(ref_num, shifted_num) >= 0.20

    ref_cat = pd.Series(["cabang"] * 600 + ["agen"] * 250 + ["daring"] * 150)
    cur_cat = pd.Series(["cabang"] * 350 + ["agen"] * 250 + ["daring"] * 400)
    assert calculate_psi(ref_cat, cur_cat) >= 0.20


def test_evaluate_trigger_rules() -> None:
    stable_psi = {"usia": 0.04, "kanal": 0.08}
    ref_m = {"recall": 0.72, "f1": 0.56, "roc_auc": 0.80}
    cur_m_ok = {"recall": 0.70, "f1": 0.54, "roc_auc": 0.79}

    triggered, reasons = evaluate_trigger_rules(stable_psi, ref_m, cur_m_ok)
    assert triggered is False
    assert reasons == []

    triggered_psi, reasons_psi = evaluate_trigger_rules({"kanal": 0.2218}, ref_m, cur_m_ok)
    assert triggered_psi is True
    assert any("PSI" in r for r in reasons_psi)

    cur_m_drop = {"recall": 0.65, "f1": 0.49, "roc_auc": 0.76}
    triggered_drop, reasons_drop = evaluate_trigger_rules(stable_psi, ref_m, cur_m_drop)
    assert triggered_drop is True
    assert len(reasons_drop) == 2


def test_should_promote_challenger() -> None:
    v1 = {"recall": 0.68, "f1": 0.52, "roc_auc": 0.78}
    v2_better = {"recall": 0.72, "f1": 0.55, "roc_auc": 0.81}
    v2_worse_f1 = {"recall": 0.73, "f1": 0.50, "roc_auc": 0.80}
    v2_below_min = {"recall": 0.62, "f1": 0.53, "roc_auc": 0.79}

    assert should_promote_challenger(v1, v2_better)[0] is True
    assert should_promote_challenger(v1, v2_worse_f1)[0] is False
    assert should_promote_challenger(v1, v2_below_min)[0] is False