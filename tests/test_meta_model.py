"""Tests for labeled_auc (src/meta_model.py).

pipeline.py and breakout_sweep.py passed the whole OOF frame —
including timeout rows whose meta_target is NaN — straight into
roc_auc_score. On the pinned scikit-learn (1.5.2) this raises
'Input y_true contains NaN', and pipeline.py's broad try/except turned
that into a silent no-result run for every primary signal.
"""
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from meta_model import labeled_auc


def _oof(targets, probs):
    return pd.DataFrame({"meta_target": targets, "meta_p": probs})


def test_labeled_auc_drops_nan_timeout_rows():
    oof = _oof([1.0, 0.0, np.nan, 1.0], [0.9, 0.2, 0.8, 0.7])
    expected = roc_auc_score([1, 0, 1], [0.9, 0.2, 0.7])
    assert abs(labeled_auc(oof) - expected) < 1e-12


def test_plain_roc_auc_score_rejects_the_same_input():
    """Documents why the helper exists (regression against sklearn)."""
    oof = _oof([1.0, 0.0, np.nan], [0.9, 0.2, 0.8])
    with pytest.raises(ValueError):
        roc_auc_score(oof["meta_target"], oof["meta_p"])


def test_labeled_auc_raises_on_single_class():
    with pytest.raises(ValueError):
        labeled_auc(_oof([1.0, 1.0], [0.6, 0.7]))


def test_labeled_auc_raises_on_no_labeled_rows():
    with pytest.raises(ValueError):
        labeled_auc(_oof([np.nan, np.nan], [0.6, 0.7]))
