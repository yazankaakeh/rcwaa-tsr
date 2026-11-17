import numpy as np
import pytest

from rcwaa.eval.metrics import classification_metrics


def onehot_logits(pred, n, scale=20.0):
    out = np.zeros((len(pred), n))
    out[np.arange(len(pred)), pred] = scale
    return out


def test_known_values():
    y = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    p = np.array([0, 0, 0, 1, 1, 1, 2, 0])
    m = classification_metrics(onehot_logits(p, 4), y, 4)
    assert m["accuracy"] == pytest.approx(6 / 8)
    # recalls: 3/4, 1, 1/2  (class 3 absent -> ignored)
    assert m["balanced_accuracy"] == pytest.approx((0.75 + 1 + 0.5) / 3)
    # precisions: 3/4, 2/3, 1
    f1 = [2 * .75 * .75 / 1.5, 2 * (2 / 3) * 1 / (2 / 3 + 1), 2 * 1 * .5 / 1.5]
    assert m["macro_f1"] == pytest.approx(np.mean(f1))
    assert m["worst_class_recall"] == pytest.approx(0.5)
    assert np.isnan(m["per_class"]["recall"][3])
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == 8 and cm[2, 0] == 1


def test_perfect_confident_is_calibrated():
    y = np.arange(10) % 3
    m = classification_metrics(onehot_logits(y, 3, 50.0), y, 3)
    assert m["accuracy"] == 1.0 and m["ece"] < 1e-6 and m["nll"] < 1e-6
