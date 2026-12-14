"""Optional: runs only when SEMISEG_MODELS points at a folder of model bundles."""
import os

import pytest

MODELS = os.environ.get("SEMISEG_MODELS")


@pytest.mark.skipif(not MODELS, reason="set SEMISEG_MODELS to run model bundle tests")
def test_bundles_load_strict():
    from semiseg.inference.bundle import load_bundles

    bundles = load_bundles(MODELS)
    assert bundles, "no bundles found"
    for b in bundles:
        b.build_predictor(folds=b.default_folds)  # strict state-dict load inside
        assert b.label_map and set(b.label_map.values()) <= {1, 2, 3}
