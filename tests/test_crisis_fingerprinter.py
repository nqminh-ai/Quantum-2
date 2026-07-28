"""Track B Phase 3 fingerprint tests."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.models.crisis_fingerprinter import CrisisFingerprinter


def market_frame(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    obi = np.linspace(0.1, -0.9, n)
    returns = rng.normal(0.0, 0.001, n) + np.minimum(obi, 0.0) * 0.002
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2022-01-01", periods=n, freq="min", tz="UTC"),
            "close": 100.0 * np.exp(np.cumsum(returns)),
            "obi": obi,
            "log_return": returns,
        }
    )


def fingerprint() -> dict:
    return CrisisFingerprinter().extract_fingerprint(
        market_frame(), "test_crisis", {"synthetic": True}, qrw_window=10, max_points=20
    )


def test_fingerprint_has_required_keys() -> None:
    result = fingerprint()
    assert {
        "name",
        "metadata",
        "crisis_signature",
        "precursor_signature",
        "onset_signature",
    } <= result.keys()


def test_amplitude_mean_is_probability() -> None:
    amplitude = np.asarray(fingerprint()["crisis_signature"]["amplitude_mean"])
    assert (amplitude >= 0.0).all()
    assert np.isclose(amplitude.sum(), 1.0)


def test_save_and_load_roundtrip(tmp_path) -> None:
    builder = CrisisFingerprinter()
    result = fingerprint()
    path = builder.save_fingerprint("test_crisis", result, tmp_path)
    loaded = CrisisFingerprinter().load_all_fingerprints(tmp_path)
    assert path.exists()
    assert loaded["test_crisis"] == json.loads(path.read_text(encoding="utf-8"))


def test_cosine_similarity_range() -> None:
    result = fingerprint()
    score = CrisisFingerprinter().compute_similarity(
        np.asarray(result["precursor_signature"]["feature_mean"]), result, "cosine"
    )
    assert 0.0 <= score <= 1.0


def test_identical_features_similarity_one() -> None:
    result = fingerprint()
    features = np.asarray(result["precursor_signature"]["feature_mean"])
    assert np.isclose(CrisisFingerprinter().compute_similarity(features, result), 1.0)


def test_wasserstein_similarity_is_bounded() -> None:
    result = fingerprint()
    features = np.asarray(result["precursor_signature"]["feature_mean"])
    score = CrisisFingerprinter().compute_similarity(features, result, "wasserstein")
    assert 0.0 <= score <= 1.0


def test_combined_similarity_is_weighted() -> None:
    result = fingerprint()
    features = np.asarray(result["precursor_signature"]["feature_mean"]) * 1.2
    builder = CrisisFingerprinter()
    combined = builder.compute_similarity(features, result, "combined")
    expected = 0.6 * builder.compute_similarity(features, result, "cosine")
    expected += 0.4 * builder.compute_similarity(features, result, "wasserstein")
    assert np.isclose(combined, expected)


def test_precursor_signature_is_strictly_pre_onset() -> None:
    """The precursor window must not contain a sample at or after onset."""
    result = fingerprint()
    onset = pd.Timestamp(result["metadata"]["crisis_timestamp"])
    sampled = pd.to_datetime(result["precursor_signature"]["timestamps"], utc=True)
    assert len(sampled) > 0
    assert sampled.max() < onset


def test_crisis_signature_extends_past_onset() -> None:
    """The crisis window must keep the drawdown; a scenario needs the crash."""
    result = fingerprint()
    onset = pd.Timestamp(result["metadata"]["crisis_timestamp"])
    sampled = pd.to_datetime(result["crisis_signature"]["timestamps"], utc=True)
    assert sampled.max() >= onset


def test_two_signatures_differ() -> None:
    """A precursor equal to the crisis signature would mean the split did nothing."""
    result = fingerprint()
    crisis = np.asarray(result["crisis_signature"]["feature_mean"])
    precursor = np.asarray(result["precursor_signature"]["feature_mean"])
    assert not np.allclose(crisis, precursor)


def test_validate_rejects_precursor_leaking_past_onset() -> None:
    """Hand-built fingerprints cannot smuggle post-onset rows into the precursor."""
    result = fingerprint()
    onset = pd.Timestamp(result["metadata"]["crisis_timestamp"])
    leaked = json.loads(json.dumps(result))
    leaked["precursor_signature"]["timestamps"][-1] = (
        onset + pd.Timedelta(minutes=1)
    ).isoformat()
    with pytest.raises(ValueError, match="leak the future"):
        CrisisFingerprinter.validate_fingerprint(leaked)


def test_validate_rejects_legacy_schema_version() -> None:
    """Schema 1 fingerprints carry the leak and must not silently load."""
    legacy = {
        "schema_version": 1,
        "name": "old",
        "metadata": {"crisis_timestamp": "2022-01-01T00:00:00+00:00"},
        "crisis_signature": {},
        "precursor_signature": {},
        "realized": {},
        "onset_signature": {},
        "calibrated_coin": {},
    }
    with pytest.raises(ValueError, match="schema_version"):
        CrisisFingerprinter.validate_fingerprint(legacy)


def test_get_top_similar_crisis_honours_exclude() -> None:
    base = fingerprint()
    other = json.loads(json.dumps(base))
    builder = CrisisFingerprinter()
    builder.fingerprints = {"base": base, "other": other}
    current = np.asarray(base["precursor_signature"]["feature_mean"])
    assert [item["key"] for item in builder.get_top_similar_crisis(current, n=2)] == [
        "base",
        "other",
    ]
    remaining = builder.get_top_similar_crisis(current, n=2, exclude={"base"})
    assert [item["key"] for item in remaining] == ["other"]


def test_top_n_sorted_descending() -> None:
    base = fingerprint()
    shifted = json.loads(json.dumps(base))
    shifted["name"] = "shifted"
    shifted["precursor_signature"]["feature_mean"][0] *= 5.0
    builder = CrisisFingerprinter()
    builder.fingerprints = {"base": base, "shifted": shifted}
    current = np.asarray(base["precursor_signature"]["feature_mean"])
    top = builder.get_top_similar_crisis(current, n=2)
    assert [item["key"] for item in top] == ["base", "shifted"]
    assert top[0]["similarity"] >= top[1]["similarity"]
