"""Train, label, and validate the Track B Phase 1 regime classifier."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.event_split import load_frozen_split  # noqa: E402
from src.models.regime_classifier import QRWRegimeClassifier  # noqa: E402
from src.data.artifact_provenance import (  # noqa: E402
    build_feature_provenance,
    feature_cache_is_valid,
    write_feature_provenance,
)
from src.governance.claim_policy import (  # noqa: E402
    claim_fields,
    is_engineering_pass,
)


def fit_event_names(
    available: list[str], manifest_path: Path
) -> tuple[set[str], set[str]]:
    """Return the training events the HMM is allowed to be fitted on.

    Reads the frozen, hash-verified split rather than a name pattern, so an
    edited manifest cannot quietly move a holdout event into the fit. Controls
    inherit their parent crisis's split: a control day matched to a training
    crisis is training-side data, and one matched to a holdout crisis is not.

    Raises rather than falling back to fitting on everything. A silent fallback
    would restore exactly the leak this function exists to close, and it would
    do so on the run where the manifest happened to be missing.

    Returns ``(fit, held_out)`` so the caller can assert they are disjoint
    rather than trusting that this function built them correctly.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"{manifest_path} is missing; run scripts/build_event_split.py first. "
            "Refusing to fit the regime model on every event, which would draw "
            "regime boundaries using holdout data."
        )
    frozen = load_frozen_split(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    allowed = set(frozen["development_train"])
    allowed.update(manifest.get("control_ids", {}).get("development_train", []))
    selected = allowed.intersection(available)
    unknown = [
        name for name in available
        if name not in set().union(*(set(v) for v in frozen.values() if isinstance(v, list)))
        and name not in {
            item
            for ids in manifest.get("control_ids", {}).values()
            for item in ids
        }
    ]
    if unknown:
        raise ValueError(
            f"{len(unknown)} observation events are in no split, so they cannot "
            f"be classified as train or held out: {sorted(unknown)[:5]}"
        )
    return selected, set(available).difference(selected)


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = ROOT / config_path
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError("configuration root must be a mapping")
    return config


def project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


def feature_provenance_identity(
    config: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    paths = config["paths"]
    settings = config["phase1"]
    provenance_path = project_path(
        paths.get(
            "feature_provenance",
            str(Path(paths["features"]).with_suffix(".provenance.json")),
        )
    )
    expected = build_feature_provenance(
        source_manifest=project_path(paths["manifest"]),
        feature_config={
            "qrw_window_minutes": int(settings["qrw_window_minutes"]),
            "coin_sensitivity": float(settings["coin_sensitivity"]),
            "feature_schema_version": str(settings["feature_schema_version"]),
        },
        feature_code_paths=[
            ROOT / "src/models/regime_classifier.py",
            ROOT / "src/models/qrw_core.py",
            ROOT / "src/models/coin_operators.py",
        ],
        source_schema_version="track_b_minute_bars_v1",
    )
    return provenance_path, expected


def run_phase1(
    config: dict[str, Any],
    *,
    rebuild_features: bool = False,
) -> dict[str, Any]:
    paths = config["paths"]
    source = project_path(paths["processed"])
    if not source.exists():
        raise FileNotFoundError(
            f"missing {source}; run scripts/track_b_import_data.py first"
        )
    market_data = pd.read_parquet(source)
    settings = config["phase1"]
    classifier = QRWRegimeClassifier(
        n_regimes=int(settings["n_regimes"]),
        n_iter=int(settings["n_iter"]),
        random_state=int(settings["random_state"]),
    )
    features_path = project_path(paths["features"])
    provenance_path, expected_provenance = feature_provenance_identity(config)
    cache_is_current = feature_cache_is_valid(
        features_path,
        provenance_path,
        expected_provenance,
    )
    if cache_is_current and not rebuild_features:
        observations = pd.read_parquet(features_path)
        print(f"Loaded cached QRW observations from {features_path}")
    else:
        observations = classifier.extract_market_features(
            market_data,
            qrw_window=int(settings["qrw_window_minutes"]),
            coin_sensitivity=float(settings["coin_sensitivity"]),
        )
        features_path.parent.mkdir(parents=True, exist_ok=True)
        observations.to_parquet(features_path, index=False)
        write_feature_provenance(
            provenance_path,
            expected_provenance,
            artifact_path=features_path,
        )
        print(f"Saved QRW observations to {features_path}")
    feature_matrix = observations[list(classifier.FEATURE_NAMES)].to_numpy()
    lengths = observations.groupby("event", sort=False).size().astype(int).tolist()
    fit_stride = int(settings.get("fit_stride_minutes", 1))
    if fit_stride != 1:
        # A strided fit learns a transition matrix at that stride's resolution.
        # Filtering then runs at one-minute resolution, so regime persistence is
        # wrong by the stride factor. Subsampling for speed is only safe if
        # inference is subsampled identically, which it is not here.
        raise ValueError(
            f"phase1.fit_stride_minutes must be 1, got {fit_stride}. A strided "
            "fit produces a transition matrix at the wrong time resolution for "
            "one-minute filtering."
        )
    # Fit on training events only. Baum-Welch is unsupervised, so fitting on
    # everything is not label leakage in the supervised sense, but the regime
    # boundaries would still have been drawn with knowledge of the validation
    # and holdout events' dynamics -- and every downstream early-warning number
    # is computed from those boundaries. Labels for the other splits are then
    # produced by the causal forward filter, which is inference, not fitting.
    fit_events, held_out_events = fit_event_names(
        observations["event"].drop_duplicates().tolist(),
        project_path(
            paths.get("split_manifest", "data/track_b/splits/split_manifest.json")
        ),
    )
    fit_parts = [
        group.iloc[::fit_stride]
        for name, group in observations.groupby("event", sort=False)
        if name in fit_events
    ]
    if not fit_parts:
        raise ValueError(
            "no training events survived the split filter; the HMM would have "
            "nothing to fit on"
        )
    fit_observations = pd.concat(fit_parts, ignore_index=True)
    fit_matrix = fit_observations[list(classifier.FEATURE_NAMES)].to_numpy()
    fit_lengths = [len(part) for part in fit_parts]
    classifier.fit_features(fit_matrix, lengths=fit_lengths)
    print(
        f"HMM fitted on {len(fit_parts)} training events "
        f"({len(fit_observations):,} rows); "
        f"{len(held_out_events)} held-out events are labelled by inference only"
    )
    labels = classifier.filter_features(feature_matrix, lengths=lengths)
    posterior = classifier.filter_proba_features(feature_matrix, lengths=lengths)
    semantic_names = classifier._regime_names(classifier.n_regimes)

    labeled = observations.copy()
    labeled["regime"] = labels
    labeled["inference_mode"] = "causal_forward_filter"
    labeled["confidence"] = posterior.max(axis=1)
    for index, name in enumerate(semantic_names):
        labeled[f"prob_{name.lower()}"] = posterior[:, index]

    labels_path = project_path(paths["labels"])
    labeled.to_parquet(labels_path, index=False)
    classifier.save(project_path(paths["model"]))

    separation = classifier.validate_regime_separation(feature_matrix, labels)
    counts = labeled["regime"].value_counts().to_dict()
    event_counts = (
        labeled.groupby(["event", "regime"], observed=True)
        .size()
        .unstack(fill_value=0)
        .to_dict(orient="index")
    )
    variance_test = separation["variance"]
    variance_p_text = (
        "<2.23e-308"
        if variance_test["p_value"] == 0.0
        else f"{variance_test['p_value']:.6g}"
    )
    monitor = getattr(classifier.model, "monitor_", None)
    hmm_converged = bool(
        getattr(
            classifier.model,
            "converged_",
            getattr(monitor, "converged", False),
        )
    )
    hmm_iterations = int(
        getattr(
            classifier.model,
            "n_iter_",
            getattr(monitor, "iter", settings["n_iter"]),
        )
    )
    checks = {
        "fresh_data_loaded": len(market_data) > 0,
        "hmm_converged": hmm_converged,
        "three_regimes_present": all(
            counts.get(name, 0) > 0 for name in classifier.REGIME_NAMES
        ),
        "posterior_sums_to_one": bool(
            np.allclose(posterior.sum(axis=1), 1.0, atol=1e-8)
        ),
        "finite_features": bool(np.isfinite(feature_matrix).all()),
        "causal_forward_filter": bool(
            labeled["inference_mode"].eq("causal_forward_filter").all()
        ),
        "feature_cache_provenance": feature_cache_is_valid(
            features_path,
            provenance_path,
            expected_provenance,
        ),
        "expected_hmm_backend": classifier.backend
        == str(settings.get("expected_hmm_backend", "native")),
        "fit_resolution_matches_inference": fit_stride == 1,
        # Disjointness, checked against the held-out set rather than against
        # itself: the first version compared fit_events with a subset of
        # itself and could only ever return True.
        "regime_fit_excludes_holdout": bool(
            fit_events and not fit_events.intersection(held_out_events)
        ),
    }
    checkpoint = {
        **claim_fields(
            all(checks.values()),
            validation_scope="regime_fit_on_training_events_only",
        ),
        "backend": classifier.backend,
        "hmm_converged": hmm_converged,
        "hmm_iterations": hmm_iterations,
        "source_rows": len(market_data),
        "observation_rows": len(observations),
        "fit_rows": len(fit_observations),
        "fit_stride_minutes": fit_stride,
        "fit_events": sorted(fit_events),
        "fit_event_count": len(fit_events),
        "held_out_event_count": len(held_out_events),
        "event_lengths": dict(
            zip(observations["event"].drop_duplicates(), lengths, strict=True)
        ),
        "regime_counts": counts,
        "event_regime_counts": event_counts,
        "mean_confidence": float(labeled["confidence"].mean()),
        "separation": separation,
        "separation_scope": "descriptive_cluster_diagnostic_not_validation_gate",
        "inference_mode": "causal_forward_filter",
        "feature_cache_key": expected_provenance["cache_key"],
        "checks": checks,
        "artifacts": {
            "features": str(features_path.relative_to(ROOT)),
            "feature_provenance": str(provenance_path.relative_to(ROOT)),
            "labels": str(labels_path.relative_to(ROOT)),
            "model": str(project_path(paths["model"]).relative_to(ROOT)),
        },
    }
    json_path = project_path(paths["checkpoint_json"])
    markdown_path = project_path(paths["checkpoint"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    check_rows = "\n".join(
        f"| {name} | {'PASS' if passed else 'FAIL'} |"
        for name, passed in checks.items()
    )
    regime_rows = "\n".join(
        f"| {name} | {counts.get(name, 0):,} |"
        for name in classifier.REGIME_NAMES
    )
    markdown_path.write_text(
        f"""# Track B Phase 1 checkpoint

**Engineering status:** {checkpoint['status']}  
**Claim level:** {checkpoint['claim_level']}  
**Predictive validation:** {checkpoint['predictive_validation']}  
**HMM backend:** `{classifier.backend}`  
**HMM convergence:** {hmm_converged} after {checkpoint['hmm_iterations']} iterations  
**Fresh source rows:** {len(market_data):,}  
**QRW observations:** {len(observations):,}  
**HMM fit rows:** {len(fit_observations):,} (stride {fit_stride} minutes)  
**Mean posterior confidence:** {checkpoint['mean_confidence']:.4f}

## Checks

| Check | Result |
|---|---|
{check_rows}

## Regime distribution

| Regime | Rows |
|---|---:|
{regime_rows}

Welch test for QRW variance, NORMAL vs CRISIS:
`t={variance_test['t_stat']:.6f}, p={variance_p_text}`. This is a descriptive
cluster diagnostic and is not part of the engineering or validation gate.

The HMM is fitted with independent sequence lengths per historical event, so
no transition is learned across unrelated crisis windows.

This checkpoint verifies engineering behavior on the fitted sample. It does not
establish prospective regime-classification accuracy.
""",
        encoding="utf-8",
    )
    print(markdown_path.read_text(encoding="utf-8"))
    if not is_engineering_pass(checkpoint):
        raise SystemExit(1)
    return checkpoint


def run_tests() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/test_regime_classifier.py",
            "-q",
            "-p",
            "no:cacheprovider",
        ],
        cwd=ROOT,
        check=False,
    )
    if result.returncode:
        raise SystemExit(result.returncode)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/track_b_data.yaml")
    parser.add_argument(
        "--skip-tests", action="store_true", help="skip the Phase 1 unit tests"
    )
    parser.add_argument(
        "--rebuild-features",
        action="store_true",
        help="ignore the QRW feature cache",
    )
    return parser


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args()
    if not args.skip_tests:
        run_tests()
    run_phase1(load_config(args.config), rebuild_features=args.rebuild_features)


if __name__ == "__main__":
    main()
