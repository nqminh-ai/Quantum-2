# Track B claim policy

Checkpoint status and research claim are separate fields. Passing software,
schema and dashboard checks does not establish forecasting accuracy.

## Status fields

| Field | Allowed values | Meaning |
|---|---|---|
| `status` | `ENGINEERING_PASS`, `ENGINEERING_FAIL` | Whether declared engineering checks pass |
| `claim_level` | See levels below | Strongest conclusion supported by evidence |
| `predictive_validation` | Boolean | Whether an audited untouched test supports predictive claims |
| `validation_scope` | Versioned string | Scope of evidence used by the checkpoint |

## Claim levels

| Level | Allowed statement |
|---|---|
| `ENGINEERING_ONLY` | Components run and satisfy engineering contracts |
| `EXPLORATORY_RESEARCH` | Historical/in-sample patterns are exploratory |
| `VALIDATED_RESEARCH` | Frozen model evaluated once on an untouched event-level test |
| `PRODUCTION_CANDIDATE` | Validated research plus operational, monitoring and governance gates |

`VALIDATED_RESEARCH` and `PRODUCTION_CANDIDATE` require
`predictive_validation=true`. The shared claim-policy code rejects those levels
without the evidence flag.

## Current BTC prototype

- Engineering status may be `ENGINEERING_PASS`.
- Claim level is capped at `EXPLORATORY_RESEARCH`.
- Predictive validation is `false`.
- Recall, lead time and false-positive numbers must be described as in-sample
  replay diagnostics, not prospective performance.

The cap remains until causal prefix tests, event-level chronological splits,
train-only fingerprints, fair baselines and an untouched final test all pass.

## VN promotion requirements

Promotion to `VALIDATED_RESEARCH` requires immutable evidence for:

1. causal feature and online-inference prefix invariance;
2. no event overlap between train, validation and test;
3. frozen scaler, model, fingerprint library and alert policy hashes;
4. final-test event results, misses and false-alert episodes;
5. fair non-QRW baseline comparison with event-level uncertainty.

Production promotion additionally requires clean rebuild, CI, live-data failure
handling, monitoring, licensing and rollback evidence.
