# VN budget pilot scope

Status: **active engineering pilot**.

The affordable FiinQuant tier and current SSI evidence do not satisfy R2 for
validated VN crisis research. The project therefore keeps R2 closed and opens a
separate, lower-claim lane:

```text
mode: VN_BUDGET_PILOT
claim_level: ENGINEERING_ONLY
predictive_validation: false
r3_allowed: false
r4_allowed: false
```

## Allowed

- Connector smoke tests for SSI and FiinQuant.
- Parser/schema tests against partial SSI 1-minute samples.
- Recent-window FiinQuant 1-minute demo data if credentials allow it.
- One-year daily FiinQuant history for metadata, rough context and UI mock data.
- Live-shadow experiments after a redacted live audit.
- Dashboard and pipeline UX that clearly says `ENGINEERING_ONLY`.

## Not Allowed

- `reports/vn/phase2_quality_checkpoint.json`.
- `reports/vn/phase3_feature_checkpoint.json`.
- Frozen VN event catalog or split manifest.
- Event-level final test.
- Validated research or production claims.
- Historical crisis backtest claims.
- `LIQUIDITY_STRESS` labels from OHLCV-only data.

## Checkpoint

Generate the pilot checkpoint with:

```powershell
python scripts/vn_budget_pilot_checkpoint.py
```

The checkpoint is written to:

```text
reports/vn/budget_pilot_checkpoint.json
```

That report may pass even while R2 is `NO_GO`, but it always keeps `r3_allowed`
and `r4_allowed` false.

## Pilot Run

After the checkpoint passes, build the scoped engineering package with:

```powershell
python scripts/vn_budget_pilot_run.py
```

This writes only pilot-lane artifacts:

```text
data/vn/pilot/ssi_history_probe_summary.csv
reports/vn/pilot/pilot_run.json
```

The run manifest is not a VN2/VN3 checkpoint. It summarizes available SSI probe
evidence and FiinQuant account status for connector, parser and dashboard work.

## Competition Integrity Audit

Before using the VN pilot in a competition/demo, run:

```powershell
python scripts/vn_competition_integrity_audit.py
```

The report is written to:

```text
reports/vn/pilot/competition_integrity.json
```

A passing report means the pilot can be presented only as
`ENGINEERING_DEMO_ONLY`. It explicitly does not establish forecasting accuracy,
validated research, historical crisis-backtest validity or production readiness.

## Competition Brief

Generate the competition-safe brief with:

```powershell
python scripts/vn_competition_brief.py
```

Outputs:

```text
reports/vn/pilot/competition_brief.json
reports/vn/pilot/competition_brief.md
```

The script refuses to run unless the integrity audit is `PASS`.

## Upgrade Path

To return to the original research track, obtain one of:

- a FiinQuant/FiinGroup add-on with at least five years or 1,000 sessions of
  1-minute `VN30F1M` and `VN30`;
- an HNX/VNX/HOSE licensed 1-minute historical archive;
- another licensed vendor export that validates against
  `config/vn_history_route.example.yaml`.

Only then should the project run `promote_vn_history_route.py` and open R3.
