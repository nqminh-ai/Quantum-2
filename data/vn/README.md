# VN generated and licensed data

This directory is intentionally empty in Git. Runtime layout:

```text
raw/          append-only source bytes and manifests
staged/       source-specific normalized tables
processed/    canonical contracts, continuous futures, index and breadth
features/     causal feature artifacts
events/       versioned event catalogs
splits/       immutable event-level split manifests
pilot/        ENGINEERING_ONLY budget-pilot summaries and recent account data
```

Real market data, API responses and licensed archives must not be committed.
Every raw artifact is content-addressed and must carry a redacted provenance
manifest. R3 import refuses to run unless the R2 feasibility report is `GO`.
R4 additionally requires real `phase2_quality_checkpoint.json` and
`phase3_feature_checkpoint.json` reports to pass every required causal/data
quality check. Budget-pilot artifacts are scoped to connector, parser and
dashboard development only. Readiness tests never create placeholder VN event
catalogs.
