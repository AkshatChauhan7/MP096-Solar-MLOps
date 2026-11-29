# SCSE3040 MLOps Mini Project

- Group ID: G199
- Problem ID: MP096

## Group Members

- S24CSEU1804
- S24CSEU1814
- S24CSEU1786
- S24CSEU1803

## Stage 4 monitoring

Run commands from the repository root using the installed project environment:

For reproducible evaluation, create an isolated environment and install
`requirements-stage4.txt`. It matches the recovered artifact's scikit-learn,
NumPy and SciPy versions; pandas 3.1.1 replaces the yanked pandas 3.0.4 recorded
in the original manifest. The existing environment need not be changed.

```powershell
python -m venv .venv-stage4
.venv-stage4/Scripts/python.exe -m pip install -r requirements-stage4.txt
.venv-stage4/Scripts/Activate.ps1
```

```powershell
python -m src.data_access D:\G199_MP096
python -m src.monitoring --psi-only
python -m pytest
```

Data restoration verifies the existing DVC fingerprints without committing raw
train/later CSVs. `params.yaml` controls monitoring paths and model configuration.
Only training data goes through the existing Stage 2 cleaner; later data is clean.
PSI uses ten equal-width training bins, open outer tails and epsilon 0.0001 for
zero frequencies. The actual P13 lab was not included in the assignment folder.

The recovered artifact directory is configured with a repository-relative path
in `params.yaml`. Restore the shared `mlruns` directory at the repository root.
To relocate registry file paths and run original-v1 monitoring:

```powershell
python -m src.artifact_paths
python -m src.monitoring
```

The loader checks the artifact's run ID against registered version 1. Alternatively,
set `STAGE4_V1_ARTIFACT_DIR` to override `monitoring.model.v1_artifact_dir` in
`params.yaml`. Registry relocation updates only artifact locations for directories
present inside the checkout, retaining original versions, runs, aliases and model
bytes. Its reversible audit is `reports/artifact_relocation.yaml`. There is no
fallback to champion, a new fit, or dummy
predictions. See `reports/stage4_audit.yaml` for prerequisites and existing gaps.

## Stage 4 retraining and finalization

```powershell
# Train/log a real candidate without requiring v1 or changing registry aliases.
python -m src.retraining --retrain-only

# After configuring the original artifact directory, compare and finish.
python -m src.retraining --finalize

# Or retrain and finalize together, once v1 is available.
python -m src.retraining
```

The candidate uses the existing Ridge pipeline with alpha 1.0, fitted on cleaned
train plus the first 70% of later rows after stable date sorting. The final 30%
is reserved for evaluation. Candidate data, model and split fingerprints prevent
using stale results. Later targets are never passed through training typo fixes.
`reports/stage4_candidate.yaml` records the actual run and candidate check MAE.
The candidate artifact is local/ignored; on a fresh checkout, rerun training.

Existing `solar-power-predictor` versions 1 and 2 and its champion alias are
preserved. Finalization creates a separate `solar-power-predictor-stage4`
registry entry: version 1 is a provenance-linked copy of the recovered original
v1 pipeline, and version 2 is the retrained candidate. Only a check MAE at least
12% lower promotes v2; a zero-MAE baseline is kept. Rerunning finalization with
the same candidate reuses these versions. A different candidate requires a new
Stage 4 registry name, so existing versions cannot be silently replaced.

Finalization loads the selected `@champion`, exports `models/model.joblib`, and
writes `predictions/holdout_predictions.csv` with exactly `record_id,prediction`
in original holdout order. It updates the monitoring and tracking fields in the
assignment form. No final output or promotion result is generated while v1 is
missing. The API serves the committed champion export through `app.main:app`.

The actual Stage 4 results are recorded in `reports/stage4_final.yaml` and
`reports/findings.yaml`. The comparison kept original v1; the selected alias is
`models:/solar-power-predictor-stage4@champion`. The versioned export and holdout
CSV can be used without MLflow's artifact store. Registry reproduction requires
the shared ignored `mlruns/` and `mlartifacts/` folders; retain
`models/stage4/candidate.joblib` as well when handing off `--finalize` to a teammate.
All database artifact paths are relative to the checkout. Original model files
and registry versions have not been replaced. `requirements-stage4.txt` pins the
evaluation environment, and the audit report records earlier-stage gaps.

The normal test suite uses synthetic fixtures, including real isolated MLflow
registration and both promotion outcomes. Actual-data integration is opt-in and
uses a temporary copy of the registry and temporary output files:

```powershell
$env:RUN_STAGE4_INTEGRATION = '1'
python -m pytest tests/test_stage4_integration.py -v
```

On Windows, if DVC cannot create its system cache, point that cache inside the
ignored repository cache before using DVC:

```powershell
$env:DVC_SITE_CACHE_DIR = Join-Path $PWD '.dvc/cache/site'
$env:ITERATIVE_DO_NOT_TRACK = '1'
python -m dvc status
```

## Submission service and deployment

Use Python 3.12 and `pip install -r requirements.txt` for the service and CI.
Start the service with `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
`POST /predict` accepts exactly one record with all eight assignment features;
missing fields, extra fields, batch wrappers, age above 30 and negative dust days
are rejected with HTTP 422 before inference. The response retains its
`predictions` list with one value. JSON prediction logs go to stdout.

With the service running, verify every committed holdout prediction and the
validation rules using `python -m scripts.smoke_api`. This needs only the tracked
holdout features and predictions, not private training data or an MLflow server.
CI performs the same check against the built `mp096-api:1.0` container.

Build with `docker build -t mp096-api:1.0 .` and run with
`docker run --rm -p 8000:8000 mp096-api:1.0`. Kubernetes manifests specify four
`mp096-api` replicas and `mp096-svc`, with readiness and liveness health probes.
Container execution needs a running Docker daemon; deployment needs a cluster
with access to this image.

Run Stage 1 with `python -m src.data_checks`; the old
`python -m scripts.run_stage1_checks` command remains available. Unit detection
compares area-wise quartiles against other training areas and clean later data
using explicit conversion factors, ignoring sentinel/missing values. The audit
reports the evidence and computes its conclusion without changing model inputs.
