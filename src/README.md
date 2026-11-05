# Research implementation

Use the task launcher at the repository root instead of choosing a Python file by name:

```bash
python -B run.py list
python -B run.py train --help
```

These two commands display a static catalog and do not import the research pipeline.
To run an authorized research workflow, follow [Research workflow](../docs/RESEARCH_WORKFLOW.md).

| Area | Start here |
|---|---|
| Training and resumption | [stage3_resumable_20261016](stage3_resumable_20261016/) |
| Validation ensemble | [stage3_validation_20261017](stage3_validation_20261017/) |
| Temporal test ensemble | [stage3_test_20261017](stage3_test_20261017/) |
| Clinical metrics and calibration | [stage3_clinical_metrics_20261022](stage3_clinical_metrics_20261022/) |
| Main manuscript figures | [figures](figures/) |
| Explainability | [stage3_xai_20261026](stage3_xai_20261026/) |
| Shared models, preprocessing, outcomes, and episode linkage | [Code map](../docs/CODE_MAP.md) |

The 27 top-level Python modules are shared dependencies, not 27 separate commands to run.
Names such as `smoke`, `audit`, or an earlier stage do not mean that a module is obsolete:
later workflows import functions from them. The code map explains their roles.

Original module names, relative locations, and byte-bound analysis sources are retained for
checkpoint and provenance compatibility. Some comments and source field names remain in
Korean because translating bound source text would change its digest. English usage
documentation is maintained outside those files. This is not an assertion that an actual
checkpoint has been loaded or validated by this cleanup.
