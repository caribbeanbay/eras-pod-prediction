# Release scope and model availability

The repository distributes analysis source, configuration, documentation, and fully synthetic examples. It was registered as a private repository on November 5, 2026. Public visibility and a license for the project's own code have not been decided.

## Included and excluded materials

Included code covers Stage3 training, fixed five-fold ensemble evaluation, clinical metrics, Figures 1–5, XAI, and required shared modules. It does not cover every historical experiment or the complete initial clinical data warehouse extraction and database-construction workflow.

The package excludes patient databases and nursing notes; Registry and preprocessed inputs; patient-level cohort, fold, and label assignments; trained weights and resume states; individual predictions; actual execution logs; study result tables and figures; notebook outputs; and access credentials. The examples are generated in code and are not transformed or deidentified patient records.

## Requests for trained models

Trained weights are not distributed, and this repository does not promise their future availability. Source publication does not require retraining. The available model, training, evaluation, and synthetic-example code can be provided within the repository's access and licensing terms.

Any future decision to distribute a trained model is separate from this source release. A full training checkpoint may contain optimizer/resume state, predictions, configuration, or binding metadata as well as model weights; it should not be treated as a weights-only deployment artifact. Applicable pretrained-model terms are described in [Third-party notices](../THIRD_PARTY_NOTICES.md).

Retraining on changed inputs, choosing a new epoch, or applying new calibration creates a separately identified model version. Preserve the original model and reported results. Select and fix any new version using Validation, then evaluate it separately; do not use Test results to select the change or claim equivalence to the original model without evidence.

## Access, licensing, and citation

- **Repository:** [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction). A GitHub account with access permission is currently required.
- **Reviewer access:** must be arranged by the researcher, through repository permission or a source-only archive. A private URL does not by itself establish access.
- **Project license:** undecided. No MIT or other license grant is implied by the repository's existence or possible future visibility.
- **Patient data:** not distributed. Do not describe the data as available on request when no such access arrangement has been established.
- **Citation:** use actual manuscript details, release tags, and DOI information only after they are available.

The partial original-run environment record appears in [Environment](ENVIRONMENT.md). Private input contracts and source/checkpoint compatibility limits appear in [Research workflow](RESEARCH_WORKFLOW.md). These documents describe the supplied code and its limits without introducing additional study-design or institutional-approval requirements.
