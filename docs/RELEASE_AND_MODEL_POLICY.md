# Release scope and model requests

This document describes the release scope agreed with the researcher. It does not establish the existence or satisfaction of a separate institutional code-approval policy, and it does not introduce an unverified institutional approval as a new author query.

## Source-code scope

See [the note-scope guide](NOTE_SCOPE.md) for the paired comparison, frozen EXAONE branch, calibration and isolated plotting examples. The package also includes existing Stage 3 training code, five-fold ensemble evaluation, additional clinical metrics, Figure 1-5 and XAI code, and the required shared modules. Its scope matches the README. It does not include the complete clinical data warehouse (CDW) acquisition/database-construction pipeline or every historical experiment.

Patient databases, nursing records, prepared inputs, patient-level cohort/fold/label assignments, stored predictions, checkpoints, actual execution logs, notebook outputs, and connection credentials are excluded. Examples are generated entirely in code; they are not taken from or adapted from real patients. Actual aggregate tables and figures are also not copied into this source package.

## Requests for trained models

The current package is a source-code distribution registered in a Private repository in preparation for a possible public release. Distribution of weights is not promised. Retraining is not necessary merely to release source code. For model requests, first provide information about the available architecture, training/evaluation code, and synthetic examples; any external provision of existing weights is a separate decision.

Retraining after de-identification is one possible future approach, not a mandatory response to every request. Removing patient identifiers or de-identifying data does not, by itself, establish that trained weights are safe to release. The researcher must assess sensitive information in actual input text, checkpoint contents, and possible exposure of training-related information within an authorized environment. Codex does not open actual models or data for that assessment.

Retraining, input changes, new calibration, or new epoch selection must be managed as a model version separate from the original manuscript model. Preserve original models, predictions, and manuscript estimates. Fix any new version using validation criteria and evaluate it separately. Do not choose changes from existing test results or claim unchanged performance without verification.

A complete training checkpoint is not equivalent to a weights-only file. It may contain resume state, optimizer state, predictions, configuration, and provenance/binding information, so it must not be sent directly to a requester. If external provision is approved separately, review the distribution format and KLUE-BERT terms for that release.

## Current access and remaining release decisions

- Repository: [caribbeanbay/eras-pod-prediction](https://github.com/caribbeanbay/eras-pod-prediction). Private registration was completed on November 5, 2026, and registration and visibility were verified through the repository API and README that day. Only GitHub accounts with repository permission can view or clone it.
- Provided material: The analysis source, configuration structure, workflow documentation, and fully synthetic examples described above. Patient data, original weights/resume states, individual predictions, and actual execution logs are excluded.
- Reviewer access: A private repository URL alone does not give reviewers access. If access is needed, the researcher can provide a source-only ZIP through a verified review channel or grant limited repository access to the required accounts. Do not state in the manuscript that access has been arranged before the file is actually provided or access granted.
- License for project-authored code, documentation, and synthetic examples: [PolyForm Noncommercial License 1.0.0](../LICENSE), adopted following the researcher's decision on November 6, 2026. Noncommercial purposes and use by the educational, public-research, health, and other organizations listed in the license are permitted under its terms; use outside the permitted scope requires separate permission. This is not an academic-research-only license and must not be described as OSI-approved open source. Third-party code and models retain their own licenses.
- Historical training-package versions and effective CLI overrides: The researcher checks these against `tools/print_environment.py` output and the configuration recorded during the original run. Current environment output is not proof of the historical environment.
- Full reproduction of the initial raw-data extraction is outside this package's scope. Nonpublic input contracts and omitted dependencies are documented in the research workflow.

The license is applied as stated above, while the repository remains Private. A change to Public visibility is a separate decision. Once public availability is actually established, update the manuscript's Code Availability statement with the public URL and release tag. Do not invent a DOI. Do not promise unavailable patient-data access procedures or provision "upon request."

## References

- JAMIA instructions to authors: https://academic.oup.com/jamia/pages/General_Instructions (accessed November 4, 2026).
- KLUE-BERT model card: https://huggingface.co/klue/bert-base (accessed November 4, 2026).
- NIST, Privacy Attacks in Federated Learning: https://www.nist.gov/blogs/cybersecurity-insights/privacy-attacks-federated-learning (accessed November 4, 2026). This is general technical context for inference of training-related information from models; it is not evidence that such an attack has been demonstrated against this study's models.
