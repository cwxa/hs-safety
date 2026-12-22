# Changelog

This project uses Semantic Versioning. Research results are tied to the recorded configuration, data revisions and seeds.

## [Unreleased]

## [0.2.0] - 2026-12-22

### Added

- Compare response and prompt-group false alarms with the risk audit.
- Decompose cross-source recall and false-positive gaps by response length.
- Calibrate scores by observed position and evaluate cross-encoder ridge priors in a few-shot study.
- Report accuracy and balanced accuracy alongside budgeted recall and false-positive rates.

### Changed

- Link both A4 papers to the versioned reproduction guide and aggregate results.
- Document how to regenerate both sets of trajectories before adapting a detector.
- Keep external and incremental replay evidence in their respective report sections across wording changes.

## [0.1.0] - 2026-11-04

### Added

- Frozen causal hidden-state extraction, train-only incremental PCA and dynamic feature construction.
- TF–IDF, static/history linear probes, MLP and GRU comparisons with response-balanced supervision.
- Independent sequence-level calibration, paired group bootstrap and external-source evaluation.
- Incremental buffer–check–release demonstration and offline/KV alignment checks.
- Completed two-backbone, three-seed research artifacts and bilingual IEEEtran papers.
- Public source export, citation metadata, third-party notices and Linux/Windows offline CI.
