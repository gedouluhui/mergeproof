# Changelog

## 0.2.2 — 2026-11-30

- Refuse existing report destinations by default, add explicit `verify --force`, and stage JSON/HTML publication with backups, reverse rollback and structured recovery filenames. Preserve concurrently replaced destinations during rollback and document that publication is not crash-atomic.
- Align public governance, bilingual quickstarts, issue templates, and documentation validation.
- Bound cumulative input bytes, tensor elements, logical reads and wall-clock work, with fail-closed `total_budget` findings and report configuration.
- Verify descriptor-backed private snapshots with one capture per physical source identity, exact safetensors metadata validation, actual read accounting and final post-cleanup budget checks.
- Enforce exact wheel/sdist module and metadata allowlists, RECORD hashes, safe member types/sizes, external installation provenance and no checkout-local installed artifacts.

## Unreleased

- Add `mergeproof manifest` to derive standard Linear LoRA targets and alpha/rank from a PEFT `adapter_config.json` plus safetensors or JSON base/adapter inventories. Reject ambiguous mappings, regex targeting, rank drift and unsupported variants without guessing; publish generated manifests atomically with explicit `--force` replacement.
- Exercise generated manifests against real PEFT merges at ranks 1/4/8, including wrong-alpha, swapped-target and unchanged-base controls, and run the full CI gate for `v*` tags.

## 0.2.1 — 2026-11-29

- Bind repeated input pathnames and hard-link aliases to one preflight/capture identity; use named stat fields and revalidate every alias before and after snapshot capture.
- Clamp path and descriptor reads to the remaining logical-read budget, charge every byte actually read, and prevent cleanup failures from replacing the original snapshot error.
- Validate sdist metadata/build configuration, strict ASCII metadata headers, unique wheel fields/tags, RECORD hashes and Python 3.10 `tomli` compatibility.
- Cap each snapshot copy at its pre-opened size and bound archive member counts with linear duplicate tracking.
- Verify 102 source tests on Windows/Python 3.12.3; installed-wheel, PEFT and hosted CI evidence are recorded separately.

## 0.2.0 — 2026-11-19

- Replace rounded/compensated PASS decisions with outward-rounded intervals and a bounded exact-rational fallback; cancellation and rounded-subtraction false PASS regressions fail closed.

## 0.1.0

- Current source version. Publication status and supported environments are documented in [README.md](README.md).
