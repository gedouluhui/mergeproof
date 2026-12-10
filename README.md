# MergeProof

[![CI](https://github.com/gedouluhui/mergeproof/actions/workflows/ci.yml/badge.svg)](https://github.com/gedouluhui/mergeproof/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/tag/gedouluhui/mergeproof?label=release&sort=semver)](https://github.com/gedouluhui/mergeproof/releases)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://github.com/gedouluhui/mergeproof/blob/main/pyproject.toml)
[![License](https://img.shields.io/github/license/gedouluhui/mergeproof)](LICENSE)
[![OpenSSF Scorecard](https://api.securityscorecards.dev/projects/github.com/gedouluhui/mergeproof/badge)](https://securityscorecards.dev/viewer/?uri=github.com/gedouluhui/mergeproof)


![Recorded terminal session](docs/assets/demo.svg)

*The demo builds a good merge and a deliberately broken one. Re-running `verify` on the broken artifact against the same manifest exits 1; the report is written to disk rather than buried in the terminal. Paths shortened; every other character is the recorded output. Raw transcript: [docs/assets/demo.txt](docs/assets/demo.txt).*

**Did your LoRA reach the right weights? Check the artifacts, not just the merge command.**

MergeProof compares a local base checkpoint, a standard Linear LoRA adapter and a merged checkpoint against an explicit tensor mapping. It checks every declared target and verifies that non-target tensor bytes did not change.

[中文快速说明](README.zh-CN.md)

## Try a real failure in one minute

From a checkout, in your Python environment:

```sh
python -m pip install .
mergeproof demo --output demo
```

Open `demo/bad.html`: the report identifies an adapter update accidentally applied at **twice** its declared scale. `demo/good.html` is the passing control. These results are computed from the generated safetensors files, not recorded answers. No GPU, model download, account or API key is needed. Choose a fresh output directory.

## Check your files

```sh
mergeproof verify --base base.safetensors --adapter adapter.safetensors \
  --merged merged.safetensors --manifest manifest.json \
  --json result.json --html result.html
```

Report destinations must be new by default. If either file already exists, the command returns a structured `ERROR` without changing either report; add `--force` to replace them explicitly. JSON and HTML are fully staged before publication. With `--force`, originals are backed up and restored in reverse publication order if a later write fails. Rollback first verifies the published file identity; a concurrent replacement is preserved rather than deleted or overwritten, and any old-report backup is retained and named in the structured error. If rollback also fails, the error includes a `recovery` list naming each retained backup. This is best-effort exception handling, not crash atomicity: process termination, power loss, interrupts and noncooperating writers are not fully serialized, and concurrent readers can observe the intermediate state between the two file publications.

The manifest is deliberately explicit:
```json
{
  "schema_version": 1,
  "variant": "standard_linear",
  "targets": [
    {"base": "model.layers.0.q_proj.weight", "a": "q.lora_A.weight", "b": "q.lora_B.weight", "alpha": 16}
  ]
}
```

Use the actual tensor keys in **your** files. Rank is derived from A; B must have compatible dimensions. All adapter keys must be used exactly once. Missing targets, extra adapter keys and ambiguous mappings are errors.

### Generate the manifest from PEFT

Instead of transcribing layer names, derive the same explicit manifest from a saved PEFT `adapter_config.json` and the base/adapter tensor inventories:

```sh
mergeproof manifest --config adapter_config.json \
  --base base.safetensors --adapter adapter.safetensors \
  --output manifest.json
```

`--base` and `--adapter` accept safetensors files or JSON objects mapping tensor names to descriptors such as `{"dtype":"F32","shape":[6,8]}` (`data_offsets` is optional). The aliases `--base-inventory` and `--adapter-inventory` make JSON use explicit. Output is atomic and refuses to replace an existing file unless `--force` is supplied.

Generation supports only standard nonquantized Linear LoRA. `target_modules` and rank/alpha pattern keys are literal module suffixes; regex targeting, DoRA, rsLoRA, bias/LoRA-bias updates, modified-base initialization and extra adapter tensors are rejected. `fan_in_fan_out=true` transposed-weight storage, including PEFT `Conv1D` adapters, is unsupported and returns `UNSUPPORTED` rather than interpreting `[in,out]` weights as ordinary `[out,in]` Linear weights. Every selected base `.weight` tensor must resolve to one complete A/B pair; missing selected pairs are errors, while non-selected base tensors are allowed. Rank is checked against each A tensor, and overlapping or ambiguous target/pattern matches are errors rather than guesses. The resulting file uses the schema above and can be passed directly to `verify`.

```python
from mergeproof import verify
report = verify("base.safetensors", "adapter.safetensors", "merged.safetensors", "manifest.json")
assert report["status"] == "PASS", report["findings"]
```

## What the result means

The intended equation is evaluated on the **stored FP32 operands with exact real semantics**. A PASS requires a proof for every declared element under the tolerances you supply:

```
abs((merged - base) - (alpha/r) * (B @ A)) <= atol + rtol * abs((alpha/r) * (B @ A))
```

Each element is first enclosed with outward-rounded float64 intervals (`nextafter`); cancellation or a rounded subtraction cannot silently pass. Elements whose interval straddles the threshold are re-evaluated by an exact rational (`Fraction`) comparison in fixed row-major order under one shared budget, `--max-exact-terms` (default 100000 multiply-add terms; `0` disables the fallback). Budget exhaustion is `INDETERMINATE`, never `PASS`.

Total work is bounded separately from tile memory. The CLI/API accept `--max-total-bytes` (default 8 GiB), `--max-total-elements` (2^31), `--max-total-read-bytes` (24 GiB) and `--max-seconds` (3600). Integer limits must be in `[1, 2^63-1]`; seconds must be finite in `(0, 86400]`. All four inputs, including the manifest, are stat-ed before hashing; oversized or sparse apparent files are refused before allocation. Tensor elements are summed across all three files before tensor reads, including logically shared tensors. Read accounting covers logical snapshot copies, stability rehashes, manifest/header/snapshot validation, conservatively scheduled tensor panels and raw comparisons. It does not measure OS readahead or page cache. Time is checked between bounded chunks/tiles and before final status. Exhaustion returns `ERROR` with a `total_budget` finding, never `PASS`. Limits and observed logical reads are recorded in report config.

Default `atol=1e-6`, `rtol=1e-5`. The relative term scales with the **update**, not the base weight: a huge base must not conceal an absent update. This is a decision procedure for the declared policy, **not** a universal rounding-error bound for all merge backends. Ordinary FP32 rounding can exceed a strict update-relative policy; inspect the witness and choose a justified tolerance rather than blindly relaxing it.

The Neumaier-compensated float64 rank reduction is retained only as a labeled **diagnostic** for the residual column. It never decides a status. Per-target reports also carry `elements_exact`, `elements_certified`, `elements_unresolved`, `exact_terms_used` and `baseline_exclusion`, so coverage is auditable without trusting the headline.

| Status / exit | Meaning |
|---|---|
| PASS / 0 | Every element is certified matched and at least one certifies the unchanged base is outside tolerance. |
| FAIL / 1 | A certified mismatch, changed non-target or nonfinite value was found. |
| ERROR / 2 | Invalid/incomplete input, budget refusal or execution error. |
| INDETERMINATE / 3 | An element remained undecided after the exact budget, or no element distinguishes the merged file from the unchanged base. |
| UNSUPPORTED / 4 | Unsupported variant or dtype. |

Reports contain SHA-256 input fingerprints, per-element certification coverage, residual witnesses and the selected policy. They do not embed checkpoint arrays. A fingerprint identifies bytes; it does not authenticate their origin.

## Using it with PEFT

Build the three artifacts yourself and name their real tensor keys:

```python
from peft import get_peft_model_state_dict

base = {name: value.detach().clone() for name, value in model.state_dict().items()}
# ... wrap with get_peft_model and train ...
adapter = get_peft_model_state_dict(peft_model)              # keys for "a" and "b"
merged = peft_model.merge_and_unload(safe_merge=True).state_dict()
```

Then save each mapping as FP32 safetensors, save the adapter config, and generate the manifest with `mergeproof manifest`. The integration test (`tests/test_peft_integration.py`) and the required runner (`scripts/check_peft_integration.py`) exercise this workflow on a self-made two-target CPU model at ranks 1, 4 and 8: the generated manifest passes the true merge, doubled alpha fails, swapped targets fail and the unchanged base fails. Measured compatibility is PEFT 0.19.1 with torch 2.12.0+cpu; other versions and backends are untested.

## Deliberate limits

- v0.2: **FP32, single-file safetensors, standard nonquantized Linear LoRA only**. Manifest generation accepts safetensors or JSON inventories, but verification still requires the three single-file FP32 safetensors artifacts. No sharded indexes, FP16/BF16, DoRA, rsLoRA, quantization, transposed-weight/Conv1D storage, bias updates, extra trained modules, regex target selection or modified-base initialization semantics.
- This checks an explicit equation. It does not establish which base was used in training, prove model behavior/quality or detect backdoors. `Proof` is a project name, not a formal-verification claim.
- Inputs are captured through open file handles into a private temporary directory before parsing. Source and snapshot are hashed in bounded chunks; device/inode/size/mtime/ctime (where available) and a source stability rehash must agree. Later reads use only snapshot paths, which are identity/byte-validated again before a final status and cleaned on every exit. This prevents ordinary path replacement and modify-then-restore races from mixing verification inputs. It requires temporary disk space equal to the total input size and is lifecycle isolation, not protection against a privileged host mutating private temporary files.
- `--block-size` tiles both matrix dimensions with fixed row-major traversal, so exact-fallback work does not depend on tile size. `--max-working-bytes` (minimum 4096) bounds the conservative estimate of tile and exact-buffer memory and sets streaming/hash buffer sizes. It does **not** cap process RSS, Python/library overhead, metadata or OS file cache. Header size is separately limited. The certified reference can be slower than BLAS; no throughput advantage is claimed.
- Non-target bytes must match exactly, including signed-zero representations. Unsupported and incomplete work does not silently pass.
- HTML/JSON may expose tensor names and filenames. Review before sharing.

## Why another tool?

PEFT's [`safe_merge`](https://huggingface.co/docs/peft/en/package_reference/tuners) checks for NaNs during merging. MergeProof instead independently compares three already-produced artifacts under an explicit contract, using interval certification plus a bounded exact oracle. It complements merge tools; it is not a new merge algorithm.

## Development

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m pip install ".[peft]"
python scripts/check_peft_integration.py   # required gate: missing deps exit nonzero
python -m pip install build==1.2.2.post1 setuptools==77.0.3 wheel==0.45.1
python -m build --no-isolation --sdist --wheel
python scripts/check_distribution.py --sdist dist/mergeproof-0.2.2.tar.gz --wheel dist/mergeproof-0.2.2-py3-none-any.whl
python -m venv /tmp/mergeproof-venv
/tmp/mergeproof-venv/bin/python -m pip install dist/mergeproof-0.2.2-py3-none-any.whl
/tmp/mergeproof-venv/bin/python scripts/check_installed_artifact.py --wheel dist/mergeproof-0.2.2-py3-none-any.whl --workdir /tmp/mergeproof-installed
```

Tests cover manifest derivation from real and JSON inventories, literal target/rank/alpha patterns, ambiguity and unsupported-variant rejection, hand-computed matrices, incorrect scale, swapped same-shaped layers, missing/unused keys, non-target changes, nonfinite values, tile invariance, zero-update ambiguity, exact cancellation and subtraction regressions, exact-budget exhaustion, cumulative byte/element/read/time budgets, real path replacement and modify-then-restore races, snapshot corruption/cleanup, CLI exit codes, safe outputs, HTML escaping, archive safety/source-byte contracts, installed imports/demo and a genuine PEFT merge at ranks 1/4/8 with generated manifests and wrong-alpha/swapped-target controls. See [implementation evidence](docs/IMPLEMENTATION.md). Real-world user adoption and broad checkpoint benchmarks have not been measured.

Bug reports are most useful with a **tiny self-generated** safetensors reproduction and manifest. Do not upload private model weights. AI-assisted implementation; review the code and contract rather than treating authorship or test counts as a correctness guarantee.

MIT. Uses NumPy (BSD-3-Clause) and safetensors (Apache-2.0); their licenses remain applicable.

## Quickstart and support

### Problem
Verify that a local LoRA merge applied the declared update to the right tensors and left non-target bytes unchanged.

### Install
```sh
python -m pip install .
```

### Success
```sh
mergeproof demo --output demo
```
Expected: The generated good control passes and the demo writes inspectable HTML/JSON evidence; exit 0.

### Deliberate failure
```sh
mergeproof verify --base demo/base.safetensors --adapter demo/adapter.safetensors --merged demo/bad.safetensors --manifest demo/manifest.json
```
Expected: The deliberately doubled update is reported as FAIL and exits 1.

### Evidence and coverage boundaries
Evidence includes generated-manifest derivation and rejection controls, hand-computed matrices, incorrect scale, swapped same-shaped layers, missing/unused keys, non-target changes, nonfinite values, tile invariance, zero-update ambiguity, exact cancellation/subtraction, cumulative byte/element/read/time budgets, descriptor-backed immutable snapshots, malformed metadata rejection, archive safety/source-byte contracts, external installed-wheel provenance, and a genuine PEFT merge at ranks 1/4/8 with wrong-alpha and swapped-target controls. Coverage is the explicit FP32 standard Linear LoRA equation, not model behavior or formal verification.

### Support status
Version 0.2.2 supports Python 3.10+ and single-file FP32 safetensors with standard nonquantized Linear LoRA. The documented route is a source checkout. Maintenance is best-effort with no SLA.

### Limitations
Sharded indexes, FP16/BF16, DoRA, rsLoRA, quantization, bias updates, extra modules, and modified-base semantics are unsupported. Hashes identify bytes but do not authenticate origin. Descriptor-backed snapshots prevent ordinary path replacement and same-user path substitution during reads; they do not defend against a privileged host modifying process memory or file descriptors, and they cost temporary disk equal to input size. Cumulative budgets do not cap process RSS.
