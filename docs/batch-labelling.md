# Batch labelling

`python -m aqmr.batch_runner --config CONFIG.toml` computes energy, gradient and Hessian for a list
of geometries and stores them as labels. Templates are in `data/runspecs/batch_*_example.toml`.

## Input

One JSON object per line; coordinates in Å, charge in e:

```json
{"frame_id": "h2o_demo", "split": "train", "Z": [8,1,1], "R_A": [[0,0,0.1173],[0,0.7572,-0.4692],[0,-0.7572,-0.4692]], "Q": 0, "mult": 1}
```

## Configuration

```toml
[input]
frames_jsonl = "frames.jsonl"

[protocol]                     # hashed: any change gives a new protocol and new labels
engine = "gpu4pyscf"           # gpu4pyscf | pyscf | pyscf_wb97mv | r2scan_jax (energy only)
engine_version = "1.8.1"
method = "wb97m-v"
basis = "def2-tzvpd"
spin_form = "RKS"
density_fit = true
auxbasis = "def2-universal-jkfit"
grid_level = 4
nlc_grid_level = 1
conv_tol = 1e-10
conv_tol_grad = 1e-8
grid_response = true
fast_response = "fp32"         # off (default) | fp64 | fp32: aqmr.gpu_response

[path]
kind = "native"                # native (analytic) | fd | energy_only
warm_start = false             # start from the previous frame of the same series

[resources]
total_cores = 24
gpu_ids = [0]                  # several ids with max_workers = number of GPUs run in parallel
max_workers = 1

[output]
root = "runs/my_batch"
dataset_version = "v1"
quality_rules_version = "none"
```

- **Dry run.** `--dry-run` writes the plan and computes nothing.
- **Resuming.** Repeat the same command. Frames that already have a label are skipped.
- **Several GPUs.** With `max_workers > 1` each worker process uses one GPU, large molecules first.
  Only the main process writes files.
- **Several nodes.** `--shard 0/4` … `--shard 3/4` write to `<root>/shard_IofN`. A shard does not see
  labels in the unsharded directory, and there is no merge tool yet.
- **Warm start.** Frames named `<series>_<number>` with the same atoms, charge and spin reuse the
  previous occupied orbitals. If the SCF fails it is repeated from the default guess.
- **Budget.** `[budget] max_native_calls` or `max_gradient_calls` stops the run when used up.
- **Quality rules.** `[quality]` accepts the fields of `aqmr.batch_quality.QualityRules`. Without
  limits, `committed` only means converged and finite.

Several GPUs, sharding and warm start have been checked with stubs, not yet on a real batch.

## Output

```
<root>/batch_manifest.json     configuration and protocol identity
<root>/batch_report.json       status of every frame
<root>/ledger.json             calls and time
<root>/store/labels/<id>/      label.npz and manifest.json
<root>/store/hessians/<id>/    the same arrays with full provenance
```

Arrays: `Z`, `R_bohr`, `E_eh`, `F_eh_bohr`, `gradient`, `H_raw` as computed and `H_sym` symmetrized, in
Hartree and bohr. Use labels with status
`committed`; `quarantined` ones failed a quality rule. Labels from different protocols never share
an identity. Do not mix them in a training set either.

## Finite differences

`kind = "fd"` displaces along the 3N−6 internal directions, adds translations and rotations
exactly, and keeps a few directions back to check the result. The `pyscf_wb97mv` engine needs
[pyscf-wb97mv-fast](https://github.com/Cedrus810/pyscf-wb97mv-fast): set `WB97MV_ROOT`, or
`wb97mv_root` in the protocol, to its checkout.
