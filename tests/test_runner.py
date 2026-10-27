"""Runner: output layout, manifest, dry run (login-node-safe path)."""

import json
import re
from pathlib import Path

import pytest

from aqmr.config import load_runspec
from aqmr.runner import main, new_run_dir, run, write_manifest


SPEC_TOML = """
[run]
system = "water"
backend = "pyscf"
method = "b3lyp"
basis = "def2-svp"
stage = "B1"
seed = 7
"""


def test_new_run_dir_naming(tmp_path):
    d = new_run_dir(tmp_path, "B1", "alkane", "octane", 42)
    name = d.name
    assert re.fullmatch(r"aqmr-B1-alkane-octane-\d{8}-42", name)
    assert d.is_dir()


def test_manifest_contents(tmp_path):
    spec = load_runspec(write_toml(tmp_path))
    d = new_run_dir(tmp_path / "runs", "B1", "smoke", "water", spec.seed)
    write_manifest(d, spec, "pyscf", ("knob-x",))
    man = json.loads((d / "manifest.json").read_text())
    assert man["backend"] == "pyscf"
    assert man["backend_unverified"] == ["knob-x"]
    for k in ("python", "numpy", "scipy", "hostname", "pyscf"):
        assert k in man["versions"]
    assert man["spec"]["system"] == "water"


def test_dry_run_zero_calls(tmp_path):
    spec = load_runspec(write_toml(tmp_path))
    out = run(spec, out_root=tmp_path, dry_run=True)
    assert (out / "manifest.json").exists()
    assert (out / "DRY_RUN.txt").exists()
    # no calls log, no report: nothing was computed
    assert not (out / "calls.jsonl").exists()
    assert not (out / "report.json").exists()


def test_main_list_systems(tmp_path, capsys):
    rc = main(["--spec", write_toml(tmp_path), "--list-systems"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "octane" in out and "malonaldehyde_ts" in out


def test_main_dry_run(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rc = main(["--spec", write_toml(tmp_path), "--dry-run",
               "--out-root", "runs"])
    assert rc == 0
    assert list((tmp_path / "runs").iterdir())


def write_toml(tmp_path) -> str:
    p = Path(tmp_path) / "spec.toml"
    p.write_text(SPEC_TOML)
    return str(p)
