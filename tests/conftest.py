"""Shared fixtures.

`contract_r` replaces `paper_analysis.teacher.r_runner.invoke_r` with a stand-in
that keeps the runner's calling contract and staging (input file first, output
directory second; scripts and file arguments copied into a temporary stage;
results written to `out` and copied back). Only the locked-runtime prefix is
omitted, because test machines do not carry the registered portable R. A call
that breaks the contract fails here, as it would with the real runner.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest


def _contract_invoke_r(rscript, script, arguments, *, required=True):
    script = Path(script)
    arguments = [str(value) for value in arguments]
    if len(arguments) < 2:
        raise AssertionError("invoke_r contract: at least an input file and an output directory are required")
    if not Path(arguments[0]).is_file():
        raise AssertionError(f"invoke_r contract: arguments[0] must be an input file, got {arguments[0]!r}")
    output = Path(arguments[1])
    if output.is_file():
        raise AssertionError(f"invoke_r contract: arguments[1] must be the output directory, got a file {output}")
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="contract_r_") as temporary:
        stage = Path(temporary)
        for dependency in script.parent.glob("*.R"):
            shutil.copyfile(dependency, stage / dependency.name)
        staged = list(arguments)
        staged[1] = "out"
        (stage / "out").mkdir()
        for index, value in enumerate(arguments):
            if index == 1 or not value:
                continue
            source = Path(value)
            if source.is_file():
                name = f"input_{index}{source.suffix}"
                shutil.copyfile(source, stage / name)
                staged[index] = name
        result = subprocess.run(["Rscript", script.name, *staged], cwd=stage, capture_output=True, text=True)
        (output / f"{script.stem}_execution.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode != 0:
            raise AssertionError(f"{script.name} failed:\n{result.stdout}\n{result.stderr}")
        for artifact in (stage / "out").iterdir():
            if artifact.is_dir():
                shutil.copytree(artifact, output / artifact.name, dirs_exist_ok=True)
            else:
                shutil.copyfile(artifact, output / artifact.name)
    return True


@pytest.fixture
def contract_r(monkeypatch):
    monkeypatch.setattr("paper_analysis.teacher.r_runner.invoke_r", _contract_invoke_r)
    return _contract_invoke_r
