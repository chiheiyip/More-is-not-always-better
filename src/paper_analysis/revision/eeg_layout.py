"""Locate the sealed EEG model inputs and analysis contract across run layouts.

The producers place the same files differently:

    fresh run       <run>/10_eeg_denominator_sensitivity/{analysis_contract.json, main_1_45/...}
    formal No-HF    <run>/10_eeg_denominator_sensitivity/main_1_45/...   (copy of audit_models/NoHF_1_45)
                    <run>/audit_models/analysis_contract.json
    eeg-denominator <out>/{analysis_contract.json, A|B|C/...}

A model folder holds trim_{0,5,10,15}s/input.csv and family_factors.csv. The config may
name the run root, its 10_eeg_denominator_sensitivity folder or the model folder itself;
`eeg_analysis_contract` overrides the contract search.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paper_analysis.teacher.state import StageBlockedError

TRIMS = (0, 5, 10, 15)
MODEL_FOLDERS = ("", "main_1_45", "10_eeg_denominator_sensitivity/main_1_45", "audit_models/NoHF_1_45")


def _is_model_folder(folder: Path) -> bool:
    return (folder / "family_factors.csv").is_file() and all(
        (folder / f"trim_{t}s" / "input.csv").is_file() for t in TRIMS)


def resolve_eeg_layout(path: str | Path, contract: str | Path | None = None) -> dict[str, Any]:
    root = Path(path)
    tried = [root / relative if relative else root for relative in MODEL_FOLDERS]
    model = next((folder for folder in tried if _is_model_folder(folder)), None)
    if model is None:
        raise StageBlockedError(
            "No EEG model folder (trim_{0,5,10,15}s/input.csv + family_factors.csv) under "
            f"{root}; looked in: " + ", ".join(str(t) for t in tried))
    if contract:
        contracts = [Path(contract)]
    else:
        contracts = [model / "analysis_contract.json", model.parent / "analysis_contract.json",
                     model.parent.parent / "audit_models" / "analysis_contract.json",
                     model.parent.parent / "analysis_contract.json"]
    found = next((c for c in contracts if c.is_file()), None)
    if found is None:
        raise StageBlockedError("No EEG analysis_contract.json found for " + str(model) + "; looked in: "
                                + ", ".join(str(c) for c in contracts) + " (set eeg_analysis_contract)")
    levels = json.loads(found.read_text(encoding="utf-8")).get("factor_levels")
    if not levels:
        raise StageBlockedError(f"{found} has no factor_levels; it is not an EEG model contract")
    files: dict[str, Any] = {f"trim_{t}": model / f"trim_{t}s" / "input.csv" for t in TRIMS}
    files.update({"family_factors": model / "family_factors.csv", "contract": found})
    layout = ("formal_no_hf" if found.parent.name == "audit_models" else
              "explicit_contract" if contract else "contract_beside_models")
    return {"files": files, "model_dir": model, "layout": layout}
