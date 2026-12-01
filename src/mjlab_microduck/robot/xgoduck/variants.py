"""Robot variants: swap part meshes (and their mass) without editing the XML.

A variant is a folder `variants/<name>/` holding `parts.json` and the part
STLs, already in the part's body frame and in metres (the duckshop web UI,
`tools/duckshop`, writes both). The active variant is `XGODUCK_VARIANT`, else
the name in `variants/ACTIVE`, else none (the stock robot).

`variants/` is tracked, so `train ... --hf-jobs` uploads the active variant
with the source snapshot and the GPU job trains on the same robot.

parts.json:
    {"parts": [{"mesh": "left_ankle", "stl": "left_ankle.stl", "body": "ankle_left",
                "mass": 0.031, "com": [x, y, z],
                "inertia": [ixx, iyy, izz, ixy, ixz, iyz]}],
     "body_mass_delta": {"trunk_base": 0.022},
     "warmstart": {"experiment": "xgoduck_velocity", "file": "warmstart.pt"},
     "rewards": {"move_when_commanded": -3.0}}   # walk task reward weights
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import mujoco

VARIANTS_DIR = Path(__file__).parent / "variants"


def active_name() -> str | None:
    name = os.environ.get("XGODUCK_VARIANT")
    if name is None and (VARIANTS_DIR / "ACTIVE").exists():
        name = (VARIANTS_DIR / "ACTIVE").read_text().strip()
    return name or None


def load(name: str | None = None) -> tuple[Path, dict] | None:
    name = name or active_name()
    if not name:
        return None
    folder = VARIANTS_DIR / name
    cfg_path = folder / "parts.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"variant {name!r}: {cfg_path} not found")
    return folder, json.loads(cfg_path.read_text())


def _mesh_name(mesh: mujoco.MjsMesh) -> str:
    return mesh.name or Path(mesh.file).stem


def apply(spec: mujoco.MjSpec, name: str | None = None) -> mujoco.MjSpec:
    """Point each overridden mesh at the variant's STL and set its body's inertia."""
    loaded = load(name)
    if loaded is None:
        return spec
    folder, cfg = loaded
    meshes = {_mesh_name(m): m for m in spec.meshes}
    for part in cfg.get("parts", []):
        mesh = meshes.get(part["mesh"])
        if mesh is None:
            raise KeyError(f"variant {folder.name}: no mesh {part['mesh']!r} in the robot")
        mesh.name = part["mesh"]  # keep geom.meshname resolving after the file changes
        mesh.file = str((folder / part["stl"]).resolve())
        if "mass" in part:
            body = spec.body(part["body"])
            body.mass = float(part["mass"])
            body.ipos = part["com"]
            body.fullinertia = part["inertia"]
            body.explicitinertial = True
        for site, pos in part.get("sites", {}).items():
            spec.site(site).pos = pos
    # Mass moved between bodies, e.g. the error of a stock part's CAD mass, so the
    # whole robot still weighs what the real one does. Inertia scales with mass.
    for body_name, delta in cfg.get("body_mass_delta", {}).items():
        body = spec.body(body_name)
        k = (body.mass + delta) / body.mass
        body.mass += delta
        body.fullinertia = [v * k for v in body.fullinertia]
        body.inertia = [v * k for v in body.inertia]
    print(f"[variant] {folder.name}: {len(cfg.get('parts', []))} part(s) swapped")
    return spec


def apply_rewards(env_cfg) -> None:
    """Set the walk task's reward weights the variant lists (`"rewards": {term: weight}`)."""
    loaded = load()
    if loaded is None:
        return
    folder, cfg = loaded
    for term, weight in cfg.get("rewards", {}).items():
        env_cfg.rewards[term].weight = float(weight)
        print(f"[variant] {folder.name}: reward {term} weight {weight}")


def install_warmstart(log_root: Path = Path("logs/rsl_rl")) -> None:
    """Copy the variant's warm-start checkpoint where `--agent.load-run _warmstart` finds it."""
    loaded = load()
    if loaded is None:
        return
    folder, cfg = loaded
    ws = cfg.get("warmstart")
    if not ws or not (folder / ws["file"]).exists():
        return
    dst = log_root / ws["experiment"] / "_warmstart" / "model_0.pt"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(folder / ws["file"], dst)
