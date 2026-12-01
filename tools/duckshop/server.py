"""Duckshop: swap XGO-Duck parts, check them in MuJoCo, retrain the policies.

    uv run python tools/duckshop/server.py      # then open http://localhost:8765

Upload an STL for any part, place it on the part's body (presets, nudges or
auto-align), save it as a variant under src/.../xgoduck/variants/<name>/, view
it in the MuJoCo viewer, play the current policy on it, and train a new policy
on Hugging Face Jobs (GPU) or, slowly, on this machine's CPU.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import mujoco
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ROBOT_DIR = ROOT / "src/mjlab_microduck/robot/xgoduck"
ASSETS = ROBOT_DIR / "assets"
VARIANTS = ROBOT_DIR / "variants"
UPLOADS = HERE / "uploads"
LOGS = ROOT / "logs/rsl_rl"
RUNTIME_PY = ROOT.parent / "xgoduck_runtime_arduino/python"
PORT = int(os.environ.get("DUCKSHOP_PORT", 8765))

TASKS = {
    "walk": {"id": "Mjlab-Velocity-Flat-XgoDuck", "experiment": "xgoduck_velocity", "onnx": "xgoduck_walk"},
    "getup": {"id": "Mjlab-StandUp-Flat-XgoDuck", "experiment": "xgoduck_standup", "onnx": "xgoduck_getup"},
}
# Checkpoints a retrain can start from (warm start trains far fewer iterations).
WARMSTART = {"walk": LOGS / "xgoduck_velocity/2026-10-27_22-50-59_xgoduck/model_3999.pt"}

# Part frames of the CAD files in xgoduck_hardware/structure/clown_shoes: origin on
# the ankle axis, X toe, Z up, Y along the axis, mm. Rows map CAD -> ankle body (m).
PRESETS = {
    "left_ankle": {"XGO foot frame (clown_shoes)": [[0, 0, -1e-3, 0], [-1e-3, 0, 0, 0], [0, 1e-3, 0, 0], [0, 0, 0, 1]]},
    "right_ankle": {"XGO foot frame (clown_shoes)": [[0, 0, -1e-3, 0], [1e-3, 0, 0, 0], [0, -1e-3, 0, -0.030], [0, 0, 0, 1]]},
}

# Real (printed) mass of a stock part, when the XML's mass for it is not real:
# swapping it moves the difference into the trunk so the robot keeps its weighed
# mass. Empty now: the XML link masses are sliced (PETG/TPU 15%) plus servos.
STOCK_REAL_G: dict[str, float] = {}

procs: dict[str, subprocess.Popen] = {}


def robot_info() -> dict:
    spec = mujoco.MjSpec.from_file(str(ROBOT_DIR / "scene_walk.xml"))
    model = spec.compile()
    data = mujoco.MjData(model)
    key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, "STAND")
    if key >= 0:
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    parts = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, model.geom_dataid[g])
        b = model.geom_bodyid[g]
        if mesh in parts:
            continue
        parts[mesh] = {
            "mesh": mesh,
            "body": mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b),
            "mass_g": round(float(model.body_mass[b]) * 1000, 1),
            "pos": data.xpos[b].tolist(),
            "quat": data.xquat[b].tolist(),  # w x y z
            "presets": list(PRESETS.get(mesh, {})),
            "stock_real_g": STOCK_REAL_G.get(mesh),
        }
    variants = sorted(p.parent.name for p in VARIANTS.glob("*/parts.json"))
    active = (VARIANTS / "ACTIVE").read_text().strip() if (VARIANTS / "ACTIVE").exists() else ""
    return {"parts": list(parts.values()), "variants": variants, "active": active, "presets": PRESETS}


def load_stl(data: bytes) -> trimesh.Trimesh:
    m = trimesh.load(io.BytesIO(data), file_type="stl", force="mesh")
    m.merge_vertices()
    return m


def auto_align(mesh: str, upload: str, init: list) -> list:
    """Trimmed ICP of the upload onto the stock part, from the UI's current placement.

    Only point pairs closer than a shrinking threshold count, so the features the
    two parts share (the mounting ears and holes) set the fit and the parts of a
    deliberately different shape (a longer toe) are ignored.
    """
    from scipy.spatial import cKDTree

    ref = trimesh.load(ASSETS / f"{mesh}.stl", force="mesh").sample(20000)
    pts = trimesh.load(upload_path(upload, mesh), force="mesh").sample(20000)
    M = np.asarray(init, float)
    tree = cKDTree(ref)
    scale = np.linalg.norm(ref.max(0) - ref.min(0))
    for thr in np.geomspace(0.1 * scale, 0.01 * scale, 40):
        cur = trimesh.transform_points(pts, M)
        d, i = tree.query(cur)
        keep = d < thr
        if keep.sum() < 50:
            break
        A, B = cur[keep], ref[i[keep]]
        ca, cb = A.mean(0), B.mean(0)
        U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        M = step @ M
    return M.tolist()


def upload_path(ident: str, mesh: str) -> Path:
    """An upload id, or `variant:<name>` for a part kept from a loaded variant."""
    if ident.startswith("variant:"):
        return VARIANTS / ident.split(":", 1)[1] / f"{mesh}.source.stl"
    return UPLOADS / f"{ident}.stl"


def save_variant(req: dict) -> dict:
    name = re.sub(r"[^a-z0-9_]+", "_", req["name"].lower()).strip("_")
    if not name:
        raise ValueError("give the variant a name")
    folder = VARIANTS / name
    folder.mkdir(parents=True, exist_ok=True)
    info = {p["mesh"]: p for p in robot_info()["parts"]}
    parts, trunk_delta = [], 0.0
    for p in req["parts"]:
        src = upload_path(p["upload"], p["mesh"])
        m = trimesh.load(src, force="mesh")
        m.apply_transform(np.asarray(p["matrix"], float))
        if np.linalg.det(np.asarray(p["matrix"])[:3, :3]) < 0:
            m.invert()
        stl = f"{p['mesh']}.stl"
        m.export(folder / stl)
        stock = trimesh.load(ASSETS / stl, force="mesh")
        if p.get("mass_g"):
            mass = float(p["mass_g"]) / 1000
        else:  # same print settings as the stock part: mass follows volume
            mass = info[p["mesh"]]["mass_g"] / 1000 * abs(m.volume) / abs(stock.volume)
        real = p.get("stock_real_g") or STOCK_REAL_G.get(p["mesh"])
        if real:
            trunk_delta += (info[p["mesh"]]["mass_g"] - float(real)) / 1000
        m.density = mass / abs(m.volume)
        I = m.moment_inertia
        parts.append({
            "mesh": p["mesh"], "stl": stl, "body": info[p["mesh"]]["body"],
            "mass": round(mass, 6), "com": m.center_mass.round(6).tolist(),
            "inertia": [float(I[0, 0]), float(I[1, 1]), float(I[2, 2]), float(I[0, 1]), float(I[0, 2]), float(I[1, 2])],
            "source": p.get("filename", ""), "matrix": p["matrix"],
        })
        if src != folder / f"{p['mesh']}.source.stl":
            shutil.copyfile(src, folder / f"{p['mesh']}.source.stl")
    cfg = {"parts": parts}
    if abs(trunk_delta) > 1e-6:
        cfg["body_mass_delta"] = {"trunk_base": round(trunk_delta, 6)}
    ws = WARMSTART["walk"]
    shared = VARIANTS / "warmstart_walk.pt"  # one copy for all variants: each HF job uploads every variant
    if ws.exists():
        if not shared.exists():  # CPU-mapped, so it loads on this Mac as well as on the GPU job
            import torch

            torch.save(torch.load(ws, map_location="cpu", weights_only=False), shared)
        cfg["warmstart"] = {"experiment": TASKS["walk"]["experiment"], "file": "../warmstart_walk.pt"}
    (folder / "parts.json").write_text(json.dumps(cfg, indent=1))
    write_scene(name)
    return {"name": name, "parts": [{k: p[k] for k in ("mesh", "mass")} for p in parts], "trunk_delta": trunk_delta}


def write_scene(name: str) -> Path:
    sys.path.insert(0, str(ROBOT_DIR))
    import variants  # noqa: E402  (the same loader the trainer uses)

    spec = mujoco.MjSpec.from_file(str(ROBOT_DIR / "scene_walk.xml"))
    variants.apply(spec, name)
    spec.meshdir = str(ASSETS)  # the file lives in the variant folder
    spec.compile()
    out = VARIANTS / name / "scene_view.xml"
    out.write_text(spec.to_xml())
    return out


def run(key: str, cmd: list[str], log: Path, env: dict | None = None) -> None:
    if key in procs and procs[key].poll() is None:
        raise RuntimeError(f"{key} is already running")
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "w")
    f.write("$ " + " ".join(cmd) + "\n")
    f.flush()
    procs[key] = subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  env={**os.environ, **(env or {})})


def bin_(name: str) -> str:
    return str(Path(sys.executable).parent / name)


def start_train(req: dict) -> dict:
    name, task = req["name"], TASKS[req["task"]]
    (VARIANTS / "ACTIVE").write_text(name + "\n")  # the HF job reads this from the snapshot
    cmd = [bin_("train"), task["id"], "--env.scene.num-envs", str(req["num_envs"]),
           "--agent.max_iterations", str(req["iterations"]), "--agent.run-name", name]
    if req.get("warmstart") and req["task"] in WARMSTART:
        cmd += ["--agent.resume", "True", "--agent.load-run", "_warmstart", "--agent.load-checkpoint", "model_0.pt"]
    if req["target"] == "hf":
        cmd += ["--hf-jobs", "--no-wandb", "--detach", "--flavor", req.get("flavor") or "l4x1",
                "--run-name", f"xgoduck-{req['task']}-{name}".replace("_", "-")]
        if req.get("namespace"):
            cmd += ["--namespace", req["namespace"]]
    else:
        cmd += ["--gpu-ids", "None", "--agent.logger", "tensorboard"]
    run("train", cmd, VARIANTS / name / f"train_{req['task']}.log", {"XGODUCK_VARIANT": name})
    return {"started": " ".join(cmd[1:])}


def fetch_policy(req: dict) -> dict:
    """Get the trained ONNX (HF checkpoint repo or local run) into the runtime repo."""
    name, task = req["name"], TASKS[req["task"]]
    log = (VARIANTS / name / f"train_{req['task']}.log").read_text()
    out = RUNTIME_PY / f"{task['onnx']}_{name}.onnx"
    m = re.search(r"\[ckpt\] checkpoints -> https://huggingface.co/(\S+)", log)
    if m:
        from huggingface_hub import hf_hub_download

        shutil.copyfile(hf_hub_download(m.group(1), "exported/policy.onnx"), out)
    else:
        runs = sorted((LOGS / task["experiment"]).glob(f"*_{name}"))
        if not runs:
            raise FileNotFoundError("no local run for this variant yet")
        ckpt = max(runs[-1].glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
        subprocess.check_call([sys.executable, "scripts/export.py", task["id"], "--checkpoint-file", str(ckpt),
                               "--num-envs", "1", "--onnx-file", str(out)], cwd=ROOT,
                              env={**os.environ, "XGODUCK_VARIANT": name})
    return {"onnx": str(out)}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json", code=200):
        if not isinstance(body, (bytes, bytearray)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send((HERE / "index.html").read_bytes(), "text/html")
            if u.path == "/api/robot":
                return self.send(robot_info())
            if u.path.startswith("/mesh/"):  # /mesh/stock/<mesh> | /mesh/upload/<id> | /mesh/<variant>/<mesh>
                kind, ident = u.path.split("/")[2:4]
                path = {"stock": ASSETS / f"{ident}.stl", "upload": UPLOADS / f"{ident}.stl"}.get(kind, VARIANTS / kind / f"{ident}.stl")
                return self.send(path.read_bytes(), "model/stl")
            if u.path == "/api/variant":
                return self.send(json.loads((VARIANTS / q["name"] / "parts.json").read_text()))
            if u.path == "/api/status":
                logs = {}
                for lp in (VARIANTS / q.get("name", "_")).glob("*.log"):
                    logs[lp.stem] = lp.read_text(errors="replace")[-6000:]
                return self.send({"running": {k: p.poll() is None for k, p in procs.items()}, "logs": logs})
            self.send({"error": "not found"}, code=404)
        except Exception as e:  # report to the page, keep serving
            self.send({"error": f"{type(e).__name__}: {e}"}, code=500)

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        try:
            if u.path == "/api/upload":
                m = load_stl(body)
                UPLOADS.mkdir(exist_ok=True)
                ident = re.sub(r"[^A-Za-z0-9_]+", "_", Path(q.get("filename", "part")).stem) + f"_{os.urandom(3).hex()}"
                m.export(UPLOADS / f"{ident}.stl")
                return self.send({"id": ident, "bounds": m.bounds.tolist(), "volume": float(m.volume), "watertight": bool(m.is_watertight)})
            req = json.loads(body or b"{}")
            if u.path == "/api/align":
                return self.send({"matrix": auto_align(req["mesh"], req["upload"], req["matrix"])})
            if u.path == "/api/save":
                return self.send(save_variant(req))
            if u.path == "/api/activate":
                (VARIANTS / "ACTIVE").write_text(req.get("name", "") + "\n")
                return self.send({"active": req.get("name", "")})
            if u.path == "/api/view":
                scene = write_scene(req["name"])
                subprocess.Popen([sys.executable, "-m", "mujoco.viewer", f"--mjcf={scene}"], cwd=ROOT)
                return self.send({"ok": True})
            if u.path == "/api/play":
                task = TASKS[req["task"]]
                ws = VARIANTS / "warmstart_walk.pt"
                ckpt = req.get("checkpoint") or (str(ws) if req["task"] == "walk" and ws.exists() else "")
                cmd = [bin_("play"), task["id"], "--num-envs", "1", "--device", "cpu", "--viewer", "viser"]
                if ckpt:
                    cmd += ["--checkpoint-file", ckpt]
                run("play", cmd, VARIANTS / req["name"] / "play.log", {"XGODUCK_VARIANT": req["name"]})
                return self.send({"url": "http://localhost:8080"})
            if u.path == "/api/train":
                return self.send(start_train(req))
            if u.path == "/api/stop":
                p = procs.get(req["key"])
                if p and p.poll() is None:
                    p.terminate()
                return self.send({"ok": True})
            if u.path == "/api/fetch":
                return self.send(fetch_policy(req))
            self.send({"error": "not found"}, code=404)
        except Exception as e:
            self.send({"error": f"{type(e).__name__}: {e}"}, code=500)


if __name__ == "__main__":
    VARIANTS.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"duckshop on http://localhost:{PORT}")
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        for p in procs.values():
            if p.poll() is None:
                p.terminate()
