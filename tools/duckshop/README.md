# Duckshop

Swap any XGO-Duck part for a new STL, check it in MuJoCo, and retrain the walk or get-up policy for it.

```bash
uv run python tools/duckshop/server.py   # http://localhost:8765
```

1. **Part**: pick the mesh to replace (each is one body of `robot_walk.xml` / `robot_allcollisions.xml`) and upload an STL.
2. **Placement**: the new part is drawn on its body (orange) over the stock part (teal), with the robot in its STAND pose. Start from a preset, then nudge with Move/Rotate (body frame). *Body frame, mm* fits an STL exported in the stock mesh's frame. *XGO foot frame (clown_shoes)* fits shoes modelled like `xgoduck_hardware/structure/clown_shoes` (origin on the ankle axis, X toe, Z up, mm). **Auto-align** is a trimmed ICP that fits the surfaces the two parts share, such as the mounting ears, and ignores the rest. It gets within 1–2 mm, so use a preset when you have one.
3. **Mass**: empty scales the stock mass by volume (same print settings as the stock part). Weigh the print and type it in for a better model. COM and inertia come from the mesh.
4. **Save variant**: writes `src/mjlab_microduck/robot/xgoduck/variants/<name>/` (`parts.json`, body-frame STLs in metres, the source STLs, and a CPU copy of the walk checkpoint for warm starts).
5. **Check**: *Open MuJoCo viewer* drops the robot in the native viewer. *Play current walk policy* runs the existing policy on the new robot (CPU, about real time) in the browser at http://localhost:8080.
6. **Train**: *HF Jobs GPU* submits the same job as `train ... --hf-jobs` (L4 by default). The variant travels with the source snapshot (`variants/ACTIVE` is set to it). A warm start resumes from the current walk policy, so about 800 iterations (around 40 min on an L4) is usually enough, against 4000 from scratch. Get-up has no local checkpoint, so it trains from scratch. *This Mac* runs mjlab on the CPU: about 560 env-steps/s, fine for a smoke test and far too slow for a real policy. *Get trained policy* downloads `exported/policy.onnx` from the job's checkpoint repo (or exports the local run) to `xgoduck_runtime_arduino/python/xgoduck_<walk|getup>_<variant>.onnx`. Load it onto the robot with **Upload policy**.

Training without the UI: `XGODUCK_VARIANT=<name> uv run train ...` locally, or put the name in `variants/ACTIVE` for `--hf-jobs`. Empty `ACTIVE` = the stock robot.
