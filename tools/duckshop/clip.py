"""Render a walk checkpoint to an MP4: stand still, then walk forward.

    XGODUCK_VARIANT=clown_100 uv run python tools/duckshop/clip.py CKPT.pt OUT.mp4 \
        [--vx 0.3] [--stand 1.0] [--walk 5.0] [--width 1920 --height 1080]

The sim runs headless (MJWarp on CPU, one env, no randomisation); each control step is
copied into a plain MuJoCo model of the same robot and rendered with a camera that
follows the trunk from the side.
"""

import argparse
from dataclasses import asdict

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

import mjlab.tasks  # noqa: F401
import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-XgoDuck"

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--vx", type=float, default=0.3)
ap.add_argument("--stand", type=float, default=1.0, help="seconds standing before the command")
ap.add_argument("--walk", type=float, default=5.0)
ap.add_argument("--width", type=int, default=1920)
ap.add_argument("--height", type=int, default=1080)
ap.add_argument("--azimuth", type=float, default=150.0, help="180 looks at the front")
ap.add_argument("--elevation", type=float, default=-18.0)
ap.add_argument("--shoe-rgba", default="1 0.85 0 1", help="colour of the feet; '' keeps the mesh colour")
ap.add_argument("--distance", type=float, default=0.55)
args = ap.parse_args()

env_cfg = load_env_cfg(TASK, play=True)
env_cfg.scene.num_envs = 1
agent_cfg = load_rl_cfg(TASK)
env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device="cpu")
runner.load(args.ckpt, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")
cmd = env.command_manager.get_term("twist")

m = env.sim.mj_model
if args.shoe_rgba:
    for b in ("robot/ankle_left", "robot/ankle_right"):
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == m.body(b).id:
                m.geom_matid[g] = -1
                m.geom_rgba[g] = [float(v) for v in args.shoe_rgba.split()]
m.vis.global_.offwidth = max(m.vis.global_.offwidth, args.width)
m.vis.global_.offheight = max(m.vis.global_.offheight, args.height)
d = mujoco.MjData(m)
renderer = mujoco.Renderer(m, args.height, args.width)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = m.body("robot/trunk_base").id
cam.distance, cam.azimuth, cam.elevation = args.distance, args.azimuth, args.elevation
opt = mujoco.MjvOption()

fps = round(1.0 / env.step_dt)
writer = imageio.get_writer(args.out, fps=fps, codec="libx264", quality=9, macro_block_size=8,
                            ffmpeg_params=["-pix_fmt", "yuv420p"])
obs = venv.get_observations()
n_stand, n_walk = int(args.stand * fps), int(args.walk * fps)
for i in range(n_stand + n_walk):
    for flag in ("is_standing_env", "is_heading_env", "is_world_env"):
        if hasattr(cmd, flag):
            getattr(cmd, flag)[:] = False
    cmd.time_left[:] = 1e9
    vx = args.vx if i >= n_stand else 0.0
    cmd.vel_command_b[:] = torch.tensor([vx, 0.0, 0.0])
    with torch.no_grad():
        obs, *_ = venv.step(policy(obs))
    d.qpos[:] = env.sim.data.qpos[0].cpu().numpy()
    mujoco.mj_forward(m, d)
    renderer.update_scene(d, cam, opt)
    writer.append_data(renderer.render())
writer.close()
print(f"wrote {args.out}: {n_stand + n_walk} frames at {fps} fps")
