"""Headless check of a walk checkpoint: fixed forward command, report gait stats.

    XGODUCK_VARIANT=clown_100 uv run python tools/duckshop/rollout.py CKPT.pt [--vx 0.3] [--seconds 6]

Prints forward speed, step frequency (from the hip-roll targets) and how far the
legs swing, which tells a real gait from a lean-and-wait pose.
"""

import argparse
from dataclasses import asdict

import numpy as np
import torch

import mjlab.tasks  # noqa: F401  (registers tasks)
import mjlab_microduck.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

TASK = "Mjlab-Velocity-Flat-XgoDuck"

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--vx", type=float, default=0.3)
ap.add_argument("--seconds", type=float, default=6.0)
ap.add_argument("--envs", type=int, default=1)
ap.add_argument("--train-cfg", action="store_true", help="training randomisation (friction, CoM, pushes)")
ap.add_argument("--reward-param", action="append", default=[], help="term.param=value, e.g. track_linear_velocity.std=0.15")
ap.add_argument("--noise", type=float, default=0.0, help="action noise std, as in training")
args = ap.parse_args()

env_cfg = load_env_cfg(TASK, play=not args.train_cfg)
env_cfg.scene.num_envs = args.envs
for kv in args.reward_param:
    k, v = kv.split("=")
    term, param = k.split(".")
    if param == "weight":
        env_cfg.rewards[term].weight = float(v)
    else:
        env_cfg.rewards[term].params[param] = float(v)
agent_cfg = load_rl_cfg(TASK)
env = ManagerBasedRlEnv(cfg=env_cfg, device="cpu")
venv = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(venv, asdict(agent_cfg), device="cpu")
runner.load(args.ckpt, map_location="cpu")
policy = runner.get_inference_policy(device="cpu")

cmd = env.command_manager.get_term("twist")
robot = env.scene["robot"]
names = robot.joint_names
obs = venv.get_observations()
acts, qs, vxs, zs = [], [], [], []
falls = 0
rew = []
steps = int(args.seconds / env.step_dt)
for i in range(steps):
    for flag in ("is_standing_env", "is_heading_env", "is_world_env"):
        if hasattr(cmd, flag):
            getattr(cmd, flag)[:] = False
    cmd.time_left[:] = 1e9  # no resampling
    cmd.vel_command_b[:] = torch.tensor([args.vx, 0.0, 0.0])
    with torch.no_grad():
        a = policy(obs)
        a = a + args.noise * torch.randn_like(a)
    obs, _, dones, extras = venv.step(a)
    to = extras.get("time_outs", torch.zeros_like(dones))
    rew.append(env.reward_manager._step_reward.mean(0).numpy().copy())
    falls += int((dones.bool() & ~to.bool()).sum())
    acts.append(a[0].numpy().copy())
    qs.append(robot.data.joint_pos[0].numpy().copy())
    vxs.append(robot.data.root_link_lin_vel_b[:, 0].mean().item())
    zs.append(robot.data.root_link_pos_w[0, 2].item())
acts, qs = np.array(acts), np.array(qs)
half = steps // 3  # skip the start
roll = [j for j, n in enumerate(names) if "hip_roll" in n]
sig = qs[half:, roll[0]] - qs[half:, roll[0]].mean()
f = np.fft.rfftfreq(len(sig), env.step_dt)
spec = np.abs(np.fft.rfft(sig))
print(f"ckpt {args.ckpt.split('/')[-1]}  vx cmd {args.vx}")
print(f"  falls {falls} in {args.envs} envs x {args.seconds:.0f} s")
print(f"  mean vx {np.mean(vxs[half:]):.3f} m/s   base z {np.mean(zs[half:]):.3f}..{min(zs):.3f} m")
print(f"  step freq {f[1:][spec[1:].argmax()]:.2f} Hz")
print("  joint swing p2p (deg), target mean (deg):")
for j, n in enumerate(names):
    if "neck" in n or "head" in n:
        continue
    print(f"    {n:18s} {np.degrees(np.ptp(qs[half:, j])):5.1f}   q {np.degrees(qs[half:, j].mean()):6.1f}")
rew = np.array(rew)[half:].mean(0)
print("  reward rate per term (per s):")
for n, v in sorted(zip(env.reward_manager.active_terms, rew), key=lambda x: -abs(x[1])):
    if abs(v) > 1e-3:
        print(f"    {n:22s} {v:7.3f}")
print(f"    {'TOTAL':22s} {rew.sum():7.3f}")
