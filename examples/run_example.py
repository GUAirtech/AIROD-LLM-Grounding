#!/usr/bin/env python
"""Run the simulator on the example days (14 buildings x 24 days of Feb / May / Aug / Nov).

  replay  the actions recorded in EnergyPlus for each day -> LLM prediction vs the EnergyPlus record
  habit   a rule policy ("habit": fixed occupant-habit setpoints) -> daily return, HVAC energy, comfort violation

    python examples/run_example.py --weights llm_sim_v4_a100k.safetensors [--mode replay|habit] [--limit 112]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from llm_sim import mdp  # noqa: E402
from llm_sim.data import load_days  # noqa: E402
from llm_sim.env import H, LLMSimEnv  # noqa: E402


def run(env, days, actions, batch):
    """actions (n, 96, 4) physical. Returns per-day return, energy (Wh/m2), comfort (degC*h), predicted zones."""
    ret, energy, comfort, zones = [], [], [], []
    for i in range(0, len(days), batch):
        env.reset(days[i:i + batch])
        B = len(days[i:i + batch])
        r_sum, e_sum, c_sum, zs = np.zeros(B), np.zeros(B), np.zeros(B), []
        for h in range(H):
            _, r, _, info = env.step(actions[i:i + B, h], physical=True)
            r_sum += r
            e_sum += np.clip(info["bld"], 0, None).sum(1) * 0.25
            c_sum += info["v_t"] * info["occ"] * 0.25
            zs.append(info["zone"])
        ret += r_sum.tolist(); energy += e_sum.tolist(); comfort += c_sum.tolist()
        zones.append(np.stack(zs, 1))
    return np.asarray(ret), np.asarray(energy), np.asarray(comfort), np.concatenate(zones)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mode", choices=["replay", "habit"], default="habit")
    ap.add_argument("--limit", type=int, help="only the first N days")
    ap.add_argument("--batch", type=int, default=112)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save", help="write per-day results to this .npz")
    a = ap.parse_args()
    days = load_days()[:a.limit]
    env = LLMSimEnv(a.weights, a.device)
    c = env.c
    acts = np.stack([d["habit_action"] if a.mode == "habit" else np.nan_to_num(d["act"][c - 1:c - 1 + H]) for d in days])
    t0 = time.time()
    ret, energy, comfort, zones = run(env, days, acts, a.batch)
    import torch
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else 0
    print(f"{len(days)} days, {time.time() - t0:.0f} s, peak GPU memory {peak:.1f} GiB")
    print(f"daily return {ret.mean():.3f} | HVAC energy {energy.mean() / 1000:.3f} kWh/m2/day | "
          f"comfort violation {comfort.mean():.3f} degC*h/day")
    if a.mode == "replay":
        truth = np.stack([d["zone"][c:c + H] for d in days])                   # EnergyPlus states after each step
        e_true = np.stack([np.clip(d["bld"][c:c + H], 0, None).sum(-1).sum() * 0.25 for d in days])
        lo, hi = mdp.band(np.stack([d["exo"][c:c + H, 0] for d in days]))
        v_t = (np.maximum(lo[..., None] - truth[..., 0], 0) + np.maximum(truth[..., 0] - hi[..., None], 0)).mean(-1)
        occ = np.stack([np.asarray(d["occ"][c:c + H]).sum(1) > 0 for d in days])
        print(f"EnergyPlus record: HVAC energy {e_true.mean() / 1000:.3f} kWh/m2/day | "
              f"comfort violation {(v_t * occ * 0.25).sum(1).mean():.3f} degC*h/day")
        err = zones - truth
        for j, name in enumerate(["temperature degC", "humidity %", "CO2 ppm"]):
            print(f"  zone {name}: RMSE over the day {np.sqrt((err[..., j] ** 2).mean()):.3f}")
    if a.save:
        np.savez(a.save, building=[d["building"] for d in days], ret=ret, energy_wh_m2=energy, comfort_degh=comfort)


if __name__ == "__main__":
    main()
