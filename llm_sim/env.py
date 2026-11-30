"""Batched one-day control episodes on the grounded LLM simulator.

One reset() starts B parallel days (00:00 -> 24:00, 96 steps of 15 min). Weather, calendar and occupants of each day
are given (they do not depend on the actions); the 16 steps before 00:00 are a recorded history. From 00:00 the zone
and building states are predicted by the model and fed back autoregressively, step by step with the agent's actions.
"""
from __future__ import annotations

import numpy as np
import torch

from llm_sim import mdp
from llm_sim.data import EXO, Norm, load_buildings, prompt, tokenize, zone_static
from llm_sim.model import load_model

H = 96
IX = {k: EXO.index(k) for k in EXO}
WEATHER = ["outdoor_temperature", "outdoor_humidity", "direct_solar_radiation", "diffuse_solar_radiation"]
STYLES = ["0", "1", "2", "3", "4"]


class LLMSimEnv:
    """env = LLMSimEnv("llm_sim_v4_a100k.safetensors"); obs = env.reset(days); obs, r, done, info = env.step(u)."""

    def __init__(self, weights, device="cuda", buildings=None, norm=None):
        self.device = device
        self.model, cfg = load_model(weights, device)
        self.tok = self.model.tok
        self.K, self.c = cfg["K"], cfg["history"]
        self.buildings = buildings or load_buildings()
        self.nm = nm = norm or Norm()
        t = lambda x: torch.tensor(np.asarray(x), device=device).float()  # noqa: E731
        self.z_mu, self.z_sd, self.b_mu, self.b_sd, self.dz_sd, self.db_sd = (
            t(nm[k]) for k in ("zone_mu", "zone_sd", "bld_mu", "bld_sd", "dz_sd", "db_sd"))

    def reset(self, days, styles=None):
        """days: list of dicts (llm_sim.data.load_days format). styles: description style per day ("0".."4"; default:
        cycled over the batch). Returns obs (B, mdp.OBS_DIM)."""
        nm, c = self.nm, self.c
        self.h = 0
        ex_l, ac_l, zo_l, bl_l, st_l, self.info = [], [], [], [], [], []
        for d in days:
            bd = self.buildings[d["building"]]
            assert len(d["exo"]) == c + H, f"a day needs {c} history + {H} rows"
            mask = np.asarray(bd["action_mask"], np.float32)
            raw = np.asarray(d["act"], np.float32).copy()
            raw[:, mask == 0] = np.nan
            an = np.nan_to_num((raw - nm["act_mu"]) / nm["act_sd"]) * mask
            ac_l.append(np.concatenate([an, np.broadcast_to(mask, an.shape)], -1))
            ex_l.append((d["exo"] - nm["exo_mu"]) / nm["exo_sd"])
            zo_l.append((d["zone"] - nm["zone_mu"]) / nm["zone_sd"])
            bl_l.append((d["bld"] - nm["bld_mu"]) / nm["bld_sd"])
            st_l.append((np.asarray([zone_static(z) for z in bd["zones"]], np.float32) - nm["st_mu"]) / nm["st_sd"])
            self.info.append(dict(exo=d["exo"][c - 1:], occ=np.asarray(d["occ"])[c - 1:].sum(1), zone0=d["zone"][c - 1],
                                  bld0=d["bld"][c - 1], low=np.asarray(bd["action_low"], np.float32),
                                  high=np.asarray(bd["action_high"], np.float32), mask=mask, area=bd["area_m2"],
                                  rated=bd["rated_w"], occ_design=bd["design_occupants"], has_gas=float(bd["has_gas"]),
                                  prev_act=d["act"][c - 2]))
        t = lambda x: torch.tensor(np.stack(x), device=self.device).float()  # noqa: E731
        self.exo, self.act, self.zone, self.bld, self.static = t(ex_l), t(ac_l), t(zo_l), t(bl_l), t(st_l)
        self.zmask = torch.ones(len(days), self.zone.shape[2], dtype=torch.long, device=self.device)
        if styles is None:
            styles = [STYLES[k % len(STYLES)] for k in range(len(days))]
        ids, mask = tokenize(self.tok, [prompt(self.buildings[d["building"]], st) for d, st in zip(days, styles)])
        ids, mask = ids.to(self.device), mask.to(self.device)
        self.ctx = (self.model.encode_prefix(ids, mask), mask)
        self.low, self.high, self.mask = (np.stack([i[k] for i in self.info]) for k in ("low", "high", "mask"))
        self.prev_u = mdp.from_action(np.stack([i["prev_act"] for i in self.info]), self.low, self.high, self.mask)
        self.cur_zone = np.stack([i["zone0"] for i in self.info])
        self.cur_bld = np.stack([i["bld0"] for i in self.info])
        self.area = np.asarray([i["area"] for i in self.info])
        self.rated_w = np.asarray([i["rated"] for i in self.info])
        self.e_prev = np.clip(np.clip(self.cur_bld, 0, None).sum(-1) * self.area / self.rated_w, 0, 1)
        return self._obs()

    def _obs(self):
        h = self.h
        exo = np.stack([i["exo"][h] for i in self.info])
        occ = np.asarray([i["occ"][h] for i in self.info])
        w = exo[:, [IX[k] for k in WEATHER]]
        return np.stack([mdp.observation(self.cur_zone[k], w[k], exo[k, IX["month"]], exo[k, IX["day_of_month"]],
                                         exo[k, IX["hour"]], exo[k, IX["minute"]], occ[k], i["occ_design"],
                                         self.prev_u[k], self.mask[k], self.e_prev[k], i["has_gas"])
                         for k, i in enumerate(self.info)])

    @torch.no_grad()
    def step(self, u, physical=False):
        """u (B, 4): policy output in [-1, 1] (or, physical=True, the physical action: degC / fractions).
        Returns obs, reward (B,), done, info (applied action, zone (B, 5, 3), bld (B, 2) W/m2, reward components)."""
        nm, c, h = self.nm, self.c, self.h
        if physical:
            u = mdp.from_action(u, self.low, self.high, self.mask)
        a = mdp.to_action(u, self.low, self.high, self.mask)                    # NaN where absent
        an = np.nan_to_num((a - nm["act_mu"]) / nm["act_sd"]) * self.mask
        L = c + h
        self.act[:, L - 1, :mdp.N_ACT] = torch.tensor(an, device=self.device).float()
        w = slice(max(0, L - self.K), L)
        pz, pb = self.model.forward_cached(self.exo[:, w], self.bld[:, w], self.act[:, w], self.zone[:, w],
                                           self.static, self.zmask, *self.ctx)
        z_next = self.zone[:, L - 1] * self.z_sd + self.z_mu + pz[:, -1] * self.dz_sd
        b_next = self.bld[:, L - 1] * self.b_sd + self.b_mu + pb[:, -1] * self.db_sd
        self.zone[:, L] = (z_next - self.z_mu) / self.z_sd
        self.bld[:, L] = (b_next - self.b_mu) / self.b_sd
        self.cur_zone = z_next.float().cpu().numpy()
        self.cur_bld = b_next.float().cpu().numpy()
        self.h = h + 1
        month = np.asarray([i["exo"][self.h][IX["month"]] for i in self.info])
        occ = np.asarray([i["occ"][self.h] for i in self.info])
        r, comp = mdp.reward(self.cur_zone, self.cur_bld, occ, month, self.area, self.rated_w)
        self.e_prev = comp["e_norm"]
        self.prev_u = mdp.from_action(a, self.low, self.high, self.mask)
        return self._obs(), r, self.h >= H, dict(action=a, zone=self.cur_zone, bld=self.cur_bld, **comp)
