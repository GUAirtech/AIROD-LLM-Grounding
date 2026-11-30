"""Observation, action mapping and reward of the control task (the same in the LLM simulator and in EnergyPlus).

Agent: one per building, 4 actions (heating / cooling setpoint, ventilation fraction, supply flow fraction) with the
building's action mask. The policy outputs u in [-1, 1]^4, mapped to the building's [action_low, action_high];
absent actions are ignored; heating <= cooling - 1 degC.

Reward for the step t -> t+1, from the state at t+1:
    r = -( E_norm + o * v_T / 5 + o * v_C / 1000 )
    E_norm = clip((HVAC electricity + gas) / rated input power, 0, 1)
    v_T    = zone mean of the temperature outside the season's comfort band (degC)
    v_C    = zone mean of max(0, CO2 - 1000 ppm)
    o      = building occupied (any occupant)
Comfort band: summer (Jun-Aug) [24, 26], mid-season [20, 26], winter (Dec-Feb) [20, 22] degC.
"""
from __future__ import annotations

import numpy as np

DT_REF, CO2_TH, CO2_SCALE = 5.0, 1000.0, 1000.0
BANDS = {"summer": (24.0, 26.0), "mid": (20.0, 26.0), "winter": (20.0, 22.0)}
DEADBAND = 1.0
N_ACT = 4
N_ZONES = 5

# fixed physical ranges for observation scaling (no running statistics: off-policy replay stays consistent)
RANGES = {"temperature": (10.0, 40.0), "humidity": (0.0, 100.0), "co2": (400.0, 2000.0),
          "outdoor_temperature": (-20.0, 40.0), "outdoor_humidity": (0.0, 100.0),
          "direct_solar_radiation": (0.0, 1000.0), "diffuse_solar_radiation": (0.0, 500.0)}


def season(month):
    m = np.asarray(month)
    return np.where((m >= 6) & (m <= 8), 2, np.where((m == 12) | (m <= 2), 0, 1))  # 0 winter, 1 mid, 2 summer


def band(month):
    """(low, high) comfort band arrays for month(s)."""
    s = season(month)
    lo = np.choose(s, [BANDS["winter"][0], BANDS["mid"][0], BANDS["summer"][0]])
    hi = np.choose(s, [BANDS["winter"][1], BANDS["mid"][1], BANDS["summer"][1]])
    return lo.astype(np.float32), hi.astype(np.float32)


def reward(zone, bld, occ, month, area, rated_w):
    """zone (..., 5, 3) degC / % / ppm, bld (..., 2) elec / gas W/m2, occ (...) occupants, month (...);
    area, rated_w scalars or broadcastable. Returns r and the components (E_norm, v_T, v_C, o)."""
    lo, hi = band(month)
    t = zone[..., 0]
    v_t = (np.maximum(lo[..., None] - t, 0) + np.maximum(t - hi[..., None], 0)).mean(-1)
    v_c = np.maximum(zone[..., 2] - CO2_TH, 0).mean(-1)
    e = np.clip(np.clip(bld, 0, None).sum(-1) * area / rated_w, 0, 1)
    o = (np.asarray(occ) > 0).astype(np.float32)
    r = -(e + o * v_t / DT_REF + o * v_c / CO2_SCALE)
    return r.astype(np.float32), dict(e_norm=e, v_t=v_t, v_c=v_c, occ=o)


def to_action(u, low, high, mask):
    """Policy output u in [-1, 1]^4 -> physical action (NaN where the system has no such action)."""
    u = np.clip(np.asarray(u, np.float32), -1, 1)
    low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
    a = low + (u + 1) * 0.5 * (high - low)
    a[..., 0] = np.minimum(a[..., 0], a[..., 1] - DEADBAND)
    a = np.clip(a, low, high)
    return np.where(np.asarray(mask) > 0, a, np.nan).astype(np.float32)


def from_action(a, low, high, mask):
    """Physical action -> u in [-1, 1]^4 (0 where absent); inverse of to_action for the offline data."""
    low, high = np.asarray(low, np.float32), np.asarray(high, np.float32)
    u = 2 * (np.asarray(a, np.float32) - low) / (high - low) - 1
    return np.where(np.asarray(mask) > 0, np.nan_to_num(np.clip(u, -1, 1)), 0).astype(np.float32)


def _scale(x, key):
    lo, hi = RANGES[key]
    return (np.asarray(x, np.float32) - lo) / (hi - lo)


OBS_DIM = N_ZONES * 3 + 4 + 2 + 2 + 2 + 2 + N_ACT + N_ACT + 1 + 1


def observation(zone, weather, month, day, hour, minute, occ, occ_design, prev_u, mask, e_norm_prev, has_gas):
    """Observation of the building agent (batched over leading dims).
    zone (..., 5, 3); weather (..., 4) outdoor temperature, humidity, direct, diffuse solar; month/day/hour/minute (...);
    occ (...) occupants, occ_design scalar (design occupants); prev_u (..., 4) previous policy output; mask (4,);
    e_norm_prev (...) previous E_norm; has_gas 0/1.
    Layout: zone T/RH/CO2 x5 | outdoor 4 | comfort band low/high | time-of-day sin/cos | day-of-year sin/cos |
            occupied flag, occupant fraction | previous action | action mask | previous E_norm | has gas."""
    zone = np.asarray(zone, np.float32)
    lead = zone.shape[:-2]
    z = np.concatenate([_scale(zone[..., 0], "temperature"), _scale(zone[..., 1], "humidity"),
                        _scale(zone[..., 2], "co2")], -1)
    w = np.asarray(weather, np.float32)
    wx = np.stack([_scale(w[..., 0], "outdoor_temperature"), _scale(w[..., 1], "outdoor_humidity"),
                   _scale(w[..., 2], "direct_solar_radiation"), _scale(w[..., 3], "diffuse_solar_radiation")], -1)
    lo, hi = band(month)
    bd = np.stack([_scale(lo, "temperature"), _scale(hi, "temperature")], -1)
    tod = (np.asarray(hour, np.float32) * 60 + np.asarray(minute, np.float32)) / 1440.0 * 2 * np.pi
    doy = ((np.asarray(month, np.float32) - 1) * 30.44 + np.asarray(day, np.float32)) / 365.0 * 2 * np.pi
    occ = np.asarray(occ, np.float32)
    oc = np.stack([(occ > 0).astype(np.float32), np.clip(occ / max(occ_design, 1e-6), 0, 2)], -1)
    m = np.broadcast_to(np.asarray(mask, np.float32), lead + (N_ACT,))
    out = np.concatenate([z, wx, bd, np.stack([np.sin(tod), np.cos(tod)], -1), np.stack([np.sin(doy), np.cos(doy)], -1),
                          oc, np.asarray(prev_u, np.float32), m, np.asarray(e_norm_prev, np.float32)[..., None],
                          np.full(lead + (1,), float(has_gas), np.float32)], -1)
    assert out.shape[-1] == OBS_DIM, out.shape
    return out
