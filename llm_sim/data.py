"""Input layout, normalization, building metadata and the prompt of the simulator."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

ASSETS = Path(__file__).resolve().parents[1] / "assets"

# exogenous inputs per 15-min step (calendar + weather). dow: Monday = 0; public holidays are given as Sunday
# (dow 6, is_sat 0, is_sun 1), as in training.
EXO = ["month", "day_of_month", "hour", "minute", "dow", "is_sat", "is_sun", "outdoor_temperature",
       "outdoor_humidity", "wind_speed", "wind_direction", "diffuse_solar_radiation", "direct_solar_radiation"]
BLD = ["hvac_electricity_w_per_m2", "hvac_gas_w_per_m2"]                   # per m2 of floor area
ZONE = ["temperature_C", "relative_humidity_pct", "co2_ppm"]
ACT = ["heating_setpoint_C", "cooling_setpoint_C", "ventilation_fraction", "supply_flow_fraction"]
N_STATIC = 4

TEMPLATE = ("다음 건물의 구역별 실내 온도·습도·이산화탄소 농도와 냉난방 전기·가스 사용 변화를 15분 단위로 예측한다.\n"
            "건물 설명: {desc}\n{zones}\n상태 기록:")


class Norm:
    """z-score statistics of the training data (zones pooled) and the scales of the predicted changes."""

    def __init__(self, path=ASSETS / "norm.json"):
        self.d = {k: np.asarray(v, np.float32) for k, v in json.load(open(path)).items()}

    def __getitem__(self, k):
        return self.d[k]


def zone_static(z: dict) -> list[float]:
    """Per-zone geometry features of a zone token."""
    a = max(z["floor_area"], 1e-3)
    return [math.log(a), z["height"], z["ext_wall_area"] / a, z["window_area"] / a]


def load_buildings(path=ASSETS / "buildings.json") -> dict[int, dict]:
    return {b["id"]: b for b in json.load(open(path))["buildings"]}


def prompt(building: dict, style: str) -> str:
    """Text condition of a building: one of its Korean descriptions (styles "0".."4") and its zone list."""
    return TEMPLATE.format(desc=building["descriptions"][style], zones=building["zone_list"])


def tokenize(tok, texts):
    """Left-padded token ids and mask (the step tokens follow the description directly)."""
    seqs = [tok(t, add_special_tokens=False).input_ids for t in texts]
    T = max(len(s) for s in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids = torch.full((len(seqs), T), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), T), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, T - len(s):] = torch.tensor(s)
        mask[i, T - len(s):] = 1
    return ids, mask


def load_days(path=Path(__file__).resolve().parents[1] / "examples/days.npz") -> list[dict]:
    """Example days: dicts with building, exo (C+96, 13), zone (C+96, 5, 3), bld (C+96, 2), act (C+96, 4; NaN where
    the system has no such action), occ (C+96, 5) occupants per zone, habit_action (96, 4).
    Row C-1 (C = 16) is 00:00 of the day; rows before it are the history, later rows the EnergyPlus record."""
    z = np.load(path)
    keys = [k for k in z.files if k not in ("building", "episode", "day")]
    return [dict(building=int(z["building"][i]), day_of_year=int(z["day"][i]) + 1, **{k: z[k][i] for k in keys})
            for i in range(len(z["building"]))]
