"""Grounded LLM building simulator: Qwen2.5-7B + LoRA with numeric input/output layers (inference only).

Token sequence fed to the causal LM (embeddings, not token ids):

    [Korean building description + zone list]   then for every 15-min step t:
    g_t  z_1,t ... z_N,t  r_t

    g_t    calendar, weather, HVAC electricity/gas and the control action of step t
    z_i,t  temperature / humidity / CO2 of zone i, its static geometry and a slot embedding i that links the token
           to the i-th entry of the zone list in the text
    r_t    a learned readout token

The hidden state at z_i,t predicts the 15-min change of zone i, the one at r_t the change of the building's HVAC
electricity and gas. The description is encoded once per episode (KV cache) and reused at every step.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

ASSETS = Path(__file__).resolve().parents[1] / "assets"


class NumericProjector(nn.Module):
    def __init__(self, d_in, d_model):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        return self.norm(self.net(x))


class ZoneTokenDynamicsLLM(nn.Module):
    def __init__(self, backbone, d_exo, d_bld, d_act, d_zone, d_static, max_zones=5, lora_r=16, lora_alpha=32,
                 lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"), revision=None, dtype=torch.bfloat16):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(backbone, revision=revision)
        lm = AutoModelForCausalLM.from_pretrained(backbone, revision=revision, torch_dtype=dtype,
                                                  attn_implementation="sdpa")
        lcfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.0, target_modules=list(lora_target_modules),
                          bias="none")
        self.lm = get_peft_model(lm, lcfg)
        d = lm.config.hidden_size
        self.g_proj = NumericProjector(d_exo + d_bld + d_act, d)
        self.z_proj = NumericProjector(d_zone + d_static, d)
        self.slot_emb = nn.Embedding(max_zones, d)
        self.kind_emb = nn.Embedding(3, d)  # global, zone, readout
        self.readout = nn.Parameter(torch.zeros(d))
        self.z_head = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, d_zone))
        self.b_head = nn.Sequential(nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, d_bld))
        self.dtype = dtype

    def numeric_tokens(self, exo, bld, act, zone, static, zone_mask):
        """(B, K*(N+2), d) embeddings and (B, K*(N+2)) mask for the step tokens."""
        B, K, N, _ = zone.shape
        g = self.g_proj(torch.cat([exo, bld, act], -1).float()) + self.kind_emb.weight[0]
        st = static[:, None].expand(B, K, N, static.shape[-1])
        z = self.z_proj(torch.cat([zone, st], -1).float()) + self.kind_emb.weight[1] + self.slot_emb.weight[:N]
        r = (self.readout + self.kind_emb.weight[2]).expand(B, K, 1, -1)
        x = torch.cat([g[:, :, None], z, r], 2).reshape(B, K * (N + 2), -1).to(self.dtype)
        ones = torch.ones(B, K, 1, dtype=zone_mask.dtype, device=zone_mask.device)
        m = torch.cat([ones, zone_mask[:, None].expand(B, K, N), ones], 2).reshape(B, K * (N + 2))
        return x, m

    def _heads(self, h, K, N):
        h = h.reshape(h.shape[0], K, N + 2, -1)
        return self.z_head(h[:, :, 1:N + 1].float()), self.b_head(h[:, :, N + 1].float())

    @torch.no_grad()
    def encode_prefix(self, text_ids, text_mask):
        """KV cache of the (left-padded) description prefix."""
        from transformers import DynamicCache
        cache = DynamicCache()
        pos = (text_mask.cumsum(1) - 1).clamp(min=0)
        self.lm(inputs_embeds=self.lm.get_input_embeddings()(text_ids), attention_mask=text_mask,
                position_ids=pos, past_key_values=cache, use_cache=True)
        return cache

    @torch.no_grad()
    def forward_cached(self, exo, bld, act, zone, static, zone_mask, cache, text_mask):
        """Normalized one-step changes (zone (B,K,N,3), building (B,K,2)) for the last K steps after the prefix."""
        K, N = zone.shape[1], zone.shape[2]
        T = text_mask.shape[1]
        x, m = self.numeric_tokens(exo, bld, act, zone, static, zone_mask)
        mask = torch.cat([text_mask, m], 1)
        pos = (mask.cumsum(1) - 1)[:, T:].clamp(min=0)
        out = self.lm(inputs_embeds=x, attention_mask=mask, position_ids=pos, past_key_values=cache,
                      use_cache=True, output_hidden_states=True)
        cache.crop(T)
        return self._heads(out.hidden_states[-1], K, N)


def load_model(weights, device="cuda", config=ASSETS / "config.json"):
    """Backbone from the Hugging Face Hub (pinned revision) + the released weights (safetensors)."""
    from safetensors.torch import load_file

    from llm_sim.data import ACT, BLD, EXO, N_STATIC, ZONE
    cfg = json.load(open(config))
    m = ZoneTokenDynamicsLLM(cfg["backbone"], d_exo=len(EXO), d_bld=len(BLD), d_act=2 * len(ACT), d_zone=len(ZONE),
                             d_static=N_STATIC, max_zones=cfg["max_zones"], lora_r=cfg["lora"]["r"],
                             lora_alpha=cfg["lora"]["alpha"], lora_target_modules=cfg["lora_target_modules"],
                             revision=cfg.get("backbone_revision"))
    missing, unexpected = m.load_state_dict(load_file(str(weights)), strict=False)
    assert not unexpected, f"unexpected keys in {weights}: {unexpected[:5]}"
    bad = [k for k in missing if "lora" in k or not k.startswith("lm.")]
    assert not bad, f"weights missing from {weights}: {bad[:5]}"
    return m.to(device).eval(), cfg
