"""RegisterLoRA v4/v4.1 inference, checkpoint identity and portable dual-bank state."""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import torch
from safetensors import SafetensorError
from safetensors.torch import load
from torch import Tensor, nn
from torch.nn import functional as F

from drowse.errors import MemorySurgeryError, UnsupportedBlockError
from drowse.model.arch import get_layers, text_config
from drowse.model.readout import get_final_norm


@dataclass(frozen=True)
class RegisterV41Config:
    d_model: int
    tap_layer: int
    readback_layers: tuple[int, ...]
    d_bot: int = 24
    n_salient: int = 2
    sem_attn_hidden: int = 16
    n_heads: int = 4
    d_k: int = 256
    d_v: int = 4
    key_attn_hidden: int = 24
    key_delta_rank: int = 8
    ctrl_hidden: int = 64
    n_lin: int = 8
    n_phase: int = 2
    alu_mlp_hidden: int = 48
    alu_out_dim: int = 20
    slot_hidden: int = 56
    rb_hidden_mid: int = 20
    rb_hidden_final: int = 43
    orth_seed: int = 20260401
    key_attn_cap: float = 8.0
    enable_span_binding: bool = True
    rb_mid_out_scale: float = 0.25
    rb_final_out_scale: float = 3.0
    backbone: str | None = None
    ckpt_name: str | None = None
    sdk_version: str | None = None

    def __post_init__(self) -> None:
        dims = (self.d_model, self.d_bot, self.n_salient, self.sem_attn_hidden, self.n_heads,
                self.d_k, self.d_v, self.key_attn_hidden, self.key_delta_rank, self.ctrl_hidden,
                self.n_lin, self.n_phase, self.alu_mlp_hidden, self.alu_out_dim, self.slot_hidden,
                self.rb_hidden_mid, self.rb_hidden_final)
        if any(type(n) is not int or n <= 0 for n in dims) or self.d_k % 4:
            raise MemorySurgeryError("Expected positive register dimensions and d_k divisible by four")
        if (type(self.tap_layer) is not int or self.tap_layer < 0
                or type(self.readback_layers) is not tuple or not self.readback_layers
                or any(type(i) is not int or i < self.tap_layer for i in self.readback_layers)
                or len(set(self.readback_layers)) != len(self.readback_layers)):
            raise MemorySurgeryError("Expected a nonnegative tap and unique readback layers at or after the tap")
        if (type(self.orth_seed) is not int or self.orth_seed < 0 or type(self.enable_span_binding) is not bool
                or any(type(x) not in (float, int) or not math.isfinite(x)
                       for x in (self.key_attn_cap, self.rb_mid_out_scale, self.rb_final_out_scale))
                or self.key_attn_cap <= 0):
            raise MemorySurgeryError("Invalid register projection seed, span binding, attention cap or readback scale")
        if any(s is not None and type(s) is not str for s in (self.backbone, self.ckpt_name, self.sdk_version)):
            raise MemorySurgeryError("Invalid RegisterLoRA checkpoint metadata")

    @property
    def d_sem(self) -> int:
        return (3 + self.n_salient) * self.d_bot

    @property
    def n_ch(self) -> int:
        return self.n_lin + self.n_phase

    @property
    def novelty_dim(self) -> int:
        return self.n_heads * self.d_v + 3 * self.n_heads

    @property
    def d_mem(self) -> int:
        return self.alu_out_dim + self.n_heads * self.d_v + 4 * self.n_heads

    @property
    def state_bytes(self) -> int:
        return (self.n_heads * self.d_v * self.d_k + self.n_ch + 1) * 4


@dataclass(frozen=True)
class SymState:
    M: Tensor
    h_alu: Tensor
    n_chunks: Tensor
    checkpoint_sha256: str = ""

    @property
    def state_bytes(self) -> int:
        return self.M.nbytes + self.h_alu.nbytes + self.n_chunks.nbytes

    def digest(self, fingerprint: str) -> str:
        digest = hashlib.sha256()
        for name, tensor in (("M", self.M), ("h_alu", self.h_alu), ("n_chunks", self.n_chunks)):
            header = [2, fingerprint, self.checkpoint_sha256, name, list(tensor.shape), str(tensor.dtype)]
            digest.update(json.dumps(header, separators=(",", ":")).encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return digest.hexdigest()


def make_isometric_qr_projection(n_heads: int, d_out: int, d_in: int, seed: int) -> Tensor:
    rng = np.random.default_rng(int(seed))
    rows = []
    for _ in range(n_heads):
        g = rng.standard_normal((int(d_in), int(d_out))).astype(np.float64)
        q, _ = np.linalg.qr(g)
        rows.append(q.T.astype(np.float32))
    return torch.from_numpy(np.ascontiguousarray(np.stack(rows, axis=0)))


def default_span_spectrum(n_heads: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if n_heads == 4:
        values = ([0, 0, 1, 1], [0, 0, 1.20, 1.60], [0.8, 1.5, 4.0, 5.8], [-0.4, 0.0, 1.6, 2.2])
    else:
        values = ([0] + [1] * (n_heads - 1), np.linspace(0, 1.6, n_heads),
                  np.geomspace(1.2, 6.2, n_heads), np.linspace(0, 2.4, n_heads))
    span, bind, gamma, logits = (torch.from_numpy(np.asarray(x, dtype=np.float32)) for x in values)
    return span[None, :, None], bind[None, :, None], gamma, logits


def canonical_value_slots(n_heads: int, d_v: int) -> Tensor:
    values = torch.zeros(n_heads, d_v, dtype=torch.float32)
    heads = torch.arange(n_heads)
    values[heads, heads % d_v] = 1.0
    return values


def unit_rms_l2_scale(x_norm: Tensor) -> Tensor:
    xf = x_norm.float()
    return xf / torch.clamp(torch.sqrt(torch.sum(xf * xf, dim=-1, keepdim=True) + 1e-6), min=1e-4)


def _unit_key(x: Tensor) -> Tensor:
    return x / torch.clamp(torch.sqrt(torch.sum(x * x, dim=-1, keepdim=True) + 1e-8), min=1e-6)


def _stretched_sigmoid_ste(z: Tensor, stretch: float = 1.15) -> Tensor:
    s = torch.sigmoid(z)
    clipped = torch.clamp(stretch * s - 0.5 * (stretch - 1.0), 0.0, 1.0)
    return s + (clipped - s).detach()


class ChunkSemanticPooler(nn.Module):
    def __init__(self, cfg: RegisterV41Config):
        super().__init__()
        self.tap = nn.Linear(cfg.d_model, cfg.d_bot, bias=False)
        self.sem_attn_in = nn.Linear(cfg.d_model, cfg.sem_attn_hidden)
        self.sem_attn_ln = nn.LayerNorm(cfg.sem_attn_hidden)
        self.sem_attn_out = nn.Linear(cfg.sem_attn_hidden, cfg.n_salient)
        self.ln_mean = nn.LayerNorm(cfg.d_bot)
        self.ln_max = nn.LayerNorm(cfg.d_bot)
        self.ln_min = nn.LayerNorm(cfg.d_bot)
        for i in range(cfg.n_salient):
            self.add_module(f"ln_sal{i}", nn.LayerNorm(cfg.d_bot))

    def forward(self, x_tap_scaled: Tensor, tok_mask: Tensor | None = None) -> Tensor:
        u = self.tap(x_tap_scaled)
        mask = u.new_ones(u.shape[:2]) if tok_mask is None else tok_mask.float()
        count = mask.sum(dim=1, keepdim=True)
        has_tok = (count > 0.5).float()
        pad = 1.0 - mask[:, :, None]
        mean = (u * mask[:, :, None]).sum(dim=1) / count.clamp_min(1.0) * has_tok
        high = (u + pad * -1e4).max(dim=1).values * has_tok
        low = (u + pad * 1e4).min(dim=1).values * has_tok
        hidden = self.sem_attn_ln(F.silu(self.sem_attn_in(x_tap_scaled)))
        logits = 8.0 * torch.tanh((4.0 * self.sem_attn_out(hidden)) / 8.0)
        weights = torch.softmax(logits + pad * -1e9, dim=1) * has_tok[:, :, None]
        pooled = [self.ln_mean(mean), self.ln_max(high), self.ln_min(low)]
        for i in range(self.sem_attn_out.out_features):
            salient = (u * weights[:, :, i:i+1]).sum(dim=1)
            pooled.append(getattr(self, f"ln_sal{i}")(salient))
        return torch.cat(pooled, dim=-1)


class AssocDeltaMemory(nn.Module):
    _p_orth_lin: Tensor
    _p_orth_rff: Tensor
    _v_canon: Tensor
    _use_span: Tensor
    _bind_w: Tensor

    def __init__(self, cfg: RegisterV41Config):
        super().__init__()
        self.config = cfg
        heads, rank = cfg.n_heads, cfg.key_delta_rank
        self.d_k_lin = cfg.d_k // 2
        self.d_k_rff = cfg.d_k // 4
        self.sqrt_width = math.sqrt(cfg.d_model)
        self.key_attn_in = nn.Linear(cfg.d_model, cfg.key_attn_hidden)
        self.key_attn_ln = nn.LayerNorm(cfg.key_attn_hidden)
        self.key_attn_out = nn.Linear(cfg.key_attn_hidden, heads)
        self.k_delta_down = nn.Linear(cfg.d_model, rank, bias=False)
        self.k_delta_head = nn.Parameter(torch.ones(heads, rank))
        self.k_delta_up = nn.Linear(rank, self.d_k_lin, bias=False)
        nn.init.zeros_(self.k_delta_up.weight)

        # Schema validation builds a meta module. Only materialize the fixed
        # projections once, after the entire checkpoint has passed validation.
        if not self.k_delta_head.is_meta:
            for name, width, seed in (("_p_orth_lin", self.d_k_lin, cfg.orth_seed),
                                      ("_p_orth_rff", self.d_k_rff, cfg.orth_seed + 101)):
                projection = make_isometric_qr_projection(heads, width, cfg.d_model, seed)
                # Reduced QR gives only d_model rows on narrow test decoders.
                if width > cfg.d_model:
                    projection = F.pad(projection, (0, 0, 0, width - cfg.d_model))
                self.register_buffer(name, projection, persistent=False)
        span, bind, gamma, logits = default_span_spectrum(heads)
        self.register_buffer("_use_span", span, persistent=False)
        self.register_buffer("_bind_w", bind, persistent=False)
        self.register_buffer("_v_canon", canonical_value_slots(heads, cfg.d_v), persistent=False)
        self.log_gamma = nn.Parameter(torch.from_numpy(np.log(gamma.numpy())))
        self.rff_logit = nn.Parameter(logits)
        self.ctrl_in = nn.Linear(cfg.d_sem + heads * cfg.d_v + 2 * heads, cfg.ctrl_hidden)
        self.ctrl_ln = nn.LayerNorm(cfg.ctrl_hidden)
        self.g_proj = nn.Linear(cfg.ctrl_hidden, heads * 2)
        self.beta_proj = nn.Linear(cfg.ctrl_hidden, heads * 3)
        self.erase_proj = nn.Linear(cfg.ctrl_hidden, heads)
        self.v_probe = nn.Parameter(self._v_canon.clone())
        self.log_inv_tau_m = nn.Parameter(torch.zeros(heads))

    def pool_entity_keys_from_alpha(self, x_l0_scaled: Tensor, alpha: Tensor,
                                    tok_mask: Tensor | None = None) -> Tensor:
        x0 = x_l0_scaled if tok_mask is None else x_l0_scaled * tok_mask[:, :, None]
        entity = alpha.transpose(1, 2) @ x0
        if self.config.enable_span_binding:
            gate = alpha / (alpha.max(dim=1, keepdim=True).values + 1e-6)
            if tok_mask is not None:
                gate = gate * tok_mask[:, :, None]
            flat = torch.tanh(3.0 * gate)
            norm = flat / flat.sum(dim=1, keepdim=True).clamp_min(1e-6)
            mix = 0.25 * alpha + 0.75 * norm
            binding = torch.zeros_like(entity)
            for lag, shift, weight in ((1, 37, 0.90), (2, 113, 0.70), (3, 251, 0.55)):
                if x0.shape[1] > lag:
                    pair = x0[:, :-lag] * torch.roll(x0[:, lag:], shifts=shift, dims=-1) * self.sqrt_width
                    pair_weight = mix[:, :-lag] * flat[:, lag:]
                    binding = binding + weight * (pair_weight.transpose(1, 2) @ pair)
            span = mix.transpose(1, 2) @ x0 + self._bind_w * binding
            entity = (1.0 - self._use_span) * entity + self._use_span * span

        unit = _unit_key(entity)
        linear = (unit[:, :, None, :] * self._p_orth_lin[None]).sum(dim=-1)
        delta = self.k_delta_up(self.k_delta_down(unit) * self.k_delta_head[None])
        k_lin = _unit_key(linear * math.sqrt(self.config.d_model / self.d_k_lin) + delta)
        gamma = self.log_gamma.exp().clamp(0.5, 8.0)[None, :, None]
        z_rff = (unit[:, :, None, :] * self._p_orth_rff[None]).sum(dim=-1) * (self.sqrt_width * gamma)
        k_rff = _unit_key(torch.cat([z_rff.cos(), z_rff.sin()], dim=-1))
        weight = self.rff_logit.sigmoid()[None, :, None]
        return _unit_key(torch.cat([(1.0 - weight).clamp_min(1e-4).sqrt() * k_lin,
                                    weight.clamp_min(1e-4).sqrt() * k_rff], dim=-1))

    def extract_key(self, x_l0_scaled: Tensor, x_tap_scaled: Tensor, tok_mask: Tensor | None = None,
                    return_attn: bool = False) -> tuple[Tensor, Tensor | None]:
        mask = x_l0_scaled.new_ones(x_l0_scaled.shape[:2]) if tok_mask is None else tok_mask.float()
        hidden = self.key_attn_ln(F.silu(self.key_attn_in(x_tap_scaled)))
        cap = self.config.key_attn_cap
        logits = cap * torch.tanh((4.0 * self.key_attn_out(hidden)) / cap)
        alpha = torch.softmax(logits + (1.0 - mask[:, :, None]) * -1e9, dim=1)
        return self.pool_entity_keys_from_alpha(x_l0_scaled, alpha, mask), alpha if return_attn else None

    def read(self, M: Tensor, k: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        r = (M @ k[..., None])[..., 0]
        norm = (torch.sqrt((r * r).sum(dim=-1) + 1e-4) - 1e-2).clamp_min(0.0)
        return r, norm, (r * self.v_probe[None]).sum(dim=-1)

    def write_step(self, M_prev: Tensor, u_sem: Tensor, k: Tensor) -> tuple[Tensor, Tensor]:
        batch, heads = M_prev.shape[:2]
        r, norm, probe = self.read(M_prev, k)
        ctrl = torch.cat([u_sem, r.flatten(1), norm, probe], dim=-1)
        hc = self.ctrl_ln(F.silu(self.ctrl_in(ctrl)))
        inv_tau = self.log_inv_tau_m.clamp(-1.0, 3.0).exp()[None, :, None]
        z_g = 6.0 * torch.tanh(self.g_proj(hc).reshape(batch, heads, 2) / 6.0)
        keep = (torch.softmax(z_g * inv_tau, dim=-1).argmax(dim=-1) == 0).float()
        z_b = 6.0 * torch.tanh(self.beta_proj(hc).reshape(batch, heads, 3) / 6.0)
        beta = torch.softmax(z_b * inv_tau, dim=-1).argmax(dim=-1).float()
        v_write = _stretched_sigmoid_ste(self.erase_proj(hc))[:, :, None] * self._v_canon[None]
        dot = (r * self._v_canon[None]).sum(dim=-1)
        decayed = keep[:, :, None, None] * M_prev
        delta = beta[:, :, None] * (v_write - (decayed @ k[..., None])[..., 0])
        updated = decayed + delta[..., None] * k[:, :, None, :]
        novelty = torch.cat([3.0 * r.flatten(1), 4.0 * norm, 4.0 * probe, 4.0 * dot], dim=-1)
        return updated, novelty


class DiscreteSymALU(nn.Module):
    def __init__(self, cfg: RegisterV41Config):
        super().__init__()
        self.n_lin = cfg.n_lin
        self.in_sem = nn.Linear(cfg.d_sem, cfg.alu_mlp_hidden)
        self.ln_sem = nn.LayerNorm(cfg.alu_mlp_hidden)
        self.gate_nov = nn.Linear(cfg.novelty_dim, cfg.alu_mlp_hidden)
        self.in_nov = nn.Linear(cfg.novelty_dim, cfg.alu_mlp_hidden)
        self.op_proj = nn.Linear(cfg.alu_mlp_hidden, 5 * cfg.n_ch)
        self.log_inv_tau = nn.Parameter(torch.zeros(cfg.n_ch))
        self.phase_step = nn.Parameter(torch.linspace(0.5, 1.3, cfg.n_phase))
        self.out_proj = nn.Linear(3 * cfg.n_lin + 2 * cfg.n_phase, cfg.alu_out_dim, bias=False)

    def readout(self, h_state: Tensor) -> Tensor:
        linear = h_state[:, 0, :self.n_lin]
        phase = h_state[:, 0, self.n_lin:]
        return self.out_proj(torch.cat([24.0 * torch.tanh(linear / 24.0), 6.0 * torch.tanh(linear / 6.0),
                                        torch.tanh(linear / 1.5), phase.cos() - 1.0, phase.sin()], dim=-1))

    def step(self, h_prev: Tensor, u_sem: Tensor, novelty_feats: Tensor) -> tuple[Tensor, Tensor]:
        semantic = self.ln_sem(F.silu(self.in_sem(u_sem)))
        gate = 2.0 * torch.sigmoid(self.gate_nov(novelty_feats))
        combined = semantic * gate + F.silu(self.in_nov(novelty_feats))
        logits = 6.0 * torch.tanh(self.op_proj(combined).reshape(u_sem.shape[0], -1, 5) / 6.0)
        inv_tau = self.log_inv_tau.clamp(-1.0, 3.0).exp()[None, :, None]
        probs = torch.softmax(logits * inv_tau, dim=-1)
        op = probs.argmax(dim=-1)
        # Preserve the reference's straight-through rounding even in eval mode.
        a_soft = probs[..., 0] + probs[..., 1] + probs[..., 2] - probs[..., 4]
        c_soft = probs[..., 1] - probs[..., 2]
        a = a_soft + (torch.where(op == 3, 0.0, torch.where(op == 4, -1.0, 1.0)) - a_soft).detach()
        c = c_soft + (torch.where(op == 1, 1.0, torch.where(op == 2, -1.0, 0.0)) - c_soft).detach()
        scales = torch.cat([c.new_ones(self.n_lin), torch.tanh(self.phase_step)])
        return a[:, None, :] * h_prev + (c * scales[None])[:, None, :], op


class SymComputeSlot(nn.Module):
    def __init__(self, cfg: RegisterV41Config):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_mem, cfg.slot_hidden)
        self.w_up = nn.Linear(cfg.d_mem, cfg.slot_hidden)
        self.w_down = nn.Linear(cfg.slot_hidden, cfg.d_mem)

    def forward(self, z: Tensor) -> Tensor:
        return z + self.w_down(torch.sigmoid(self.w_gate(z)) * torch.tanh(self.w_up(z)))


class ContextGatedReadBack(nn.Module):
    def __init__(self, cfg: RegisterV41Config, hidden: int, out_scale: float):
        super().__init__()
        self.out_scale = out_scale
        self.w_up = nn.Linear(cfg.d_mem, hidden)
        self.w_ctx = nn.Linear(cfg.d_model, hidden)
        self.w_down = nn.Linear(hidden, cfg.d_model, bias=False)
        nn.init.zeros_(self.w_down.weight)

    def forward(self, z_mem: Tensor, x_sem: Tensor, target_dtype: torch.dtype) -> Tensor:
        gate = torch.sigmoid(self.w_ctx(unit_rms_l2_scale(x_sem)))
        return (self.out_scale * self.w_down(gate * torch.tanh(0.5 * self.w_up(z_mem)))).to(target_dtype)


class RegisterV41Adapter(nn.Module):
    def __init__(self, config: RegisterV41Config):
        super().__init__()
        self.config = config
        self.sem_pooler = ChunkSemanticPooler(config)
        self.assoc_mem = AssocDeltaMemory(config)
        self.scalar_alu = DiscreteSymALU(config)
        self.compute_slots = nn.ModuleDict({f"L{i}": SymComputeSlot(config) for i in config.readback_layers})
        self.readbacks = nn.ModuleDict({
            f"L{i}": ContextGatedReadBack(config, config.rb_hidden_mid, config.rb_mid_out_scale)
            for i in config.readback_layers
        })
        self.final_readback = ContextGatedReadBack(config, config.rb_hidden_final, config.rb_final_out_scale)
        self.float().eval()

    def build_query_readout(self, M: Tensor, h_alu: Tensor, x_l0_scaled: Tensor, x_tap_scaled: Tensor) -> Tensor:
        query, _ = self.assoc_mem.extract_key(x_l0_scaled, x_tap_scaled)
        r, norm, probe = self.assoc_mem.read(M, query)
        occ = (M * M).sum(dim=(-2, -1))
        return torch.cat([self.scalar_alu.readout(h_alu), 3.0 * r.flatten(1), 4.0 * norm, 4.0 * probe,
                          24.0 * torch.tanh(occ / 24.0), 3.0 * torch.tanh(occ / 2.0)], dim=-1)[:, None, :]

    def update_state(self, M: Tensor, h_alu: Tensor, n_chunks: Tensor, x_l0_scaled: Tensor,
                     x_tap_scaled: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        u_sem = self.sem_pooler(x_tap_scaled)
        key, _ = self.assoc_mem.extract_key(x_l0_scaled, x_tap_scaled)
        updated, novelty = self.assoc_mem.write_step(M, u_sem, key)
        h_next, op = self.scalar_alu.step(h_alu, u_sem, novelty)
        return updated, h_next, n_chunks + 1.0, op


def sidecar_final_norm(model: Any) -> nn.Module:
    try:
        if not isinstance(model, nn.Module):
            raise TypeError("Expected a PyTorch module")
        return get_final_norm(cast(Any, model))
    except (ValueError, UnsupportedBlockError, AttributeError, TypeError) as exc:
        raise MemorySurgeryError("Register sidecar requires a PyTorch decoder with a final normalization module") from exc


def block_input_norm(block: nn.Module) -> nn.Module:
    for name in ("input_layernorm", "ln_1", "self_attn_layer_norm", "norm1"):
        norm = getattr(block, name, None)
        if isinstance(norm, nn.Module):
            return norm
    raise MemorySurgeryError("RegisterLoRA requires an exposed block input normalization module")


def normalize_backbone_family(raw_type: str) -> str:
    family = raw_type.lower()
    if "qwen3_5" in family or "qwen3.5" in family:
        return "qwen3_5"
    return "granite" if "granite" in family else family


def resolve_model_readback_scales(model: Any) -> tuple[str, float, float]:
    try:
        cfg = text_config(model)
        outer = model.config
        family = normalize_backbone_family(getattr(outer, "model_type", None) or getattr(cfg, "model_type", "generic"))
        embedding = float(getattr(cfg, "embedding_multiplier", None) or getattr(outer, "embedding_multiplier", None) or 1)
        logits = float(getattr(cfg, "logits_scaling", None) or getattr(outer, "logits_scaling", None) or 1)
    except (AttributeError, TypeError, ValueError, OverflowError) as exc:
        raise MemorySurgeryError("Invalid model configuration for RegisterLoRA") from exc
    return family, 4.0 if family == "granite" else 0.25 * max(embedding, 1.0), 3.0 * logits


def validate_v41_model(model: Any, config: RegisterV41Config, *,
                       strict_backbone: bool = True) -> tuple[nn.ModuleList, nn.Module]:
    final_norm = sidecar_final_norm(model)
    layers = get_layers(model)
    if getattr(text_config(model), "hidden_size", None) != config.d_model:
        raise MemorySurgeryError("RegisterLoRA d_model does not match the decoder width")
    if not 0 <= config.tap_layer < len(layers) or any(
        not config.tap_layer <= i < len(layers) for i in config.readback_layers
    ):
        raise MemorySurgeryError("RegisterLoRA tap or readback layer outside the decoder")
    block_input_norm(layers[0])
    block_input_norm(layers[config.tap_layer])
    if strict_backbone and config.backbone is not None:
        family, _, _ = resolve_model_readback_scales(model)
        if normalize_backbone_family(config.backbone) != family:
            raise MemorySurgeryError(f"RegisterLoRA backbone does not match {family}")
    return layers, final_norm


def resolve_checkpoint_path(path: str | Path, *, root: str | None = None) -> Path:
    try:
        boundary = Path(root).expanduser().resolve(strict=True) if root is not None else None
        if boundary is not None and (not root or not boundary.is_dir()):
            raise MemorySurgeryError("Invalid sidecar checkpoint root")
        source = Path(path).expanduser().resolve(strict=True)
        if boundary is not None and not source.is_relative_to(boundary):
            raise MemorySurgeryError("Checkpoint path outside configured sidecar root")
        if not source.is_file():
            raise MemorySurgeryError("Expected a regular checkpoint file")
        return source
    except MemorySurgeryError:
        raise
    except (OSError, RuntimeError, ValueError, TypeError) as exc:
        raise MemorySurgeryError("Cannot resolve sidecar checkpoint path or root") from exc


def safetensors_header(data: bytes) -> dict[str, Any]:
    size = int.from_bytes(data[:8], "little")
    if not 0 < size <= min(len(data) - 8, 100_000_000):
        raise MemorySurgeryError("Invalid register safetensors header size")
    try:
        header = json.loads(data[8:8 + size])
    except (ValueError, RecursionError) as exc:
        raise MemorySurgeryError("Invalid register safetensors header") from exc
    if not isinstance(header, dict) or not all(isinstance(v, dict) for v in header.values()):
        raise MemorySurgeryError("Invalid register safetensors header")
    return header


def inspect_safetensors_kind(data: bytes) -> Literal["prototype_state", "v41_state", "v41_checkpoint"]:
    keys = safetensors_header(data).keys() - {"__metadata__"}
    if keys == {"slots", "registers"}:
        return "prototype_state"
    if keys == {"M", "h_alu", "n_chunks"}:
        return "v41_state"
    if {"sem_pooler.tap.weight", "assoc_mem.v_probe", "final_readback.w_down.weight"} <= keys:
        return "v41_checkpoint"
    raise MemorySurgeryError("Unknown register safetensors format")


def prototype_slots(data: bytes) -> Literal[16, 32]:
    """Choose a supported bank size before allocating. Full validation is in import_state."""
    shape = safetensors_header(data).get("slots", {}).get("shape")
    if (not isinstance(shape, list) or len(shape) != 2 or type(shape[0]) is not int
            or shape[0] not in (16, 32) or shape[1] != 256):
        raise MemorySurgeryError("Expected a saved prototype with 16 or 32 slots of width 256")
    return 16 if shape[0] == 16 else 32


def load_register_tensors(data: bytes) -> tuple[dict[str, Tensor], dict[str, str]]:
    meta = safetensors_header(data).get("__metadata__", {})
    try:
        return load(data), meta
    except (SafetensorError, RuntimeError, ValueError, TypeError, OverflowError, KeyError) as exc:
        raise MemorySurgeryError("Invalid register safetensors payload") from exc


def _checkpoint_config(weights: dict[str, Tensor], meta: dict[str, str], model: Any) -> RegisterV41Config:
    extra = json.loads(meta.get("register_lora_config", "{}"))
    if not isinstance(extra, dict):
        raise MemorySurgeryError("Invalid register_lora_config")

    def option(key: str, default: Any) -> Any:
        return json.loads(meta[key]) if key in meta else extra.get(key, default)

    tap = option("tap_layer", None)
    layers = option("readback_layers", None)
    if type(tap) is not int:
        raise MemorySurgeryError("Expected integer RegisterLoRA tap_layer metadata")
    if layers is None:
        layers = sorted({int(k.split(".")[1][1:]) for k in weights if k.startswith("readbacks.L")})
    if not isinstance(layers, list) or not layers or len(layers) > len(weights):
        raise MemorySurgeryError("Invalid RegisterLoRA readback layers")
    first = f"L{layers[0]}"
    bot, width = weights["sem_pooler.tap.weight"].shape
    heads, dv = weights["assoc_mem.v_probe"].shape
    phase = weights["scalar_alu.phase_step"].shape[0]

    def rows(name: str) -> int:
        return weights[name + ".weight"].shape[0]

    dims = dict(d_model=width, d_bot=bot, n_salient=rows("sem_pooler.sem_attn_out"),
                sem_attn_hidden=rows("sem_pooler.sem_attn_in"), n_heads=heads, d_v=dv,
                d_k=2 * rows("assoc_mem.k_delta_up"), key_attn_hidden=rows("assoc_mem.key_attn_in"),
                key_delta_rank=rows("assoc_mem.k_delta_down"), ctrl_hidden=rows("assoc_mem.ctrl_in"),
                n_phase=phase, n_lin=weights["scalar_alu.log_inv_tau"].shape[0] - phase,
                alu_mlp_hidden=rows("scalar_alu.in_sem"), alu_out_dim=rows("scalar_alu.out_proj"),
                slot_hidden=rows(f"compute_slots.{first}.w_gate"), rb_hidden_mid=rows(f"readbacks.{first}.w_up"),
                rb_hidden_final=rows("final_readback.w_up"))
    if dims["n_salient"] > len(weights):
        raise MemorySurgeryError("Invalid number of salient attention pools")
    for key, value in dims.items():
        for declared in (extra.get(key, value), json.loads(meta[key]) if key in meta else value):
            if type(declared) is not int or declared != value:
                raise MemorySurgeryError(f"RegisterLoRA {key} disagrees with checkpoint weights")

    if model is None:
        mid, final = option("rb_mid_out_scale", 0.25), option("rb_final_out_scale", 3.0)
    else:
        _, mid, final = resolve_model_readback_scales(model)
    return RegisterV41Config(
        **dims, tap_layer=tap, readback_layers=tuple(layers), orth_seed=option("orth_seed", 20260401),
        key_attn_cap=option("key_attn_cap", 8.0), enable_span_binding=option("enable_span_binding", True),
        rb_mid_out_scale=mid, rb_final_out_scale=final, backbone=meta.get("backbone", extra.get("backbone")),
        ckpt_name=meta.get("ckpt_name", extra.get("ckpt_name")), sdk_version=meta.get("sdk_version", extra.get("sdk_version")),
    )


def parse_v41_checkpoint(
    data: bytes, *, model: Any | None = None, strict_backbone: bool = True,
) -> tuple[RegisterV41Config, dict[str, Tensor], str]:
    """Infer and check the entire trainable schema before allocating projection buffers."""
    weights, meta = load_register_tensors(data)
    try:
        cfg = _checkpoint_config(weights, meta, model)
        if model is not None:
            validate_v41_model(model, cfg, strict_backbone=strict_backbone)
        with torch.device("meta"):
            expected = RegisterV41Adapter(cfg).state_dict()
    except MemorySurgeryError:
        raise
    except (KeyError, IndexError, ValueError, TypeError, RuntimeError, OverflowError, RecursionError) as exc:
        raise MemorySurgeryError("Invalid RegisterLoRA checkpoint dimensions, keys or metadata") from exc
    if weights.keys() != expected.keys():
        raise MemorySurgeryError("Missing or unexpected RegisterLoRA checkpoint weights")

    # Bind the effective computation, independent of header ordering and descriptive metadata.
    settings = [cfg.tap_layer, cfg.readback_layers, float(cfg.rb_mid_out_scale), float(cfg.rb_final_out_scale),
                cfg.orth_seed, float(cfg.key_attn_cap), cfg.enable_span_binding]
    digest = hashlib.sha256(json.dumps(settings, separators=(",", ":")).encode())
    for name in sorted(weights):
        tensor = weights[name]
        if tensor.shape != expected[name].shape or not tensor.is_floating_point():
            raise MemorySurgeryError(f"Invalid shape or dtype for RegisterLoRA weight {name}")
        tensor = weights[name] = tensor.float().contiguous()
        if not torch.isfinite(tensor).all():
            raise MemorySurgeryError(f"Non-finite RegisterLoRA weight {name}")
        digest.update(json.dumps([name, list(tensor.shape)], separators=(",", ":")).encode())
        digest.update(tensor.numpy().tobytes())
    return cfg, weights, digest.hexdigest()
