"""Cache identity and split-vs-whole forward conformance."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

import torch
from typing_extensions import TypedDict

from drowse.backends.gtkv import kv_policy_digest as default_kv_digest
from drowse.errors import MemorySurgeryError

TokenInput = str | list[int] | torch.Tensor


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _digest(value: Any) -> str:
    return _sha(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


@dataclass(frozen=True, slots=True)
class CacheLineageKey:
    """Model, ordered adapters, rendered grammar, program bytes and register state."""

    loaded_model_fingerprint: str
    adapter_digest: str
    program_digest: str
    kv_policy: str
    quantization: str
    grammar_digest: str
    dtype: str
    static: bool
    sidecar_digest: str = ""
    kv_policy_digest: str = default_kv_digest()

    @classmethod
    def build(cls, *, loaded_model_fingerprint: str, adapters: Any = (), program: bytes = b"",
              kv_policy: str = "default", quantization: str = "none", grammar: str = "",
              dtype: str = "torch.float32", static: bool = False, sidecar: str = "",
              kv_policy_digest: str = default_kv_digest()) -> CacheLineageKey:
        return cls(loaded_model_fingerprint, _digest(adapters), _sha(program), kv_policy,
                   quantization, _sha(grammar.encode()), dtype, static, sidecar, kv_policy_digest)

    def digest(self) -> str:
        return _digest(asdict(self))


class RopeCheck(TypedDict):
    supported: bool
    passed: bool | None
    max_abs_diff: float | None


class ReplayParity(TypedDict):
    max_abs_logit_diff: float
    top1_match: bool
    lineage_key: str
    rope: RopeCheck


@torch.inference_mode()
def rope_batch_row_canary(model: Any) -> RopeCheck:
    """Exercise the model's actual rotary module, with distinct offsets and L=1."""
    base = getattr(model, "_orig_mod", model)
    decoder = getattr(base, "model", base)
    rotary = getattr(getattr(decoder, "language_model", decoder), "rotary_emb", None)
    unavailable = RopeCheck(supported=False, passed=None, max_abs_diff=None)
    if rotary is None or not hasattr(rotary, "inv_freq"):
        return unavailable
    try:
        x = rotary.inv_freq.new_zeros((2, 1, 1), dtype=next(base.parameters()).dtype)
        pos = torch.tensor([[1], [3]], device=x.device)
        pair = rotary(x, pos)
        single = rotary(x[1:], pos[1:])
        if any(t.shape[:2] != (2, 1) for t in pair):
            return RopeCheck(supported=True, passed=False, max_abs_diff=None)
        diff = max(float((b[1:] - s).abs().max()) for b, s in zip(pair, single, strict=True))
        return RopeCheck(supported=True, passed=diff == 0, max_abs_diff=diff)
    except (ValueError, TypeError, RuntimeError, IndexError, AttributeError):
        # Some multimodal rotary modules require several position axes.
        return unavailable


def token_ids(host: Any, value: TokenInput) -> torch.Tensor:
    """Convert text or nonempty [T] or [1, T] integer IDs to [1, T] long IDs on the host device."""
    if isinstance(value, str):
        value = host.tokenizer.encode(value, add_special_tokens=False)
    try:
        ids = torch.as_tensor(value, device="cpu")
    except (ValueError, TypeError, OverflowError, RuntimeError) as exc:
        raise MemorySurgeryError("Expected a non-empty sequence of valid token IDs") from exc
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    get_embeddings = getattr(host.model, "get_input_embeddings", None)
    embeddings = get_embeddings() if callable(get_embeddings) else None
    shape = getattr(getattr(embeddings, "weight", None), "shape", ())
    # MLXSessionModel exposes the checkpoint config without a torch embedding.
    vocab = shape[0] if shape else getattr(getattr(host.model, "config", None), "vocab_size", None)
    if not isinstance(vocab, int) or vocab <= 0:
        raise MemorySurgeryError("Cannot validate token IDs without a model vocabulary size")
    if (ids.ndim != 2 or ids.shape[0] != 1 or not ids.numel()
            or ids.dtype not in (torch.long, torch.int32)
            or ids.min() < 0 or ids.max() >= vocab):
        raise MemorySurgeryError("Expected a non-empty sequence of valid token IDs")
    return ids.to(device=host.device, dtype=torch.long)


def verify_cold_replay_parity(session: Any, prompt_prefix: TokenInput, suffix: TokenInput,
                              *, steering: Any = None) -> ReplayParity:
    """Compare every suffix logit. Tokenize the two raw segments independently."""
    from drowse.generation.prefix_cache import PrefixCache

    with session.memory_scope(steering) as (model, manager), torch.inference_mode():
        prefix = token_ids(session, prompt_prefix)
        full = torch.cat((prefix, token_ids(session, suffix)), dim=1)
        key = session.cache_lineage()
        cache = PrefixCache()
        manager.begin_forward(prefill=True, ends_prompt=False)
        if not cache.build(model, prefix, lineage_key=key):
            raise MemorySurgeryError("Model returned no prefix cache")
        hit = cache.hit(full, lineage_key=key, static_eligible=False, required_max_new_tokens=None)
        if hit is None:
            raise MemorySurgeryError("Could not reuse the prefilled prefix")
        success = False
        try:
            manager.begin_forward(prefill=True, ends_prompt=True, sink_column=None)
            mask = torch.ones_like(full)
            warm = model(input_ids=hit.suffix_ids, attention_mask=mask,
                         past_key_values=hit.past_key_values, use_cache=True).logits
            success = True
        finally:
            cache.release(hit, commit=success)
        manager.reset()
        manager.begin_forward(prefill=True, ends_prompt=True)
        cold = model(input_ids=full, attention_mask=mask, use_cache=False).logits[:, hit.prefix_len:]
        return ReplayParity(max_abs_logit_diff=float((warm.float() - cold.float()).abs().max()),
                            top1_match=torch.equal(warm.argmax(-1), cold.argmax(-1)),
                            lineage_key=key.digest(), rope=session.rope_check)
