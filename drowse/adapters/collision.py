"""Aligned raw-token diagnostics. Position i names the input predicting token i+1."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, ExitStack
from dataclasses import replace
from functools import partial
from typing import Any, Literal, Protocol

import torch
from typing_extensions import NotRequired, TypedDict

from drowse.adapters.errors import AdapterError, AdapterIncompatibleError
from drowse.adapters.loader import Site
from drowse.adapters.runtime import AdapterManager, Mount
from drowse.model.anatomy import proj_weight

RepairMode = Literal["mask_positions", "site_filter", "input_nullspace", "shift_centroid"]
Matrix = torch.Tensor | list[list[float]]
Matrices = Matrix | Mapping[Site, Matrix] | Mapping[str, Matrix]


class Host(Protocol):
    @property
    def adapters(self) -> AdapterManager: ...
    @property
    def tokenizer(self) -> Any: ...
    @property
    def device(self) -> torch.device: ...
    def verification_scope(self) -> AbstractContextManager[None]: ...


class CollisionToken(TypedDict):
    text_index: int
    position: int
    token_id: int
    token: str
    kl: float
    js: float
    flip: bool
    old_top1: int
    new_top1: int
    reference_id: int
    probability_drop: float


class CollisionReport(TypedDict):
    tokens: list[CollisionToken]
    top: list[CollisionToken]
    total_kl: float
    flips: int
    concentration: dict[str, float]
    after_kl: NotRequired[float]
    kl_reduction: NotRequired[float]
    rescued: NotRequired[int]
    regressed: NotRequired[int]
    retention_delta: NotRequired[float]
    after_tokens: NotRequired[list[CollisionToken]]


class LeakageRow(TypedDict):
    layer: int
    site: str
    eps_basis: float
    eps_sample: float
    eps_functional: float


class LeakageReport(TypedDict):
    sites: list[LeakageRow]
    output_kl: float
    layer_kl: dict[str, float]
    cascade_amplification: float


def _matrix(data: Matrices, key: Site, width: int, *, basis: bool) -> torch.Tensor:
    label = f"L{key[0]}.{key[1]}"
    try:
        if isinstance(data, Mapping):
            values: Mapping[Any, Matrix] = data
            data = values[key] if key in values else values[label]
        matrix = (
            data.detach().cpu().double() if isinstance(data, torch.Tensor) else torch.tensor(data, dtype=torch.float64)
        )
    except (KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise AdapterError(f"Missing or invalid matrix at {label}") from exc
    if (
        matrix.ndim != 2
        or not matrix.numel()
        or matrix.shape[0 if basis else 1] != width
        or not torch.isfinite(matrix).all()
    ):
        raise AdapterError(
            f"Expected finite {'basis columns' if basis else 'activation rows'} of width {width} at {label}"
        )
    if basis and (
        matrix.shape[1] > width
        or not torch.allclose(matrix.T @ matrix, torch.eye(matrix.shape[1], dtype=matrix.dtype), atol=1e-5)
    ):
        raise AdapterError(f"Expected orthonormal basis columns at {label}")
    return matrix


def _inputs(host: Host, texts: str | Sequence[str]) -> list[torch.Tensor]:
    result = []
    for text in [texts] if isinstance(texts, str) else texts:
        ids = host.tokenizer.encode(text, add_special_tokens=False)
        limit = getattr(host.adapters.model.config, "max_position_embeddings", None)
        if not ids or (isinstance(limit, int) and len(ids) > limit):
            raise AdapterError("Probe must contain tokens and fit the model context")
        result.append(torch.tensor([ids], dtype=torch.long, device=host.device))
    if not result:
        raise AdapterError("Provide at least one probe text")
    return result


def _forward(host: Host, ids: torch.Tensor, selection: Sequence[Mount]) -> torch.Tensor:
    with host.adapters.use(selection):
        return _logits(host, ids)


def _base_inputs(host: Host, mount: Mount, inputs: list[torch.Tensor]) -> Iterator[tuple[Site, torch.Tensor]]:
    chunks: dict[Site, list[torch.Tensor]] = {key: [] for key in mount.selected()}

    def capture(key: Site, module: Any, args: Any, output: Any) -> None:
        chunks[key].append(args[0].flatten(0, -2).detach().cpu().double())

    with host.adapters.use([]), ExitStack() as hooks:
        for key in chunks:
            hooks.callback(mount.targets[key].register_forward_hook(partial(capture, key)).remove)
        for ids in inputs:
            host.adapters.model(input_ids=ids, use_cache=False)

    for key, parts in chunks.items():
        if not parts:
            raise AdapterError(f"No projection inputs captured at L{key[0]}.{key[1]}")
        rows = torch.cat(parts)
        parts.clear()
        if not rows.numel() or not torch.isfinite(rows).all():
            raise AdapterError(f"Empty or non-finite projection inputs at L{key[0]}.{key[1]}")
        yield key, rows


@torch.inference_mode()
def capture_adapter_subspace(
    host: Host,
    adapter_name: str,
    protected_texts: str | Sequence[str],
    *,
    heldout_texts: str | Sequence[str] | None = None,
    rank: int = 8,
) -> tuple[dict[Site, torch.Tensor], dict[Site, torch.Tensor]]:
    """Return per-site protected bases V and optional held-out activations X.

    With adapters disabled, collect CPU fp64 projection inputs. The uncentered
    SVD gives V of shape [d_in, k] with orthonormal columns, k <= rank.
    X holds [N, d_in] token rows, or its mapping is empty without held-out texts.
    """
    if type(rank) is not int or rank < 1:
        raise AdapterError("rank must be a positive integer")
    protected_inputs = _inputs(host, protected_texts)
    heldout_inputs = _inputs(host, heldout_texts) if heldout_texts is not None else None
    with host.verification_scope():
        mount = host.adapters.get(adapter_name)
        for key in mount.selected():
            weight = getattr(mount.targets[key], "weight", None)
            if not isinstance(weight, torch.Tensor) or not torch.is_floating_point(weight):
                raise AdapterIncompatibleError(
                    "Protected subspace capture requires floating PyTorch projections (unsupported on MLX)"
                )
        basis_v = {}
        for key, rows in _base_inputs(host, mount, protected_inputs):
            _, _, vh = torch.linalg.svd(rows, full_matrices=False)
            k = min(rank, vh.shape[0], rows.shape[1])
            if k < 1 or not torch.isfinite(vh[:k]).all():
                raise AdapterError(f"Invalid protected basis at L{key[0]}.{key[1]}")
            basis_v[key] = vh[:k].T.contiguous()
        heldout_x = dict(_base_inputs(host, mount, heldout_inputs)) if heldout_inputs is not None else {}
        return basis_v, heldout_x


def _logits(host: Host, ids: torch.Tensor) -> torch.Tensor:
    return host.adapters.model(input_ids=ids, use_cache=False).logits[0].detach().cpu()


def _kl(logp: torch.Tensor, logq: torch.Tensor) -> torch.Tensor:
    return (logp.exp() * (logp - logq)).sum(-1).clamp_min(0)


def _log_probs(base: torch.Tensor, changed: torch.Tensor) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
    # Bound temporary fp64 vocabulary buffers independently of context length.
    for start in range(0, len(base), 32):
        p, q = (t[start : start + 32].double().log_softmax(-1) for t in (base, changed))
        if not torch.isfinite(p).all() or not torch.isfinite(q).all():
            raise AdapterError("Non-finite logits in adapter comparison")
        yield start, p, q


def _rows(host: Host, index: int, ids: torch.Tensor, base: torch.Tensor, changed: torch.Tensor) -> list[CollisionToken]:
    tokens = ids[0].tolist()
    rows: list[CollisionToken] = []
    for start, p, q in _log_probs(base, changed):
        midpoint = torch.logaddexp(p, q) - math.log(2)
        kl = _kl(p, q)
        js = (_kl(p, midpoint) + _kl(q, midpoint)) / 2
        for j, (old, new) in enumerate(zip(p.argmax(-1).tolist(), q.argmax(-1).tolist(), strict=True)):
            i = start + j
            ref = tokens[i + 1] if i + 1 < len(tokens) else old
            rows.append(
                CollisionToken(
                    text_index=index,
                    position=i,
                    token_id=tokens[i],
                    token=host.tokenizer.decode([tokens[i]]),
                    kl=float(kl[j]),
                    js=float(js[j]),
                    flip=old != new,
                    old_top1=old,
                    new_top1=new,
                    reference_id=ref,
                    probability_drop=float(p[j, ref].exp() - q[j, ref].exp()),
                )
            )
    return rows


def _repair(
    new: Mount,
    mode: RepairMode,
    positions: tuple[int, ...],
    sites: Sequence[str] | None,
    basis: Matrices | None,
    shifts: dict[Site, torch.Tensor],
) -> Mount:
    if mode == "mask_positions":
        return replace(new, excluded=positions)
    if mode == "site_filter":
        if not sites or not set(sites) <= {k[1] for k in new.selected()}:
            raise AdapterError("Select sites from the active adapter projections")
        return replace(new, sites=tuple(sites)).checked()
    changed = dict(new.adapter.factors)
    for key, pair in new.selected().items():
        if mode == "input_nullspace" and basis is not None:
            a = pair.a.double()
            v = _matrix(basis, key, a.shape[1], basis=True)
            changed[key] = replace(pair, a=a - (a @ v) @ v.T)
        elif mode == "shift_centroid":
            b = pair.b.double()
            shift = shifts[key]
            unit = shift / shift.norm().clamp_min(1e-30)
            changed[key] = replace(pair, b=b - unit[:, None] * (unit @ b))
        else:
            raise AdapterError("Unknown repair mode or missing protected basis")
    return replace(new, adapter=replace(new.adapter, factors=changed))


def _capture_inputs(key: Site, positions: tuple[int, ...], sums: dict[Site, torch.Tensor]):
    def capture(module: Any, args: Any, output: Any) -> None:
        rows = args[0].flatten(0, -2)[list(positions)]
        sums[key] += rows.sum(0, dtype=sums[key].dtype)

    return capture


def _prepare_shift_centroid(
    new: Mount, positions: tuple[int, ...]
) -> tuple[tuple[int, ...], dict[Site, torch.Tensor]]:
    flagged = tuple(p for p in positions if new.positions is None or p in new.positions)
    sums: dict[Site, torch.Tensor] = {}
    if not flagged:
        raise AdapterError("No selected position receives the adapter")
    # Keep the running sum on the projection's device throughout capture.
    for key, pair in new.selected().items():
        weight = getattr(new.targets[key], "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise AdapterIncompatibleError(
                "shift_centroid repair requires direct PyTorch projection weights (unsupported on MLX)"
            )
        device = weight.device
        dtype = torch.float64 if device.type == "cpu" else torch.float32
        sums[key] = torch.zeros(pair.a.shape[1], dtype=dtype, device=device)
    return flagged, sums


def _build_collision_report(
    before: list[CollisionToken], after: list[CollisionToken], top_k: int
) -> CollisionReport:
    ranked = sorted(before, key=lambda row: -row["kl"])
    total = math.fsum(r["kl"] for r in ranked)

    def share(n: int) -> float:
        return math.fsum(r["kl"] for r in ranked[:n]) / total if total else 0.0

    report = CollisionReport(
        tokens=before,
        top=ranked[:top_k],
        total_kl=total,
        flips=sum(r["flip"] for r in before),
        concentration={
            "top_1pct": share(math.ceil(len(before) / 100)),
            "top_5pct": share(math.ceil(len(before) / 20)),
            "top_k": share(top_k),
        },
    )
    if after:
        report["after_tokens"] = after
        report["after_kl"] = math.fsum(r["kl"] for r in after)
        report["kl_reduction"] = total - report["after_kl"]
        report["rescued"] = sum(a["flip"] and not b["flip"] for a, b in zip(before, after, strict=True))
        report["regressed"] = sum(not a["flip"] and b["flip"] for a, b in zip(before, after, strict=True))
        report["retention_delta"] = (report["rescued"] - report["regressed"]) / len(before)
    return report


@torch.inference_mode()
def _compare(
    host: Host,
    texts: str | Sequence[str],
    *,
    adapter_old: str | None,
    adapter_new: str,
    top_k: int,
    stack: bool,
    mode: RepairMode | None = None,
    protected_basis_V: Matrices | None = None,
    collision_positions: Sequence[int] | None = None,
    sites: Sequence[str] | None = None,
) -> CollisionReport:
    if type(top_k) is not int or top_k < 1:
        raise AdapterError("top_k must be a positive integer")
    if collision_positions is not None and any(type(p) is not int for p in collision_positions):
        raise AdapterError("Expected integer collision positions")
    with host.verification_scope():
        old = [] if adapter_old is None else [host.adapters.get(adapter_old)]
        new = host.adapters.get(adapter_new)
        prior = old if stack else []
        before: list[CollisionToken] = []
        after: list[CollisionToken] = []
        inputs = _inputs(host, texts)
        positions = tuple(dict.fromkeys(collision_positions or ()))
        if mode in ("mask_positions", "shift_centroid") and (
            not positions or min(positions) < 0 or max(positions) >= min(t.shape[1] for t in inputs)
        ):
            raise AdapterError("Specify collision positions present in each probe")
        flagged, sums = _prepare_shift_centroid(new, positions) if mode == "shift_centroid" else ((), {})

        # Only the unrepaired forwards contribute to the fit.
        baselines: list[torch.Tensor] = []
        for index, ids in enumerate(inputs):
            base = _forward(host, ids, old)
            with ExitStack() as hooks:
                for key in sums:
                    capture = _capture_inputs(key, flagged, sums)
                    hooks.callback(new.targets[key].register_forward_hook(capture).remove)
                changed = _forward(host, ids, [*prior, new])
            before.extend(_rows(host, index, ids, base, changed))
            del changed
            if mode is not None:
                baselines.append(base)

        if mode is not None:
            # The local write is linear. Project each site's pooled input once.
            shifts = {}
            for key, pooled in sums.items():
                pair = new.adapter.factors[key]
                mean = pooled.cpu().double() / (len(inputs) * len(flagged))
                shifts[key] = pair.b.double() @ (pair.a.double() @ mean)
            repair = _repair(new, mode, positions, sites, protected_basis_V, shifts)
            with host.adapters.use([*prior, repair]):
                for index, (ids, base) in enumerate(zip(inputs, baselines, strict=True)):
                    after.extend(_rows(host, index, ids, base, _logits(host, ids)))
    return _build_collision_report(before, after, top_k)


def scan_token_collisions(
    host: Host,
    prompt_or_texts: str | Sequence[str],
    *,
    adapter_old: str | None = None,
    adapter_new: str,
    top_k: int = 10,
    stack: bool = True,
) -> CollisionReport:
    """Compare old with old + new, or old with new alone when stack=False.

    A missing old adapter selects the base model. Compute KL and Jensen-Shannon
    divergence in nats in 32-token fp64 chunks and rank positions by KL.
    """
    return _compare(host, prompt_or_texts, adapter_old=adapter_old, adapter_new=adapter_new, top_k=top_k, stack=stack)


def preview_collision_repair(
    host: Host,
    texts: str | Sequence[str],
    *,
    adapter_old: str | None = None,
    adapter_new: str,
    mode: RepairMode,
    protected_basis_V: Matrices | None = None,
    collision_positions: Sequence[int] | None = None,
    sites: Sequence[str] | None = None,
    top_k: int = 10,
    stack: bool = True,
) -> CollisionReport:
    """Compare original and temporary repairs against the same reference logits.

    The input_nullspace repair takes V of shape [d_in, k] with orthonormal
    columns and uses A - (A V) Vᵀ. Both passes score 32-token fp64 chunks.
    Retention delta is (rescued flips - new flips) / number of positions.
    """
    return _compare(
        host,
        texts,
        adapter_old=adapter_old,
        adapter_new=adapter_new,
        top_k=top_k,
        stack=stack,
        mode=mode,
        protected_basis_V=protected_basis_V,
        collision_positions=collision_positions,
        sites=sites,
    )


@torch.inference_mode()
def measure_nullspace_leakage(
    host: Host,
    adapter_name: str,
    *,
    protected_basis_V: Matrices,
    heldout_activations_X: Matrices,
    texts: str | Sequence[str] = ("The answer is", "1 + 2 ="),
) -> LeakageReport:
    """Measure mounted factors against V [d_in, k] with orthonormal columns
    and held-out activation rows X [N, d_in], without projecting A or X.

    For base weight W, combined factor and mount scale s, and e = 1e-12,
    the per-site ratios use Frobenius norms except for spectral norm ||A||₂.

        eps_basis      = ||A V|| / (||A|| + e)
        eps_sample     = ||X Aᵀ|| / (||X|| ||A||₂ + e)
        eps_functional = |s| ||X Aᵀ Bᵀ|| / (||X Wᵀ|| + e)

    Full and single-layer output KL sum over probes in 32-token fp64 chunks.
    """
    with host.verification_scope():
        mount = host.adapters.get(adapter_name)
        rows: list[LeakageRow] = []
        for key, pair in mount.selected().items():
            a, b = pair.a.double(), pair.b.double()
            v = _matrix(protected_basis_V, key, a.shape[1], basis=True)
            x = _matrix(heldout_activations_X, key, a.shape[1], basis=False)
            target = mount.targets[key]
            weight = getattr(target, "weight", None)
            if not isinstance(weight, torch.Tensor) or not torch.is_floating_point(weight):
                raise AdapterIncompatibleError("Functional leakage requires a floating PyTorch base projection")
            w = proj_weight(target).detach().cpu().double()
            xa = x @ a.T
            rows.append(
                LeakageRow(
                    layer=key[0],
                    site=key[1],
                    eps_basis=float((a @ v).norm() / (a.norm() + 1e-12)),
                    eps_sample=float(xa.norm() / (x.norm() * torch.linalg.matrix_norm(a, ord=2) + 1e-12)),
                    eps_functional=float(
                        (xa @ b.T).norm() * abs(pair.scale * mount.scale) / ((x @ w.T).norm() + 1e-12)
                    ),
                )
            )
        single = {str(r["layer"]): 0.0 for r in rows}
        total = 0.0
        for ids in _inputs(host, texts):
            base = _forward(host, ids, [])

            def divergence(m: Mount) -> float:
                changed = _forward(host, ids, [m])
                return math.fsum(float(_kl(p, q).sum()) for _, p, q in _log_probs(base, changed))

            total += divergence(mount)
            for layer in single:
                single[layer] += divergence(replace(mount, layers=(int(layer),)))
        return LeakageReport(
            sites=rows, output_kl=total, layer_kl=single, cascade_amplification=total / max(sum(single.values()), 1e-12)
        )
