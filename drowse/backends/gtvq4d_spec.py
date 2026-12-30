"""gt-vq4d-v1 manifest. Each shard holds contiguous little-endian fp16 4-vectors."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .errors import BackendError

BROWSER_BUDGET_BYTES = int(2.80 * (1 << 30))


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False, frozen=True, extra="forbid")


class CodebookShard(_Record):
    path: str = Field(pattern=r"^[a-zA-Z0-9_-][a-zA-Z0-9_.-]*\.bin$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    entries: int = Field(gt=0)
    dim: int = Field(ge=4, le=4)
    bytes: int = Field(gt=0)


class Calibration(_Record):
    method: Literal["H_GT + LEACE"]
    loop_passes: int = Field(gt=0)
    loop_scales: list[float]
    leace_rank: int = Field(ge=0)


class GTVQ4DManifest(_Record):
    weight_format: Literal["gt-vq4d-v1"]
    codebooks: list[CodebookShard] = Field(min_length=1)
    calibration: Calibration
    # Peak live bytes including resident codebooks, streamed experts and scratch.
    active_ram_bytes: int = Field(gt=0, le=BROWSER_BUDGET_BYTES)


def validate_manifest(manifest: Mapping[str, Any], shards: Mapping[str, bytes] | None = None) -> GTVQ4DManifest:
    """Validate metadata, additionally verifying every payload when supplied."""
    try:
        spec = GTVQ4DManifest.model_validate(manifest)
    except ValidationError as exc:
        raise BackendError(f"Invalid gt-vq4d-v1 manifest field {exc.errors()[0]['loc']}") from None
    cal = spec.calibration
    if len(cal.loop_scales) != cal.loop_passes or any(s <= 0 for s in cal.loop_scales):
        raise BackendError("Expected one positive H_GT scale per loop pass")
    if len({s.path for s in spec.codebooks}) != len(spec.codebooks):
        raise BackendError("Duplicate codebook shard")
    if sum(s.bytes for s in spec.codebooks) > spec.active_ram_bytes:
        raise BackendError("Resident codebooks exceed declared active RAM")
    for shard in spec.codebooks:
        if shard.bytes != shard.entries * shard.dim * 2:
            raise BackendError("Inconsistent codebook dimensions")
        if shards is not None:
            data = shards.get(shard.path)
            if data is None or len(data) != shard.bytes or hashlib.sha256(data).hexdigest() != shard.sha256:
                raise BackendError("Codebook missing or checksum mismatch")
    return spec
