"""Shared CLI and HTTP workflows for portable packs."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from drowse.base.paths import encode_release_id, manifold_dir, tensor_filename
from drowse.base.staging import staging_area
from drowse.errors import ManifoldNotFoundError, RequestError
from drowse.geometry.platonic import extract_portable_anchors, transport_portable_pack
from drowse.model.fingerprint import loaded_model_fingerprint
from drowse.store import selectors
from drowse.store.archive import export_drowse_archive, extract_drowse_archive, load_portable_anchors
from drowse.store.install import install_closure
from drowse.store.manifold_lifecycle import transfer_manifold

if TYPE_CHECKING:
    from drowse.session.session import DrowseSession


def _installed(name: str) -> Path:
    selector = selectors.parse(name)
    if selector.kind != "name" or ":" in name:
        raise RequestError("Expected one installed manifold name")
    matches = selectors.resolve(selector)
    if not matches:
        raise ManifoldNotFoundError(f"Manifold {name!r} is not installed")
    return matches[0].folder


def export_anchored_pack(
    host: DrowseSession,
    name: str,
    output: str | Path | None,
    *,
    prompts: Sequence[str] | None = None,
) -> Path:
    """Export one installed raw manifold with portable anchors as a .drowse v2 archive.

    Use shipped defaults or supply 8–1024 distinct nonblank prompts with
    enough training rows for the fitted rank. The anchor manifest (1 MiB)
    includes the prompt texts. Projections must fit in under 250 KB.
    """
    folder = _installed(name)
    key = f"{folder.parent.name}/{folder.name}"
    anchors = extract_portable_anchors(host, key, anchor_prompts=prompts)
    return export_drowse_archive(folder.parent.name, folder.name, output=output, portable_anchors=anchors)


def transfer_pack(
    host: DrowseSession,
    source: str | Path,
    *,
    n_nulls: int = 99,
    seed: int = 0,
    save: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Paths are supplied by the CLI only. An HTTP name always uses the selector index."""
    with staging_area() as area:
        closure = extract_drowse_archive(source, area) if isinstance(source, Path) else None
        if closure is not None:
            folder = closure.manifold
            anchors = closure.portable_anchors
            if anchors is None:
                raise RequestError("Archive has no portable anchors. Export with --with-anchors.")
        else:
            folder = _installed(str(source))
            if save and folder.parent.name == "default":
                raise RequestError("To save a bundled manifold locally, transfer its anchored .drowse archive")
            anchors = load_portable_anchors(folder)
        with host.verification_scope():
            report = transport_portable_pack(host, anchors, n_nulls=n_nulls, seed=seed)
            result = report.to_dict()
            if save:
                filename = tensor_filename(host.model_id, transferred_from=anchors.source_model_id)
                if len(filename) + len(".12345678.tmp") + 1 > 255:
                    raise RequestError("Variant filename is too long. Use shorter model IDs to save a transfer.")
                # A new pack and its variant are promoted together. For an
                # existing local pack only the variant leaves the stage.
                source_folder = None
                if closure is not None:
                    installed = manifold_dir("local", closure.folder.name)
                    if installed.exists():
                        source_folder = closure.manifold
                        folder = installed
                transfer_manifold(
                    folder,
                    source_folder=source_folder,
                    force=force,
                    from_model=anchors.source_model_id,
                    to_model=host.model_id,
                    alignment=report,
                    transfer_quality_estimate=report.reality_score,
                    source_model_fingerprint=anchors.source_model_fingerprint,
                    expected_nodes_sha256=anchors.nodes_sha256,
                    target_model_fingerprint=loaded_model_fingerprint(host.model, host.model_id),
                    whitener=host.whitener,
                    target_layer_means=host.layer_means,
                )
                if closure is not None and source_folder is None:
                    folder = install_closure(closure, as_=None, source="local", force=False)
                suffix = encode_release_id(anchors.source_model_id)
                result["saved_variant"] = f"{folder.parent.name}/{folder.name}:from-{suffix}"
            return result
