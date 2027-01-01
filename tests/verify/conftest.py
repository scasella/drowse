from typing import Any

import pytest
import torch

from drowse.geometry.domains import BoxAxis, BoxDomain
from drowse.geometry.manifold import Manifold
from drowse.geometry.subspace import fit_curved_subspace
from tests.support.manifolds import stamp_current_geometry


@pytest.fixture
def curve(tiny_session: Any) -> Manifold:
    """Fit a parabola through the tiny session's neutral mean."""
    domain = BoxDomain([BoxAxis("t", periodic=False, lo=-1.0, hi=1.0)])
    coords = torch.tensor([[-1.0], [0.0], [1.0]])
    mean = tiny_session.layer_means[1]
    centers = mean.repeat(3, 1)
    centers[:, :2] += torch.cat((coords, coords.square()), dim=1)
    frame = fit_curved_subspace(
        centers, domain.embed(coords), neutral_mean=mean, whitener=tiny_session.whitener, layer=1
    ).subspace
    manifold = stamp_current_geometry(Manifold("curve", domain, ["left", "center", "right"], coords, {1: frame}))
    tiny_session.registry.put_manifold(manifold.name, manifold)
    return manifold
