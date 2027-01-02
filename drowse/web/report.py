"""Portable comparison and calibration reports. The viewer is a dashboard build asset."""
from __future__ import annotations

from typing import TYPE_CHECKING

from drowse.errors import RequestError
from drowse.web.routes import WebUINotBuilt, dist_path

if TYPE_CHECKING:
    from drowse.verify import CalibrationReport, ComparisonReport

_MARKER = "__DROWSE_STUDY_DATA__"


def render_study_html(report: ComparisonReport | CalibrationReport, *, blind: bool = False) -> str:
    """Embed measurements in inert JSON. The result needs neither server nor weights."""
    try:
        template = (dist_path() / "assets" / "drowse-report.html").read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise WebUINotBuilt("Missing offline report viewer") from exc
    if template.count(_MARKER) != 1:
        raise WebUINotBuilt("Invalid offline report viewer")
    if blind:
        if not hasattr(report, "replies"):
            raise RequestError("Blind review requires a reply comparison.")
        if template.count('<div id="viewer">') != 1:
            raise WebUINotBuilt("Missing blind review viewer")
        template = template.replace('<div id="viewer">', '<div id="viewer" data-blind>')
    # The HTML parser still recognizes </script> inside application/json.
    # Keep all model text as data, never script, markup or a template.
    data = report.model_dump_json().replace("<", r"\u003c")
    return template.replace(_MARKER, data)
