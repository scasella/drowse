"""Offline witness checks. This import path must work without any model runtime."""

from __future__ import annotations

import operator
import zipfile
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any

from .bundle import (
    PROTOCOLS,
    REQUIRED,
    Evidence,
    Row,
    Source,
    SplitLockbox,
    canonical,
    decode,
    inventory,
    evaluation_items,
    read_members,
    sha256,
    validate_programs,
)
from .errors import WitnessError
from .metrics import number, recompute

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}
ALIASES = {"S_4": "s4", "S_2": "s2", "Δ_specific": "delta_specific"}
INVALID = (ValueError, TypeError, KeyError, IndexError, AttributeError, ArithmeticError, RecursionError)


@dataclass
class WitnessVerificationReport:
    """Offline outcome with recomputed metrics, predicate results and findings.

    Terminal statuses are PASS, FAIL_TAMPER (unreadable or invalid bundle),
    FAIL_SPLIT_LEAK (overlap or missing registration), FAIL_RECOMPUTE_MISMATCH
    (inconsistent metrics or invalid claims) and FAIL_CLAIM (false predicate).
    """

    status: str
    tamper_detected: bool = False
    discrepancies: int = 0
    findings: list[str] = field(default_factory=list)
    summary: Row = field(default_factory=dict)
    predicates: dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Row:
        return asdict(self)


def load_evidence(path: Source) -> tuple[Evidence, Row, SplitLockbox]:
    files = read_members(path)
    manifest = decode(files["manifest.json"])
    if (
        not REQUIRED.issubset(files)
        or type(manifest["format_version"]) is not int
        or manifest["format_version"] != 1
        or manifest["protocol"] not in PROTOCOLS
        or not manifest["created_at_utc"]
        or not manifest["drowse_version"]
        or inventory(files) != manifest["sha256_inventory"]
    ):
        raise WitnessError("Invalid manifest or member inventory")
    rows = [decode(line) for line in files["receipts.jsonl"].splitlines()]
    evidence = Evidence(
        manifest["protocol"],
        rows,
        model_source_fingerprint=manifest["model_source_fingerprint"],
        loaded_model_fingerprint=manifest["loaded_model_fingerprint"],
    )
    for name, raw in files.items():
        if name.startswith("program"):
            if name == "program.json" and raw == b"null":
                continue
            digest = sha256(raw)
            if name not in ("program.json", f"program-{digest}.json") or not isinstance(decode(raw), dict):
                raise WitnessError("Invalid program member")
            evidence.programs[digest] = raw.decode()
    validate_programs(rows, evidence.programs)
    lock = decode(files["split_lockbox.json"])
    if not {"dev_hashes", "eval_hashes", "excluded_hashes"} <= lock.keys():
        raise WitnessError("Incomplete lockbox")
    return evidence, decode(files["claims.json"]), SplitLockbox(**lock)


def metric(summary: Row, key: str) -> Any:
    value = summary
    for part in ALIASES.get(key, key).split("."):
        value = value[part]
    return value


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b and isinstance(a, bool) == isinstance(b, bool)


def verify_witness_bundle(path: Source) -> WitnessVerificationReport:
    """Check integrity, splits, recomputed metrics and claims without a model.

    Return a ``WitnessVerificationReport`` with the first failing stage or PASS.
    Summary and claim keys accept the aliases S_4, S_2 and Δ_specific for
    s4, s2 and delta_specific respectively.
    """
    return verify_and_read(path)[0]


def verify_and_read(path: Source) -> tuple[WitnessVerificationReport, Evidence | None]:
    """Return the exact checked snapshot for live replay without reopening the source."""
    try:
        evidence, claims, lock = load_evidence(path)
        if lock.leaks:
            return WitnessVerificationReport("FAIL_SPLIT_LEAK", findings=sorted(lock.leaks)), None
        evaluated = {sha256(canonical(item)) for item in evaluation_items(evidence.receipts)}
        if not evaluated.issubset(lock.eval_hashes):
            return WitnessVerificationReport("FAIL_SPLIT_LEAK", findings=["Unregistered evaluation item"]), None
    except (*INVALID, OSError, EOFError, zipfile.BadZipFile, RuntimeError, zlib.error) as exc:
        return WitnessVerificationReport("FAIL_TAMPER", tamper_detected=True, findings=[str(exc)]), None
    report = WitnessVerificationReport("PASS")
    try:
        report.summary = recompute(evidence.protocol, evidence.receipts)
        if not isinstance(claims["claims"], list) or not claims["summary"]:
            raise WitnessError("Expected assertions and a nonempty summary")
        missing = report.summary.keys() - {ALIASES.get(k, k) for k in claims["summary"]}
        if missing:
            report.findings.append("Incomplete summary, missing " + ", ".join(sorted(missing)))
        for key, value in claims["summary"].items():
            if not _same(metric(report.summary, key), value):
                report.findings.append(f"Summary mismatch at {key}")
        for claim in claims["claims"]:
            name = claim["id"]
            if not isinstance(name, str) or not name or name in report.predicates:
                raise WitnessError("Expected distinct nonempty claim IDs")
            actual = number(metric(report.summary, claim["metric"]))
            if actual != number(claim["claimed_value"]):
                report.findings.append(f"Claimed value mismatch at {name}")
            report.predicates[name] = OPS[claim["op"]](actual, number(claim["threshold"]))
    except INVALID as exc:
        report.findings.append(f"Invalid evidence or claim ({exc})")
    report.discrepancies = len(report.findings)
    if report.discrepancies:
        report.status = "FAIL_RECOMPUTE_MISMATCH"
    elif not all(report.predicates.values()):
        report.status = "FAIL_CLAIM"
    return report, evidence
