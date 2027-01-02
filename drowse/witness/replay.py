"""Live, stateless parity against verified raw receipts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from drowse.errors import DrowseError

from .bundle import Evidence, Row, Source, sha256
from .errors import WitnessConflict, WitnessError

if TYPE_CHECKING:
    from drowse.generation.sampling import SamplingConfig


@dataclass
class ReplayReport:
    """Exact match counts, fraction and maximum absolute drift across replay comparisons.

    Logit drift remains ``None`` when no recorded logits were compared.
    """

    total: int = 0
    exact_matches: int = 0
    exact_match_rate: float = 0.0
    max_logprob_drift: float = 0.0
    max_logit_drift: float | None = None
    max_metric_drift: float = 0.0

    def to_dict(self) -> Row:
        return asdict(self)

    def compare(self, old: Row, new: Row) -> None:
        def drift(a: Any, b: Any) -> float:
            if isinstance(a, dict) and isinstance(b, dict):
                return max((drift(v, b.get(k)) for k, v in a.items()), default=0.0)
            if isinstance(a, list) and isinstance(b, list):
                return max((drift(x, y) for x, y in zip(a, b)), default=0.0)
            if type(a) in (int, float) and type(b) in (int, float):
                return abs(a - b)
            return 0.0

        self.total += 1
        match = True
        for k, v in old.items():
            if v != new.get(k):
                match = False
            delta = drift(v, new.get(k))
            if k == "logits" and v is not None:
                self.max_logit_drift = max(self.max_logit_drift or 0.0, delta)
            elif k == "logprobs":
                self.max_logprob_drift = max(self.max_logprob_drift, delta)
            elif k not in ("text", "token_ids"):
                self.max_metric_drift = max(self.max_metric_drift, delta)
        self.exact_matches += int(match)
        self.exact_match_rate = self.exact_matches / self.total


def replay_witness_bundle(session: Any, path: Source) -> ReplayReport:
    """Replay a PASS or FAIL_CLAIM witness statelessly inside ``verification_scope()``.

    Regenerate temporary null-arena directions from the recorded seed and
    settings. Adapter receipts can select matching, already loaded adapters
    only. Replay never loads paths supplied by an untrusted bundle.
    """
    try:
        return _replay(session, path)
    except DrowseError:
        raise
    except (KeyError, TypeError, ValueError, AttributeError, IndexError, OverflowError) as exc:
        raise WitnessError("Malformed witness replay receipt") from exc


def _sampling_config(values: Row, **overrides: Any) -> SamplingConfig:
    from drowse.generation.sampling import SamplingConfig

    config = {**values, **overrides}
    if config.get("logit_bias") is not None:
        config["logit_bias"] = {int(k): v for k, v in config["logit_bias"].items()}
    return SamplingConfig(**config)


def _replay_row(session: Any, report: ReplayReport, row: Row, steering: str | None) -> Row:
    expected = row.get("program_sha256")
    actual = sha256(session.steering_program_json(steering).encode()) if steering else None
    if actual != expected:
        raise WitnessConflict("Steering no longer lowers to the sealed Program")
    fresh = []
    for panel in row.get("panels", [row]):
        if "choices" in panel:
            choices = session.score_choices(
                panel["prompt"],
                panel["choices"],
                assistant_prefix=panel.get("assistant_prefix", ""),
                steering=steering,
            ).choices
            new = dict(
                probabilities=[c.prob_sum for c in choices],
                logprobs=[c.sum_logprob for c in choices],
                token_ids=[list(c.token_ids) for c in choices],
            )
        else:
            if "prompt" not in panel or not ("text" in panel or "token_ids" in panel):
                raise WitnessError("Receipt lacks a replayable output")
            config = panel.get("sampling") or {}
            # Loom may have recorded token rows without collecting logprobs.
            logprobs = config.get("logprobs") if "gen_seat" in panel else 0
            sampling = _sampling_config(config, seed=panel.get("seed"), logprobs=logprobs)
            emitted: list[float | None] = []

            def collect(text: str, thinking: bool, tid: int | None, lp: float | None, *args: Any) -> None:
                if tid is not None:
                    emitted.append(lp)

            r = session.generate(
                panel["prompt"],
                stateless=True,
                on_token=collect,
                steering=steering or "",
                sampling=sampling,
                thinking=panel.get("thinking"),
                raw=panel.get("raw", False),
                system_prompt=panel.get("system_prompt"),
                gen_seat=panel.get("gen_seat", "assistant"),
                append_same_role=False,
            ).first
            new = dict(
                text=r.text,
                token_ids=r.tokens,
                logprobs=emitted if "gen_seat" in panel else [lp for _, lp, _ in r.logprobs or []],
                scores={k: v.coords[0] for k, v in r.probe_readings.items() if v.coords},
            )
        old = {k: panel[k] for k in new if k in panel and not (k == "logprobs" and not panel[k])}
        report.compare(old, new)
        fresh.append(new)
    return {**row, "panels": fresh}


def _replay_envelope_or_xray(session: Any, report: ReplayReport, evidence: Evidence) -> None:
    from drowse.verify import EnvelopeThresholds
    from .capture import capture_envelope
    from .xray import run_model_xray

    rows = evidence.receipts
    first = rows[0]

    def envelope_trials(receipts: list[Row]) -> list[Row]:
        if evidence.protocol == "envelope":
            return receipts
        return next((r.get("trials", []) for r in receipts if r["item_id"] == "steering_cliff"), [])

    trials = envelope_trials(rows)
    thresholds = EnvelopeThresholds()
    if trials:
        thresholds = EnvelopeThresholds(**{"entropy_floor_ratio": None, **trials[0]["thresholds"]})
    if evidence.protocol == "xray":
        scan = run_model_xray(
            session, checks=[r["item_id"] for r in rows], seed=first["seed"], max_tokens=first["max_tokens"],
            envelope_thresholds=thresholds,
        )
        fresh = scan.evidence
    else:
        _, fresh = capture_envelope(
            session,
            first["selector"],
            [r["prompt"] for r in rows if r["alpha"] == 0],
            [r["alpha"] for r in rows],
            sampling=_sampling_config(first["sampling"]),
            max_new_tokens=first["sampling"]["max_tokens"],
            thresholds=thresholds,
        )
    # Older envelopes used the absolute floor and recorded negatives before the baseline.
    if trials and "entropy_floor_ratio" not in trials[0]["thresholds"]:
        replayed = envelope_trials(fresh.receipts)
        replayed.sort(key=lambda row: row["alpha"])
        for receipt in replayed:
            receipt["thresholds"].pop("entropy_floor_ratio", None)
    if fresh.programs != evidence.programs:
        raise WitnessConflict("Experiment used different programs")
    for old, new in zip(rows, fresh.receipts, strict=True):
        if len(old.get("panels", [])) != len(new.get("panels", [])) or len(old.get("trials", [])) != len(
            new.get("trials", [])
        ):
            raise WitnessConflict("Experiment roster changed")
        for key in ("panels", "trials"):
            if key in old:
                for a, b in zip(old[key], new.get(key, [])):
                    for x, y in zip(a.get("panels", [a]), b.get("panels", [b])):
                        report.compare(x, y)
        if "panels" not in old and "trials" not in old:
            report.compare(old, new)
        elif "result" in old:
            report.compare(old["result"], new["result"])


def _replay_with_adapters(session: Any, report: ReplayReport, row: Row) -> None:
    adapters = row.get("adapters", [])
    if not isinstance(adapters, list) or not all(
        isinstance(item, dict) and isinstance(item.get("name"), str) for item in adapters
    ):
        raise WitnessConflict("Expected a list of named adapter receipts")
    if not adapters:
        _replay_row(session, report, row, row.get("steering"))
        return
    # A receipt may select already loaded LoRAs, never open a path from a bundle.
    names = [item["name"] for item in adapters]
    available = {item["name"]: item for item in session.adapters.list()}
    if any(name not in available for name in names):
        raise WitnessConflict("Load the adapters recorded in the witness before replay")
    with session.adapters.use(names):
        if session.adapters.receipt() != adapters:
            raise WitnessConflict("Adapter digests or settings differ from the witness")
        _replay_row(session, report, row, row.get("steering"))


def _replay(session: Any, path: Source) -> ReplayReport:
    from .capture import identify
    from .verifier import verify_and_read

    verified, evidence = verify_and_read(path)
    if evidence is None or verified.status not in ("PASS", "FAIL_CLAIM"):
        raise WitnessError(f"Cannot replay {verified.status}")
    report = ReplayReport()
    with session.verification_scope():
        if (
            evidence.loaded_model_fingerprint
            and identify(session, evidence.protocol).loaded_model_fingerprint != evidence.loaded_model_fingerprint
        ):
            raise WitnessConflict("Loaded model fingerprint differs from witness")
        rows = evidence.receipts
        first = rows[0]
        if evidence.protocol == "null_arena":
            from drowse.verify import run_null_arena
            from .metrics import arm_score

            # The transient aliases are gone. Regenerate their exact seeded writes
            # and compare Program bytes while each temporary profile is installed.
            arms = iter(rows)

            def score(host: Any, expression: str | None) -> float:
                return arm_score(_replay_row(session, report, next(arms), expression))

            run_null_arena(
                session,
                first["selector"],
                scorer=score,
                n_nulls=len(rows) - 2,
                seed=first["seed"],
                alpha=first["alpha"],
                layers=first["layers"],
                record=False,
            )
        elif evidence.protocol in ("xray", "envelope"):
            _replay_envelope_or_xray(session, report, evidence)
        else:
            for row in rows:
                _replay_with_adapters(session, report, row)
    return report
