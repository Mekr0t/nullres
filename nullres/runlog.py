"""The evidence layer beneath the graveyard.

Two things are being kept, and keeping them apart is the whole design:

    runs/*.json          machine-written, append-only, never hand-edited.
                         What was measured, under exactly which config, at
                         which commit. Boring by design.

    docs/05-graveyard.md hand-written. WHY it died and what it means. That
                         judgement is the actual work and stays human.

Neither half works alone. Prose without evidence rots — six months on, nobody
can reproduce "mean AUC 0.5443". Evidence without prose is a spreadsheet that
teaches nothing: no log entry will ever contain "one bear market wearing a
trend-following costume". Graveyard entries cite run ids; run records point
back at the graveyard.

The one capability that genuinely needs the machine layer is recognising that
you are about to re-run something you already killed. Markdown cannot do that.
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

RUNS_DIR = "runs"

# Changing these does not make an experiment a different experiment, so they are
# excluded from the fingerprint and from distance comparisons.
COSMETIC = {"name", "out_dir", "cache_dir", "prior_trials"}

# Command-line arguments that pick which DATA an experiment runs on. Like the
# `data.*` config keys, a change here is a new experiment, not a near miss.
DATA_ARGS = {"universe", "symbols", "top_n", "holdout"}

# Command-line arguments that pick WHAT is tested. That momentum died says
# nothing about carry, or about a model on the same panel.
STRATEGY_ARGS = {"rule"}

# `robust`'s transfer arguments change the battery, not the thing being tested,
# so they count as separate trials but do not hide a killed config.
BATTERY_ARGS = {"transfer_symbols", "transfer_start"}

# Config keys added after the ledger existed, with the value that means "as
# before". At that value a key is left out of the fingerprint, so an old record
# still matches a re-run of the same file; at any other value it counts like
# every other key. The values are frozen here on purpose, not read from the
# dataclass: a later change of default IS a different experiment. When you add a
# config key, add it here too.
ADDED_KEYS = {"margin.enabled": True, "margin.maintenance_rate": 0.025,
              "cost.impact_coef": 0.0, "cost.capital_usd": 100_000.0}

# What xsec wrote before it recorded its arguments.
_LEGACY_XSEC = re.compile(r"(\d+) symbols, top_n=(\d+|None)")


@dataclass
class RunRecord:
    """One execution of one command against one config."""

    id: str
    timestamp: str
    command: str
    config_name: str
    config_hash: str
    git_sha: str
    git_dirty: bool
    config: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    verdict: str | None = None          # KILLED | SURVIVED | None
    notes: str = ""
    # How many distinct parameter combinations this run evaluated. A `run` over
    # five strategies is five; a 25-cell sweep is twenty-five. This is the
    # multiple-testing exposure the run added, and aggregating it across the
    # ledger is the only honest input to `deflated_sharpe`.
    #
    # None means the record predates the field. It is NOT the same as 1, and
    # defaulting it to 1 silently counted a 23-cell robustness battery as a
    # single look — an undercount, in the flattering direction, invisible
    # because the dataclass default filled the hole. `unrecorded_variants`
    # counts these so the gap can be reported rather than absorbed.
    variants: int | None = None
    # Experiment parameters that came from the command line or the API rather
    # than the config file, non-default ones only. None means the record
    # predates the field; see `record_args`.
    args: dict[str, Any] | None = None

    @property
    def short_id(self) -> str:
        return self.id[:8]


def flatten_config(cfg: Any, prefix: str = "") -> dict[str, Any]:
    """Flatten nested dataclasses to {"data.symbol": "BTCUSDT", ...}."""
    out: dict[str, Any] = {}
    if is_dataclass(cfg):
        items = [(f.name, getattr(cfg, f.name)) for f in fields(cfg)]
    elif isinstance(cfg, dict):
        items = list(cfg.items())
    else:
        return {prefix.rstrip("."): cfg}

    for key, value in items:
        path = f"{prefix}{key}"
        if is_dataclass(value) or isinstance(value, dict):
            out.update(flatten_config(value, f"{path}."))
        elif isinstance(value, list):
            out[path] = ",".join(map(str, value))
        else:
            out[path] = value
    return out


def _significant(flat: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in flat.items()
           if k.rsplit(".", 1)[-1] not in COSMETIC
           and not (k in ADDED_KEYS and v == ADDED_KEYS[k])}
    if "cost.impact_coef" not in out:       # nothing reads the account size then
        out.pop("cost.capital_usd", None)
    return out


def _with_args(cfg: Any, args: dict[str, Any] | None) -> dict[str, Any]:
    flat = _significant(flatten_config(cfg))
    flat.update({f"args.{k}": v for k, v in (args or {}).items()})
    return flat


def config_hash(cfg: Any, args: dict[str, Any] | None = None) -> str:
    """Stable fingerprint of everything that makes this a distinct experiment.

    `args` holds only the parameters that differ from their defaults, so a
    default run hashes exactly as it did before arguments were fingerprinted.
    """
    payload = json.dumps(_with_args(cfg, args), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def record_args(record: RunRecord) -> dict[str, Any]:
    """The record's arguments, reconstructed for records that predate them.

    Derived at read time because the ledger is append-only. Two assumptions,
    neither of which the old records can prove on their own:

    * Every legacy `xsec` record covering more than the 11 default symbols used
      `--universe 2021-12`. It is the only wide universe in the documents and in
      `scripts/reproduce_all.py`, and its captured output shows 136 symbols of
      which the noted 123 ever pass the top-40 screen. `top_k` and `rebalance`
      were left at their defaults (the variant counts confirm the k sweep).
    * Every legacy `robust` record on `btc_4h_deriv` used
      `--transfer-start 2021-12`, the documented command for both ML strategies.

    Legacy `sweep` and `ablate` records all used the default strategy and group.
    """
    if record.args is not None:
        return record.args
    if record.command == "xsec":
        match = _LEGACY_XSEC.fullmatch(record.notes)
        if match:
            out: dict[str, Any] = {}
            if int(match[1]) > 11:
                out["universe"] = "2021-12"
            if match[2] != "None":
                out["top_n"] = int(match[2])
            return out
    if record.command == "robust" and record.config_name == "btc_4h_deriv":
        return {"transfer_start": "2021-12"}
    return {}


def fingerprint(record: RunRecord) -> str:
    """`record.config_hash`, corrected for arguments it was written without."""
    if record.args is None:
        derived = record_args(record)
        if derived:
            return config_hash(record.config, derived)
    return record.config_hash


def config_distance(a: Any, b: Any, a_args: dict[str, Any] | None = None,
                    b_args: dict[str, Any] | None = None) -> tuple[int, list[str]]:
    """How many meaningful parameters differ, and which.

    Used to answer "is this config a near-miss of something already killed".
    A distance of 0 means you are re-running an identical experiment; 1-3 means
    you are tuning around one that may already be dead.
    """
    fa, fb = _with_args(a, a_args), _with_args(b, b_args)
    keys = set(fa) | set(fb)
    differing = sorted(k for k in keys if str(fa.get(k)) != str(fb.get(k)))
    return len(differing), differing


def _status_path(line: str) -> str:
    """The path out of one `git status --porcelain` line."""
    path = line[3:].strip()
    if " -> " in path:                      # a rename; judge the destination
        path = path.split(" -> ", 1)[1].strip()
    return path.strip('"')


def _git_state(repo: Path, runs_dir: str = RUNS_DIR) -> tuple[str, bool]:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    sha = run("rev-parse", "--short", "HEAD") or "unknown"

    # `git_dirty` answers one question: was the CODE that produced this result
    # uncommitted, so that the recorded SHA does not reproduce it? The ledger's
    # own output must not count toward that. Writing a record dirties the tree,
    # so every run after the first in a session reported dirty against pristine
    # code — the flag was true almost always, which is the same as saying
    # nothing. Changes under `runs/` are therefore ignored.
    prefix = runs_dir.rstrip("/") + "/"
    dirty = any(
        not _status_path(line).startswith(prefix)
        for line in run("status", "--porcelain").splitlines()
        if line.strip()
    )
    return sha, dirty


def count_trials(runs: list[RunRecord], prior: int = 0,
                 pending: tuple[str, str, int] | None = None) -> int:
    """Distinct parameter combinations explored, across every recorded run.

    This is deliberately GLOBAL rather than scoped to one config. The question
    multiple-testing correction asks is "how many things did you look at before
    reporting this one", and a researcher who would have published whichever of
    six configs worked has tried all six — not one.

    It counts DISTINCT experiments, not executions. Summing every record made
    the correction a function of how often commands were run: repeating one
    `xsec` five times took the count 230 -> 270 and quietly lowered every
    reported deflated Sharpe without a single new hypothesis being tested, which
    also means a number quoted in the docs could not be reproduced later. Each
    (config fingerprint, command) pair therefore contributes once, at the
    largest variant count seen for it — a re-run is the same look, and a wider
    sweep of the same config is a bigger one.

    `prior` declares trials that predate the ledger. Undercounting is the
    failure this whole function exists to fix, so an honest estimate of past
    work belongs here rather than a zero.

    `pending` is the run about to happen, as `(config_hash, command, variants)`.
    It is folded into the same dedupe rather than added on top, because adding
    it on top reintroduces the bug in miniature: re-running an experiment
    already in the ledger would nudge its own trial count up by its own size
    every time, so a reported deflated Sharpe drifted with each verification.
    Folded in, a re-run adds nothing and only a wider sweep of the same config
    raises the count.
    """
    seen: dict[tuple[str, str], int] = {}
    if pending is not None:
        config_hash_, command, variants = pending
        seen[(config_hash_, command)] = max(int(variants), 1)
    for record in runs:
        # Calibration is not exploration. `configs/null.toml` runs the pipeline
        # on a random walk to prove the harness finds nothing; it tests no
        # hypothesis about any market, and counting it would mean that
        # verifying your instrument made every real result deflate harder.
        if str(record.config.get("data.source", "")) == "synthetic":
            continue
        key = (fingerprint(record), record.command)
        declared = 1 if record.variants is None else max(record.variants, 1)
        seen[key] = max(seen.get(key, 0), declared)
    return prior + sum(seen.values())


def unrecorded_variants(runs: list[RunRecord]) -> int:
    """Records written before `variants` existed, each counted as a single look.

    Reported rather than repaired: the ledger is append-only and back-filling a
    guess would be worse than naming the gap. A non-zero count means the true
    multiple-testing exposure is HIGHER than `count_trials` returns.
    """
    return sum(1 for r in runs if r.variants is None)


def record_run(cfg: Any, command: str, metrics: dict[str, Any] | None = None,
               verdict: str | None = None, notes: str = "", variants: int = 1,
               runs_dir: str = RUNS_DIR, repo: Path | None = None,
               args: dict[str, Any] | None = None) -> RunRecord:
    """Append one record. Never overwrites: the log is a ledger, not a cache."""
    repo = repo or Path.cwd()
    now = datetime.now(timezone.utc)
    sha, dirty = _git_state(repo)
    chash = config_hash(cfg, args)

    # Deterministic id from (config, command, time) so two runs never collide.
    seed = f"{chash}|{command}|{now.isoformat()}"
    run_id = hashlib.sha256(seed.encode()).hexdigest()[:12]

    record = RunRecord(
        id=run_id,
        timestamp=now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        command=command,
        config_name=getattr(cfg, "name", "unnamed"),
        config_hash=chash,
        git_sha=sha,
        git_dirty=dirty,
        config=flatten_config(cfg),
        metrics=metrics or {},
        verdict=verdict,
        notes=notes,
        variants=max(int(variants), 1),      # always written; never left unset
        args=dict(args or {}),               # likewise: {} means "all default"
    )

    out = Path(runs_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{now:%Y%m%d-%H%M%S}-{run_id[:8]}.json"
    path.write_text(json.dumps(asdict(record), indent=2, default=str))
    return record


def load_runs(runs_dir: str = RUNS_DIR) -> list[RunRecord]:
    """Every record on disk, newest last. Corrupt files are skipped, not fatal."""
    out = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        try:
            raw = json.loads(path.read_text())
            out.append(RunRecord(**raw))
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
    return out


def find_similar(cfg: Any, runs: list[RunRecord], max_distance: int = 3,
                 verdict: str | None = "KILLED",
                 args: dict[str, Any] | None = None
                 ) -> list[tuple[int, list[str], RunRecord]]:
    """Past runs whose config is within `max_distance` parameters of this one.

    This is the reason the machine layer exists. Nobody re-reads a 294-line
    markdown file before every experiment, so eighteen months from now the dead
    end gets re-run. A config comparison does not forget.

    **A change of data is a change of experiment.** Counting every key equally
    made `data.symbol: BTCUSDT -> DOGEUSDT` a distance of 1, identical to
    `min_hold: 84 -> 85` — so testing a dead rule on a completely different
    asset was flagged as re-treading a dead end, which it is not. Whatever
    killed a rule on BTC is not evidence about SOL. Runs whose data differs are
    therefore not near-misses at all, no matter how close the rest looks. The
    warning has to stay rare or it gets ignored, which costs more than it saves.
    A different universe or `top_n` is different data in the same sense, and a
    different cross-sectional rule is a different strategy.
    """
    unrelated = {f"args.{k}" for k in DATA_ARGS | STRATEGY_ARGS}

    def tested(values: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in values.items() if k not in BATTERY_ARGS}

    hits = []
    for record in runs:
        if verdict and record.verdict != verdict:
            continue
        distance, differing = config_distance(
            cfg, record.config, tested(args or {}), tested(record_args(record)))
        if any(k.startswith("data.") or k in unrelated for k in differing):
            continue
        if distance <= max_distance:
            hits.append((distance, differing, record))
    return sorted(hits, key=lambda h: h[0])


def format_warning(hits: list[tuple[int, list[str], RunRecord]]) -> str:
    """Render the near-miss warning. Empty string when there is nothing to say."""
    if not hits:
        return ""
    lines = [
        f"  WARNING: this config is within {hits[0][0]} parameter(s) of "
        f"{len(hits)} run(s) already marked KILLED."
    ]
    for distance, differing, record in hits[:3]:
        changed = ", ".join(differing[:4]) or "nothing — this is an exact re-run"
        lines.append(f"    {record.timestamp[:10]}  {record.config_name:<16} "
                     f"{record.command:<8} [{record.short_id}]  differs by: {changed}")
    lines.append("    See docs/05-graveyard.md before spending time on this.")
    return "\n".join(lines)
