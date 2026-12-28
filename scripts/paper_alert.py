"""Telegram messages about the paper-trading journal, for cron on a server.

    python scripts/paper_alert.py --setup    # once: bot token, chat, a test message
    python scripts/paper_alert.py            # cron, minute 35 of every 4th hour, UTC

`scripts/paper_run.sh` writes the journal, and nothing else says when that
stops. This script reads the journal and the task log, and for the weekly
summary runs `paper.report()`, which also reads the config, the coin list and
the stored bars. It asks the exchange nothing. It cannot see a dead server: a
weekly summary that stops arriving is the signal, which is why the summary says
so.

Once a week it also sends the journal itself, as a file. That is the backup: the
decisions could be computed again, but not when they were written or what the
quotes were.

Token and chat id live in a file under the user's config directory, created
readable by that user only. Request errors are reduced to their type before
they are printed, because the token is part of the request URL.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nullres import paper as P  # noqa: E402
from nullres.results import PaperReport  # noqa: E402

CONFIG = Path.home() / ".config" / "nullres-paper" / "telegram.json"
STATE_NAME = "alert_state.json"
TASK_LOG = "task.log"
API = "https://api.telegram.org/bot{token}/{method}"
TIMEOUT = 20
TRIES = 3
#: The longest text Telegram takes.
MAX_TEXT = 4096
#: A problem is repeated at most this often while it lasts.
REMINDER = pd.Timedelta("24h")
#: Missing bars from this count on. One missed bar heals itself on the next run.
PROBLEM_AT = 2
Tell = Callable[[str], bool]
Attach = Callable[[str, bytes], bool]


def send(session, token: str, chat_id: int, text: str,
         pause: Callable[[float], None] = time.sleep) -> bool:
    """Deliver `text`; True once Telegram has accepted it. Plain text, retried."""
    return _post(session, token, "sendMessage", pause,
                 json={"chat_id": chat_id, "text": text[:MAX_TEXT]})


def send_file(session, token: str, chat_id: int, name: str, content: bytes,
              pause: Callable[[float], None] = time.sleep) -> bool:
    """Deliver a file, on the same terms as `send`."""
    return _post(session, token, "sendDocument", pause,
                 data={"chat_id": chat_id}, files={"document": (name, content)})


def _post(session, token: str, method: str, pause: Callable[[float], None],
          **payload) -> bool:
    url = API.format(token=token, method=method)
    problem = "no attempt"
    for attempt in range(TRIES):
        if attempt:
            pause(2 * attempt)
        try:
            resp = session.post(url, timeout=TIMEOUT, **payload)
        except requests.RequestException as exc:
            problem = type(exc).__name__          # its text holds the URL
        else:
            problem = f"HTTP {resp.status_code}"
            if resp.status_code == 200:
                try:
                    body = resp.json()
                except ValueError:
                    body = None
                if isinstance(body, dict) and body.get("ok") is True:
                    return True
                problem += " without ok"
    print(f"paper_alert: Telegram send failed ({problem})", file=sys.stderr)
    return False


def load_state(path: Path) -> dict:
    """The alert state. An unreadable file counts as empty."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(path: Path, state: dict) -> None:
    """Replaced in one step: a crash leaves the old state or the new, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _when(text, now: pd.Timestamp) -> pd.Timestamp | None:
    """A time from the state, or None if it cannot be used: a bad state may cost
    an extra message, never silence one."""
    try:
        when = P._time(text) if text else None
    except (AttributeError, OverflowError, TypeError, ValueError):
        return None
    if when is None or pd.isna(when) or when.tzinfo is not None or when > now:
        return None
    return when


def _journal(root: Path) -> dict:
    """The journal by bar. Raises if a line or its bar time cannot be used."""
    journal, _ = P.read_journal(root)
    if any(pd.isna(bar) or bar.tzinfo is not None for bar in journal):
        raise ValueError("unusable bar time")
    return journal


def _tail(path: Path) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return "(no task.log yet)"
    return "\n".join(lines[-5:])[-1000:]


def _week(now: pd.Timestamp) -> str:
    iso = now.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"


def _summary(now: pd.Timestamp, root: Path, report_fn) -> str:
    head = f"Weekly paper summary, {P._iso(now)}. If this stops coming, check the server."
    try:
        rep: PaperReport = report_fn(root, clock=lambda: now)
        equity = ("not yet marked" if rep.equity is None
                  else f"{100 * (rep.equity - 1):+.2f} %")
        liquidated = "none" if rep.liquidated_at is None else P._iso(rep.liquidated_at)
        return "\n".join([
            head,
            f"days covered: {rep.days:.1f}",
            f"return: {equity}",
            f"max drawdown: {100 * rep.max_drawdown:.2f} %",
            f"decisions: {rep.decisions}, on time: {rep.on_time}",
            f"mismatches: {len(rep.mismatches)}, revisions: {len(rep.revisions)}, "
            f"damaged lines: {rep.damaged_lines}",
            f"liquidated: {liquidated}",
        ])
    except Exception as exc:              # noqa: BLE001, a summary must not stop alerts
        return f"{head}\nnot available: {type(exc).__name__}: {exc}"


def alerts(now: pd.Timestamp, root: Path, tell: Tell, attach: Attach,
           report_fn=P.report) -> bool:
    """Send whatever is due at `now`. False if a message could not be sent.

    State changes only after Telegram accepted the message, so a failed send is
    simply tried again on the next run.
    """
    state_path = root / P.DATA_DIR / STATE_NAME
    state = load_state(state_path)
    try:
        journal, broken = _journal(root), None
    except Exception as exc:              # noqa: BLE001, any such journal is a problem
        journal, broken = {}, f"{type(exc).__name__}: {exc}"
    newest = max(journal) if journal else P.PAPER_START - P.BAR
    expected = now.floor(P.BAR) - P.BAR
    missing = 0 if broken else round((expected - newest) / P.BAR)
    kind = "journal" if broken else "behind"
    was = state.get("problem_kind") or "behind"
    since = _when(state.get("problem_since"), now)
    last_alert = _when(state.get("last_alert"), now) or since
    stamp = P._iso(now)
    ok = True

    if broken or missing >= PROBLEM_AT:
        if since is None or was != kind:
            lead = "The paper journal cannot be read." if broken else "Paper trading is behind."
            change = {"problem_since": stamp, "last_alert": stamp, "problem_kind": kind}
        elif now - last_alert >= REMINDER:
            what = "The paper journal still cannot be read" if broken \
                else "Paper trading is still behind"
            lead = f"{what}, since {P._iso(since)}."
            change = {"last_alert": stamp}
        else:
            lead = None
        if lead:
            if broken:
                detail = broken[:500]
            else:
                newest_text = P._iso(newest) if journal else "none, the journal is empty"
                detail = f"newest journaled bar: {newest_text}\nbars missing: {missing}"
            text = (f"{lead}\n{detail}\n"
                    f"task.log, last lines:\n{_tail(root / P.DATA_DIR / TASK_LOG)}")
            if tell(text):
                state.update(change)
                save_state(state_path, state)
            else:
                ok = False
    elif since is not None:
        what = "The paper journal can be read again" if was == "journal" \
            else "Paper trading caught up"
        newest_text = P._iso(newest) if journal else "none, the journal is empty"
        if tell(f"{what}. The problem began {P._iso(since)}.\n"
                f"Newest journaled bar: {newest_text}."):
            state.update(problem_since=None, last_alert=None, problem_kind=None)
            save_state(state_path, state)
        else:
            ok = False

    # The first run on or after Monday 08:00 UTC of each ISO week.
    monday = now.normalize() - pd.Timedelta(days=now.weekday()) + pd.Timedelta("8h")
    if journal and now >= monday and state.get("summary_week") != _week(now):
        if tell(_summary(now, root, report_fn)):
            state["summary_week"] = _week(now)
            save_state(state_path, state)
        else:
            ok = False

    # The backup, byte for byte and also when the journal cannot be read. It has
    # its own week, so a failed upload is tried again without a second summary.
    path = root / P.JOURNAL
    content = path.read_bytes() if path.exists() else b""
    if content and now >= monday and state.get("backup_week") != _week(now):
        if attach(f"journal-{now:%Y-%m-%d}.jsonl", content):
            state["backup_week"] = _week(now)
            save_state(state_path, state)
        else:
            ok = False
    return ok


def _write_config(path: Path, data: dict) -> None:
    """The file is created 600 and never chmodded afterwards, so no one else can read it."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def setup(session, config: Path = CONFIG, getpass_fn=getpass.getpass,
          input_fn=input, pause: Callable[[float], None] = time.sleep) -> int:
    """Interactive: find the chat through the bot's newest private message."""
    token = getpass_fn("Bot token (not shown): ").strip()
    if not token:
        print("no token given; nothing saved")
        return 1
    try:
        resp = session.get(API.format(token=token, method="getUpdates"), timeout=TIMEOUT)
        if resp.status_code != 200:
            print(f"Telegram getUpdates failed (HTTP {resp.status_code})", file=sys.stderr)
            return 1
        updates = resp.json()["result"]
        if not isinstance(updates, list):
            raise TypeError("result is not a list")
        private = [u["message"] for u in updates
                   if (u.get("message") or {}).get("chat", {}).get("type") == "private"]
        chat = (max(private, key=lambda m: m.get("date", 0))["chat"]
                if private else None)
        question = chat and (f"Use the chat with {chat.get('first_name', '?')} "
                             f"(id {chat['id']})? [y/n] ")
    except (requests.RequestException, AttributeError, KeyError, TypeError,
            ValueError) as exc:
        print(f"Telegram getUpdates failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    if chat is None:
        print("send any message to your bot, then run this again")
        return 0
    answer = input_fn(question)
    if answer.strip().lower() != "y":
        print("nothing saved")
        return 1
    if not send(session, token, chat["id"], "nullres paper alerts are set up.", pause):
        print("the test message failed; nothing saved")
        return 1
    _write_config(config, {"token": token, "chat_id": chat["id"]})
    print(f"saved to {config}")
    return 0


def main(argv: list[str] | None = None, *, root: Path = ROOT, config: Path = CONFIG,
         session=None, now: pd.Timestamp | None = None, report_fn=P.report,
         pause: Callable[[float], None] = time.sleep, getpass_fn=getpass.getpass,
         input_fn=input) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--setup", action="store_true",
                        help="find the chat, send a test message, save the config")
    args = parser.parse_args(argv)
    session = session or requests.Session()
    if args.setup:
        return setup(session, config, getpass_fn, input_fn, pause)
    if not config.exists():
        print("paper alerts are not set up; run scripts/paper_alert.py --setup")
        return 0
    try:
        cfg = json.loads(config.read_text(encoding="utf-8"))

        def tell(text: str) -> bool:
            return send(session, cfg["token"], cfg["chat_id"], text, pause)

        def attach(name: str, content: bytes) -> bool:
            return send_file(session, cfg["token"], cfg["chat_id"], name, content,
                             pause)

        ok = alerts(now or P.utc_now(), root, tell, attach, report_fn)
    except Exception as exc:              # noqa: BLE001, one line for cron's mail
        print(f"paper_alert: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
