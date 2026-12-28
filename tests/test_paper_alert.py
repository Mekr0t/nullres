"""The paper-journal alerts, with a fake Telegram session. No network.

Times sit on the 4h grid from PAPER_START. Nothing here is monkeypatched: the
clock, the session, the paths and the report are arguments.
"""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path

import pandas as pd
import pytest
import requests

from nullres import paper as P
from nullres.results import PaperReport

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import paper_alert as A  # noqa: E402

TOKEN = "123456:FAKE-TOKEN-FOR-TESTS"
CHAT = 42
START = P.PAPER_START
BAR = P.BAR
MIN35 = pd.Timedelta("35min")
MONDAY = pd.Timestamp("2027-01-04 08:35")         # a Monday, 08:00 UTC passed
assert START.weekday() == 4 and MONDAY.weekday() == 0


def no_pause(seconds: float) -> None:
    pass


class Response:
    def __init__(self, status: int, body: object = None) -> None:
        self.status_code = status
        self.body = {"ok": True, "result": []} if body is None else body

    def json(self) -> object:
        if isinstance(self.body, Exception):
            raise self.body
        return self.body


class Session:
    """Records what Telegram would have received. `fail` makes every post raise."""

    def __init__(self, fail: bool = False, status: int = 200,
                 updates: list | None = None, answer: object = None,
                 updates_body: object = None) -> None:
        self.fail, self.status, self.updates = fail, status, updates or []
        self.answer, self.updates_body = answer, updates_body
        self.sent: list[str] = []
        self.files: list[tuple[str, bytes]] = []
        self.fail_files = False
        self.posts = 0

    def post(self, url, timeout, json=None, data=None, files=None):
        assert timeout == 20
        if files:
            assert url.endswith("/sendDocument") and data == {"chat_id": CHAT}
            if self.fail or self.fail_files:
                raise requests.ConnectionError(f"could not reach {url}")
            self.files.append(files["document"])
            return Response(self.status, self.answer)
        self.posts += 1
        if self.fail:
            raise requests.ConnectionError(f"could not reach {url}")
        self.sent.append(json["text"])
        return Response(self.status, self.answer)

    def get(self, url, timeout):
        if self.updates_body is not None:
            return Response(200, self.updates_body)
        return Response(200, {"ok": True, "result": self.updates})


def tell_via(session: Session):
    return lambda text: A.send(session, TOKEN, CHAT, text, pause=no_pause)


def attach_via(session: Session):
    return lambda name, content: A.send_file(session, TOKEN, CHAT, name, content,
                                             pause=no_pause)


def fake_report(root, clock):
    return PaperReport(start=START, first_close=START + BAR, started=True,
                       days=3.5, decisions=10, on_time=9, equity=1.02,
                       max_drawdown=-0.01)


def broken_report(root, clock):
    raise RuntimeError("the store is missing")


def set_journal(root: Path, last: pd.Timestamp | None) -> None:
    """The journal holds one line per bar from PAPER_START up to `last`."""
    (root / P.JOURNAL).unlink(missing_ok=True)
    if last is None:
        return
    bars = pd.date_range(START, last, freq=BAR)
    P.append_jsonl(root / P.JOURNAL, [{"bar": P._iso(b)} for b in bars])


def expected(now: pd.Timestamp) -> pd.Timestamp:
    return now.floor(BAR) - BAR


def run(root: Path, now: pd.Timestamp, session: Session, report_fn=fake_report) -> bool:
    return A.alerts(now, root, tell_via(session), attach_via(session), report_fn)


def alarms(session: Session) -> list[str]:
    """The sent texts that are not the weekly summary; these runs are Saturdays."""
    return [t for t in session.sent if not t.startswith("Weekly")]


def state_of(root: Path) -> dict:
    return A.load_state(root / P.DATA_DIR / A.STATE_NAME)


def test_quiet_before_the_start(tmp_path):
    session = Session()
    for now in (START + MIN35, START + BAR + MIN35):
        assert run(tmp_path, now, session)
    assert session.sent == []


def test_one_missing_bar_is_quiet(tmp_path):
    now = START + 3 * BAR + MIN35                 # expects the bar at START + 2 BAR
    set_journal(tmp_path, expected(now) - BAR)
    session = Session()
    assert run(tmp_path, now, session)
    assert alarms(session) == []


def test_two_missing_bars_alert_once_remind_daily_then_recover(tmp_path):
    start = START + 6 * BAR + MIN35               # expects START + 5 BAR
    set_journal(tmp_path, START + 3 * BAR)        # newest is two bars short
    session = Session()

    assert run(tmp_path, start, session)
    assert len(alarms(session)) == 1
    text = alarms(session)[0]
    assert "behind" in text and "bars missing: 2" in text
    assert P._iso(START + 3 * BAR) in text
    assert state_of(tmp_path)["problem_since"] == P._iso(start)

    assert run(tmp_path, start + pd.Timedelta("1h"), session)
    assert len(alarms(session)) == 1              # no repeat within 24 h

    assert run(tmp_path, start + pd.Timedelta("25h"), session)
    assert len(alarms(session)) == 2 and "still behind" in alarms(session)[1]

    later = start + pd.Timedelta("26h")
    set_journal(tmp_path, expected(later))
    assert run(tmp_path, later, session)
    assert len(alarms(session)) == 3 and "caught up" in alarms(session)[2]
    assert state_of(tmp_path)["problem_since"] is None


def test_failed_send_leaves_state_alone_and_leaks_no_token(tmp_path, capsys):
    now = START + 6 * BAR + MIN35
    set_journal(tmp_path, START + 3 * BAR)

    for session in (Session(fail=True), Session(status=500)):
        assert run(tmp_path, now, session) is False
        assert not (tmp_path / P.DATA_DIR / A.STATE_NAME).exists()
    captured = capsys.readouterr()
    assert TOKEN not in captured.out + captured.err
    assert "ConnectionError" in captured.err and "HTTP 500" in captured.err


def test_weekly_summary_once_a_week(tmp_path):
    set_journal(tmp_path, expected(MONDAY))
    session = Session()

    assert run(tmp_path, MONDAY - pd.Timedelta("1h"), session)   # before 08:00
    assert session.sent == []

    assert run(tmp_path, MONDAY, session)
    assert len(session.sent) == 1
    summary = session.sent[0]
    assert "Weekly paper summary" in summary and "check the server" in summary
    assert "return: +2.00 %" in summary and "max drawdown: -1.00 %" in summary
    assert "decisions: 10, on time: 9" in summary

    assert run(tmp_path, MONDAY + pd.Timedelta("4h"), session)
    assert len(session.sent) == 1

    next_monday = MONDAY + pd.Timedelta("7D")
    set_journal(tmp_path, expected(next_monday))
    assert run(tmp_path, next_monday, session)
    assert len(session.sent) == 2


def test_no_summary_with_an_empty_journal(tmp_path):
    monday = pd.Timestamp("2026-12-28 08:35")     # before the start: nothing due
    assert monday.weekday() == 0
    session = Session()
    assert run(tmp_path, monday, session)
    assert session.sent == []
    assert "summary_week" not in state_of(tmp_path)


def test_report_raising_is_sent_as_the_summary(tmp_path):
    set_journal(tmp_path, expected(MONDAY))
    session = Session()
    assert run(tmp_path, MONDAY, session, report_fn=broken_report)
    assert len(session.sent) == 1
    assert "not available" in session.sent[0] and "RuntimeError" in session.sent[0]
    assert state_of(tmp_path)["summary_week"] == "2027-W01"


def test_setup_saves_the_chat_of_the_newest_private_message(tmp_path, capsys):
    config = tmp_path / "nullres-paper" / "telegram.json"
    updates = [
        {"update_id": 1, "message": {"date": 100, "chat": {"id": 7, "type": "group"}}},
        {"update_id": 2, "message": {"date": 300, "chat": {
            "id": CHAT, "type": "private", "first_name": "Alice"}}},
        {"update_id": 3, "message": {"date": 200, "chat": {
            "id": 9, "type": "private", "first_name": "Bob"}}},
    ]
    session = Session(updates=updates)
    code = A.setup(session, config, getpass_fn=lambda prompt: TOKEN,
                   input_fn=lambda prompt: "y", pause=no_pause)
    assert code == 0
    assert json.loads(config.read_text(encoding="utf-8")) == {"token": TOKEN,
                                                             "chat_id": CHAT}
    assert session.sent == ["nullres paper alerts are set up."]
    assert TOKEN not in capsys.readouterr().out
    if os.name != "nt":
        assert stat.S_IMODE(config.stat().st_mode) == 0o600
        assert stat.S_IMODE(config.parent.stat().st_mode) == 0o700


def test_setup_without_a_message_saves_nothing(tmp_path, capsys):
    config = tmp_path / "telegram.json"
    session = Session(updates=[])
    code = A.setup(session, config, getpass_fn=lambda prompt: TOKEN,
                   input_fn=lambda prompt: "y", pause=no_pause)
    assert code == 0
    assert not config.exists() and session.sent == []
    assert "send any message to your bot, then run this again" in capsys.readouterr().out


def test_setup_declined_saves_nothing(tmp_path):
    config = tmp_path / "telegram.json"
    session = Session(updates=[{"message": {"date": 1, "chat": {
        "id": CHAT, "type": "private", "first_name": "Alice"}}}])
    code = A.setup(session, config, getpass_fn=lambda prompt: TOKEN,
                   input_fn=lambda prompt: "n", pause=no_pause)
    assert code == 1 and not config.exists() and session.sent == []


def test_corrupt_state_file_counts_as_empty(tmp_path):
    state = tmp_path / P.DATA_DIR / A.STATE_NAME
    state.parent.mkdir(parents=True)
    state.write_text("{not json", encoding="utf-8")
    set_journal(tmp_path, START + 3 * BAR)
    session = Session()
    assert run(tmp_path, START + 6 * BAR + MIN35, session)
    assert len(alarms(session)) == 1 and "behind" in alarms(session)[0]
    assert state_of(tmp_path)["problem_since"] is not None


def test_main_not_set_up_exits_zero(tmp_path, capsys):
    code = A.main([], root=tmp_path, config=tmp_path / "missing.json")
    assert code == 0
    assert "not set up" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["NaT", "nan", "2027-01-01T00:00:00+00:00",
                                 "2099-01-01T00:00:00Z", 5])
def test_unusable_state_times_never_silence(tmp_path, bad):
    now = START + 6 * BAR + MIN35
    state = tmp_path / P.DATA_DIR / A.STATE_NAME

    # As the time the problem started: a new alert.
    A.save_state(state, {"problem_since": bad, "last_alert": bad})
    set_journal(tmp_path, START + 3 * BAR)
    session = Session()
    assert run(tmp_path, now, session)
    assert len(alarms(session)) == 1 and "is behind" in alarms(session)[0]

    # As the last reminder of an old problem: it falls back to the start.
    A.save_state(state, {"problem_since": P._iso(START), "last_alert": bad})
    session = Session()
    assert run(tmp_path, START + pd.Timedelta("25h"), session)
    assert len(alarms(session)) == 1 and "still behind" in alarms(session)[0]

    # With nothing wrong: no recovery crash.
    A.save_state(state, {"problem_since": bad, "last_alert": bad})
    set_journal(tmp_path, expected(now))
    session = Session()
    assert run(tmp_path, now, session)
    assert alarms(session) == []


@pytest.mark.parametrize("line", [{"x": 1}, [1, 2], "text", {"bar": 5},
                                  {"bar": "NaT"}, {"bar": "2027-01-01T00:00:00+00:00"}])
def test_unreadable_journal_is_a_problem(tmp_path, line):
    start = START + 6 * BAR + MIN35
    set_journal(tmp_path, expected(start))
    P.append_jsonl(tmp_path / P.JOURNAL, [line])
    session = Session()

    assert run(tmp_path, start, session, report_fn=broken_report)
    assert run(tmp_path, start + pd.Timedelta("1h"), session)
    assert len(session.sent) == 1 and "cannot be read" in session.sent[0]
    assert run(tmp_path, MONDAY, session)           # a reminder, and no summary
    assert len(session.sent) == 2 and "still cannot be read" in session.sent[1]
    assert "summary_week" not in state_of(tmp_path)

    later = MONDAY + BAR
    set_journal(tmp_path, expected(later))
    assert run(tmp_path, later, session)
    assert "can be read again" in alarms(session)[-1]
    assert state_of(tmp_path)["problem_since"] is None


def test_unreadable_journal_is_announced_although_already_behind(tmp_path):
    start = START + 6 * BAR + MIN35
    set_journal(tmp_path, START + 3 * BAR)
    session = Session()
    assert run(tmp_path, start, session)
    P.append_jsonl(tmp_path / P.JOURNAL, [{"x": 1}])
    assert run(tmp_path, start + pd.Timedelta("1h"), session)
    assert len(alarms(session)) == 2 and "cannot be read" in alarms(session)[1]


def test_messages_are_cut_to_the_telegram_limit():
    session = Session()
    assert A.send(session, TOKEN, CHAT, "x" * 5000, pause=no_pause)
    assert session.sent == ["x" * 4096]


def test_summary_that_cannot_be_formatted_is_still_sent(tmp_path):
    def no_drawdown(root, clock):
        rep = fake_report(root, clock)
        rep.max_drawdown = None
        return rep

    set_journal(tmp_path, expected(MONDAY))
    session = Session()
    assert run(tmp_path, MONDAY, session, report_fn=no_drawdown)
    assert "not available: TypeError" in session.sent[0]


@pytest.mark.parametrize("answer", [{"ok": False}, {}, [], {"ok": "true"},
                                    ValueError(f"not JSON {TOKEN}")])
def test_http_200_without_ok_is_a_failure(capsys, answer):
    session = Session(answer=answer)
    assert A.send(session, TOKEN, CHAT, "hello", pause=no_pause) is False
    assert session.posts == A.TRIES
    captured = capsys.readouterr()
    assert "without ok" in captured.err and TOKEN not in captured.out + captured.err


@pytest.mark.parametrize("body", [
    [], {"ok": True, "result": None}, {"ok": True, "result": {}}, {"ok": True},
    {"result": [1]}, {"result": [{"message": "hi"}]},
    {"result": [{"message": {"chat": None}}]},
    {"result": [{"message": {"chat": {"type": "private"}}}]},
    {"result": [{"message": {"date": d, "chat": {"id": 1, "type": "private"}}}
                for d in (1, "2")]},
])
def test_setup_on_a_malformed_answer_saves_nothing(tmp_path, capsys, body):
    config = tmp_path / "telegram.json"
    session = Session(updates_body=body)
    code = A.setup(session, config, getpass_fn=lambda prompt: TOKEN,
                   input_fn=lambda prompt: "y", pause=no_pause)
    assert code == 1 and not config.exists() and session.sent == []
    captured = capsys.readouterr()
    assert captured.out == "" and len(captured.err.splitlines()) == 1
    assert "getUpdates failed" in captured.err and TOKEN not in captured.err


def test_the_journal_is_backed_up_once_a_week(tmp_path, capsys):
    set_journal(tmp_path, expected(MONDAY))
    content = (tmp_path / P.JOURNAL).read_bytes()
    session = Session()
    session.fail_files = True
    assert not run(tmp_path, MONDAY, session)
    assert len(session.sent) == 1 and "backup_week" not in state_of(tmp_path)
    streams = capsys.readouterr()
    assert TOKEN not in streams.out + streams.err

    # The upload alone is tried again; then nothing until the next week.
    session.fail_files = False
    for bars in (1, 2):
        assert run(tmp_path, MONDAY + bars * BAR, session)
    assert session.files == [("journal-2027-01-04.jsonl", content)]
    assert sum(text.startswith("Weekly") for text in session.sent) == 1
    set_journal(tmp_path, expected(MONDAY + pd.Timedelta("7D")))
    assert run(tmp_path, MONDAY + pd.Timedelta("7D"), session)
    assert [name for name, _ in session.files][1:] == ["journal-2027-01-11.jsonl"]


def test_a_journal_that_cannot_be_read_is_backed_up_all_the_same(tmp_path):
    path = tmp_path / P.JOURNAL
    path.parent.mkdir(parents=True)
    path.write_bytes(b'{"no":"bar"}\n')
    session = Session()
    assert run(tmp_path, MONDAY, session)
    assert session.files == [("journal-2027-01-04.jsonl", b'{"no":"bar"}\n')]


def test_nothing_to_back_up(tmp_path):
    session = Session()
    assert run(tmp_path, START + MIN35, session)
    assert session.files == []
