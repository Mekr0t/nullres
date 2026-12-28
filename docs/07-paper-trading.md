# 07 - Paper trading

One rule, `carry_staggered`, is paper traded from 2027-01-01. Nothing is ever
ordered: the harness writes down what the rule would hold, and later computes
what that would have been worth.

The rule, the coins (December 2021, top 40), `configs/xrule_4h.toml` and the
start are constants in `nullres/paper.py`, not options. A start that can be
moved is tuning.

**A KILLED 2026 holdout ends it.** See the terms in
[04 - Labels and strategies](04-labels-and-strategies.md). The result here
decides nothing by itself.

## Commands

```bash
python -m nullres paper run       # journal the closed bars with no decision yet
python -m nullres paper report    # the account; asks the exchange nothing
python -m nullres paper check     # the API against the cached 2025 archive
```

`run` needs `data/universe-um-4h-2021-12.txt`, which the research runs wrote.
Before the first paper bar has closed it says when that is and requests nothing.
Otherwise it fetches closed 4h bars and settled funding from the public REST
API. No key, no account. If a request for bars or funding fails, or a coin that is trading lacks
its newest bar or a due funding settlement, nothing is journaled: a failed
download must not look like a dead coin. The next run catches up. Missing quotes
are only recorded as missing.

On Windows, `scripts/paper_task.ps1` registers a task for your user that runs
`paper run` three minutes after every 4h close, and `-Remove` removes it. It
runs while you are logged on, and after the PC was off.

On a Linux server, `scripts/paper_run.sh` is the same for cron; the line for the
crontab is at its top. The server must not be in a country Binance refuses.

## Files

| file | what it holds |
|---|---|
| `paper/journal.jsonl` | one line per 4h decision bar; commit it, it is the evidence |
| `data/paper/bars/`, `data/paper/funding/` | what was fetched; the API can drop delisted coins later |
| `data/paper/revisions.jsonl` | values served differently later; the first one is kept |
| `data/paper/task.log` | output of the scheduled task |

No line in any of them is rewritten. A line torn by an interrupted write stays,
is skipped and is reported.

A journal line holds the decision bar, its close (the fill time), when it was
written, the target weights, the commit, a hash of the config and coin list and,
if on time, the best bid and ask of the coins concerned.

## On time and reconstructed

A decision is **on time** if it was written within 30 minutes of its fill time,
and **reconstructed** if it was written later, for instance after the PC was
off. Both come from data up to their own bar only, so both are out of sample.
Only the on-time ones say something about execution: the quoted half-spread and
how far the price had moved from the assumed fill, the open of the next bar.

Every run and report computes the journaled targets again. A **mismatch** means
look-ahead, or data that was revised or lost. It is reported and the journal is
left as it is.

## The account

The journaled targets go through the backtest engine, with the same daily reset,
costs, impact, funding and margin. A decision is marked once the price two bars
later is known. A liquidation ends the account. No Sharpe ratio is shown before
90 days.

## Alerts on Telegram

`scripts/paper_alert.py` sends plain-text messages about the journal. It reads
`paper/journal.jsonl` and `data/paper/task.log`. For the weekly summary it also
runs the paper report, which reads the config, the coin list and the stored
bars. It asks the exchange nothing.

- **Behind**: the newest journaled bar is two or more 4h bars older than the
  last closed bar. One missed bar heals itself and sends nothing. The message
  says when it started, the newest journaled bar, how many bars are missing and
  the last five lines of `task.log`. It is repeated at most once every 24 hours
  while it lasts, and once more when it is over.
- **Journal unreadable**: a line that parses but cannot be used (no `bar`, not
  an object) is a problem of its own, with the same repeat and all-clear. No
  summary is sent while it lasts.
- **Weekly summary**: on the first run on or after Monday 08:00 UTC, once per
  ISO week and only once the journal has a line. It gives the days covered, the
  return, the max drawdown, decisions on time and in total, mismatches,
  revisions, damaged lines and any liquidation. It is also the sign of life: if
  it stops coming, check the server. Nothing else can report a dead server,
  because a dead server sends nothing.

- **Backup**: right after the summary, `paper/journal.jsonl` itself, as a file.
  A server that breaks costs at most the records of a week. The decisions could
  be computed again, but not when they were written or what the quotes were.

Setup, once, as the user who runs cron. First send any message to your bot in
Telegram, then:

```bash
.venv/bin/python scripts/paper_alert.py --setup
```

The token is asked for without echo. The setup finds the chat of the newest
private message, asks you to confirm its name, sends a test message and saves
both to `~/.config/nullres-paper/telegram.json`, created readable by you only.
Without a message yet it saves nothing. Without the file, the script prints one
line and exits 0.

The crontab line, the same minute of every 4th hour as the run, UTC:

```
35 */4 * * * /home/USER/projects/nullres-paper/.venv/bin/python /home/USER/projects/nullres-paper/scripts/paper_alert.py
```

The state of the alerts is in `data/paper/alert_state.json`. A failed send is
tried again on the next run. The token never goes to stdout, stderr or a log.
