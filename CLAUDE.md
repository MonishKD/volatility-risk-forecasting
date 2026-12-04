# CLAUDE.md

Shared instructions for every coding agent working in this repo, for every team member.
Personal preferences go in `CLAUDE.local.md` or `~/.claude/CLAUDE.md`, not here.

## Project

QUARCC research project: can machine learning forecast daily variance of SPY, TLT and GLD
better than HAR and GARCH, and do better forecasts improve VaR calibration and
volatility targeting?

- **`START_HERE_CODING_AGENT.md` is the only scope and protocol document.** Read the
  sections relevant to your task before coding. (`PROJECT_BRIEF.md` was removed on
  2026-11-15. Don't recreate it or follow plans from it.)
- Reference papers are in `risk-volatility-documentation/` (HAR guide, electricity HAR-GARCH
  paper, `arch` manual).
- The team is students learning ML for finance. Explain financial and statistical ideas
  briefly as they come up. Avoid overengineering. When you make a methodological
  choice, write down why in the relevant report README.

## Commands

```bash
uv sync                                  # install dependencies into .venv
uv run pytest                            # offline test suite, < 1 s, no internet
uv run python scripts/run_baselines.py   # download snapshots if missing, evaluate, write reports/
```

## Research rules (never break these)

1. **Holdout:** 2021-01-01 onward is the final holdout. Do not download, plot, print, score
   or tune on it. Configs end at 2020-12-31. Only the holdout story (US-09) may change that,
   after a freeze tag.
2. **Timing:** a forecast with origin t is made after the close of session t and uses
   returns through r[t] only. It predicts sessions t+1..t+h and is never tradable at the
   close of t.
3. **Units:** forecasts, targets and losses are daily variance (squared log returns).
   Convert to annualized volatility only for plots.
4. **Label maturity:** a training row is usable at a refit only if its whole target has
   happened by that refit cutoff (`walk_forward.training_rows`).
5. **One evaluation loop:** every model implements `models/base.py::ForecastModel`
   (`fit` / `predict`) and runs through `evaluation/walk_forward.walk_forward`. Don't write
   a separate evaluation path. All models for an asset and horizon must share the same
   forecast origins and targets.
6. **No random CV or shuffling.** Hyperparameters are tuned only inside each training
   window, in time order.
7. **Floor policy is fixed** (`configs/*.yaml`), never tuned on development results.
   Report clip counts per model.
8. **Don't invent data or results.** Report only what a command actually produced. If
   something couldn't be run or verified, say so.
9. Every new model or feature ships with a leakage test: a poisoned-future check like
   those in `tests/test_walk_forward.py`.

## Gate

Milestone 1 ends with HAR (US-02, issue #14). Don't start GARCH, ML, VaR or strategy work
until issue #24 (Milestone 1 review and sign-off) is closed.

## Work tracking (GitHub issues)

- Stories are parent issues labeled `user-story` plus `P0`/`P1`/`P2`. Subtasks are
  sub-issues titled `US-NN.k: ...` and labeled `subtask`.
- Status: not started = open with no status label; `status: in progress`,
  `status: in review`, `status: blocked` labels; done = closed as completed;
  discarded = closed as not planned. A workflow removes status labels when an issue closes.
- Two people work here. **Check the assignee before starting an issue.** Don't take
  one that is assigned to someone else.
- Use `/start-subtask <issue>` to begin and `/finish-subtask <issue>` to open the PR.

## Git

- `main` is protected: changes go through pull requests only, with no force pushes, and
  the `pytest` CI check must pass before a PR can merge.
- Branch from up-to-date `origin/main` as `<name>/us-NN.k-short-slug`, one subtask per PR
  where practical. Put `Closes #<issue>` in the PR body.
- Ask before committing, pushing or opening a PR unless the person already asked for it.
- `data/raw/*.csv` stays untracked. Commit `data/raw/manifest.json` when snapshots change.
