# Contributing

How a team member gets set up, and how work flows from issue to merged PR.

## One-time setup

1. **Tools:** install [git](https://git-scm.com/), [uv](https://docs.astral.sh/uv/),
   the [GitHub CLI](https://cli.github.com/) and [Claude Code](https://docs.claude.com/en/docs/claude-code).
2. **Sign in to GitHub from the terminal:** `gh auth login`. You need write access to
   this repo; ask the owner if `gh repo view MonishKD/volatility-risk-forecasting` fails.
3. **Clone and check:**

   ```bash
   gh repo clone MonishKD/volatility-risk-forecasting
   cd volatility-risk-forecasting
   uv sync
   uv run pytest          # should pass offline in about a second
   ```

4. **Price data:** `uv run python scripts/run_baselines.py` downloads the snapshots into
   `data/raw/` (not tracked by git) and rebuilds `reports/days1_5/`. yfinance restates
   adjusted prices after dividends, so your file hashes may differ slightly from
   `data/raw/manifest.json`. Don't commit a changed manifest unless the PR is about data.
5. **Start Claude Code** in the repo root with `claude`. On first launch it asks whether
   to trust the folder. Say yes so the shared settings and the test hook load.

## What the shared Claude Code setup gives you

| File | What it does |
|---|---|
| `CLAUDE.md` | Project rules every agent follows: scope, holdout, timing, units, gates, workflow |
| `.claude/settings.json` | Allows routine commands (tests, git status, reading issues) without prompts; blocks force pushes and reading `.env` |
| `.claude/hooks/tests-must-pass.sh` | When Claude ends a turn with code changes, it runs the tests and sends Claude back if they fail |
| `/start-subtask <issue>` | Checks the issue is free and not gated, assigns it to you, labels it in progress, makes a branch, plans |
| `/finish-subtask <issue>` | Runs the tests, checks the research rules, commits, pushes, opens a PR with `Closes #N`, labels it in review |
| `.github/workflows/tests.yml` | Runs the tests on every PR. `main` requires this check, so a PR with failing tests can't merge |
| `.github/workflows/clear-status-labels.yml` | Removes `status: ...` labels when an issue closes |

Personal preferences go in `CLAUDE.local.md` or `.claude/settings.local.json`. Both are
gitignored, so they never affect your teammate.

## Workflow

1. Pick an open, unassigned subtask from the [issues](https://github.com/MonishKD/volatility-risk-forecasting/issues?q=is%3Aopen+label%3Asubtask+no%3Aassignee)
   and run `/start-subtask <number>` in Claude Code (or assign it to yourself by hand).
2. Work on your branch. `main` is protected, so all changes arrive by pull request.
3. Run `/finish-subtask <number>` to open the PR. It can merge once the `pytest` check
   passes. Merging closes the issue and a workflow clears its status label.
4. Two people share this repo, so never pick up an issue assigned to someone else. Pull
   `main` often (`git fetch origin && git rebase origin/main`) to avoid conflicts.
