---
name: finish-subtask
description: Finish a research subtask. Runs the tests, checks the research rules, commits, pushes and opens a PR that closes the issue, then marks it in review. Use when someone says "finish #N", "open the PR for US-02.2", or "wrap this up".
---

# Finish a subtask

Argument: the issue number. If missing, take it from the branch name (`us-NN.k`) and the
matching open issue assigned to the current user.

1. **Tests:** `uv run pytest`. Stop and fix if anything fails.
2. **Self-check the diff** (`git diff origin/main...`) against the research rules in
   `CLAUDE.md`. Pay most attention to anything touching dates after 2020-12-31, use of
   data after the forecast origin, label maturity, and variance units. Report what you checked.
3. **Docs:** if results or methods changed, update the relevant `reports/*/README.md` and
   the README status line. Every number written there must come from a run you made.
4. **Show the person** the summary of changes and the proposed commit message, and get
   their OK before committing and pushing.
5. **Commit and push:** `git push -u origin HEAD`.
6. **Open the PR:** `gh pr create --fill-first --body "<summary>\n\nCloses #<N>"`, using
   `.github/pull_request_template.md` as the outline for the body.
7. **Update the issue:**
   `gh issue edit <N> --remove-label "status: in progress" --add-label "status: in review"`.
8. Give the PR link. The PR can merge once the required `pytest` check passes. Merging
   closes the issue, and `.github/workflows/clear-status-labels.yml` removes its status label.
