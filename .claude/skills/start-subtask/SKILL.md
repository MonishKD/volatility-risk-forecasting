---
name: start-subtask
description: Start work on a research subtask issue (US-NN.k). Reads the issue and its story, checks the assignee and the Milestone 1 gate, claims it, makes a branch, and proposes a plan. Use when someone says "start #N", "work on US-02.2", or "pick up the next subtask".
---

# Start a subtask

Argument: an issue number (e.g. `15`) or a code (e.g. `US-02.2`). If none is given, list
open, unassigned `subtask` issues of the lowest-numbered open story and ask which one to take.

1. **Read the issue.** `gh issue view <N> --json number,title,body,labels,assignees,state`.
   The body says `Part of #<story>`. Read that story issue too for its "Done when" list.
2. **Check before claiming:**
   - If it is assigned to someone other than the current user (`gh api user --jq .login`),
     stop and say who has it.
   - If it is closed, or labeled `status: blocked`, stop and say so.
   - If the story is US-03 or later and issue #24 (Milestone 1 sign-off) is still open,
     stop and point to the gate in `CLAUDE.md`.
3. **Read the scope.** Read the parts of `START_HERE_CODING_AGENT.md` and the code this
   subtask touches. Check `reports/` for earlier decisions on the same topic.
4. **Claim it** (tell the person you are doing this):
   `gh issue edit <N> --add-assignee @me --add-label "status: in progress"`
5. **Branch** from fresh main:
   `git fetch origin && git switch -c <name>/us-NN.k-<short-slug> origin/main`,
   where `<name>` is the person's first name or GitHub login in lowercase.
6. **Plan.** Give a short plan: files to change, the tests you will add (leakage tests
   first for anything that touches time), and any methodological choice that needs the
   person's decision. Wait for a go-ahead if a choice affects research validity.
