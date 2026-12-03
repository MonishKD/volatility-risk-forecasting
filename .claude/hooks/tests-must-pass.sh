#!/usr/bin/env bash
# Stop hook: when Claude finishes a turn with uncommitted code or config changes,
# run the offline test suite. If it fails, Claude is sent back to fix it (exit 2).
input=$(cat)

# Already continuing because of this hook once: let it stop, to avoid a loop.
if printf '%s' "$input" | grep -Eq '"stop_hook_active"[[:space:]]*:[[:space:]]*true'; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0
command -v uv >/dev/null 2>&1 || exit 0

# Only when Python, configs or dependencies changed (staged, unstaged or untracked).
if [ -z "$(git status --porcelain -- '*.py' 'configs/' 'pyproject.toml' 'uv.lock' 2>/dev/null)" ]; then
  exit 0
fi

if out=$(uv run --quiet pytest -q -x 2>&1); then
  exit 0
fi

{
  echo "The test suite fails after your changes. Fix it before finishing,"
  echo "or explain to the person why it has to stay failing:"
  printf '%s\n' "$out" | tail -40
} >&2
exit 2
