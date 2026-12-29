#!/usr/bin/env bash
# Run one agy (Antigravity CLI) agent headless in its own sub-workspace.
#
#   agy-run.sh <name> <workspace (unix path, contains BRIEF.md)> <session-settings.json (unix path)>
#
# Rules: at most two sub-agents at once across grok and agy (shared lock
# slots), no retries, wall-clock timeout, accept-edits mode with an exact command allow-list
# passed as session-only settings (the persisted settings on C: are not touched).
# One function, so editing this file cannot affect a running launch.
main() {
  local name="$1" ws="$2" settings="$3"
  local agents=/d/AI_Models/Neuro-symbolic-research/quantum/work/agents
  local out="$agents/$name"
  if [ -z "$name" ] || [ -z "$ws" ] || [ -z "$settings" ]; then
    echo "usage: agy-run.sh <name> <workspace> <settings.json>"; return 2
  fi
  if [ -e "$agents/STOP" ]; then
    echo "agent $name NOT started: $agents/STOP exists: $(cat "$agents/STOP")"; return 2
  fi
  if [ ! -f "$ws/BRIEF.md" ]; then
    echo "agent $name NOT started: $ws/BRIEF.md missing"; return 2
  fi
  local slot="" candidate
  for candidate in 1 2; do
    if mkdir "$agents/lock$candidate" 2>/dev/null; then
      slot="$agents/lock$candidate"
      break
    fi
  done
  if [ -z "$slot" ]; then
    echo "agent $name NOT started: both slots busy: $(cat "$agents"/lock*/owner 2>/dev/null | tr '\n' ';')"
    return 3
  fi
  echo "$name $(date -Iseconds)" >| "$slot/owner"
  trap "command rm -f '$slot/owner'; rmdir '$slot' 2>/dev/null" EXIT
  mkdir -p "$out"

  # Makes `import torch` work: Python auto-imports work/pyfix/sitecustomize.py, which preloads
  # a newer Visual C++ runtime (the one in System32 is too old for torch 2.12).
  export PYTHONPATH='D:\AI_Models\Neuro-symbolic-research\quantum\work\pyfix'

  local start code elapsed
  start=$(date +%s)
  echo "agent $name started $(date -Iseconds) in $ws (model ${AGY_MODEL:-gemini-4-hydrogen-high})"
  cd "$ws" || return 2
  timeout "${AGY_TIMEOUT:-100m}" agy \
    --print "Read the file BRIEF.md in the current directory and carry out the task exactly as specified. Use only relative paths inside the current directory. Run no command other than the ones BRIEF.md lists." \
    --model "${AGY_MODEL:-gemini-4-hydrogen-high}" --mode accept-edits --output-format json \
    --print-timeout "${AGY_PRINT_TIMEOUT:-5400s}" --settings "$(cygpath -w "$settings")" \
    >| "$out/out.json" 2>| "$out/stderr.log"
  code=$?
  elapsed=$(( $(date +%s) - start ))
  echo "agent $name exit=$code elapsed=${elapsed}s output=$out/out.json"
  [ "$code" -eq 124 ] && echo "agent $name: stopped by the wall-clock timeout"
  if grep -q -i -E '\b429\b|quota|RESOURCE_EXHAUSTED' "$out/stderr.log" 2>/dev/null; then
    echo "agent $name: quota message seen in stderr; NOT retrying"
  fi
  py -3.13 -X utf8 "$(cygpath -w "$agents/ledger.py")" "$(cygpath -w "$out/out.json")" \
    "$(cygpath -w "$agents/ledger.tsv")" "$name" agy "$code" "$elapsed"
  return "$code"
}
main "$@"; exit $?
