#!/usr/bin/env bash
# Run one Grok Build agent headless in its own sub-workspace.
#
#   grok-run.sh <name> <brief.md (absolute Windows path)> <workspace (absolute Windows path)>
#
# Rules: at most two sub-agents at once across grok and agy (shared lock
# slots), no retries, bounded turns and wall-clock time, deny rules that still apply under
# --always-approve. One function, so editing this file cannot affect a running launch.
main() {
  local name="$1" brief="$2" ws="$3"
  local agents=/d/AI_Models/Neuro-symbolic-research/quantum/work/agents
  local out="$agents/$name"
  if [ -z "$name" ] || [ -z "$brief" ] || [ -z "$ws" ]; then
    echo "usage: grok-run.sh <name> <brief.md> <workspace>"; return 2
  fi
  if [ -e "$agents/STOP" ]; then
    echo "agent $name NOT started: $agents/STOP exists: $(cat "$agents/STOP")"; return 2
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

  local deny=()
  local verb
  for verb in commit push reset checkout clean rebase stash restore switch merge branch worktree \
      config tag am apply cherry-pick revert update-ref gc prune submodule rm init clone; do
    deny+=(--deny "Bash(git $verb*)" --deny "Bash(git -C * $verb*)" --deny "Bash(git -c * $verb*)")
  done
  local pattern
  for pattern in 'gh *' '*shutdown*' '*Restart-Computer*' '*Stop-Computer*' '*bcdedit*' '*diskpart*' \
      '*reg add*' '*reg delete*' '*reg import*' '*sc config*' '*sc delete*' '*sc create*' \
      '*setx*' '*Set-ItemProperty*' '*New-ItemProperty*' '*Remove-ItemProperty*' '*netsh*' \
      '*takeown*' '*icacls*' '*Set-ExecutionPolicy*' '*schtasks*' \
      '*winget*' '*choco *' '*scoop *' '*pip install*' '*pip3 install*' '*uv pip*' '*conda install*' \
      '*Install-Module*' '*Install-Package*' '*msiexec*' '*npm i *' '*npm install*' \
      '*Stop-Process*' '*taskkill*' 'kill *' \
      '*Remove-Item*C:*' '*Remove-Item*c:*' 'rm *C:*' 'rm */c/*' '*del *C:*' '*rmdir*C:*' \
      '*quantum\\architecture*' '*quantum/architecture*' '*work\\agents*' '*work/agents*' \
      '*work\\papers*' '*work/papers*'; do
    deny+=(--deny "Bash($pattern)")
  done
  # Network is off unless GROK_NET=1 (download tasks only): no curl/wget and no web search.
  local net=(--disable-web-search)
  if [ "${GROK_NET:-0}" = "1" ]; then
    net=()
  else
    for pattern in '*curl *' '*wget *' '*Invoke-WebRequest*'; do
      deny+=(--deny "Bash($pattern)")
    done
  fi
  local root='D:/AI_Models/Neuro-symbolic-research/quantum'
  for pattern in 'C:/**' 'C:\\**' 'c:/**' '/c/**' \
      "$root/architecture/**" "$root/work/agents/**" "$root/work/papers/**" \
      "$root/experiments/**" "$root/CLAUDE.md" "$root/SUBAGENT_PITFALLS.md"; do
    deny+=(--deny "Edit($pattern)" --deny "Write($pattern)")
  done

  # Makes `import torch` work: Python auto-imports work/pyfix/sitecustomize.py, which preloads
  # a newer Visual C++ runtime (the one in System32 is too old for torch 2.12).
  export PYTHONPATH='D:\AI_Models\Neuro-symbolic-research\quantum\work\pyfix'

  local start code elapsed
  start=$(date +%s)
  echo "agent $name started $(date -Iseconds) in $ws (model ${GROK_MODEL:-grok-4.6}, effort ${GROK_EFFORT:-high}, net ${GROK_NET:-0})"
  timeout "${GROK_TIMEOUT:-100m}" grok -m "${GROK_MODEL:-grok-4.6}" --reasoning-effort "${GROK_EFFORT:-high}" \
    --prompt-file "$brief" --cwd "$ws" --trust --always-approve \
    --output-format json --max-turns "${GROK_MAX_TURNS:-120}" --disallowed-tools Agent "${net[@]}" \
    "${deny[@]}" >| "$out/result.json" 2>| "$out/stderr.log"
  code=$?
  elapsed=$(( $(date +%s) - start ))
  echo "agent $name exit=$code elapsed=${elapsed}s output=$out/result.json"
  [ "$code" -eq 124 ] && echo "agent $name: stopped by the wall-clock timeout"
  # stderr only: the report text itself can mention these words.
  if grep -q -i -E '\b429\b|\b402\b|rate.?limit|too many requests|quota|balance exhausted' "$out/stderr.log" 2>/dev/null; then
    echo "agent $name: rate limit or quota message seen in stderr; NOT retrying"
  fi
  py -3.13 -X utf8 "$(cygpath -w "$agents/ledger.py")" "$(cygpath -w "$out/result.json")" \
    "$(cygpath -w "$agents/ledger.tsv")" "$name" grok "$code" "$elapsed"
  return "$code"
}
main "$@"; exit $?
