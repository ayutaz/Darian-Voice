#!/usr/bin/env bash
# Show the newest log, optionally for one NAME (e.g. clear, nano-reader1, smoke, prepare).
# Usage: logs.sh [-f|-w] [-n LINES] [NAME]
#   -f  follow until Ctrl-C
#   -w  follow until the run finishes, then exit with its exit code
set -euo pipefail
# shellcheck source=scripts/vast/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/common.sh"

follow=0
wait_exit=0
lines=200
name=""
while (($#)); do
  case "$1" in
    -f) follow=1 ;;
    -w) wait_exit=1 ;;
    -n)
      lines="$2"
      shift
      ;;
    -l | --list)
      find "$DARIAN_LOGS" -maxdepth 1 -type f -printf '%TY-%Tm-%Td %TH:%TM  %10s  %f\n' 2>/dev/null |
        sort -r | head -n 40
      exit 0
      ;;
    *) name="${1#darian-}" ;;
  esac
  shift
done

# Newest timestamped log (<name>-YYYYmmdd-HHMMSS.log); names sort by time within a prefix,
# so pick by modification time across prefixes.
pattern="${name:-*}-2*.log"
file="$(find "$DARIAN_LOGS" -maxdepth 1 -type f -name "$pattern" -printf '%T@ %p\n' 2>/dev/null |
  sort -rn | head -n1 | cut -d' ' -f2- || true)"
[[ -n "$file" ]] || die "no log matching $pattern in $DARIAN_LOGS (logs.sh --list shows all)"
echo "==> $file <==" >&2
if ((wait_exit)); then
  tail -n "$lines" -F "$file" &
  tailpid=$!
  trap 'kill "$tailpid" 2>/dev/null || true' EXIT
  until grep -q '^\[darian\] exit=' "$file"; do sleep 3; done
  sleep 1
  code="$(sed -n 's/^\[darian\] exit=\([0-9]*\).*/\1/p' "$file" | tail -n1)"
  exit "${code:-1}"
fi
if ((follow)); then
  exec tail -n "$lines" -F "$file"
fi
tail -n "$lines" "$file"
