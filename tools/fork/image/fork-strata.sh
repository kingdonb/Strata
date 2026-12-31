#!/bin/sh
# kingdonb fork: `strata` inside a fork image (/usr/local/bin/strata). It closes the update path (closed-updates.sh),
# refuses the commands and options that fetch or switch an engine or a Terminal, and hands everything else to upstream's
# strata-wrapper.sh, which is in the image unchanged.
#
# Refused, with one line and exit 2:
#   strata update
#   strata components update | rollback | install-file | add-build | use
#   any option that is --feed, --mirror, --channel or --components-dir, also shortened (--fee) or with a value (--feed=X):
#   the Terminal's parsers take a shortened option, and `launch` and setup take --feed too
# One option that looks shortened is a whole one and passes: `strata doctor --components` (the read-only component list).
# POSIX sh only: the image's sh is dash.

. /opt/strata/fork-image/closed-updates.sh
unset FORK_IGNORED

fork_refuse() {
  printf '%s\n' "strata: $1 is not available in this image. It holds the engines and the Terminal of one release and never updates them: to upgrade, start a newer image." >&2
  exit 2
}

if [ "${1:-}" = "update" ]; then
  fork_refuse "\`strata update\`"
fi

if [ "${1:-}" = "components" ]; then
  fork_first=1
  for fork_arg in "$@"; do
    if [ -n "$fork_first" ]; then fork_first=""; continue; fi
    case "$fork_arg" in
      -*) continue ;;
      update|rollback|install-file|add-build|use) fork_refuse "\`strata components $fork_arg\`" ;;
    esac
    break
  done
fi

for fork_arg in "$@"; do
  fork_name=${fork_arg%%=*}
  case "$fork_name" in
    --?*) ;;
    *) continue ;;
  esac
  if [ "${1:-}" = "doctor" ] && [ "$fork_arg" = "--components" ]; then continue; fi
  for fork_option in --feed --mirror --channel --components-dir; do
    case "$fork_option" in
      "$fork_name"*) fork_refuse "The option $fork_name ($fork_option)" ;;
    esac
  done
done

unset fork_first fork_arg fork_name fork_option
exec /opt/strata/strata-wrapper.sh "$@"
