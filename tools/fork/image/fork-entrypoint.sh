#!/bin/sh
# kingdonb fork: the entry point of a fork image. It closes the update path (closed-updates.sh), says so in one line when
# the server is about to start, and then runs upstream's entrypoint.sh, which is in the image unchanged.
#
#   <engine> run ... IMAGE              start the server (upstream's entrypoint.sh; its settings are in its header)
#   <engine> run ... IMAGE strata ...   run a strata command (through /usr/local/bin/strata, which refuses the update commands)
#   <engine> run ... IMAGE sh           a shell, with the same closed environment
#
# The release and the train in the line are read from a file of the image, never from the environment.
# POSIX sh only: the image's sh is dash.
set -u

. /opt/strata/fork-image/closed-updates.sh

fork_tag=""
fork_train=""
if [ -r /opt/strata/fork-image/release.txt ]; then
  { IFS= read -r fork_tag && IFS= read -r fork_train; } < /opt/strata/fork-image/release.txt || true
fi

if [ "$#" -gt 0 ] && [ "$1" = "strata" ]; then
  shift
  exec /usr/local/bin/strata "$@"
fi

if [ "$#" -eq 0 ] || [ "$1" = "run" ] || [ "$1" = "serve" ]; then
  fork_line="This image holds the engines and the Terminal of release ${fork_tag:-unknown} (${fork_train:-unknown} train) and never updates them: ALLOW_ENGINE_UPDATE has no effect. To upgrade, start a newer image."
  if [ -n "$FORK_IGNORED" ]; then
    fork_line="$fork_line Ignored here: $(printf '%s' "$FORK_IGNORED" | sed 's/ /, /g')."
  fi
  printf '%s\n' "$fork_line"
fi

unset FORK_IGNORED fork_tag fork_train fork_line
exec /opt/strata/entrypoint.sh "$@"
