# kingdonb fork: the closure of a fork image. Sourced by fork-entrypoint.sh and fork-strata.sh, never run.
#
# An image of a fork release holds the engines and the Terminal of that one release and has no update path: nothing in it
# reads an update feed, and nothing in it changes trains. The Terminal's update code is still in the image (it is the
# release's own Control package, unchanged), so the switches that would point it at a feed are taken out of the
# environment here and the ones that keep it still are set. docs/FORK_IMAGE.md says what this does not close.
#
# After this file FORK_IGNORED names what was overridden, separated by spaces: a switch that was set and is unset here,
# a forced switch that was set to another value, and a word taken out of STRATA_SET (as STRATA_SET:<name>). A plain start
# names nothing: the image's ENV already holds the forced values.
#
# terminal/tests/terminal/test_fork_image.py reads the names below and checks them against every update switch the
# Terminal and upstream's entrypoint.sh know (fork_image.KNOWN_SWITCHES): a new one after a sync fails there.
# POSIX sh only: the image's sh is dash.

FORK_IGNORED=""

fork_note() {
  case " $FORK_IGNORED " in
    *" $1 "*) ;;
    *) FORK_IGNORED="${FORK_IGNORED:+$FORK_IGNORED }$1" ;;
  esac
}

# $1 a switch, $2 the value this image runs with: noted when it was set to something else
fork_differs() {
  eval "fork_set=\${$1+set}; fork_have=\${$1-}"
  if [ -n "$fork_set" ] && [ "$fork_have" != "$2" ]; then fork_note "$1"; fi
}

fork_differs STRATA_UPDATE_FEED /opt/strata/no-feed
fork_differs STRATA_NO_AUTO_UPDATE 1
fork_differs STRATA_NO_HANDOVER 1
fork_differs STRATA_UPDATE_CHECK 0
fork_differs STRATA_FEED_MODELS 0
fork_differs STRATA_REQUIRE_SIGNED_COMPONENTS 1
fork_differs STRATA_COMPONENTS_DIR /opt/strata/components

# unset: the switch that would let the entrypoint fetch an engine, every STRATA_UPDATE_* (another feed, more trusted
# keys, a mirror, plain http), the app's update key, and the test switch that lets a checkout hand over
for fork_name in ALLOW_ENGINE_UPDATE STRATA_APP_UPDATE_PUBKEY STRATA_HANDOVER_IN_CHECKOUT \
                 $(env | sed -n 's/^\(STRATA_UPDATE_[A-Za-z0-9_]*\)=.*/\1/p'); do
  eval "fork_set=\${$fork_name+set}"
  [ -n "$fork_set" ] || continue
  case "$fork_name" in
    STRATA_UPDATE_FEED|STRATA_UPDATE_CHECK) ;;
    *) fork_note "$fork_name" ;;
  esac
  unset "$fork_name"
done

# forced: the feed address is an empty folder inside the image, so every read of a feed fails at once and reaches no host
STRATA_UPDATE_FEED=/opt/strata/no-feed
STRATA_NO_AUTO_UPDATE=1
STRATA_NO_HANDOVER=1
STRATA_UPDATE_CHECK=0
STRATA_FEED_MODELS=0
STRATA_REQUIRE_SIGNED_COMPONENTS=1
STRATA_COMPONENTS_DIR=/opt/strata/components
export STRATA_UPDATE_FEED STRATA_NO_AUTO_UPDATE STRATA_NO_HANDOVER STRATA_UPDATE_CHECK STRATA_FEED_MODELS \
       STRATA_REQUIRE_SIGNED_COMPONENTS STRATA_COMPONENTS_DIR

# STRATA_SET (upstream's entrypoint.sh turns each word into `strata launch --set`): a word that names one of the switches
# above would reach the run config's environment, so it is taken out. The name is judged by its letters, digits and
# underscores alone: `--set` strips white space the shell does not split on (a form feed, a no-break space) from a name.
if [ -n "${STRATA_SET:-}" ]; then
  fork_kept=""
  fork_glob=""
  case "$-" in *f*) ;; *) set -f; fork_glob=1 ;; esac
  for fork_word in $STRATA_SET; do
    fork_key=$(printf '%s' "${fork_word%%=*}" | LC_ALL=C tr -cd 'A-Za-z0-9_')
    case "$fork_key" in
      ALLOW_ENGINE_UPDATE|STRATA_APP_UPDATE_PUBKEY|STRATA_HANDOVER_IN_CHECKOUT|STRATA_UPDATE_*|STRATA_NO_AUTO_UPDATE|STRATA_NO_HANDOVER|STRATA_FEED_MODELS|STRATA_REQUIRE_SIGNED_COMPONENTS|STRATA_COMPONENTS_DIR)
        fork_note "STRATA_SET:$fork_key" ;;
      *) fork_kept="${fork_kept:+$fork_kept }$fork_word" ;;
    esac
  done
  [ -n "$fork_glob" ] && set +f
  STRATA_SET=$fork_kept
  export STRATA_SET
fi
unset fork_set fork_have fork_name fork_word fork_key fork_kept fork_glob
