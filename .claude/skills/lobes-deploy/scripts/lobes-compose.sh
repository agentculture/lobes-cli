#!/usr/bin/env bash
# lobes-compose — run `docker compose` against the DEPLOYMENT, never the repo.
#
# The compose files in this repo (lobes/templates/**) are PACKAGED TEMPLATES.
# They are not a deployment. Running `docker compose` inside them starts a
# second compose project (named after the folder, e.g. `fleet`) that fights the
# real one for container names, lands on a different network the gateway
# cannot see, and mounts files that only exist in a scaffolded deployment dir.
# This is exactly what happened on the Spark on 2026-09-18 (see
# docs/operating-a-deployment.md).
#
# This wrapper:
#   1. resolves the deployment dir: --compose-dir DIR, else $LOBES_DIR, else ~/.lobes;
#   2. refuses a dir that is inside a lobes-cli checkout's lobes/templates tree;
#   3. asks `lobes fleet files` for the deployment's own -f chain (the CLI's single
#      composition authority, so the shape and override files are never dropped);
#   4. runs from that dir, so the compose project name is the deployment's own.
#
# Read-only subcommands run straight away. Anything else is DRY-RUN: it prints
# the exact command and exits 0 until you add --apply (the repo's
# mutation-safety rule).
#
# Examples:
#   lobes-compose.sh ps
#   lobes-compose.sh logs --tail 50 comfyui
#   lobes-compose.sh build comfyui                           # prints the plan
#   lobes-compose.sh --apply build comfyui
#   lobes-compose.sh --apply up -d --no-deps comfyui         # ALWAYS --no-deps for one service
#   lobes-compose.sh --apply --profile innereye stop comfyui # profile-gated services need --profile
set -euo pipefail

apply=0
dir=""
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) apply=1; shift ;;
    --compose-dir) dir="${2:?--compose-dir needs a path}"; shift 2 ;;
    --compose-dir=*) dir="${1#*=}"; shift ;;
    *) break ;;
  esac
done
[ $# -gt 0 ] || { echo "usage: lobes-compose.sh [--apply] [--compose-dir DIR] <compose args...>" >&2; exit 2; }

dir="${dir:-${LOBES_DIR:-$HOME/.lobes}}"
dir="$(cd "$dir" 2>/dev/null && pwd -P)" || { echo "lobes-compose: no such deployment dir: ${dir}" >&2; exit 2; }

case "$dir" in
  */lobes/templates|*/lobes/templates/*)
    echo "lobes-compose: REFUSED — $dir is a packaged template folder, not a deployment." >&2
    echo "  Edit the template in the repo (and open a PR), then copy the change into the" >&2
    echo "  deployment dir (~/.lobes by default) and run compose THERE." >&2
    exit 2 ;;
esac
[ -f "$dir/docker-compose.yml" ] || { echo "lobes-compose: $dir has no docker-compose.yml (not scaffolded? see 'lobes init')" >&2; exit 2; }

# The deployment's own -f chain, from the CLI (one line per argv element).
# Refuse when the CLI cannot answer: an empty chain makes compose fall back to
# docker-compose.yml + docker-compose.override.yml alone, which drops the shape
# override and recreates a service from its base definition. That happened on
# the Orin, 2026-12-18, over a non-interactive ssh with ~/.local/bin off PATH.
command -v lobes >/dev/null || { echo "lobes-compose: REFUSED — 'lobes' is not on PATH (non-interactive ssh? try PATH=\$HOME/.local/bin:\$PATH)." >&2; exit 2; }
chain="$(lobes fleet files --compose-dir "$dir")" || { echo "lobes-compose: REFUSED — 'lobes fleet files' failed for $dir." >&2; exit 2; }
mapfile -t files <<<"$chain"
[ "${#files[@]}" -ge 2 ] && [ "${files[0]}" = "-f" ] || { echo "lobes-compose: REFUSED — 'lobes fleet files' returned no -f chain for $dir." >&2; exit 2; }

# `--profile X` is a GLOBAL compose option: after the subcommand
# (`up -d --no-deps --profile innereye comfyui`) compose rejects it with
# "unknown flag". Move it to the front, but only while it is still among the
# subcommand's own options: after the first service name (as in
# `exec comfyui python main.py --profile x`) it belongs to the command inside.
# Options whose value is a separate word (`-p lobes`, `--tail 50`): that word
# is neither the subcommand nor a service name.
takes_value() {
  case "$1" in
    -p|--project-name|-f|--file|--env-file|--project-directory|--ansi|--progress|--parallel) return 0 ;;
    --tail|--since|--until|-t|--timeout|--scale|--index|-u|--user|-w|--workdir|-e|--env) return 0 ;;
    --entrypoint|--name|--pull|--wait-timeout|--signal|-s) return 0 ;;
    *) return 1 ;;
  esac
}
profiles=()
rest=()
seen_sub=0
in_cmd=0
while [ $# -gt 0 ]; do
  if [ "$in_cmd" = 0 ]; then
    case "$1" in
      --profile) profiles+=(--profile "${2:?--profile needs a name}"); shift 2; continue ;;
      --profile=*) profiles+=(--profile "${1#*=}"); shift; continue ;;
      -*)
        if takes_value "$1" && [ $# -gt 1 ]; then
          rest+=("$1" "$2"); shift 2; continue
        fi ;;
      *) if [ "$seen_sub" = 1 ]; then in_cmd=1; else seen_sub=1; fi ;;
    esac
  fi
  rest+=("$1"); shift
done
# ${a[@]+"${a[@]}"}: an empty array is "unbound" under `set -u` before bash 4.4.
set -- ${profiles[@]+"${profiles[@]}"} ${rest[@]+"${rest[@]}"}

# First non-option word decides read-only vs mutating. Compose's global options
# that take a value (`--profile innereye`) must not be mistaken for it.
sub=""
skip=0
for a in "$@"; do
  if [ "$skip" = 1 ]; then skip=0; continue; fi
  case "$a" in
    --profile|-p|--project-name|-f|--file|--env-file|--project-directory|--ansi|--progress|--parallel) skip=1 ;;
    -*) ;;
    *) sub="$a"; break ;;
  esac
done
case "$sub" in
  ps|config|logs|images|ls|top|version|port|events) readonly=1 ;;
  *) readonly=0 ;;
esac

cmd=(docker compose "${files[@]}" "$@")
if [ "$readonly" = 1 ] || [ "$apply" = 1 ]; then
  cd "$dir"
  exec "${cmd[@]}"
fi
printf 'DRY-RUN (add --apply to run) in %s:\n  ' "$dir"
printf '%q ' "${cmd[@]}"
printf '\n'
