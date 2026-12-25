# Source this from bash launchers. Loads repo-root .env; does not print values.
# Usage: . /path/to/sae-moe/scripts/load_env.sh
# Or walk from the calling script until this file (or .env) is found.

_sae_moe_load_env() {
  local start dir
  start="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  dir="$start"
  while [ "$dir" != "/" ]; do
    if [ -f "$dir/.env" ]; then
      set -a
      # shellcheck disable=SC1091
      . "$dir/.env"
      set +a
      if [ -n "${OPENROUTER_API_KEY:-}" ] && [ -z "${OPEN_ROUTER_API_KEY:-}" ]; then
        export OPEN_ROUTER_API_KEY="$OPENROUTER_API_KEY"
      fi
      if [ -n "${OPEN_ROUTER_API_KEY:-}" ] && [ -z "${OPENROUTER_API_KEY:-}" ]; then
        export OPENROUTER_API_KEY="$OPEN_ROUTER_API_KEY"
      fi
      return 0
    fi
    dir="$(dirname "$dir")"
  done
  return 0
}

# If this file lives in scripts/, start from repo root (parent).
_sae_moe_scripts_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$_sae_moe_scripts_dir/../.env" ]; then
  set -a
  # shellcheck disable=SC1091
  . "$_sae_moe_scripts_dir/../.env"
  set +a
  if [ -n "${OPENROUTER_API_KEY:-}" ] && [ -z "${OPEN_ROUTER_API_KEY:-}" ]; then
    export OPEN_ROUTER_API_KEY="$OPENROUTER_API_KEY"
  fi
  if [ -n "${OPEN_ROUTER_API_KEY:-}" ] && [ -z "${OPENROUTER_API_KEY:-}" ]; then
    export OPENROUTER_API_KEY="$OPEN_ROUTER_API_KEY"
  fi
else
  _sae_moe_load_env
fi
unset _sae_moe_scripts_dir
