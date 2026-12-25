
_d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
while [ "$_d" != "/" ]; do
  if [ -f "$_d/scripts/load_env.sh" ]; then
    # shellcheck disable=SC1091
    . "$_d/scripts/load_env.sh"
    break
  fi
  _d="$(dirname "$_d")"
done
unset _d
/home/jovyan/f.zakharov/scoring/scripts/humaneval_removal.sh
/home/jovyan/f.zakharov/scoring/scripts/pubmedqa_removal.sh