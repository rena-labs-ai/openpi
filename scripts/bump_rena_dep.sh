#!/usr/bin/env bash
# Replace third_party/autolabel-pointing with rena-autolabel's copy at <commit>, and pin it in
# deps/autolabel-pointing.pin.json. Serving's Gemini boxes ask its PROMPT; their schema and parsing are serve_policy's.
#   scripts/bump_rena_dep.sh <commit>
set -euo pipefail
ref=${1:?usage: scripts/bump_rena_dep.sh <commit>}
dep=autolabel-pointing repo=rena-labs-ai/rena-autolabel path=packages/autolabel-pointing
cd "$(git rev-parse --show-toplevel)"
copy=third_party/$dep
if [[ -n $(git status --porcelain --untracked-files=all -- "$copy") ]]; then
    echo "$copy has local changes; commit or discard them before bumping" >&2
    exit 1
fi
git fetch -q "git@github.com:$repo.git" "$ref"
commit=$(git rev-parse "FETCH_HEAD^{commit}")
tree=$(git rev-parse "$commit:$path")
git rm -rqf --ignore-unmatch "$copy"
rm -rf "$copy"
git read-tree --prefix="$copy/" -u "$tree"
pin=deps/$dep.pin.json
printf '{"repo": "%s", "path": "%s", "commit": "%s", "tree": "%s"}\n' "$repo" "$path" "$commit" "$tree" > "$pin"
git add "$pin"
echo "$copy is $repo@${commit:0:7}:$path"
