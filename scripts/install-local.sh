#!/usr/bin/env bash
# Install a user-owned snapshot, independent of this checkout.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
data="${XDG_DATA_HOME:-$HOME/.local/share}/heavily"
entry="$HOME/.local/bin/heavily"
app="$data/app"

if [[ -e "$entry" || -L "$entry" ]] && [[ "$(readlink "$entry" || true)" != "$app/bin/heavily" ]]; then
  echo "Refusing to overwrite an existing command at $entry" >&2
  exit 1
fi
if [[ -L "$app" || ( -e "$app" && ! -f "$app/.heavily-install" ) ]]; then
  echo "Refusing to overwrite an unmanaged directory at $app" >&2
  exit 1
fi
mkdir -p "$data" "$HOME/.local/bin"
stage=$(mktemp -d "$data/.install-XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/app/runtime"
cp -R bin src examples LICENSE README.md STUDIES.md LATENT.md package.json package-lock.json "$stage/app/"
cp runtime/*.py runtime/*.html "$stage/app/runtime/"
touch "$stage/app/.heavily-install"
(cd "$stage/app" && npm ci --omit=dev --ignore-scripts --prefer-offline --no-fund --no-audit)

python="$data/venv/bin/python"
if [[ ! -x "$python" ]]; then python3.12 -m venv "$data/venv"; fi
"$python" -m pip install --disable-pip-version-check --no-cache-dir \
  --index-url https://download.pytorch.org/whl/cpu "$(grep '^torch==' requirements.txt)"
"$python" -m pip install --disable-pip-version-check --no-cache-dir -r requirements.txt
"$python" -I -c 'import torch, safetensors.torch, numpy'
bash scripts/setup-local.sh
"$stage/app/bin/heavily" --version

# Earlier studies pin CLI versions and source hashes. The Node packages
# are unchanged across these releases, so retain just the previous sources.
previous=""
if [[ -f "$app/package.json" ]]; then
  previous=$(node -p 'JSON.parse(require("fs").readFileSync(process.argv[1],"utf8")).version' "$app/package.json")
fi
legacy="$data/versions/$previous"
if [[ "$previous" =~ ^0\.[234]\.0$ && ! -e "$legacy" ]]; then
  mkdir -p "$data/versions" "$stage/legacy"
  cp -R "$app"/{bin,src,runtime,examples,README.md,package.json,package-lock.json} "$stage/legacy/"
  if [[ -f "$app/STUDIES.md" ]]; then cp "$app/STUDIES.md" "$stage/legacy/"; fi
  ln -s "$app/node_modules" "$stage/legacy/node_modules"
  mv -T "$stage/legacy" "$legacy"
  echo "Preserved  $legacy/bin/heavily"
fi
if [[ -d "$app" ]]; then mv -T "$app" "$stage/previous"; fi
if ! mv -T "$stage/app" "$app"; then
  if [[ -d "$stage/previous" ]]; then mv -T "$stage/previous" "$app"; fi
  exit 1
fi
if [[ ! -L "$entry" ]]; then ln -s "$app/bin/heavily" "$entry"; fi
echo "Installed  $entry"
