#!/usr/bin/env bash
set -euo pipefail
[[ "$(uname -sm)" == "Linux x86_64" ]] || { echo "This installer requires Linux x86_64." >&2; exit 1; }
assets="${XDG_DATA_HOME:-$HOME/.local/share}/heavily/local"
mkdir -p "$assets"
cd "$assets"

download() {
  local file="$1" hash="$2" url="$3"
  if [[ ! -f "$file" ]]; then
    curl --fail --location --retry 2 --output "$file.part" "$url"
    echo "$hash  $file.part" | sha256sum --check
    mv "$file.part" "$file"
  else
    echo "$hash  $file" | sha256sum --check
  fi
}
if [[ ! -x llama-b13747/llama-server ]]; then
  download llama.tar.gz 7a46323aa9dd745e374e3f9a99ea2e0a078cd0e28101452f4d1077999b74faad \
    https://github.com/ggml-org/llama.cpp/releases/download/b13747/llama-b13747-bin-ubuntu-x64.tar.gz
  tar -xzf llama.tar.gz
  rm -- llama.tar.gz
fi
download Qwen3.5-2B-Q4_K_M.gguf aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223 \
  https://huggingface.co/unsloth/Qwen3.5-2B-GGUF/resolve/f6d5376be1edb4d416d56da11e5397a961aca8ae/Qwen3.5-2B-Q4_K_M.gguf
