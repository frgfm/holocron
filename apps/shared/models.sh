#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

src=${HOLOCRON_MODELS:-}
if [ -z "$src" ]; then
    revision=5de18e45b3efda33905d4968006fc8932d05c086
    sha=8384102a861e5bccc5c894f1d417fd06ee9a9b424a0ca86e5332cb581a2a151f
    cache="$HOME/Library/Caches/holocron"
    mkdir -p "$cache"
    src=$(mktemp -d "$cache/build.XXXXXX")
    trap 'rm -r "$src"' EXIT
    # Keep this build's verified copy stable while another checkout replaces the cache.
    zip="$src/cached.zip"
    if ! ln "$cache/ocr.zip" "$zip" 2>/dev/null || ! echo "$sha  $zip" | shasum -a 256 -cs; then
        zip="$src/new.zip"
        curl -qfsSL --retry 2 --max-time 60 \
            "https://huggingface.co/frgfm/holocron-ocr/resolve/$revision/print/coreml.zip" -o "$zip"
        echo "$sha  $zip" | shasum -a 256 -c
    fi
    unzip -q "$zip" -d "$src"
    if [ -f "$src/new.zip" ]; then mv "$zip" "$cache/ocr.zip"; fi
fi

mkdir -p "$1"
for model in "$src"/*.mlpackage; do
    xcrun coremlcompiler compile "$model" "$1"
done
cp "$src/ocr.json" "$1/"
if [ -f "$src/street.words" ]; then
    cp "$src/street.words" "$1/"
elif [ -f "$1/street.words" ]; then
    rm "$1/street.words"
fi
