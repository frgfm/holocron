#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

src=${HOLOCRON_MODELS:-}
if [ -z "$src" ]; then
    revision=b8bb2f36f5aab853605fceb14ec83f28db0a0974
    archive=coreml
    sha=2fdf82c236037aa580c8cfbdf8c167f64ee54d132ff74b9ca6a7fabc77903afd
    case ${IPHONEOS_DEPLOYMENT_TARGET:-18} in
        17|17.*) archive=coreml17; sha=b1f4b413c7197f97ec6084056e6802199259bc112f79176ffd955fee0dba5b46 ;;
    esac
    cache="$HOME/Library/Caches/holocron"
    mkdir -p "$cache"
    src=$(mktemp -d "$cache/build.XXXXXX")
    trap 'rm -r "$src"' EXIT
    # Keep this build's verified copy stable while another checkout replaces the cache.
    zip="$src/cached.zip"
    if ! ln "$cache/ocr.zip" "$zip" 2>/dev/null || ! echo "$sha  $zip" | shasum -a 256 -cs; then
        zip="$src/new.zip"
        curl -qfsSL --retry 2 --max-time 60 \
            "https://huggingface.co/frgfm/holocron-ocr/resolve/$revision/mobile/$archive.zip" -o "$zip"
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
rm -f "$1/street.words"
# Incremental builds can switch from the iOS 18 export to the CPU export.
for name in camera paper; do
    if [ ! -d "$src/$name.mlpackage" ] && [ -d "$1/$name.mlmodelc" ]; then rm -r "$1/$name.mlmodelc"; fi
done
