#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
set -eu

src=${HOLOCRON_MODELS:-}
if [ -z "$src" ]; then
    revision=76afb28ee0de3887dc89ad1631df3c6e8db4f651
    archive=coreml
    sha=a6b69f244abd69bcadac58e7e26670ec8decbbc6482df1c69ee29d05c89eadb9
    case ${IPHONEOS_DEPLOYMENT_TARGET:-18} in
        17|17.*) archive=coreml17; sha=a30e4896aaf753f80ca8938373782e607404dc49a26902d4fe7dede0cc6588e7 ;;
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
