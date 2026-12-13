#!/bin/sh
# Fetch the small training and evaluation fixtures into a new directory.
set -eu
mkdir "${1:?Supply a new data directory}"
cd "$1"
for name in grass gravel camera coffee astronaut horse brick chelsea text; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.25.2/skimage/data/$name.png" -o "$name.png"
done
for name in lemur lemur_alpha; do
    curl -fsSL --retry 3 "https://raw.githubusercontent.com/pymatting/pymatting/6d5c4a6bed0e5672abac0bad078e594423ffe4fd/data/lemur/$name.png" -o "$name.png"
done
