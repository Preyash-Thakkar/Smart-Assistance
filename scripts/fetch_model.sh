#!/usr/bin/env bash
# Fetch the published weights for the Config Assist intent classifier.
#
# The 133 MB safetensors file is not tracked in git (GitHub rejects blobs over
# 100 MB), so it is attached to a release. This downloads the pinned asset and
# verifies it against the tracked checksum, so a corrupted or swapped file
# fails loudly instead of silently serving wrong predictions.
#
# Usage:
#   scripts/fetch_model.sh
#   TAG=model-v2 scripts/fetch_model.sh      # newer release
#   REPO=owner/fork scripts/fetch_model.sh   # fork
#
# Releasing a new model: upload the asset, then update
# models/intent_classifier/model.safetensors.sha256 in the same commit.

set -euo pipefail

REPO="${REPO:-Preyash-Thakkar/Smart-Assistance}"
TAG="${TAG:-model-v1}"
ASSET="model.safetensors"
DEST="${DEST:-models/intent_classifier}"

cd "$(dirname "$0")/.."

if [ ! -d "$DEST" ]; then
  echo "error: $DEST not found; run this from a checkout of the repo" >&2
  exit 1
fi

CHECKSUM="$DEST/$ASSET.sha256"
TARGET="$DEST/$ASSET"

verify() {
  if [ ! -f "$CHECKSUM" ]; then
    echo "warning: $CHECKSUM missing; skipping verification" >&2
    return 0
  fi
  if ! ( cd "$DEST" && sha256sum -c "$(basename "$CHECKSUM")" >/dev/null 2>&1 ); then
    echo "error: checksum mismatch for $TARGET" >&2
    echo "       asset from $REPO@$TAG does not match $CHECKSUM" >&2
    echo "       (did the release tag and the committed checksum get out of sync?)" >&2
    return 1
  fi
}

if [ -f "$TARGET" ] && verify 2>/dev/null; then
  echo "already present and verified: $TARGET"
  exit 0
fi

echo "Downloading $ASSET from $REPO@$TAG ..."
if command -v gh >/dev/null 2>&1; then
  gh release download "$TAG" --repo "$REPO" --pattern "$ASSET" --dir "$DEST" --clobber
else
  curl -fL --retry 3 -o "$TARGET" \
    "https://github.com/$REPO/releases/download/$TAG/$ASSET"
fi

verify
echo "verified: $TARGET"
