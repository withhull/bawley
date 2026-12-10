#!/bin/sh
# Package a standalone Apple Silicon macOS release tarball for Bawley.
#
# Usage:
#   scripts/package-macos.sh [--skip-build]
#
# Optional signing/notarization environment variables:
#   CODESIGN_IDENTITY   Apple Developer ID Application identity
#   NOTARY_PROFILE      xcrun notarytool keychain profile (requires CODESIGN_IDENTITY)
#
# Outputs (under dist/, gitignored):
#   dist/bawley-<version>-macos-arm64.tar.gz
#   dist/bawley-<version>-macos-arm64.tar.gz.sha256
#   dist/SHA256SUMS
set -eu
cd "$(dirname "$0")/.."

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "error: scripts/package-macos.sh targets Apple Silicon macOS (Darwin arm64)" >&2
    exit 1
fi

SKIP_BUILD=0
if [ "${1:-}" = "--skip-build" ]; then
    SKIP_BUILD=1
fi

VERSION="$(awk -F'"' '/^version *= *"/ { print $2; exit }' Cargo.toml)"
if [ -z "$VERSION" ]; then
    echo "error: could not parse workspace version from Cargo.toml" >&2
    exit 1
fi

if [ "$SKIP_BUILD" -eq 0 ]; then
    cargo build --release -p bawley-cli
fi

BIN="target/release/bawley"
if [ ! -x "$BIN" ]; then
    echo "error: release binary not found at $BIN" >&2
    exit 1
fi

# Verify only Apple system libraries/frameworks are linked (zero Homebrew/third-party dylibs).
BAD_DEPS="$(otool -L "$BIN" | tail -n +2 | awk '{print $1}' | grep -Ev '^(/System/Library/|/usr/lib/)' || true)"
if [ -n "$BAD_DEPS" ]; then
    echo "error: unexpected non-system dynamic dependencies in $BIN:" >&2
    echo "$BAD_DEPS" >&2
    exit 1
fi

PKG_NAME="bawley-${VERSION}-macos-arm64"
STAGE_DIR="dist/${PKG_NAME}"
TARBALL="dist/${PKG_NAME}.tar.gz"

rm -rf "$STAGE_DIR" "$TARBALL" "${TARBALL}.sha256"
mkdir -p "$STAGE_DIR"

cp "$BIN" "${STAGE_DIR}/bawley"
chmod 0755 "${STAGE_DIR}/bawley"
cp README.md "${STAGE_DIR}/README.md"
cp LICENSE "${STAGE_DIR}/LICENSE"
cp NOTICE "${STAGE_DIR}/NOTICE"

if [ -n "${CODESIGN_IDENTITY:-}" ]; then
    echo "signing binary with identity: ${CODESIGN_IDENTITY}"
    codesign --force --options runtime --timestamp --sign "$CODESIGN_IDENTITY" "${STAGE_DIR}/bawley"
    codesign --verify --strict --verbose=2 "${STAGE_DIR}/bawley"
else
    echo "note: CODESIGN_IDENTITY unset; packaging unsigned local release binary (not notarized)"
fi

tar -C dist -czf "$TARBALL" "$PKG_NAME"

if [ -n "${NOTARY_PROFILE:-}" ]; then
    if [ -z "${CODESIGN_IDENTITY:-}" ]; then
        echo "error: NOTARY_PROFILE requires CODESIGN_IDENTITY" >&2
        exit 1
    fi
    # notarytool accepts .zip/.dmg/.pkg (not .tar.gz); submit a temporary zip of the signed binary.
    NOTARY_ZIP="dist/${PKG_NAME}-notary.zip"
    rm -f "$NOTARY_ZIP"
    ditto -c -k "${STAGE_DIR}/bawley" "$NOTARY_ZIP"
    xcrun notarytool submit "$NOTARY_ZIP" --keychain-profile "$NOTARY_PROFILE" --wait
    rm -f "$NOTARY_ZIP"
fi

(
    cd dist
    shasum -a 256 "${PKG_NAME}.tar.gz" > "${PKG_NAME}.tar.gz.sha256"
    cp "${PKG_NAME}.tar.gz.sha256" SHA256SUMS
)

# Smoke-test the extracted release tarball in an isolated temp data directory.
VERIFY_TMP="$(mktemp -d)"
trap 'rm -rf "$VERIFY_TMP"' EXIT
tar -C "$VERIFY_TMP" -xzf "$TARBALL"
"${VERIFY_TMP}/${PKG_NAME}/bawley" --version
BAWLEY_DATA_DIR="${VERIFY_TMP}/data" "${VERIFY_TMP}/${PKG_NAME}/bawley" doctor --json >/dev/null

echo "packaged: ${TARBALL}"
cat "${TARBALL}.sha256"
