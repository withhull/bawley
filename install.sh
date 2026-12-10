#!/bin/sh
# Install Bawley on Apple Silicon macOS (Darwin arm64).
#
# Usage:
#   curl -fsSL https://bawley.run/install.sh | sh
#
# Optional environment variables:
#   BAWLEY_VERSION       Specific release tag to install (e.g. v0.2.0; defaults to latest)
#   BAWLEY_INSTALL_DIR   Destination directory (defaults to /usr/local/bin if writable, else ~/.local/bin)
set -eu

REPO="withhull/bawley"

if [ "$(uname -s)" != "Darwin" ] || [ "$(uname -m)" != "arm64" ]; then
    echo "error: Bawley requires macOS on Apple Silicon (arm64); detected $(uname -s) $(uname -m)" >&2
    exit 1
fi

for cmd in curl tar shasum awk; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "error: required command '$cmd' not found" >&2
        exit 1
    fi
done

if [ -n "${BAWLEY_VERSION:-}" ]; then
    TAG="$BAWLEY_VERSION"
else
    TAG="$(curl -fsSL "https://api.github.com/repos/${REPO}/releases/latest" \
        | awk -F'"' '/"tag_name"[[:space:]]*:/ { print $4; exit }')"
    if [ -z "$TAG" ]; then
        echo "error: could not determine latest release tag from GitHub (${REPO})" >&2
        echo "hint: build from source with 'cargo build --release -p bawley-cli' or set BAWLEY_VERSION" >&2
        exit 1
    fi
fi

VERSION="${TAG#v}"
ARCHIVE="bawley-${VERSION}-macos-arm64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading Bawley ${TAG} (${ARCHIVE})..."
curl -fsSL -o "${TMP_DIR}/${ARCHIVE}" "${BASE_URL}/${ARCHIVE}"
curl -fsSL -o "${TMP_DIR}/SHA256SUMS" "${BASE_URL}/SHA256SUMS"

echo "Verifying SHA-256 checksum..."
(
    cd "$TMP_DIR"
    grep " ${ARCHIVE}\$" SHA256SUMS | shasum -a 256 -c -
)

tar -C "$TMP_DIR" -xzf "${TMP_DIR}/${ARCHIVE}"
BIN="${TMP_DIR}/bawley-${VERSION}-macos-arm64/bawley"
if [ ! -x "$BIN" ]; then
    echo "error: expected executable not found in archive" >&2
    exit 1
fi

if [ -n "${BAWLEY_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$BAWLEY_INSTALL_DIR"
elif [ -w "/usr/local/bin" ]; then
    INSTALL_DIR="/usr/local/bin"
else
    INSTALL_DIR="${HOME}/.local/bin"
fi

mkdir -p "$INSTALL_DIR"
cp "$BIN" "${INSTALL_DIR}/bawley"
chmod 0755 "${INSTALL_DIR}/bawley"

echo "Installed Bawley to ${INSTALL_DIR}/bawley"
"${INSTALL_DIR}/bawley" --version

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *)
        echo
        echo "Add ${INSTALL_DIR} to your PATH:"
        echo "  export PATH=\"${INSTALL_DIR}:\$PATH\""
        ;;
esac
