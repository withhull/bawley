# Homebrew formula for Bawley (Apple Silicon macOS).
#
# Install via Homebrew tap:
#   brew install withhull/tap/bawley
#
# Or install from HEAD (builds from source with Rust + Xcode CLT):
#   brew install --HEAD withhull/tap/bawley
#
# For tagged releases, update `url`, `version`, and `sha256` from the output of
# `scripts/package-macos.sh` after publishing the GitHub release tarball.
class Bawley < Formula
  desc "Run Qwen, Llama, Gemma, and other open-weight models locally on Apple Silicon"
  homepage "https://bawley.run"
  version "0.2.2"
  license "Apache-2.0"

  url "https://github.com/withhull/bawley/releases/download/v#{version}/bawley-#{version}-macos-arm64.tar.gz"
  sha256 "f883a4b2eb6b0dd55a88debd9186f708d2b025c6259d810dcf21af82313c911a"

  head do
    url "https://github.com/withhull/bawley.git", branch: "main"
    depends_on "rust" => :build
  end

  depends_on :macos
  depends_on arch: :arm64

  def install
    if build.head?
      system "cargo", "build", "--release", "-p", "bawley-cli"
      bin.install "target/release/bawley"
    else
      bin.install "bawley"
    end
  end

  test do
    assert_match "bawley", shell_output("#{bin}/bawley --version")
    data_dir = testpath/"bawley-data"
    out = shell_output("BAWLEY_DATA_DIR=#{data_dir} #{bin}/bawley doctor --json")
    assert_match "\"chip\"", out
  end
end
