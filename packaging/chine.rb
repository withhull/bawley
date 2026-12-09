# Homebrew formula for Chine (Apple Silicon macOS).
#
# Install from HEAD (builds from source with Rust + Xcode CLT):
#   brew install --HEAD ./packaging/chine.rb
#
# For tagged releases, update `url`, `version`, and `sha256` from the output of
# `scripts/package-macos.sh` after publishing the GitHub release tarball.
class Chine < Formula
  desc "Run Qwen, Llama, Gemma, and other open-weight models locally on Apple Silicon"
  homepage "https://github.com/withhull/chine"
  version "0.2.0"
  license "Apache-2.0"

  url "https://github.com/withhull/chine/releases/download/v#{version}/chine-#{version}-macos-arm64.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"

  head do
    url "https://github.com/withhull/chine.git", branch: "main"
    depends_on "rust" => :build
  end

  depends_on :macos
  depends_on arch: :arm64

  def install
    if build.head?
      system "cargo", "build", "--release", "-p", "chine-cli"
      bin.install "target/release/chine"
    else
      bin.install "chine"
    end
  end

  test do
    assert_match "chine", shell_output("#{bin}/chine --version")
    data_dir = testpath/"chine-data"
    out = shell_output("CHINE_DATA_DIR=#{data_dir} #{bin}/chine doctor --json")
    assert_match "\"chip\"", out
  end
end
