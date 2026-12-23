#!/usr/bin/env bash
set -euo pipefail

app_name="molchanica"

# The version is defined in one place only: Cargo.toml's `[package] version`. Read it from there,
# so a release never ships under a version that disagrees with the one the app reports.
# Archive names use underscores, e.g. 0.3.7 -> 0_3_7.
version=$(sed -n -E 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' Cargo.toml | head -n 1 | tr '.' '_')
if [[ -z "$version" ]]; then
    echo "Could not read the version from Cargo.toml" >&2
    exit 1
fi
outdir=target/release
exe="$outdir/$app_name"
readme="README.md"
setup="install_scripts/setup_${app_name}.sh"
icon="resources/icon.png"
cufft="/usr/local/cuda/lib64/libcufft.so.12"
# Needed by the bio_tools ProteinMPNN recipe for native ΔΔG scanning. Its absence is handled (the
# conversion is skipped), but shipping it means one less reason to need the repository.
mpnn_convert="scripts/convert_mpnn_weights.py"

# Prevents NVCC from having to be on the path.
export PATH=/usr/local/cuda/bin:$PATH

# cuEST 0.3 ships separately from the toolkit. Pin the CUDA 13 archives and hashes from
# https://developer.download.nvidia.com/compute/cuest/redist/redistrib_0.3.0.json
case "$(uname -m)" in
    x86_64)
        platform=linux-x86_64
        sha256=3c05c2eaf8ac1bdc68f82d3002462df112e2f441922163d5a1d0c3c0651375db
        ;;
    aarch64)
        platform=linux-sbsa
        sha256=ef989aace2b7e5f3ce377aab503bd5457690bc4ca8b6a9d9fd59b052c71b3d40
        ;;
    *) echo "No cuEST release for $(uname -m)" >&2; exit 1 ;;
esac

package="libcuest-${platform}-0.3.0.1_cuda13-archive"
cache="${XDG_CACHE_HOME:-$HOME/.cache}/molchanica"
mkdir -p "$cache"
stage=$(mktemp -d "$cache/release.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT

archive="$cache/$package.tar.xz"
if [[ ! -f "$archive" ]] || ! echo "$sha256  $archive" | sha256sum --check --status; then
    curl -fSL --retry 3 "https://developer.download.nvidia.com/compute/cuest/redist/libcuest/$platform/$package.tar.xz" \
        -o "$stage/$package.tar.xz"
    echo "$sha256  $stage/$package.tar.xz" | sha256sum --check
    mv "$stage/$package.tar.xz" "$archive"
fi

# Ship a regular file under the SONAME, without the development symlinks or static archive.
tar -xJf "$archive" -C "$stage" --strip-components=1 \
    "$package/lib/libcuest.so.0.3.0" "$package/LICENSE"
mv "$stage/lib/libcuest.so.0.3.0" "$stage/libcuest.so.0"
mv "$stage/LICENSE" "$stage/LICENSE-cuEST.txt"

chmod +x "$setup"

# The zip takes the setup script as it is on disk, not as git stores it. On Windows, that copy can
# have CRLF endings (core.autocrlf, or an editor), which makes bash fail on the first line for
# whoever installs the release. Strip them here so the archive is right regardless.
sed -i 's/\r$//' "$setup"

# adme and synthesis are private path deps, so Cargo.toml keeps them commented out for public
# clones. Uncomment them for this build only.
cp Cargo.toml "$stage/Cargo.toml"
trap 'cp "$stage/Cargo.toml" Cargo.toml && rm -rf -- "$stage"' EXIT
sed -i -E 's/^#((adme|synthesis) = )/\1/' Cargo.toml

cargo build --release --features adme,synthesis

# The CUDA build is also what people without an Nvidia GPU download, so it must not name any CUDA
# library as a load-time dependency: the dynamic loader would refuse to start it there, before the
# program ever gets a chance to fall back to the CPU. cudarc's `dynamic-loading` feature and the
# `dlopen` in ewald's cufft.cu keep these out; a stray `cargo:rustc-link-lib` would put them back,
# so fail the release here rather than in a bug report.
cuda_libs='lib(cuda|cufft|cuest|nvrtc|cudart)\.so'
if ldd "$exe" | grep -E "$cuda_libs" >/dev/null; then
    echo "Error: $exe links a CUDA library at load time, so it will not start without the" >&2
    echo "Nvidia driver installed. Offending entries:" >&2
    ldd "$exe" | grep -E "$cuda_libs" >&2
    exit 1
fi

# Both archives use the same binary. Build fresh ZIPs so reruns cannot retain stale libraries.
release="${app_name}_${version}_linux"
common=("$exe" "$readme" "$setup" "$icon" "$mpnn_convert")
zip -j -MM "$stage/$release.zip" "${common[@]}" "$cufft" \
    "$stage/libcuest.so.0" "$stage/LICENSE-cuEST.txt"
zip -j -MM "$stage/${release}_nocufft.zip" "${common[@]}"
mv "$stage/$release.zip" "$stage/${release}_nocufft.zip" .
