#!/bin/sh
# Builds the app: rust/app/build.sh [aarch64|x86_64]
# Needs ANDROID_HOME with an NDK, build-tools 35.0.0 and platforms;android-35, a JDK for the
# signing tool, and: rustup target add aarch64-linux-android
# Signs with your own key if these are set, otherwise with the public test key:
#   TINYWAKE_KEYSTORE           path of the key file
#   TINYWAKE_KEYSTORE_PASSWORD  its password
set -eu
if [ -n "${TINYWAKE_KEYSTORE:-}" ]; then
    : "${TINYWAKE_KEYSTORE_PASSWORD:?set it too}"
    keystore=$(realpath "$TINYWAKE_KEYSTORE")
    [ -f "$keystore" ] || { echo "no key file at $keystore"; exit 1; }
fi
cd "$(dirname "$0")"
cpu=${1:-aarch64}
version=$(sed -n 's/^version = "\(.*\)"/\1/p' ../Cargo.toml)
case $cpu in aarch64) abi=arm64-v8a ;; x86_64) abi=x86_64 ;; *) echo "unknown processor $cpu"; exit 1 ;; esac
ndk=${ANDROID_NDK_HOME:-$(ls -d "$ANDROID_HOME"/ndk/* | tail -1)}
tools=$ANDROID_HOME/build-tools/35.0.0
linker=$(echo "$ndk"/toolchains/llvm/prebuilt/*/bin/$cpu-linux-android29-clang)
export "CARGO_TARGET_$(echo $cpu | tr a-z A-Z)_LINUX_ANDROID_LINKER=$linker"
cargo build --release -p tinywake-app --target $cpu-linux-android

out=../target/apk/$cpu
rm -rf "$out"
mkdir -p "$out/lib/$abi"
cp ../target/$cpu-linux-android/release/libtinywake_app.so "$out/lib/$abi/"
"$tools/aapt2" compile --dir android/res -o "$out/res.zip"
"$tools/aapt2" link "$out/res.zip" -o "$out/raw.apk" -I "$ANDROID_HOME/platforms/android-35/android.jar" \
    --manifest android/AndroidManifest.xml --min-sdk-version 29 --target-sdk-version 34 \
    --version-code "$(git rev-list --count HEAD)" --version-name "$version"
(cd "$out" && python3 - <<'P'
import glob, zipfile
with zipfile.ZipFile("raw.apk", "a") as apk:
    for f in glob.glob("lib/*/*.so"):
        apk.write(f)
P
)
"$tools/zipalign" -P 16 -f 4 "$out/raw.apk" "$out/tinywake.apk"
if [ -n "${TINYWAKE_KEYSTORE:-}" ]; then
    "$tools/apksigner" sign --ks "$keystore" --ks-pass env:TINYWAKE_KEYSTORE_PASSWORD "$out/tinywake.apk"
else
    echo "signed with the public test key; set TINYWAKE_KEYSTORE for a release"
    "$tools/apksigner" sign --ks android/test.keystore --ks-pass pass:android "$out/tinywake.apk"
fi
ls -l "$out/tinywake.apk"
