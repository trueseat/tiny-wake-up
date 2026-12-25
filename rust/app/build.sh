#!/bin/sh
# Builds the app: rust/app/build.sh [aarch64|x86_64]
# Needs ANDROID_HOME with an NDK, build-tools 35.0.0 and platforms;android-35, a JDK for the
# signing tool, and: rustup target add aarch64-linux-android
set -eu
cd "$(dirname "$0")"
cpu=${1:-aarch64}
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
    --version-code "$(git rev-list --count HEAD)" --version-name 0.1.0
(cd "$out" && python3 - <<'P'
import glob, zipfile
with zipfile.ZipFile("raw.apk", "a") as apk:
    for f in glob.glob("lib/*/*.so"):
        apk.write(f)
P
)
"$tools/zipalign" -P 16 -f 4 "$out/raw.apk" "$out/tinywake.apk"
# A key for test builds only, kept here so that a newer build installs over an older one.
"$tools/apksigner" sign --ks android/test.keystore --ks-pass pass:android "$out/tinywake.apk"
ls -l "$out/tinywake.apk"
