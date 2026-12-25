#!/bin/sh
# Puts the firmware with your phrase on a board: rust/esp/flash.sh BOARD TAKES [--build-only]
# BOARD is esp32, esp32s3, esp32c3 or esp32c6. TAKES is the zip from the phone app, a folder or a wav.
# SENSITIVITY=-0.02 in front makes it fire less often, 0.02 more often.
set -eu
[ $# -ge 2 ] || { sed -n 2,4p "$0"; exit 1; }
board=$1
TAKES=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
export TAKES
cd "$(dirname "$0")"
extra=
case $board in
esp32c3) target=riscv32imc-unknown-none-elf ;;
esp32c6) target=riscv32imac-unknown-none-elf ;;
esp32 | esp32s3)
    # These need Espressif's compiler: cargo install espup && espup install
    target=xtensa-$board-none-elf
    extra="-Zbuild-std=core,alloc"
    rustup run esp true 2>/dev/null || { echo "this board needs: cargo install espup && espup install"; exit 1; }
    export RUSTUP_TOOLCHAIN=esp
    [ ! -f "$HOME/export-esp.sh" ] || . "$HOME/export-esp.sh"
    export CARGO_ENCODED_RUSTFLAGS="-Clink-arg=-nostartfiles"
    ;;
*) echo "unknown board $board"; exit 1 ;;
esac
# The library takes only ESP32 chips of revision 3 or newer unless told otherwise; many boards are older.
[ "$board" != esp32 ] || export ESP_HAL_CONFIG_MIN_CHIP_REVISION=100
[ "${3:-}" = --build-only ] || command -v espflash >/dev/null || { echo "install the uploader first: cargo install espflash"; exit 1; }
cargo build --release --features "$board" --target "$target" $extra
[ "${3:-}" = --build-only ] || espflash flash --chip "$board" --monitor "target/$target/release/tinywake-esp"
