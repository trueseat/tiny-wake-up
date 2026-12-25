//! Listens for the phrase on an ESP32 with an I2S microphone such as the INMP441.
//! Lights a LED for a second and prints a line when it hears it.
#![no_std]
#![no_main]
#![cfg_attr(target_arch = "xtensa", feature(asm_experimental_arch))]

extern crate alloc;

use alloc::boxed::Box;
use alloc::vec::Vec;

use esp_backtrace as _;
use esp_hal::clock::CpuClock;
use esp_hal::dma_rx_stream_buffer;
use esp_hal::gpio::{Input, InputConfig, Level, Output, OutputConfig, Pull};
use esp_hal::i2s::master::{Channels, DataFormat, I2s, TdmConfig};
use esp_hal::time::{Duration, Instant, Rate};
use esp_println::println;
use tinywake::{Listener, Model, Phrase, RATE};

esp_bootloader_esp_idf::esp_app_desc!();

/// These microphones are quiet: this brings speech to about the level a phone gives.
const GAIN: f32 = 16.0;

/// The pins, in this order: clock (SCK), word select (WS), data (SD), LED. Change them here.
macro_rules! pins {
    ($p:ident) => {{
        #[cfg(feature = "esp32")]
        let pins = ($p.GPIO26, $p.GPIO25, $p.GPIO33, $p.GPIO2);
        #[cfg(not(feature = "esp32"))]
        let pins = ($p.GPIO4, $p.GPIO5, $p.GPIO6, $p.GPIO7);
        pins
    }};
}

/// Plays a stored take to the recogniser: shows that all is well without a microphone.
fn check(model: &'static Model, phrase: &Phrase) {
    let raw = include_bytes!(concat!(env!("OUT_DIR"), "/check.bin")).as_chunks::<2>().0;
    let mut listener = Listener::with(model, phrase.clone());
    let start = Instant::now();
    let mut nearest = f32::MAX;
    for part in raw.chunks(RATE / 25) {
        let sound: Vec<f32> = part.iter().map(|&b| f32::from(i16::from_le_bytes(b)) / 32768.0).collect();
        nearest = listener.distances(&sound).iter().fold(nearest, |n, (_, d)| n.min(*d));
    }
    let share = start.elapsed().as_micros() * 100 / (raw.len() * 1000 / 16) as u64;
    let heard = if nearest < phrase.threshold { "heard" } else { "NOT heard" };
    println!("check: stored take {heard}, distance {nearest:.3}, threshold {:.3}", phrase.threshold);
    println!("check: listening takes {share}% of the processor");
}

#[esp_hal::main]
fn main() -> ! {
    let p = esp_hal::init(esp_hal::Config::default().with_cpu_clock(CpuClock::max()));
    // Nothing else is sure to switch on the unit for fractions.
    #[cfg(target_arch = "xtensa")]
    // SAFETY: only allows its use; the interrupt handlers save its registers.
    unsafe {
        core::arch::asm!("wsr.cpenable {0}", "rsync", in(reg) 1)
    };

    esp_alloc::heap_allocator!(size: 64 * 1024);

    let model: &'static Model =
        Box::leak(Box::new(Model::from_bytes(include_bytes!(concat!(env!("OUT_DIR"), "/model.bin")))));
    let phrase = Phrase::from_bytes(include_bytes!(concat!(env!("OUT_DIR"), "/phrase.bin")));
    check(model, &phrase);
    println!("memory in use: {} bytes", esp_alloc::HEAP.used());

    let (clock, select, data, led) = pins!(p);
    let mut led = Output::new(led, Level::Low, OutputConfig::default());
    #[cfg(feature = "esp32")]
    let channel = p.DMA_I2S0;
    #[cfg(not(feature = "esp32"))]
    let channel = p.DMA_CH0;
    let config = TdmConfig::new_tdm_philips()
        .with_sample_rate(Rate::from_hz(RATE as u32))
        .with_data_format(DataFormat::Data32Channel32)
        .with_channels(Channels::STEREO);
    let i2s = I2s::new(p.I2S0, channel, config).expect("the microphone settings are right");
    // The microphone lets go of the wire during the other channel; the pull makes that read as zero.
    let data = Input::new(data, InputConfig::default().with_pull(Pull::Down));
    let mic = i2s.i2s_rx.with_bclk(clock).with_ws(select).with_din(data).build();
    // A quarter of a second, in case a step takes longer than usual.
    let mut stream = mic.read(dma_rx_stream_buffer!(32 * 1024, 1024)).expect("the microphone starts");

    let mut listener = Listener::with(model, phrase);
    let mut raw = [0u8; 2048];
    let mut sound = Vec::with_capacity(raw.len() / 8);
    let mut mean = 0.0;
    let mut lit: Option<Instant> = None;
    let mut came = Instant::now();
    let (mut samples, mut loudest, mut nearest, mut said) = (0, 0.0f32, 2.0f32, Instant::now());
    println!("listening");
    loop {
        if lit.is_some_and(|t| t.elapsed() > Duration::from_secs(1)) {
            led.set_low();
            lit = None;
        }
        // The stream ends if the buffer was ever full.
        if came.elapsed() > Duration::from_millis(500) {
            let (mic, buffer) = stream.stop();
            stream = mic.read(buffer).expect("the microphone starts again");
            came = Instant::now();
        }
        let whole = stream.available_bytes().min(raw.len()) / 8 * 8;
        let n = if whole == 0 { 0 } else { stream.pop(&mut raw[..whole]) };
        if n > 0 {
            came = Instant::now();
            samples += n / 8;
        }
        sound.clear();
        for pair in raw[..n].as_chunks::<8>().0 {
            // Two channels of 32 bits. The microphone is on one of them and the other is zero.
            let channel = |b: &[u8]| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0;
            let x = channel(&pair[..4]) + channel(&pair[4..]);
            mean += (x - mean) * 0.002; // these microphones don't rest at zero
            let x = ((x - mean) * GAIN).clamp(-1.0, 1.0);
            loudest = loudest.max(x.abs());
            sound.push(x);
        }
        for (time, distance) in listener.distances(&sound) {
            nearest = nearest.min(distance);
            if listener.fires(time, distance) {
                println!("WAKE at {time:.1} s, distance {distance:.3}");
                led.set_high();
                lit = Some(Instant::now());
            }
        }
        if said.elapsed() > Duration::from_secs(10) {
            println!(
                "last {} s of sound: loudest {loudest:.4}, nearest {nearest:.3}, fires below {:.3}",
                samples / RATE,
                listener.phrase.threshold
            );
            if loudest < 0.0005 {
                println!("no sound: check the microphone's wires");
            }
            (samples, loudest, nearest, said) = (0, 0.0, 2.0, Instant::now());
        }
    }
}
