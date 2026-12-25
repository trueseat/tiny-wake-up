//! What the app keeps on the phone, in its own private folder.

use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use tinywake::RATE;
use zip::write::SimpleFileOptions;

/// Clips kept, 3 to 6 seconds each. About 60 MB at most.
const CLIPS: usize = 400;

#[derive(Default, Clone, Copy)]
pub struct Counts {
    pub sensitivity: f32,
    pub listened: f64,
    pub heard: u32,
    pub missed: u32,
    pub wrong: u32,
}

pub struct Store(PathBuf);

type Result<T> = std::result::Result<T, String>;

fn text(e: impl std::fmt::Display) -> String {
    format!("Can't use the phone's storage: {e}")
}

pub fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

fn files(dir: &Path) -> Vec<PathBuf> {
    let mut all: Vec<_> = fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).collect();
    all.sort();
    all
}

impl Store {
    pub fn open(dir: PathBuf) -> Result<Self> {
        for d in ["takes", "clips"] {
            fs::create_dir_all(dir.join(d)).map_err(text)?;
        }
        Ok(Self(dir))
    }

    fn write(&self, name: &str, sound: &[f32]) -> Result<()> {
        let spec = hound::WavSpec {
            channels: 1,
            sample_rate: RATE as u32,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        let mut w = hound::WavWriter::create(self.0.join(name), spec).map_err(text)?;
        for x in sound {
            w.write_sample((x.clamp(-1.0, 1.0) * 32767.0) as i16).map_err(text)?;
        }
        w.finalize().map_err(text)
    }

    pub fn takes(&self) -> Vec<(PathBuf, Vec<f32>)> {
        let read = |p: &PathBuf| -> hound::Result<Vec<f32>> {
            let mut r = hound::WavReader::open(p)?;
            r.samples::<i16>().map(|x| Ok(f32::from(x?) / 32768.0)).collect()
        };
        files(&self.0.join("takes")).into_iter().filter_map(|p| Some((p.clone(), read(&p).ok()?))).collect()
    }

    pub fn add_take(&self, sound: &[f32]) -> Result<()> {
        self.write(&format!("takes/{}.wav", now()), sound)
    }

    pub fn remove(&self, take: &Path) -> Result<()> {
        fs::remove_file(take).map_err(text)
    }

    pub fn counts(&self) -> Counts {
        let raw = fs::read_to_string(self.0.join("counts.txt")).unwrap_or_default();
        let v: Vec<f64> = raw.split_whitespace().filter_map(|x| x.parse().ok()).collect();
        let &[sensitivity, listened, heard, missed, wrong] = &v[..] else {
            return Counts::default();
        };
        Counts {
            sensitivity: sensitivity as f32,
            listened,
            heard: heard as u32,
            missed: missed as u32,
            wrong: wrong as u32,
        }
    }

    pub fn save(&self, c: &Counts) -> Result<()> {
        let line = format!("{} {} {} {} {}", c.sensitivity, c.listened, c.heard, c.missed, c.wrong);
        fs::write(self.0.join("counts.txt"), line).map_err(text)
    }

    pub fn log(&self, line: &str) -> Result<()> {
        let mut f = fs::File::options().create(true).append(true).open(self.0.join("log.txt")).map_err(text)?;
        writeln!(f, "{} {line}", now()).map_err(text)
    }

    /// Saves the sound around an event; gives the name for the log.
    pub fn clip(&self, kind: &str, sound: &[f32]) -> Result<String> {
        if files(&self.0.join("clips")).len() >= CLIPS {
            return Ok("(not saved, too many)".into());
        }
        let name = format!("clips/{}-{kind}.wav", now());
        self.write(&name, sound)?;
        Ok(name)
    }

    pub fn clear_results(&self) -> Result<()> {
        for f in files(&self.0.join("clips")) {
            fs::remove_file(f).map_err(text)?;
        }
        let _ = fs::remove_file(self.0.join("log.txt")); // may not be there yet
        Ok(())
    }

    /// Everything in one zip file.
    pub fn bundle(&self) -> Result<Vec<u8>> {
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let plain = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        let top = ["log.txt", "counts.txt"].map(|f| self.0.join(f));
        for path in top.into_iter().chain(files(&self.0.join("takes"))).chain(files(&self.0.join("clips"))) {
            let Ok(data) = fs::read(&path) else { continue };
            let name = path.strip_prefix(&self.0).map_err(text)?.to_string_lossy().into_owned();
            zip.start_file(name, plain).map_err(text)?;
            zip.write_all(&data).map_err(text)?;
        }
        Ok(zip.finish().map_err(text)?.into_inner())
    }
}
