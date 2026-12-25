use std::path::PathBuf;
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::thread;
use std::time::{Duration, Instant};

use eframe::egui::{self, Color32, RichText, vec2};
use tinywake::{Phrase, RATE, trim};

use crate::audio::{self, Audio, READY, SPEAK, Want};
use crate::store::{self, Counts, Store};
use crate::system;
use android_activity::AndroidApp;

const GREEN: Color32 = Color32::from_rgb(46, 160, 67);
const RED: Color32 = Color32::from_rgb(200, 60, 50);
const AMBER: Color32 = Color32::from_rgb(225, 165, 50);
const GREY: Color32 = Color32::from_rgb(60, 64, 72);
/// Takes that work well together.
const TAKES: usize = 3;

pub struct App {
    android: AndroidApp,
    audio: Audio,
    store: Option<Store>,
    takes: Vec<(PathBuf, Vec<f32>)>,
    counts: Counts,
    allowed: bool,
    checked: Instant,
    /// The phrase being worked out from the takes.
    working: Option<Receiver<Result<Phrase, String>>>,
    ready: bool,
    sharing: Option<Receiver<Result<(), String>>>,
    last_wake: Option<Instant>,
    /// Whether the last wake can still be marked as wrong.
    can_mark: bool,
    clearing: bool,
    message: String,
    saved: Instant,
}

impl App {
    pub fn new(android: AndroidApp) -> Self {
        let mut message = String::new();
        let dir = android.internal_data_path().ok_or("Android gives the app no folder".to_owned());
        let store = dir.and_then(Store::open).map_err(|e| message = e).ok();
        let allowed = system::may_record(&android);
        if !allowed && let Err(e) = system::ask_to_record(&android) {
            message = e;
        }
        let mut app = Self {
            android,
            audio: Audio::start(),
            takes: Vec::new(),
            counts: store.as_ref().map(Store::counts).unwrap_or_default(),
            store,
            allowed,
            checked: Instant::now(),
            working: None,
            ready: false,
            sharing: None,
            last_wake: None,
            can_mark: false,
            clearing: false,
            message,
            saved: Instant::now(),
        };
        app.audio.lock().sensitivity = app.counts.sensitivity;
        app.load_takes();
        app
    }

    fn stored(&mut self, f: impl FnOnce(&Store) -> Result<(), String>) {
        if let Some(Err(e)) = self.store.as_ref().map(f) {
            self.message = e;
        }
    }

    fn load_takes(&mut self) {
        self.takes = self.store.as_ref().map(Store::takes).unwrap_or_default();
        self.ready = false;
        self.audio.lock().phrase = None;
        self.working = None;
        if self.takes.is_empty() {
            return;
        }
        let takes: Vec<Vec<f32>> = self.takes.iter().map(|(_, t)| t.clone()).collect();
        let (send, receive) = channel();
        thread::spawn(move || send.send(tinywake::enroll(&takes)));
        self.working = Some(receive);
    }

    /// The results belong to the old takes, so counting starts again.
    fn takes_changed(&mut self) {
        self.counts = Counts { sensitivity: self.counts.sensitivity, ..Counts::default() };
        let counts = self.counts;
        self.stored(|s| s.save(&counts).and_then(|()| s.log("takes changed, counts start again")));
        self.can_mark = false;
        self.load_takes();
    }

    /// Collects what the other threads have done.
    fn collect(&mut self) {
        let (take, wakes) = {
            let mut s = self.audio.lock();
            s.alive = Instant::now();
            self.counts.listened += std::mem::take(&mut s.listened);
            if let Some(e) = s.error.take() {
                self.message = e;
            }
            (s.take.take(), std::mem::take(&mut s.wakes))
        };
        if let Some(take) = take {
            let seconds = trim(&take).len() as f32 / RATE as f32;
            if seconds < 0.35 || !stands_out(&take) {
                self.message = "I heard no clear speech. Try again, louder or somewhere quieter.".into();
            } else {
                self.message = match seconds {
                    ..0.6 => "Saved. That phrase is very short; a longer one works better.".into(),
                    2.2.. => "Saved, but it filled the whole recording. Play it: other sounds may be in it.".into(),
                    _ => String::new(),
                };
                self.stored(|s| s.add_take(&take));
                self.takes_changed();
            }
        }
        for w in wakes {
            audio::beep();
            self.counts.heard += 1;
            self.last_wake = Some(Instant::now());
            self.can_mark = true;
            let (counts, line) = (self.counts, format!("woke distance {:.3} threshold {:.3}", w.distance, w.threshold));
            self.stored(|s| {
                let clip = s.clip("woke", &w.clip)?;
                s.log(&format!("{line} {clip}"))?;
                s.save(&counts)
            });
        }
        match self.working.as_ref().map(Receiver::try_recv) {
            Some(Ok(Ok(phrase))) => {
                self.audio.lock().phrase = Some(phrase);
                self.ready = true;
                self.working = None;
            }
            Some(Ok(Err(e))) => {
                self.message = format!("Can't use these takes: {e}");
                self.working = None;
            }
            Some(Err(TryRecvError::Disconnected)) => {
                self.message = "Learning the phrase failed. Delete the takes and record new ones.".into();
                self.working = None;
            }
            _ => {}
        }
        let shared = match self.sharing.as_ref().map(Receiver::try_recv) {
            Some(Err(TryRecvError::Disconnected)) => Some(Err("Saving failed".to_owned())),
            Some(result) => result.ok(),
            None => None,
        };
        if let Some(result) = shared {
            self.sharing = None;
            self.message = match result {
                Ok(()) => "Saved a zip file in Downloads.".into(),
                Err(e) => e,
            };
        }
        if !self.allowed && self.checked.elapsed() > Duration::from_millis(500) {
            self.allowed = system::may_record(&self.android);
            self.checked = Instant::now();
        }
        if self.saved.elapsed() > Duration::from_secs(10) {
            let counts = self.counts;
            self.stored(|s| s.save(&counts));
            self.saved = Instant::now();
        }
    }

    fn takes_ui(&mut self, ui: &mut egui::Ui, want: Want) {
        ui.heading("1. Teach it your phrase");
        ui.label(format!("Record the same phrase {TAKES} times, as you would really say it."));
        let mut remove = None;
        for (i, (path, sound)) in self.takes.iter().enumerate() {
            ui.horizontal(|ui| {
                ui.set_min_height(42.0);
                let said = trim(sound);
                ui.label(format!("Take {}   {:.1} s", i + 1, said.len() as f32 / RATE as f32));
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.add_enabled(want == Want::Nothing, egui::Button::new("Delete")).clicked() {
                        remove = Some(path.clone());
                    }
                    if ui.add_enabled(want == Want::Nothing, egui::Button::new("Play")).clicked() {
                        audio::play(said.to_vec());
                    }
                });
            });
        }
        if let Some(path) = remove {
            self.stored(|s| s.remove(&path));
            self.takes_changed();
        }
        let progress = self.audio.lock().progress;
        let (label, colour) = match want {
            Want::Take if progress < READY => ("Get ready...".into(), AMBER),
            Want::Take => (format!("Say it now   {:.0}", (READY + SPEAK - progress).ceil().max(1.0)), RED),
            _ => (format!("Record take {}", self.takes.len() + 1), GREY),
        };
        let free = want == Want::Nothing && self.allowed;
        if big(ui, &label, colour, 64.0, free || want == Want::Take).clicked() && free {
            let mut s = self.audio.lock();
            s.progress = 0.0;
            s.want = Want::Take;
            self.message.clear();
        }
    }

    fn listen_ui(&mut self, ui: &mut egui::Ui, want: Want) {
        ui.heading("2. Test it");
        let on = want == Want::Listen;
        let woke = on && self.last_wake.is_some_and(|t| t.elapsed() < Duration::from_millis(1500));
        let (label, colour) = match (woke, on) {
            (true, _) => ("Heard it!", GREEN),
            (_, true) => ("Listening... tap to stop", Color32::from_rgb(40, 90, 150)),
            _ if self.working.is_some() => ("Learning the phrase...", GREY),
            _ => ("Start listening", GREY),
        };
        let can = on || (self.ready && self.allowed && want == Want::Nothing);
        if big(ui, label, colour, 110.0, can).clicked() && can {
            self.audio.lock().want = if on { Want::Nothing } else { Want::Listen };
            self.message.clear();
            let line = if on { "stopped" } else { "started" };
            let (takes, counts) = (self.takes.len(), self.counts);
            self.stored(|s| {
                s.log(&format!(
                    "{line} takes {takes} sensitivity {:.2} listened {:.0} s",
                    counts.sensitivity, counts.listened
                ))?;
                s.save(&counts)
            });
        }
        self.meter(ui, on);

        ui.columns(2, |c| {
            if big(&mut c[0], "It missed me", GREY, 56.0, on).clicked() && on {
                self.missed();
            }
            if big(&mut c[1], "False alarm", GREY, 56.0, self.can_mark).clicked() && self.can_mark {
                self.can_mark = false;
                self.counts.heard -= 1;
                self.counts.wrong += 1;
                let counts = self.counts;
                self.stored(|s| s.log("the last wake was a false alarm").and_then(|()| s.save(&counts)));
            }
        });
        let c = self.counts;
        ui.label(
            RichText::new(format!("Heard {}    Missed {}    False alarms {}", c.heard, c.missed, c.wrong)).strong(),
        );
        let minutes = c.listened / 60.0;
        let mut line = format!("Listened for {minutes:.0} min");
        if minutes >= 10.0 {
            line += &format!(", {:.1} false alarms per hour", f64::from(c.wrong) / minutes * 60.0);
        }
        ui.label(line);

        ui.horizontal(|ui| {
            ui.label("Fires less");
            let mut steps = (self.counts.sensitivity * 100.0).round() as i32;
            ui.spacing_mut().slider_width = (ui.available_width() - 90.0).max(80.0);
            let slider = egui::Slider::new(&mut steps, -8..=8).show_value(false);
            if ui.add(slider).changed() {
                self.counts.sensitivity = steps as f32 / 100.0;
                self.audio.lock().sensitivity = self.counts.sensitivity;
                let s = self.counts.sensitivity;
                self.stored(|store| store.log(&format!("sensitivity {s:.2}")));
            }
            ui.label("Fires more");
        });
        ui.label(match (c.sensitivity * 100.0).round() as i32 {
            0 => "Sensitivity: normal".to_owned(),
            n => format!("Sensitivity: {n:+}"),
        });
    }

    fn missed(&mut self) {
        let (clip, nearest, threshold) = {
            let s = self.audio.lock();
            let clip: Vec<f32> = s.memory.iter().copied().collect();
            let threshold = s.phrase.as_ref().map_or(0.0, |p| p.threshold) + s.sensitivity;
            (clip, s.recent.iter().copied().fold(9.0, f32::min), threshold)
        };
        self.counts.missed += 1;
        let counts = self.counts;
        let line = format!("missed nearest {nearest:.3} threshold {threshold:.3}");
        self.stored(|s| {
            let clip = s.clip("missed", &clip)?;
            s.log(&format!("{line} {clip}"))?;
            s.save(&counts)
        });
    }

    /// How close the last half second came, and the line it must cross.
    fn meter(&self, ui: &mut egui::Ui, on: bool) {
        let (near, line, level) = {
            let s = self.audio.lock();
            let near = s.recent.iter().rev().take(12).copied().fold(1.0, f32::min);
            (near, s.phrase.as_ref().map(|p| p.threshold + s.sensitivity), s.level)
        };
        let (rect, _) = ui.allocate_exact_size(vec2(ui.available_width(), 26.0), egui::Sense::hover());
        let x = |distance: f32| rect.left() + rect.width() * ((1.0 - distance) / 0.9).clamp(0.0, 1.0);
        let p = ui.painter();
        p.rect_filled(rect, 4.0, Color32::from_gray(35));
        if on {
            let hit = line.is_some_and(|l| near < l);
            let bar = egui::Rect::from_min_max(rect.min, egui::pos2(x(near), rect.bottom()));
            p.rect_filled(bar, 4.0, if hit { GREEN } else { AMBER });
        }
        if let Some(line) = line {
            p.vline(x(line), rect.y_range(), egui::Stroke::new(3.0, Color32::WHITE));
        }
        let sound = if !on || level > 0.0 { "" } else { "  (the microphone is silent)" };
        ui.label(RichText::new(format!("How close the sound is. It fires past the white line.{sound}")).small());
    }

    fn results_ui(&mut self, ui: &mut egui::Ui, want: Want) {
        ui.heading("3. Send the results");
        ui.label(
            "The zip file holds your takes, the last seconds of sound around every wake and miss, and a log. \
             Nothing leaves the phone unless you share it.",
        );
        let free = want == Want::Nothing && self.sharing.is_none();
        if big(ui, "Save and share", GREY, 56.0, free).clicked()
            && free
            && let Some(store) = &self.store
        {
            match store.bundle() {
                Ok(data) => {
                    let (send, receive) = channel();
                    let android = self.android.clone();
                    let name = format!("tinywake-{}.zip", store::now());
                    thread::spawn(move || send.send(system::share(&android, &name, &data)));
                    self.sharing = Some(receive);
                }
                Err(e) => self.message = e,
            }
        }
        let label = if self.clearing { "Tap again to delete the results" } else { "Delete the results" };
        if ui.add_enabled(want == Want::Nothing, egui::Button::new(label)).clicked() {
            if self.clearing {
                self.counts = Counts { sensitivity: self.counts.sensitivity, ..Counts::default() };
                self.can_mark = false;
                let counts = self.counts;
                self.stored(|s| s.clear_results().and_then(|()| s.save(&counts)));
            }
            self.clearing = !self.clearing;
        }
    }
}

/// Whether a take has something at least 12 dB louder than its quiet parts.
fn stands_out(take: &[f32]) -> bool {
    let mut level: Vec<f32> = take.chunks_exact(RATE / 100).map(|c| c.iter().map(|x| x * x).sum()).collect();
    level.sort_by(f32::total_cmp);
    // A microphone may start with pure zeros, so the quiet parts count as -60 dB at least.
    let floor = level[level.len() / 10].max(1e-6 * RATE as f32 / 100.0);
    level.last().is_some_and(|loud| *loud > 16.0 * floor)
}

fn big(ui: &mut egui::Ui, label: &str, colour: Color32, height: f32, enabled: bool) -> egui::Response {
    let text = RichText::new(label).size(20.0).color(Color32::WHITE);
    let size = vec2(ui.available_width(), height);
    // Centred, whatever the layout around it.
    ui.add_enabled_ui(enabled, |ui| ui.add_sized(size, egui::Button::new(text).fill(colour))).inner
}

impl eframe::App for App {
    /// Keeps clear of the status and navigation bars.
    fn raw_input_hook(&mut self, ctx: &egui::Context, input: &mut egui::RawInput) {
        if let (Some(window), Some(screen)) = (self.android.native_window(), input.screen_rect) {
            let r = self.android.content_rect();
            let scale = ctx.pixels_per_point();
            let below = (window.height() - r.bottom).max(0) as f32 / scale;
            if r.bottom > r.top && screen.height() > below {
                input.safe_area_insets = Some(egui::SafeAreaInsets(egui::epaint::MarginF32 {
                    left: r.left as f32 / scale,
                    right: (window.width() - r.right).max(0) as f32 / scale,
                    top: r.top as f32 / scale,
                    bottom: below,
                }));
            }
        }
    }

    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        self.collect();
        if ui.input(|i| i.key_pressed(egui::Key::BrowserBack))
            && let Err(e) = system::leave(&self.android)
        {
            self.message = e;
        }
        let want = self.audio.lock().want;
        for (style, size) in [
            (egui::TextStyle::Heading, 22.0),
            (egui::TextStyle::Body, 17.0),
            (egui::TextStyle::Button, 17.0),
            (egui::TextStyle::Small, 13.0),
        ] {
            ui.style_mut().text_styles.insert(style, egui::FontId::proportional(size));
        }
        ui.visuals_mut().override_text_color = Some(Color32::from_gray(225));
        ui.spacing_mut().item_spacing = vec2(10.0, 10.0);
        ui.spacing_mut().button_padding = vec2(14.0, 9.0);
        // At the bottom and always there, so that a message never moves the buttons.
        egui::Panel::bottom("message").show(ui, |ui| {
            ui.set_min_height(50.0);
            ui.colored_label(AMBER, &self.message);
        });
        egui::CentralPanel::default().show(ui, |ui| {
            egui::ScrollArea::vertical().auto_shrink(false).show(ui, |ui| {
                if !self.allowed {
                    ui.colored_label(AMBER, "The app needs the microphone.");
                    if big(ui, "Allow the microphone", RED, 56.0, true).clicked()
                        && let Err(e) = system::ask_to_record(&self.android)
                    {
                        self.message = e;
                    }
                    ui.label("If nothing happens, allow it in Android's settings for this app.");
                }
                self.takes_ui(ui, want);
                ui.separator();
                self.listen_ui(ui, want);
                ui.separator();
                self.results_ui(ui, want);
                ui.add_space(30.0);
            });
        });
        // Often while something is moving, now and then otherwise.
        let busy = want != Want::Nothing || self.working.is_some() || self.sharing.is_some();
        ui.ctx().request_repaint_after(Duration::from_millis(if busy { 60 } else { 500 }));
    }
}
