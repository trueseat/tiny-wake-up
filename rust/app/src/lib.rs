//! A phone app for trying the recogniser: record takes, listen, count what goes right and wrong.
#![cfg(target_os = "android")]

mod audio;
mod store;
mod system;
mod ui;

use android_activity::{AndroidApp, WindowManagerFlags};
use eframe::egui;

#[unsafe(no_mangle)]
fn android_main(app: AndroidApp) {
    app.set_window_flags(WindowManagerFlags::KEEP_SCREEN_ON, WindowManagerFlags::empty());
    let options = eframe::NativeOptions { android_app: Some(app.clone()), ..Default::default() };
    let result = eframe::run_native(
        "Tiny wake",
        options,
        Box::new(move |cc| {
            cc.egui_ctx.set_theme(egui::Theme::Dark);
            Ok(Box::new(ui::App::new(app)))
        }),
    );
    if let Err(e) = result {
        eprintln!("{e}");
    }
    // The window system can't start twice in one process, so leave nothing behind for the next launch.
    std::process::exit(0);
}
