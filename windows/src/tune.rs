use crate::{
    model::Model,
    spectrum::Spectrum,
    stream::{Stream, Timing},
};
use anyhow::Result;
use std::time::{Duration, Instant};

pub const HOST_RATE: u32 = 48000;

pub struct Preset {
    pub rate: u32,
    pub timing: Timing,
}

const fn preset(rate: u32, context_ms: usize, hop_ms: usize) -> Preset {
    Preset {
        rate,
        timing: Timing {
            context_ms,
            hop_ms,
            lookahead_ms: 20,
            overlap_ms: 5,
            reminder_ms: 160,
        },
    }
}

pub const PRESETS: [Preset; 5] = [
    preset(48000, 1000, 40),
    preset(48000, 500, 40),
    preset(24000, 500, 40),
    preset(16000, 500, 40),
    preset(16000, 400, 40),
];

pub fn measure(model: &mut Model, rate: u32, timing: Timing) -> Result<Duration> {
    let mut stream = Stream::new(HOST_RATE, rate, timing)?;
    let hop: Vec<f32> = (0..timing.hop_ms * Spectrum::new(HOST_RATE).hop / 5)
        .map(|i| 0.05 * (i as f32 * 0.06).sin())
        .collect();
    let mut out = Vec::new();
    let mut times = Vec::new();
    for i in 0..24 {
        stream.push(&hop);
        let started = Instant::now();
        out.clear();
        stream.process(model, &mut out)?;
        if i >= 4 {
            times.push(started.elapsed());
        }
    }
    times.sort();
    Ok(times[times.len() * 9 / 10])
}

pub fn share(time: Duration, timing: Timing) -> f64 {
    time.as_secs_f64() * 1000.0 / timing.hop_ms as f64
}

pub fn pick(model: &mut Model, limit: f64) -> Result<(u32, Timing)> {
    for preset in &PRESETS {
        let time = measure(model, preset.rate, preset.timing)?;
        if share(time, preset.timing) <= limit {
            return Ok((preset.rate, preset.timing));
        }
    }
    let last = &PRESETS[PRESETS.len() - 1];
    eprintln!("This GPU is slower than recommended; expect gaps in the audio.");
    Ok((last.rate, last.timing))
}
