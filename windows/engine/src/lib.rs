#![allow(clippy::missing_safety_doc)]

mod align;
mod host;
mod worker;

use align::Aligner;
use hushward::stream::Stream;
use ringbuf::{
    HeapCons, HeapProd, HeapRb,
    traits::{Consumer, Producer, Split},
};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicU32, Ordering::*},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use worker::{FAILED, LOADING, Mode, READY, RESTART, Shared, Worker};

const RATES: std::ops::RangeInclusive<u32> = 16000..=192000;

pub struct Engine {
    shared: Arc<Shared>,
    input: HeapProd<f32>,
    output: HeapCons<f32>,
    aligner: Aligner,
    dry: [Vec<f32>; 2],
    mono: Vec<f32>,
    wet: Vec<f32>,
    position: u64,
    mix: f32,
    ramp: f32,
    worker: Option<JoinHandle<()>>,
}

#[repr(C)]
pub struct Status {
    pub state: u32,
    pub band: u32,
    pub context_ms: u32,
    pub micros: u32,
    pub gaps: u32,
}

pub fn latency(rate: u32, block: u32, mode: Mode) -> u32 {
    let timing = mode.timing(500);
    let delay = Stream::new(rate, rate, timing).map_or(0, |s| s.hop() + s.delay());
    (delay + mode.compute_ms() * rate as usize / 1000) as u32 + block
}

impl Engine {
    pub fn new(rate: u32, block: u32, mode: Mode) -> Self {
        let latency = latency(rate, block, mode) as usize;
        let shared = Arc::new(Shared::default());
        let capacity = rate as usize * 2;
        let (input, worker_input) = HeapRb::new(capacity).split();
        let (worker_output, output) = HeapRb::new(capacity).split();
        let delay = Stream::new(rate, rate, mode.timing(500)).map_or(0, |s| s.delay());
        let worker = RATES.contains(&rate).then(|| {
            let worker = Worker {
                shared: shared.clone(),
                input: worker_input,
                output: worker_output,
                rate,
                mode,
            };
            thread::Builder::new()
                .name("hushward".into())
                .spawn(move || worker.run())
                .ok()
        });
        let worker = worker.flatten();
        if worker.is_none() {
            shared.state.store(FAILED, Release);
        }
        Self {
            shared,
            input,
            output,
            aligner: Aligner::new(latency, delay),
            dry: [vec![0.0; latency], vec![0.0; latency]],
            mono: Vec::with_capacity(block as usize),
            wet: Vec::with_capacity(block as usize),
            position: 0,
            mix: 0.0,
            ramp: 200.0 / rate as f32,
            worker,
        }
    }

    fn wait(&self, ready: impl Fn(&Self) -> bool, limit: Duration) {
        let started = Instant::now();
        while !ready(self) && started.elapsed() < limit {
            thread::sleep(Duration::from_millis(1));
        }
    }

    pub fn process(&mut self, channels: &mut [&mut [f32]], strength: f32, offline: bool) {
        let frames = channels[0].len();
        self.shared.offline.store(offline, Release);
        if offline {
            self.wait(
                |e| !matches!(e.shared.state.load(Acquire), LOADING | RESTART),
                Duration::from_secs(120),
            );
        }
        let state = self.shared.state.load(Acquire);
        self.mono.clear();
        let share = 1.0 / channels.len() as f32;
        self.mono
            .extend((0..frames).map(|i| channels.iter().map(|c| c[i]).sum::<f32>() * share));
        if state == READY {
            if self.aligner.start(self.position) {
                self.output.clear();
            }
            if self.input.push_slice(&self.mono) < frames {
                self.shared.state.store(RESTART, Release);
            }
            if let Some(worker) = &self.worker {
                worker.thread().unpark();
            }
        } else {
            self.aligner.stop();
        }
        self.wet.clear();
        for offset in 0..frames as u64 {
            let at = self.position + offset;
            if offline {
                while self.aligner.wants(at) && self.output.is_empty_now() {
                    if self.shared.state.load(Acquire) != READY {
                        break;
                    }
                    thread::sleep(Duration::from_micros(200));
                }
            }
            let output = &mut self.output;
            self.wet.push(self.aligner.take(at, || output.try_pop()));
        }
        let length = self.dry[0].len() as u64;
        let mut missing = false;
        for (i, &wet) in self.wet.iter().enumerate() {
            let slot = ((self.position + i as u64) % length) as usize;
            let target = if wet.is_nan() { 0.0 } else { strength };
            self.mix += (target - self.mix).clamp(-self.ramp, self.ramp);
            missing |= wet.is_nan();
            for (channel, delayed) in channels.iter_mut().zip(&mut self.dry) {
                let dry = std::mem::replace(&mut delayed[slot], channel[i]);
                let wet = if wet.is_nan() { dry } else { wet };
                channel[i] = dry + self.mix * (wet - dry);
            }
        }
        if missing && self.aligner.settled(self.position) {
            self.shared.gaps.fetch_add(1, Relaxed);
        }
        self.position += frames as u64;
    }

    pub fn status(&self) -> Status {
        let shared = &self.shared;
        Status {
            state: u32::from(shared.state.load(Acquire)),
            band: shared.band.load(Relaxed),
            context_ms: shared.context_ms.load(Relaxed),
            micros: shared.micros.load(Relaxed),
            gaps: shared.gaps.load(Relaxed),
        }
    }
}

trait EmptyNow {
    fn is_empty_now(&self) -> bool;
}

impl EmptyNow for HeapCons<f32> {
    fn is_empty_now(&self) -> bool {
        ringbuf::traits::Observer::is_empty(self)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.stop.store(true, Release);
        if let Some(worker) = self.worker.take() {
            worker.thread().unpark();
            let _ = worker.join();
        }
    }
}

fn mode(fast: u32) -> Mode {
    if fast == 0 { Mode::Normal } else { Mode::Fast }
}

#[unsafe(no_mangle)]
pub extern "C" fn hushward_latency(rate: u32, block: u32, fast: u32) -> u32 {
    catch_unwind(|| latency(rate, block, mode(fast))).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn hushward_open(rate: u32, block: u32, fast: u32) -> *mut Engine {
    catch_unwind(|| Box::into_raw(Box::new(Engine::new(rate, block, mode(fast)))))
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hushward_close(engine: *mut Engine) {
    if !engine.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| drop(unsafe { Box::from_raw(engine) })));
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hushward_process(
    engine: *mut Engine,
    left: *mut f32,
    right: *mut f32,
    frames: u32,
    strength: f32,
    offline: u32,
) -> u32 {
    if engine.is_null() || left.is_null() || left == right {
        return 0;
    }
    let run = || {
        let frames = frames as usize;
        let left = unsafe { std::slice::from_raw_parts_mut(left, frames) };
        let engine = unsafe { &mut *engine };
        let strength = strength.clamp(0.0, 1.0);
        if right.is_null() {
            engine.process(&mut [left], strength, offline != 0);
        } else {
            let right = unsafe { std::slice::from_raw_parts_mut(right, frames) };
            engine.process(&mut [left, right], strength, offline != 0);
        }
    };
    u32::from(catch_unwind(AssertUnwindSafe(run)).is_ok())
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hushward_status(engine: *const Engine, status: *mut Status) {
    if !engine.is_null() && !status.is_null() {
        unsafe { status.write((*engine).status()) };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn hushward_release() {
    let _ = catch_unwind(worker::release_models);
}

#[unsafe(no_mangle)]
pub extern "C" fn hushward_allocate(words: usize) -> *mut u64 {
    Box::into_raw(vec![0u64; words].into_boxed_slice()).cast()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hushward_free(memory: *mut u64, words: usize) {
    if !memory.is_null() {
        let memory = std::ptr::slice_from_raw_parts_mut(memory, words);
        drop(unsafe { Box::from_raw(memory) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn hushward_count(counter: *const AtomicU32, by: i32) -> u32 {
    unsafe { &*counter }
        .fetch_add(by as u32, AcqRel)
        .wrapping_add(by as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hushward::{cuda::Gpu, model::Model, stream::clean};

    fn speech(rate: usize, seconds: usize) -> Vec<f32> {
        (0..rate * seconds)
            .map(|i| {
                let t = i as f32 / rate as f32;
                let voice: f32 = (1..20)
                    .map(|k| (std::f32::consts::TAU * 140.0 * k as f32 * t).sin() / k as f32)
                    .sum();
                0.1 * voice * (0.5 + 0.5 * (std::f32::consts::TAU * 3.0 * t).sin())
            })
            .collect()
    }

    fn run(engine: &mut Engine, input: &[f32], block: usize, strength: f32) -> Vec<f32> {
        let mut out = Vec::new();
        for part in input.chunks(block) {
            let (mut left, mut right) = (part.to_vec(), part.to_vec());
            engine.process(&mut [&mut left, &mut right], strength, true);
            assert_eq!(left, right);
            out.extend(left);
        }
        out
    }

    #[test]
    fn unsupported_rates_pass_audio_through_delayed() {
        let mut engine = Engine::new(11025, 64, Mode::Normal);
        let input = speech(11025, 1);
        let delay = latency(11025, 64, Mode::Normal) as usize;
        let out = run(&mut engine, &input, 64, 1.0);
        assert_eq!(out[delay..], input[..input.len() - delay]);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and the model"]
    fn cleaned_audio_arrives_exactly_when_promised() {
        let path = std::env::var_os("HUSHWARD_MODEL").map(Into::into);
        let bytes = hushward::assets::model(path, true).unwrap();
        let mut model = Model::load(&bytes, Gpu::open(0).unwrap()).unwrap();
        for (rate, block, mode) in [
            (48000, 512, Mode::Normal),
            (48000, 480, Mode::Fast),
            (96000, 512, Mode::Normal),
            (44100, 333, Mode::Normal),
        ] {
            let mut engine = Engine::new(rate, block, mode);
            let input = speech(rate as usize, 3);
            let delay = latency(rate, block, mode) as usize;
            let out = run(&mut engine, &input, block as usize, 1.0);
            assert_eq!(engine.status().gaps, 0, "{rate}");
            let Status {
                band, context_ms, ..
            } = engine.status();
            let timing = mode.timing(context_ms as usize);
            let expected = clean(&mut model, rate, band, timing, &input).unwrap();
            let settled = rate as usize / 10;
            for (i, (a, b)) in out[delay..].iter().zip(&expected).enumerate().skip(settled) {
                assert!((a - b).abs() < 1e-5, "{rate} Hz, sample {i}: {a} != {b}");
            }
            let mut engine = Engine::new(rate, block, mode);
            let dry = run(&mut engine, &input, block as usize, 0.0);
            assert_eq!(dry[delay..], input[..input.len() - delay], "{rate}");
        }
    }
}
