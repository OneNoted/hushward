use anyhow::Result;
use hushward::{
    assets,
    cuda::Gpu,
    model::Model,
    stream::{Stream, Timing},
    tune,
};
use ringbuf::{
    HeapCons, HeapProd,
    traits::{Consumer, Producer},
};
use std::{
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::*},
    },
    thread,
    time::{Duration, Instant},
};

pub const LOADING: u8 = 0;
pub const READY: u8 = 1;
pub const FAILED: u8 = 2;
pub const RESTART: u8 = 3;

const LIMIT: f64 = 0.6;

pub static IDLE: Mutex<Vec<Model>> = Mutex::new(Vec::new());
static CHOSEN: Mutex<[Option<usize>; 2]> = Mutex::new([None; 2]);

fn locked<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn release_models() {
    locked(&IDLE).clear();
}

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Normal,
    Fast,
}

impl Mode {
    pub fn timing(self, context_ms: usize) -> Timing {
        Timing {
            context_ms,
            hop_ms: match self {
                Self::Normal => 40,
                Self::Fast => 20,
            },
            lookahead_ms: 20,
            overlap_ms: 5,
            reminder_ms: 160,
        }
    }

    pub fn compute_ms(self) -> usize {
        match self {
            Self::Normal => 26,
            Self::Fast => 14,
        }
    }

    fn presets(self) -> &'static [(u32, usize)] {
        match self {
            Self::Normal => &[(48000, 500), (24000, 500), (16000, 500), (16000, 400)],
            Self::Fast => &[(24000, 500), (16000, 500), (16000, 400)],
        }
    }
}

#[derive(Default)]
pub struct Shared {
    pub state: AtomicU8,
    pub stop: AtomicBool,
    pub offline: AtomicBool,
    pub band: AtomicU32,
    pub context_ms: AtomicU32,
    pub micros: AtomicU32,
    pub gaps: AtomicU32,
}

pub struct Worker {
    pub shared: Arc<Shared>,
    pub input: HeapCons<f32>,
    pub output: HeapProd<f32>,
    pub rate: u32,
    pub mode: Mode,
}

impl Worker {
    pub fn run(mut self) {
        if self.work().is_err() {
            self.shared.state.store(FAILED, Release);
        }
    }

    fn load(&self) -> Result<Model> {
        if let Some(model) = locked(&IDLE).pop() {
            return Ok(model);
        }
        let bytes = assets::model(std::env::var_os("HUSHWARD_MODEL").map(Into::into), true)?;
        Model::load(&bytes, Gpu::open(0)?)
    }

    fn choose(&self, model: &mut Model, from: usize) -> Result<usize> {
        let presets = self.mode.presets();
        for (index, &(band, context)) in presets.iter().enumerate().skip(from) {
            let timing = self.mode.timing(context);
            if tune::share(tune::measure(model, band, timing)?, timing) <= LIMIT {
                return Ok(index);
            }
        }
        Ok(presets.len() - 1)
    }

    fn work(&mut self) -> Result<()> {
        let mut model = self.load()?;
        let slot = self.mode as usize;
        let known = locked(&CHOSEN)[slot];
        let mut preset = match known {
            Some(preset) => preset,
            None => self.choose(&mut model, 0)?,
        };
        locked(&CHOSEN)[slot] = Some(preset);
        self.serve(&mut model, &mut preset)?;
        locked(&IDLE).push(model);
        Ok(())
    }

    fn serve(&mut self, model: &mut Model, preset: &mut usize) -> Result<()> {
        let presets = self.mode.presets();
        let mut clean = Vec::new();
        let mut raw = vec![0.0; 4096];
        while !self.shared.stop.load(Acquire) {
            let (band, context) = presets[*preset];
            let mut stream = Stream::new(self.rate, band, self.mode.timing(context))?;
            tune::measure(model, band, self.mode.timing(context))?;
            self.input.clear();
            self.shared.band.store(band, Relaxed);
            self.shared.context_ms.store(context as u32, Relaxed);
            self.shared.state.store(READY, Release);
            let mut late = 0.0f32;
            while !self.shared.stop.load(Acquire) && self.shared.state.load(Acquire) == READY {
                let count = self.input.pop_slice(&mut raw);
                if count == 0 {
                    thread::park_timeout(Duration::from_millis(20));
                    continue;
                }
                stream.push(&raw[..count]);
                let live = !self.shared.offline.load(Acquire);
                if live && stream.backlog() >= 3 {
                    let skipped = stream.skip();
                    late += 1.0;
                    self.output
                        .push_iter(std::iter::repeat_n(f32::NAN, skipped * stream.hop()));
                }
                while stream.ready() {
                    let started = Instant::now();
                    clean.clear();
                    stream.process(model, &mut clean)?;
                    let took = started.elapsed();
                    self.shared.micros.store(took.as_micros() as u32, Relaxed);
                    let over = took.as_millis() as usize > self.mode.compute_ms();
                    late = late * 0.98 + f32::from(u8::from(over));
                    self.output.push_slice(&clean);
                }
                if live && late >= 5.0 && *preset + 1 < presets.len() {
                    *preset += 1;
                    self.shared.state.store(RESTART, Release);
                }
            }
        }
        Ok(())
    }
}
