use anyhow::Result;
use hushward::{
    assets::{self, REALTIME},
    live::Live,
};
use ringbuf::{
    HeapCons, HeapProd,
    traits::{Consumer, Producer},
};
use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering::*},
    },
    thread,
    time::{Duration, Instant},
};

pub const LOADING: u8 = 0;
pub const READY: u8 = 1;
pub const FAILED: u8 = 2;
pub const RESTART: u8 = 3;

#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Best,
    Light,
}

impl Mode {
    pub fn layers(self) -> &'static [usize] {
        match self {
            Self::Best => &[8, 6, 4, 3],
            Self::Light => &[4, 3],
        }
    }

    pub fn compute_ms(self) -> usize {
        match self {
            Self::Best => 18,
            Self::Light => 14,
        }
    }
}

#[cfg(windows)]
fn raise_priority() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut std::ffi::c_void;
        fn SetThreadPriority(thread: *mut std::ffi::c_void, priority: i32) -> i32;
    }
    const TIME_CRITICAL: i32 = 15;
    unsafe { SetThreadPriority(GetCurrentThread(), TIME_CRITICAL) };
}

#[cfg(not(windows))]
fn raise_priority() {}

#[derive(Default)]
pub struct Shared {
    pub state: AtomicU8,
    pub stop: AtomicBool,
    pub offline: AtomicBool,
    pub idle: AtomicBool,
    pub micros: AtomicU32,
    pub gaps: AtomicU32,
    pub layers: AtomicU32,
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

    fn state(&self) -> u8 {
        if self.shared.stop.load(Acquire) {
            RESTART
        } else {
            self.shared.state.load(Acquire)
        }
    }

    fn work(&mut self) -> Result<()> {
        let path = std::env::var_os("HUSHWARD_REALTIME_MODEL").map(Into::into);
        let bytes = assets::model(&REALTIME, path, true)?;
        let choices = self.mode.layers();
        let mut choice = 0;
        raise_priority();
        while !self.shared.stop.load(Acquire) {
            let live = Live::new(&bytes, choices[choice], self.rate)?;
            self.input.clear();
            self.shared.layers.store(choices[choice] as u32, Relaxed);
            self.shared.state.store(READY, Release);
            let spare = choice + 1 < choices.len();
            if self.serve(live, spare)? {
                choice += 1;
                self.shared.state.store(RESTART, Release);
            }
        }
        Ok(())
    }

    fn serve(&mut self, mut live: Live, spare: bool) -> Result<bool> {
        let hop = live.hop();
        let mut pending = Vec::with_capacity(self.rate as usize);
        let mut raw = vec![0.0; hop];
        let mut clean = Vec::with_capacity(hop);
        let mut late = 0.0f32;
        while self.state() == READY {
            let count = self.input.pop_slice(&mut raw);
            if count == 0 {
                thread::park_timeout(Duration::from_millis(20));
                continue;
            }
            pending.extend_from_slice(&raw[..count]);
            if !self.shared.offline.load(Acquire) && pending.len() >= 4 * hop {
                let lost = (pending.len() / hop - 1) * hop;
                pending.drain(..lost);
                self.output.push_iter(std::iter::repeat_n(f32::NAN, lost));
            }
            while pending.len() >= hop {
                let started = Instant::now();
                let rest = self.shared.idle.load(Relaxed);
                clean.clear();
                let idle = live.process(&pending[..hop], rest, &mut clean)?;
                pending.drain(..hop);
                self.output.push_slice(&clean);
                let micros = if idle {
                    0
                } else {
                    started.elapsed().as_micros() as u32
                };
                self.shared.micros.store(micros, Relaxed);
                let over = micros as usize > self.mode.compute_ms() * 1000;
                late = late * 0.99 + f32::from(u8::from(over));
            }
            if spare && late > 8.0 && !self.shared.offline.load(Acquire) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}
