use anyhow::Result;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex};
use std::{f64::consts::PI, sync::Arc};

pub const RATES: [u32; 7] = [8000, 16000, 22050, 24000, 32000, 44100, 48000];

pub struct Spectrum {
    pub size: usize,
    pub hop: usize,
    pub bins: usize,
    window: Vec<f64>,
    synthesis: Vec<f64>,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    time: Vec<f64>,
    freq: Vec<Complex<f64>>,
    scratch: Vec<Complex<f64>>,
}

impl Spectrum {
    pub fn new(rate: u32) -> Self {
        let even = |n: usize| n + n % 2;
        let size = even(320 * rate as usize / 8000);
        let hop = even(40 * rate as usize / 8000);
        let mut planner = RealFftPlanner::new();
        let forward = planner.plan_fft_forward(size);
        let inverse = planner.plan_fft_inverse(size);
        let scratch = forward.get_scratch_len().max(inverse.get_scratch_len());
        let mut spectrum = Self {
            synthesis: Vec::new(),
            size,
            hop,
            bins: size / 2 + 1,
            window: (0..size)
                .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / size as f64).cos())
                .collect(),
            forward,
            inverse,
            time: vec![0.0; size],
            freq: vec![Complex::default(); size / 2 + 1],
            scratch: vec![Complex::default(); scratch],
        };
        spectrum.set_overlap(4);
        spectrum
    }

    pub fn lead(&self) -> usize {
        self.size - self.synthesis.len()
    }

    pub fn set_overlap(&mut self, frames: usize) {
        let half = self.size / 2;
        let rise = (frames * self.hop).min(half);
        self.synthesis = (0..rise)
            .map(|i| 0.5 - 0.5 * (PI * i as f64 / rise as f64).cos())
            .chain(self.window[half..].iter().copied())
            .collect();
    }

    pub fn frames(&self, samples: usize) -> usize {
        samples / self.hop + 1
    }

    pub fn analyze(&mut self, samples: &[f32], out: &mut [f32]) -> Result<()> {
        let (half, last) = (self.size as isize / 2, samples.len() as isize - 1);
        for (t, frame) in out.chunks_exact_mut(self.bins * 2).enumerate() {
            let start = (t * self.hop) as isize - half;
            for (i, (v, w)) in self.time.iter_mut().zip(&self.window).enumerate() {
                let mut at = (start + i as isize).abs();
                if at > last {
                    at = (2 * last - at).max(0);
                }
                *v = f64::from(samples[at as usize]) * w;
            }
            self.forward
                .process_with_scratch(&mut self.time, &mut self.freq, &mut self.scratch)?;
            for (out, value) in frame.as_chunks_mut::<2>().0.iter_mut().zip(&self.freq) {
                *out = [value.re as f32, value.im as f32];
            }
        }
        Ok(())
    }

    pub fn analyze_one(&mut self, samples: &[f32], out: &mut [f32]) -> Result<()> {
        for ((v, s), w) in self.time.iter_mut().zip(samples).zip(&self.window) {
            *v = f64::from(*s) * w;
        }
        self.forward
            .process_with_scratch(&mut self.time, &mut self.freq, &mut self.scratch)?;
        for (out, value) in out.as_chunks_mut::<2>().0.iter_mut().zip(&self.freq) {
            *out = [value.re as f32, value.im as f32];
        }
        Ok(())
    }

    pub fn synthesize(&mut self, frame: &[f32], sum: &mut [f32], weight: &mut [f32]) -> Result<()> {
        let pairs = frame.as_chunks::<2>().0;
        if pairs.iter().filter(|v| **v == [0.0, 0.0]).count() * 2 > self.bins {
            self.time.fill(0.0);
        } else {
            for (value, &[re, im]) in self.freq.iter_mut().zip(pairs) {
                *value = Complex::new(f64::from(re), f64::from(im));
            }
            self.freq[0].im = 0.0;
            self.freq[self.bins - 1].im = 0.0;
            self.inverse
                .process_with_scratch(&mut self.freq, &mut self.time, &mut self.scratch)?;
        }
        let scale = 1.0 / self.size as f64;
        let lead = self.lead();
        let output = sum.iter_mut().zip(weight);
        let input = self.time[lead..].iter().zip(&self.window[lead..]);
        for (((s, n), (v, w)), shape) in output.zip(input).zip(&self.synthesis) {
            *s += (v * scale * shape) as f32;
            *n += (w * shape) as f32;
        }
        Ok(())
    }
}
