use crate::{
    realtime::Realtime,
    spectrum::Spectrum,
    stream::{SILENCE, blend},
};
use anyhow::Result;

const MODEL_RATE: usize = 16000;

pub struct Live {
    model: Realtime,
    spectrum: Spectrum,
    window: Vec<f32>,
    sum: Vec<f32>,
    weight: Vec<f32>,
    dry: Vec<f32>,
    mixed: Vec<f32>,
    given: Vec<f32>,
    made: Vec<f32>,
    level: f32,
}

impl Live {
    pub fn new(bytes: &[u8], layers: usize, rate: u32) -> Result<Self> {
        let spectrum = Spectrum::new(rate);
        let covered = spectrum.bins.min(MODEL_RATE / 50 + 1);
        Ok(Self {
            model: Realtime::load(bytes, layers, covered)?,
            window: vec![0.0; spectrum.size],
            sum: vec![0.0; spectrum.size],
            weight: vec![0.0; spectrum.size],
            dry: vec![0.0; spectrum.bins * 2],
            mixed: vec![0.0; spectrum.bins * 2],
            given: vec![0.0; covered * 2],
            made: vec![0.0; covered * 2],
            level: (covered - 1) as f32 / (spectrum.bins - 1) as f32,
            spectrum,
        })
    }

    pub fn window_size(rate: u32) -> usize {
        Spectrum::new(rate).size
    }

    pub fn hop(&self) -> usize {
        self.spectrum.size / 2
    }

    fn is_silent(&self) -> bool {
        self.window.chunks(self.spectrum.size / 4).all(|part| {
            part.iter().map(|v| v * v).sum::<f32>() < SILENCE * SILENCE * part.len() as f32
        })
    }

    pub fn process(&mut self, input: &[f32], rest: bool, out: &mut Vec<f32>) -> Result<bool> {
        let hop = self.hop();
        self.window.copy_within(hop.., 0);
        self.window[hop..].copy_from_slice(input);
        let idle = rest || self.is_silent();
        if idle {
            self.mixed.fill(0.0);
        } else {
            self.spectrum.analyze_one(&self.window, &mut self.dry)?;
            for (to, from) in self.given.iter_mut().zip(&self.dry) {
                *to = from * self.level;
            }
            self.model
                .step(self.given.as_chunks().0, self.made.as_chunks_mut().0);
            blend(
                self.dry.as_chunks().0,
                self.made.as_chunks().0,
                self.level,
                self.mixed.as_chunks_mut().0,
            );
        }
        self.spectrum
            .synthesize(&self.mixed, &mut self.sum, &mut self.weight)?;
        out.extend(
            self.sum[..hop]
                .iter()
                .zip(&self.weight)
                .map(|(s, w)| if *w > 1e-6 { s / w } else { 0.0 }),
        );
        for buffer in [&mut self.sum, &mut self.weight] {
            buffer.copy_within(hop.., 0);
            buffer[hop..].fill(0.0);
        }
        Ok(idle)
    }
}
