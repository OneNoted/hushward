use crate::{model::Model, spectrum::Spectrum};
use anyhow::{Result, ensure};
use std::collections::VecDeque;

const FRAME_MS: usize = 5;
const TOKEN_FRAMES: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timing {
    pub context_ms: usize,
    pub hop_ms: usize,
    pub lookahead_ms: usize,
}

impl Timing {
    pub fn validate(self) -> Result<Self> {
        let token = FRAME_MS * TOKEN_FRAMES;
        ensure!(
            self.hop_ms > 0 && self.hop_ms.is_multiple_of(token),
            "Hop must be a multiple of {token} ms"
        );
        ensure!(
            self.context_ms.is_multiple_of(token) && self.context_ms <= 4000,
            "Context must be a multiple of {token} ms, up to 4000 ms"
        );
        ensure!(
            self.lookahead_ms.is_multiple_of(FRAME_MS),
            "Lookahead must be a multiple of {FRAME_MS} ms"
        );
        ensure!(
            self.context_ms >= self.hop_ms + self.lookahead_ms + 40,
            "Context must cover the hop, the lookahead and 40 ms more"
        );
        Ok(self)
    }

    pub fn delay_ms(self) -> usize {
        self.hop_ms + self.lookahead_ms + 3 * FRAME_MS
    }
}

pub struct Stream {
    spectrum: Spectrum,
    window: Vec<f32>,
    pending: VecDeque<f32>,
    sum: Vec<f32>,
    weight: Vec<f32>,
    hop_frames: usize,
    lookahead_frames: usize,
}

impl Stream {
    pub fn new(rate: u32, timing: Timing) -> Result<Self> {
        let timing = timing.validate()?;
        let spectrum = Spectrum::new(rate);
        let hop_frames = timing.hop_ms / FRAME_MS;
        let length = spectrum.size + hop_frames * spectrum.hop;
        Ok(Self {
            window: vec![0.0; timing.context_ms / FRAME_MS * spectrum.hop],
            pending: VecDeque::new(),
            sum: vec![0.0; length],
            weight: vec![0.0; length],
            hop_frames,
            lookahead_frames: timing.lookahead_ms / FRAME_MS,
            spectrum,
        })
    }

    pub fn hop(&self) -> usize {
        self.hop_frames * self.spectrum.hop
    }

    pub fn delay(&self) -> usize {
        self.lookahead_frames * self.spectrum.hop + self.spectrum.size / 2 - self.spectrum.hop
    }

    pub fn push(&mut self, samples: &[f32]) {
        self.pending.extend(samples);
    }

    pub fn ready(&self) -> bool {
        self.pending.len() >= self.hop()
    }

    pub fn backlog(&self) -> usize {
        self.pending.len() / self.hop()
    }

    pub fn skip(&mut self) -> usize {
        let (hop, count) = (self.hop(), self.backlog().saturating_sub(1));
        for _ in 0..count {
            self.advance(hop);
        }
        count
    }

    fn advance(&mut self, hop: usize) {
        let kept = self.window.len() - hop;
        self.window.copy_within(hop.., 0);
        for (slot, value) in self.window[kept..]
            .iter_mut()
            .zip(self.pending.drain(..hop))
        {
            *slot = value;
        }
    }

    pub fn process(&mut self, model: &mut Model, out: &mut Vec<f32>) -> Result<()> {
        let (hop, step, size) = (self.hop(), self.spectrum.hop, self.spectrum.size);
        self.advance(hop);
        let frames = self.spectrum.frames(self.window.len());
        let bins = self.spectrum.bins;
        self.spectrum
            .analyze(&self.window, model.input(frames, bins)?)?;
        let first = frames - self.lookahead_frames - self.hop_frames;
        let output = model.run(first, self.hop_frames)?;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "The model returned invalid audio"
        );
        for (t, frame) in output.chunks_exact(bins * 2).enumerate() {
            let range = t * step..t * step + size;
            self.spectrum.synthesize(
                frame,
                &mut self.sum[range.clone()],
                &mut self.weight[range],
            )?;
        }
        out.extend(
            self.sum[..hop]
                .iter()
                .zip(&self.weight)
                .map(|(s, w)| if *w > 1e-6 { s / w } else { 0.0 }),
        );
        for buffer in [&mut self.sum, &mut self.weight] {
            buffer.copy_within(hop.., 0);
            let kept = buffer.len() - hop;
            buffer[kept..].fill(0.0);
        }
        Ok(())
    }
}

pub fn clean(model: &mut Model, rate: u32, timing: Timing, samples: &[f32]) -> Result<Vec<f32>> {
    let mut stream = Stream::new(rate, timing)?;
    let (delay, hop) = (stream.delay(), stream.hop());
    stream.push(samples);
    stream.push(&vec![0.0; delay + hop]);
    let mut out = Vec::with_capacity(samples.len() + delay + hop);
    while stream.ready() {
        stream.process(model, &mut out)?;
    }
    out.drain(..delay);
    out.truncate(samples.len());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::Gpu;

    fn whole(model: &mut Model, rate: u32, samples: &[f32]) -> Result<Vec<f32>> {
        let mut spectrum = Spectrum::new(rate);
        let (frames, bins) = (spectrum.frames(samples.len()), spectrum.bins);
        let (step, size) = (spectrum.hop, spectrum.size);
        spectrum.analyze(samples, model.input(frames, bins)?)?;
        let output = model.run(0, frames)?;
        let length = (frames - 1) * step + size;
        let (mut sum, mut weight) = (vec![0.0; length], vec![0.0; length]);
        for (t, frame) in output.chunks_exact(bins * 2).enumerate() {
            let range = t * step..t * step + size;
            spectrum.synthesize(frame, &mut sum[range.clone()], &mut weight[range])?;
        }
        let mut out: Vec<f32> = sum[size / 2..length - size / 2]
            .iter()
            .zip(&weight[size / 2..])
            .map(|(s, w)| if *w > 1e-11 { s / w } else { *s })
            .collect();
        out.resize(samples.len(), 0.0);
        Ok(out)
    }

    fn snr(reference: &[f32], other: &[f32]) -> f64 {
        let power: f64 = reference.iter().map(|&v| f64::from(v).powi(2)).sum();
        let error: f64 = reference
            .iter()
            .zip(other)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        10.0 * (power / error.max(1e-30)).log10()
    }

    fn fixture() -> (Vec<f32>, Vec<f32>) {
        let values: Vec<f32> = include_bytes!("../tests/nvidia-16k.f32")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect();
        let (input, output) = values.split_at(values.len() / 2);
        (input.to_vec(), output.to_vec())
    }

    fn model() -> Model {
        let bytes =
            crate::assets::model(std::env::var_os("HUSHWARD_MODEL").map(Into::into)).unwrap();
        Model::load(&bytes, Gpu::open(0).unwrap()).unwrap()
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and the model"]
    fn matches_nvidia_reference() {
        let (input, expected) = fixture();
        let output = whole(&mut model(), 16000, &input).unwrap();
        let snr = snr(&expected, &output);
        assert!(snr > 40.0, "only {snr:.1} dB agreement");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and the model"]
    fn stream_is_aligned_and_deterministic() {
        let (input, _) = fixture();
        let input = input.repeat(3);
        let timing = Timing {
            context_ms: 500,
            hop_ms: 40,
            lookahead_ms: 80,
        };
        let mut model = model();
        let first = clean(&mut model, 16000, timing, &input).unwrap();
        assert_eq!(first, clean(&mut model, 16000, timing, &input).unwrap());
        assert_eq!(first.len(), input.len());
        let reference = whole(&mut model, 16000, &input).unwrap();
        let body = 8000..16000;
        let snr = snr(&reference[body.clone()], &first[body]);
        assert!(snr > 8.0, "stream differs from the full pass: {snr:.1} dB");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and the model"]
    fn stream_lines_up_at_every_rate() {
        let (input, _) = fixture();
        let mut model = model();
        for rate in [22050, 44100, 48000] {
            let input = crate::resample::recording(&input.repeat(2), 16000, rate).unwrap();
            let timing = Timing {
                context_ms: 500,
                hop_ms: 40,
                lookahead_ms: 80,
            };
            let reference = whole(&mut model, rate, &input).unwrap();
            let output = clean(&mut model, rate, timing, &input).unwrap();
            let middle = input.len() / 2..input.len() * 3 / 4;
            let score = |lag: isize| -> f64 {
                middle
                    .clone()
                    .map(|i| {
                        let shifted = output[(i as isize + lag) as usize];
                        f64::from(reference[i]) * f64::from(shifted)
                    })
                    .sum()
            };
            let best = (-6..=6).max_by(|&a, &b| score(a).total_cmp(&score(b)));
            assert_eq!(best, Some(0), "{rate} Hz");
        }
    }

    #[test]
    fn rejects_bad_timing() {
        let timing = |context_ms, hop_ms, lookahead_ms| Timing {
            context_ms,
            hop_ms,
            lookahead_ms,
        };
        assert!(timing(500, 40, 20).validate().is_ok());
        assert!(timing(500, 30, 20).validate().is_err());
        assert!(timing(80, 40, 20).validate().is_err());
        assert!(timing(500, 40, 3).validate().is_err());
        assert!(timing(500, 0, 20).validate().is_err());
    }
}
