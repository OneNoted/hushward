use crate::{model::Model, spectrum::Spectrum};
use anyhow::{Result, ensure};
use std::collections::VecDeque;

const FRAME_MS: usize = 5;
const TOKEN_FRAMES: usize = 4;
const BAND_BINS: usize = 20;
const SETTLE_MS: usize = 100;
const FORGET_MS: f32 = 5000.0;
pub(crate) const SILENCE: f32 = 0.0005;
const VOICE_BINS: std::ops::Range<usize> = 4..40;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Timing {
    pub context_ms: usize,
    pub hop_ms: usize,
    pub lookahead_ms: usize,
    pub overlap_ms: usize,
    pub reminder_ms: usize,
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
            matches!(self.overlap_ms, 5 | 10 | 15 | 20),
            "Overlap must be 5, 10, 15 or 20 ms"
        );
        ensure!(
            self.reminder_ms.is_multiple_of(token),
            "Reminder must be a multiple of {token} ms"
        );
        ensure!(
            self.context_ms >= self.reminder_ms + self.hop_ms + self.lookahead_ms + 40,
            "Context must cover the hop, the lookahead and 40 ms more"
        );
        Ok(self)
    }

    pub fn delay_ms(self) -> usize {
        self.hop_ms + self.lookahead_ms + self.overlap_ms - FRAME_MS
    }
}

fn energy(bins: &[[f32; 2]]) -> f32 {
    bins.iter().map(|[re, im]| re * re + im * im).sum()
}

fn scale(bins: &mut [[f32; 2]], by: f32) {
    for value in bins.iter_mut().flatten() {
        *value *= by;
    }
}

pub(crate) fn blend(dry: &[[f32; 2]], wet: &[[f32; 2]], level: f32, out: &mut [[f32; 2]]) {
    let covered = wet.len();
    out[..covered].copy_from_slice(wet);
    scale(&mut out[..covered], 1.0 / level);
    for (part, source) in out[..covered]
        .chunks_mut(BAND_BINS)
        .zip(dry.chunks(BAND_BINS))
    {
        let (made, given) = (energy(part), energy(&source[..part.len()]));
        if made > given {
            scale(part, (given / made).sqrt());
        }
    }
    if covered < out.len() {
        let guide = covered * 6 / 10..covered * 95 / 100;
        let given = energy(&dry[guide.clone()]);
        let gain = if given > 0.0 {
            (energy(&out[guide]) / given).sqrt().min(1.0)
        } else {
            0.0
        };
        out[covered..].copy_from_slice(&dry[covered..]);
        scale(&mut out[covered..], gain);
    }
}

pub struct Stream {
    spectrum: Spectrum,
    history: Vec<f32>,
    reminder: usize,
    loudest: f32,
    fade: f32,
    covered: usize,
    level: f32,
    dry: Vec<f32>,
    mixed: Vec<f32>,
    window: Vec<f32>,
    pending: VecDeque<f32>,
    sum: Vec<f32>,
    weight: Vec<f32>,
    hop_frames: usize,
    lookahead_frames: usize,
    overlap_frames: usize,
}

impl Stream {
    pub fn new(rate: u32, model_rate: u32, timing: Timing) -> Result<Self> {
        let timing = timing.validate()?;
        let mut spectrum = Spectrum::new(rate);
        let overlap_frames = timing.overlap_ms / FRAME_MS;
        spectrum.set_overlap(overlap_frames);
        let hop_frames = timing.hop_ms / FRAME_MS;
        let length = spectrum.size - spectrum.lead() + hop_frames * spectrum.hop;
        let samples = timing.context_ms / FRAME_MS * spectrum.hop;
        let covered = spectrum.bins.min(model_rate as usize / 50 + 1);
        Ok(Self {
            covered,
            level: (covered - 1) as f32 / (spectrum.bins - 1) as f32,
            dry: vec![0.0; spectrum.frames(samples) * spectrum.bins * 2],
            mixed: vec![0.0; spectrum.bins * 2],
            history: vec![0.0; (timing.reminder_ms + SETTLE_MS) / FRAME_MS * spectrum.hop],
            reminder: timing.reminder_ms / FRAME_MS * spectrum.hop,
            loudest: 0.0,
            fade: 0.5f32.powf(timing.hop_ms as f32 / FORGET_MS),
            window: vec![0.0; samples],
            pending: VecDeque::new(),
            sum: vec![0.0; length],
            weight: vec![0.0; length],
            hop_frames,
            lookahead_frames: timing.lookahead_ms / FRAME_MS,
            overlap_frames,
            spectrum,
        })
    }

    pub fn hop(&self) -> usize {
        self.hop_frames * self.spectrum.hop
    }

    pub fn delay(&self) -> usize {
        (self.lookahead_frames + self.overlap_frames - 1) * self.spectrum.hop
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
        self.window
            .copy_within(self.reminder + hop.., self.reminder);
        for (slot, value) in self.window[kept..]
            .iter_mut()
            .zip(self.pending.drain(..hop))
        {
            *slot = value;
        }
        if self.reminder > 0 {
            self.history.extend_from_slice(&self.window[kept..]);
            self.history.drain(..hop);
        }
    }

    fn remember(&mut self, voice: f32) {
        self.loudest *= self.fade;
        if voice > self.loudest * 0.5 && voice > 0.0 {
            self.loudest = self.loudest.max(voice);
            self.window[..self.reminder].copy_from_slice(&self.history[..self.reminder]);
        }
    }

    fn is_silent(&self) -> bool {
        let step = self.spectrum.hop;
        let needed = self.hop() + self.lookahead_frames * step + self.spectrum.size / 2;
        let from = self.window.len().saturating_sub(needed);
        self.window[from..].chunks(2 * step).all(|part| {
            part.iter().map(|v| v * v).sum::<f32>() < SILENCE * SILENCE * part.len() as f32
        })
    }

    fn emit(&mut self, out: &mut Vec<f32>) {
        let hop = self.hop();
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
    }

    pub fn rest(&mut self, out: &mut Vec<f32>) -> Result<()> {
        self.advance(self.hop());
        self.pause(out)
    }

    fn pause(&mut self, out: &mut Vec<f32>) -> Result<()> {
        let (step, size) = (self.spectrum.hop, self.spectrum.size - self.spectrum.lead());
        self.mixed.fill(0.0);
        for t in 0..self.hop_frames {
            let range = t * step..t * step + size;
            self.spectrum.synthesize(
                &self.mixed,
                &mut self.sum[range.clone()],
                &mut self.weight[range],
            )?;
        }
        self.emit(out);
        Ok(())
    }

    pub fn process(&mut self, model: &mut Model, out: &mut Vec<f32>) -> Result<()> {
        let (hop, step) = (self.hop(), self.spectrum.hop);
        let size = self.spectrum.size - self.spectrum.lead();
        self.advance(hop);
        if self.is_silent() {
            return self.pause(out);
        }
        let frames = self.spectrum.frames(self.window.len());
        let (bins, covered, level) = (self.spectrum.bins, self.covered, self.level);
        self.spectrum.analyze(&self.window, &mut self.dry)?;
        for (part, frame) in model
            .input(frames, covered)?
            .chunks_exact_mut(covered * 2)
            .zip(self.dry.chunks_exact(bins * 2))
        {
            for (to, from) in part.iter_mut().zip(frame) {
                *to = from * level;
            }
        }
        let first = frames - self.lookahead_frames - self.hop_frames;
        let output = model.run(first, self.hop_frames)?;
        ensure!(
            output.iter().all(|v| v.is_finite()),
            "The model returned invalid audio"
        );
        let mut voice = 0.0;
        for (t, wet) in output.chunks_exact(covered * 2).enumerate() {
            voice += energy(&wet.as_chunks().0[VOICE_BINS]);
            let cleared = wet.chunks_exact(2).filter(|v| **v == [0.0, 0.0]).count() * 2 > covered;
            let dry = &self.dry[(first + t) * bins * 2..][..bins * 2];
            let mixed = self.mixed.as_chunks_mut::<2>().0;
            if cleared {
                mixed.fill([0.0; 2]);
            } else {
                blend(dry.as_chunks().0, wet.as_chunks().0, level, mixed);
            }
            let range = t * step..t * step + size;
            self.spectrum.synthesize(
                &self.mixed,
                &mut self.sum[range.clone()],
                &mut self.weight[range],
            )?;
        }
        if self.reminder > 0 {
            self.remember(voice);
        }
        self.emit(out);
        Ok(())
    }
}

pub fn clean(
    model: &mut Model,
    rate: u32,
    model_rate: u32,
    timing: Timing,
    samples: &[f32],
) -> Result<Vec<f32>> {
    let mut stream = Stream::new(rate, model_rate, timing)?;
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
        let (step, size) = (spectrum.hop, spectrum.size - spectrum.lead());
        let start = spectrum.size / 2 - spectrum.lead();
        spectrum.analyze(samples, model.input(frames, bins)?)?;
        let output = model.run(0, frames)?;
        let length = (frames - 1) * step + size;
        let (mut sum, mut weight) = (vec![0.0; length], vec![0.0; length]);
        for (t, frame) in output.chunks_exact(bins * 2).enumerate() {
            let range = t * step..t * step + size;
            spectrum.synthesize(frame, &mut sum[range.clone()], &mut weight[range])?;
        }
        let span = (frames - 1) * step;
        let mut out: Vec<f32> = sum[start..start + span]
            .iter()
            .zip(&weight[start..])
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
        let bytes = crate::assets::model(
            &crate::assets::STUDIO,
            std::env::var_os("HUSHWARD_MODEL").map(Into::into),
            true,
        )
        .unwrap();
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
            overlap_ms: 20,
            reminder_ms: 0,
        };
        let mut model = model();
        let first = clean(&mut model, 16000, 16000, timing, &input).unwrap();
        assert_eq!(
            first,
            clean(&mut model, 16000, 16000, timing, &input).unwrap()
        );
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
                overlap_ms: 20,
                reminder_ms: 0,
            };
            let reference = whole(&mut model, rate, &input).unwrap();
            let output = clean(&mut model, rate, rate, timing, &input).unwrap();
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
    fn silence_is_noticed_until_a_word_enters_the_lookahead() {
        let timing = Timing {
            context_ms: 500,
            hop_ms: 40,
            lookahead_ms: 20,
            overlap_ms: 5,
            reminder_ms: 160,
        };
        let mut stream = Stream::new(48000, 24000, timing).unwrap();
        stream.push(&[0.0001; 1920]);
        let mut out = Vec::new();
        stream.rest(&mut out).unwrap();
        assert!(stream.is_silent());
        assert_eq!(out, vec![0.0; 1920]);
        stream.window.last_chunk_mut::<240>().unwrap().fill(0.01);
        assert!(!stream.is_silent());
    }

    #[test]
    fn output_is_never_louder_than_the_input() {
        let dry: Vec<[f32; 2]> = (0..101).map(|i| [0.01 * (i % 7) as f32, 0.02]).collect();
        let loud = vec![[3.0, -4.0]; 81];
        let mut out = vec![[9.0; 2]; 101];
        blend(&dry, &loud, 0.8, &mut out);
        for (made, given) in out.chunks(BAND_BINS).zip(dry.chunks(BAND_BINS)) {
            assert!(energy(made) <= energy(given) * 1.0001);
        }
    }

    #[test]
    fn treble_follows_the_model() {
        let dry = vec![[1.0, 0.0]; 101];
        let half = vec![[0.4, 0.0]; 81];
        let mut out = vec![[0.0; 2]; 101];
        blend(&dry, &half, 0.8, &mut out);
        assert!((out[100][0] - 0.5).abs() < 1e-5 && (out[10][0] - 0.5).abs() < 1e-5);
        blend(&dry, &vec![[0.0; 2]; 81], 0.8, &mut out);
        assert_eq!(out[100], [0.0; 2]);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU and the model"]
    fn a_speech_reminder_silences_clicks_between_words() {
        let (speech, _) = fixture();
        let mut input = speech.repeat(3);
        let start = input.len();
        input.extend((0..32000).map(|i| {
            let since = i % 2000;
            let noise = ((i * 7919 % 1009) as f32 / 504.5 - 1.0) * 0.3;
            noise * (-(since as f32) / 60.0).exp()
        }));
        let mut model = model();
        let mut leftover = |reminder_ms| -> f32 {
            let timing = Timing {
                context_ms: 500,
                hop_ms: 40,
                lookahead_ms: 20,
                overlap_ms: 5,
                reminder_ms,
            };
            let out = clean(&mut model, 16000, 16000, timing, &input).unwrap();
            out[start + 12000..].iter().map(|v| v * v).sum()
        };
        let (without, with) = (leftover(0), leftover(160));
        assert!(with < without * 0.1, "{without} -> {with}");
    }

    #[test]
    fn rejects_bad_timing() {
        let timing = |context_ms, hop_ms, lookahead_ms| Timing {
            context_ms,
            hop_ms,
            lookahead_ms,
            overlap_ms: 20,
            reminder_ms: 0,
        };
        assert!(timing(500, 40, 20).validate().is_ok());
        assert!(timing(500, 30, 20).validate().is_err());
        assert!(timing(80, 40, 20).validate().is_err());
        assert!(timing(500, 40, 3).validate().is_err());
        assert!(timing(500, 0, 20).validate().is_err());
    }
}
