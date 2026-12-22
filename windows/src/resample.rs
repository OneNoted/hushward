use anyhow::{Result, anyhow};
use rubato::{
    Adjustable, Async, FixedAsync, Resampler, SincInterpolationParameters, WindowFunction,
    audioadapter_buffers::direct::InterleavedSlice,
};

const CHUNK: usize = 240;
const MAX_ADJUST: f64 = 0.004;

pub struct Converter {
    inner: Async<f32>,
    pending: Vec<f32>,
    chunk: Vec<f32>,
}

impl Converter {
    pub fn new(from: u32, to: u32) -> Result<Self> {
        let inner = Async::new_sinc(
            f64::from(to) / f64::from(from),
            1.0 + 2.0 * MAX_ADJUST,
            &SincInterpolationParameters::new(64, WindowFunction::BlackmanHarris2),
            CHUNK,
            1,
            FixedAsync::Input,
        )
        .map_err(|e| anyhow!("Set up resampling from {from} to {to} Hz: {e}"))?;
        Ok(Self {
            chunk: vec![0.0; inner.output_frames_max()],
            pending: Vec::new(),
            inner,
        })
    }

    pub fn adjust(&mut self, relative: f64) -> Result<()> {
        let relative = 1.0 + relative.clamp(-MAX_ADJUST, MAX_ADJUST);
        self.inner
            .set_resample_ratio_relative(relative, true)
            .map_err(|e| anyhow!("Adjust resampling: {e}"))
    }

    pub fn convert(&mut self, samples: &[f32], out: &mut Vec<f32>) -> Result<()> {
        self.pending.extend_from_slice(samples);
        let mut used = 0;
        while self.pending.len() - used >= CHUNK {
            let input = InterleavedSlice::new(&self.pending[used..used + CHUNK], 1, CHUNK)?;
            let frames = self.chunk.len();
            let mut output = InterleavedSlice::new_mut(&mut self.chunk, 1, frames)?;
            let (_, made) = self
                .inner
                .process_into_buffer(&input, &mut output, None)
                .map_err(|e| anyhow!("Resample: {e}"))?;
            out.extend_from_slice(&self.chunk[..made]);
            used += CHUNK;
        }
        self.pending.drain(..used);
        Ok(())
    }
}

pub fn recording(samples: &[f32], from: u32, to: u32) -> Result<Vec<f32>> {
    let mut converter = Converter::new(from, to)?;
    let delay = converter.inner.output_delay();
    let length = (samples.len() as u64 * u64::from(to)).div_ceil(u64::from(from)) as usize;
    let mut out = Vec::with_capacity(length + delay + converter.chunk.len());
    converter.convert(samples, &mut out)?;
    while out.len() < delay + length {
        converter.convert(&[0.0; CHUNK], &mut out)?;
    }
    out.drain(..delay);
    out.truncate(length);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recordings_keep_their_length_and_position() {
        for from in [11025, 12000, 88200, 96000, 192000] {
            for seconds in [0.001, 0.37, 1.0] {
                let count = (f64::from(from) * seconds) as usize;
                let mut samples = vec![0.0; count];
                samples[count / 2] = 1.0;
                let out = recording(&samples, from, 48000).unwrap();
                let ratio = 48000.0 / f64::from(from);
                assert!(
                    (out.len() as f64 - count as f64 * ratio).abs() < 1.0,
                    "{from}: {}",
                    out.len()
                );
                let peak = (0..out.len())
                    .max_by(|&a, &b| out[a].total_cmp(&out[b]))
                    .unwrap();
                let expected = (count / 2) as f64 * ratio;
                assert!(
                    (peak as f64 - expected).abs() <= 1.0,
                    "{from}: {peak} != {expected}"
                );
            }
        }
    }

    fn run(from: u32, to: u32, relative: f64) -> Vec<f32> {
        let mut converter = Converter::new(from, to).unwrap();
        converter.adjust(relative).unwrap();
        let tone: Vec<f32> = (0..from)
            .map(|i| (std::f32::consts::TAU * 440.0 * i as f32 / from as f32).sin())
            .collect();
        let mut out = Vec::new();
        for block in tone.chunks(173) {
            converter.convert(block, &mut out).unwrap();
        }
        out
    }

    #[test]
    fn converts_rate_and_keeps_level() {
        for (from, to) in [
            (44100, 48000),
            (48000, 16000),
            (16000, 48000),
            (48000, 48000),
        ] {
            let out = run(from, to, 0.0);
            assert!((out.len() as f64 / f64::from(to) - 1.0).abs() < 0.02);
            let body = &out[out.len() / 4..out.len() * 3 / 4];
            let rms = (body.iter().map(|v| v * v).sum::<f32>() / body.len() as f32).sqrt();
            assert!(
                (rms - std::f32::consts::FRAC_1_SQRT_2).abs() < 0.01,
                "{from}->{to}: {rms}"
            );
        }
    }

    #[test]
    fn adjustment_changes_length() {
        let (slow, fast) = (run(48000, 48000, 0.004), run(48000, 48000, -0.004));
        let ratio = slow.len() as f64 / fast.len() as f64;
        assert!((ratio - 1.008).abs() < 0.001, "{ratio}");
    }
}
