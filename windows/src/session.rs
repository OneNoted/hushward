use crate::devices::{self, Pick};
use anyhow::{Context, Result, anyhow, bail};
use cpal::{
    Device, ErrorKind, FromSample, I24, Sample, SampleFormat, SizedSample, StreamConfig,
    traits::{DeviceTrait, StreamTrait},
};
use hushward::{
    model::Model,
    pacer::Pacer,
    resample::Converter,
    stream::{Stream, Timing},
    tune::HOST_RATE,
};
use ringbuf::{
    HeapCons, HeapProd, HeapRb,
    traits::{Consumer, Observer, Producer, Split},
};
use std::{
    io::{IsTerminal, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed},
    },
    thread::{self, Thread},
    time::{Duration, Instant},
};

pub struct Options {
    pub input: Option<String>,
    pub output: Option<String>,
    pub rate: u32,
    pub timing: Timing,
    pub seconds: Option<Duration>,
}

#[derive(Default)]
struct Health {
    lost: AtomicBool,
    starved: AtomicUsize,
    overrun: AtomicUsize,
}

fn on_error(health: Arc<Health>, worker: Thread) -> impl FnMut(cpal::Error) + Send + 'static {
    move |error| {
        if !matches!(
            error.kind(),
            ErrorKind::Xrun | ErrorKind::RealtimeDenied | ErrorKind::DeviceChanged
        ) {
            health.lost.store(true, Relaxed);
            worker.unpark();
        }
    }
}

fn capture<T: SizedSample>(
    device: &Device,
    config: StreamConfig,
    mut ring: HeapProd<f32>,
    health: Arc<Health>,
) -> Result<cpal::Stream>
where
    f32: FromSample<T>,
{
    let channels = config.channels as usize;
    let (worker, status) = (thread::current(), health.clone());
    let stream = device.build_input_stream(
        config,
        move |data: &[T], _: &_| {
            let frames = data.len() / channels;
            let written = ring.push_iter(data.chunks_exact(channels).map(|frame| {
                frame.iter().map(|&s| f32::from_sample(s)).sum::<f32>() / channels as f32
            }));
            if written < frames {
                status.overrun.fetch_add(1, Relaxed);
            }
            worker.unpark();
        },
        on_error(health, thread::current()),
        Some(Duration::from_secs(5)),
    )?;
    Ok(stream)
}

fn playback<T: SizedSample + FromSample<f32>>(
    device: &Device,
    config: StreamConfig,
    mut ring: HeapCons<f32>,
    health: Arc<Health>,
) -> Result<cpal::Stream> {
    let channels = config.channels as usize;
    let status = health.clone();
    let mut primed = false;
    let stream = device.build_output_stream(
        config,
        move |data: &mut [T], _: &_| {
            for frame in data.chunks_exact_mut(channels) {
                let sample = ring.try_pop();
                if sample.is_none() && primed {
                    status.starved.fetch_add(1, Relaxed);
                }
                primed = sample.is_some();
                frame.fill(T::from_sample(sample.unwrap_or(0.0)));
            }
        },
        on_error(health, thread::current()),
        Some(Duration::from_secs(5)),
    )?;
    Ok(stream)
}

macro_rules! by_format {
    ($format:expr, $build:ident($($arg:expr),*)) => {
        match $format {
            SampleFormat::F32 => $build::<f32>($($arg),*),
            SampleFormat::I16 => $build::<i16>($($arg),*),
            SampleFormat::I24 => $build::<I24>($($arg),*),
            SampleFormat::I32 => $build::<i32>($($arg),*),
            other => bail!("Unsupported audio format {other}"),
        }
    };
}

struct Session {
    _streams: [cpal::Stream; 2],
    microphone: HeapCons<f32>,
    speaker: HeapProd<f32>,
    from_mic: Converter,
    to_speaker: Converter,
    speaker_rate: usize,
    health: Arc<Health>,
    route: Route,
}

#[derive(Clone)]
struct Route {
    input: String,
    output: String,
}

impl Session {
    fn open(options: &Options, route: Option<&Route>) -> Result<Self> {
        let host = cpal::default_host();
        let (from, to) = match route {
            Some(route) => (Pick::Exactly(&route.input), Pick::Exactly(&route.output)),
            None => (
                Pick::new(options.input.as_deref()),
                Pick::new(options.output.as_deref()),
            ),
        };
        let (input_name, input) = devices::input(&host, from)?;
        let (output_name, output) = devices::output(&host, to)?;
        let input_config = input
            .default_input_config()
            .with_context(|| format!("Read the format of {input_name}"))?;
        let output_config = output
            .default_output_config()
            .with_context(|| format!("Read the format of {output_name}"))?;
        let (input_rate, output_rate) = (input_config.sample_rate(), output_config.sample_rate());
        let (mic_in, microphone) = HeapRb::new(input_rate as usize * 2).split();
        let (speaker, speaker_out) =
            HeapRb::new(output_rate as usize * (2000 + options.timing.hop_ms) / 1000).split();
        let health = Arc::new(Health::default());
        let playing = by_format!(
            output_config.sample_format(),
            playback(&output, output_config.config(), speaker_out, health.clone())
        )
        .with_context(|| format!("Open {output_name}"))?;
        let recording = by_format!(
            input_config.sample_format(),
            capture(&input, input_config.config(), mic_in, health.clone())
        )
        .with_context(|| {
            format!("Open {input_name}. Check that Windows lets desktop apps use the microphone")
        })?;
        playing.play()?;
        recording.play()?;
        eprintln!("{input_name} ({input_rate} Hz) -> {output_name} ({output_rate} Hz)");
        Ok(Self {
            _streams: [recording, playing],
            microphone,
            speaker,
            from_mic: Converter::new(input_rate, HOST_RATE)?,
            to_speaker: Converter::new(HOST_RATE, output_rate)?,
            speaker_rate: output_rate as usize,
            health,
            route: Route {
                input: input_name,
                output: output_name,
            },
        })
    }

    fn run(
        mut self,
        model: &mut Model,
        options: &Options,
        stop: &AtomicBool,
        end: Option<Instant>,
    ) -> Result<()> {
        let mut stream = Stream::new(HOST_RATE, options.rate, options.timing)?;
        let (mut raw, mut clean, mut resampled, mut ready) =
            (vec![0.0; 4096], Vec::new(), Vec::new(), Vec::new());
        let mut pacer = Pacer::new(self.speaker_rate);
        let (mut skipped, mut slowest) = (0usize, Duration::ZERO);
        let mut reported = Instant::now();
        let terminal = std::io::stderr().is_terminal();
        while !stop.load(Relaxed) && end.is_none_or(|end| Instant::now() < end) {
            if self.health.lost.load(Relaxed) {
                bail!("An audio device was disconnected or changed");
            }
            if self.microphone.is_empty() {
                thread::park_timeout(Duration::from_millis(100));
            }
            loop {
                let count = self.microphone.pop_slice(&mut raw);
                if count == 0 {
                    break;
                }
                resampled.clear();
                self.from_mic.convert(&raw[..count], &mut resampled)?;
                stream.push(&resampled);
            }
            if stream.backlog() >= 3 {
                skipped += stream.skip();
            }
            while stream.ready() {
                let started = Instant::now();
                clean.clear();
                stream.process(model, &mut clean)?;
                slowest = slowest.max(started.elapsed());

                let pace = pacer.next(self.speaker.occupied_len());
                ready.clear();
                ready.resize(pace.silence, 0.0);
                self.to_speaker.adjust(pace.adjust)?;
                self.to_speaker.convert(&clean, &mut ready)?;
                if pace.spill || self.speaker.push_slice(&ready) < ready.len() {
                    skipped += 1;
                }
            }
            let interval = if terminal { 1 } else { 30 };
            if reported.elapsed() >= Duration::from_secs(interval) {
                let line = self.report(options, slowest, pacer.margin_ms(), skipped);
                if terminal {
                    eprint!("\r{line}   ");
                    let _ = std::io::stderr().flush();
                } else {
                    eprintln!("{line}");
                }
                (slowest, reported) = (Duration::ZERO, Instant::now());
            }
        }
        eprintln!(
            "\r{}   ",
            self.report(options, slowest, pacer.margin_ms(), skipped)
        );
        Ok(())
    }

    fn report(
        &self,
        options: &Options,
        slowest: Duration,
        margin_ms: usize,
        skipped: usize,
    ) -> String {
        let time = slowest.as_secs_f64() * 1000.0;
        format!(
            "Live | GPU {time:.0} of {} ms | delay about {:.0} ms | gaps {}",
            options.timing.hop_ms,
            (options.timing.delay_ms() + margin_ms) as f64 + time,
            skipped + self.health.starved.load(Relaxed) + self.health.overrun.load(Relaxed),
        )
    }
}

fn survive<T>(open: impl FnOnce() -> Result<T>) -> Result<T> {
    catch_unwind(AssertUnwindSafe(open))
        .unwrap_or_else(|_| bail!("An audio device went away while it was being opened"))
}

pub fn run(model: &mut Model, options: &Options) -> Result<()> {
    let stop = Arc::new(AtomicBool::new(false));
    let (flag, worker) = (stop.clone(), thread::current());
    ctrlc::set_handler(move || {
        flag.store(true, Relaxed);
        worker.unpark();
    })
    .map_err(|e| anyhow!("Handle Ctrl-C: {e}"))?;
    let end = options.seconds.map(|s| Instant::now() + s);
    let first = Session::open(options, None)?;
    let route = first.route.clone();
    let mut session = Some(first);
    eprintln!("Pick the cable's output as the microphone in your app. Ctrl-C stops.");
    let left = || end.map(|end| end.saturating_duration_since(Instant::now()));
    while !stop.load(Relaxed) && left() != Some(Duration::ZERO) {
        let result = match session.take() {
            Some(session) => session.run(model, options, &stop, end),
            None => match survive(|| Session::open(options, Some(&route))) {
                Ok(opened) => {
                    session = Some(opened);
                    continue;
                }
                Err(error) => Err(error),
            },
        };
        match result {
            Ok(()) => break,
            Err(error) => {
                eprintln!("\n{error:#}. Trying again...");
                let pause = Duration::from_secs(2);
                thread::park_timeout(left().map_or(pause, |left| left.min(pause)));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_in_the_audio_library_becomes_an_error() {
        assert!(survive(|| -> Result<()> { panic!("could not open property store") }).is_err());
        assert_eq!(survive(|| Ok(7)).unwrap(), 7);
    }
}
