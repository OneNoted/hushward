mod devices;
mod session;
mod wav;

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use hushward::{
    assets, cuda, model, resample, spectrum,
    stream::{self, Timing},
    tune,
};
use std::{io::IsTerminal, path::PathBuf, process::ExitCode, time::Instant};

#[derive(Parser)]
#[command(
    version,
    about = "Removes background noise from your microphone in real time, on an NVIDIA GPU",
    after_help = "Run without a command to clean your microphone into VB-CABLE."
)]
struct Cli {
    #[arg(
        long,
        global = true,
        help = "Model file, instead of the downloaded one"
    )]
    model: Option<PathBuf>,
    #[arg(
        long,
        global = true,
        default_value_t = 0,
        help = "GPU number, if you have several"
    )]
    gpu: usize,
    #[command(flatten)]
    live: LiveArgs,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Args)]
struct LiveArgs {
    #[arg(long, help = "Microphone name, or part of it")]
    input: Option<String>,
    #[arg(long, help = "Output name, or part of it [default: VB-CABLE]")]
    output: Option<String>,
    #[arg(
        long,
        default_value_t = 0.7,
        help = "Largest share of GPU time to use, 0.1 to 0.9"
    )]
    load: f64,
    #[arg(long, requires_all = ["context", "hop"], help = "Processing rate in Hz, instead of tuning")]
    rate: Option<u32>,
    #[arg(long, requires = "rate", help = "Past audio the model sees, in ms")]
    context: Option<usize>,
    #[arg(long, requires = "rate", help = "Audio per step, in ms")]
    hop: Option<usize>,
    #[arg(
        long,
        requires = "rate",
        default_value_t = 20,
        help = "Future audio the model waits for, in ms"
    )]
    lookahead: usize,
    #[arg(long, help = "Stop after this many seconds")]
    seconds: Option<f32>,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "List microphones, outputs and GPUs")]
    Devices,
    #[command(about = "Measure how fast this GPU runs each preset")]
    Check,
    #[command(about = "Clean a WAV file")]
    Clean { input: PathBuf, output: PathBuf },
}

fn open(cli: &Cli) -> Result<model::Model> {
    let gpu = cuda::Gpu::open(cli.gpu)?;
    let bytes = assets::model(&assets::STUDIO, cli.model.clone(), false)?;
    let started = Instant::now();
    let model = model::Model::load(&bytes, gpu)?;
    eprintln!(
        "NVIDIA RE-USE on {} (loaded in {:.1} s)",
        model.gpu_name(),
        started.elapsed().as_secs_f64()
    );
    Ok(model)
}

fn supported(rate: u32) -> Result<u32> {
    ensure!(
        spectrum::RATES.contains(&rate),
        "Rate must be one of {:?}",
        spectrum::RATES
    );
    Ok(rate)
}

fn run(cli: &Cli) -> Result<()> {
    match &cli.command {
        Some(Command::Devices) => {
            devices::print(&cpal::default_host())?;
            println!("GPUs (--gpu):");
            for (index, name) in cuda::devices()?.iter().enumerate() {
                println!("  {index}: {name}");
            }
            Ok(())
        }
        Some(Command::Check) => {
            let mut model = open(cli)?;
            println!("   rate  context   hop     time  GPU share");
            for preset in &tune::PRESETS {
                let t = preset.timing;
                let time = tune::measure(&mut model, preset.rate, t)?;
                println!(
                    "{:>7} {:>5} ms {:>2} ms {:>5.1} ms {:>9.0}%",
                    preset.rate,
                    t.context_ms,
                    t.hop_ms,
                    time.as_secs_f64() * 1000.0,
                    tune::share(time, t) * 100.0
                );
            }
            Ok(())
        }
        Some(Command::Clean { input, output }) => {
            ensure!(!output.exists(), "{} already exists", output.display());
            let (samples, rate) = wav::read(input)?;
            let mut model = open(cli)?;
            let working = if spectrum::RATES.contains(&rate) {
                rate
            } else {
                48000
            };
            let source = if working == rate {
                samples
            } else {
                resample::recording(&samples, rate, working)?
            };
            let timing = Timing {
                context_ms: 4000,
                hop_ms: 1000,
                lookahead_ms: 1000,
                overlap_ms: 20,
                reminder_ms: 0,
            };
            let started = Instant::now();
            let clean = stream::clean(&mut model, working, working, timing, &source)?;
            wav::write(output, &clean, working)?;
            println!(
                "Cleaned {:.1} s of audio in {:.1} s: {}",
                clean.len() as f64 / f64::from(working),
                started.elapsed().as_secs_f64(),
                output.display()
            );
            Ok(())
        }
        None => {
            let args = &cli.live;
            ensure!(
                (0.1..=0.9).contains(&args.load),
                "--load must be between 0.1 and 0.9"
            );
            let seconds = args
                .seconds
                .map(|s| {
                    std::time::Duration::try_from_secs_f32(s)
                        .ok()
                        .filter(|s| !s.is_zero() && Instant::now().checked_add(*s).is_some())
                        .with_context(|| format!("--seconds {s} is not a usable duration"))
                })
                .transpose()?;
            let host = cpal::default_host();
            devices::input(&host, devices::Pick::new(args.input.as_deref()))?;
            devices::output(&host, devices::Pick::new(args.output.as_deref()))?;
            let mut model = open(cli)?;
            let (rate, timing) = match args.rate {
                Some(rate) => (
                    supported(rate)?,
                    Timing {
                        context_ms: args.context.context("--context is required")?,
                        hop_ms: args.hop.context("--hop is required")?,
                        lookahead_ms: args.lookahead,
                        overlap_ms: 5,
                        reminder_ms: 160,
                    }
                    .validate()?,
                ),
                None => tune::pick(&mut model, args.load)?,
            };
            tune::measure(&mut model, rate, timing)?;
            eprintln!(
                "{} Hz, {} ms of context, {} ms steps",
                rate, timing.context_ms, timing.hop_ms
            );
            raise_priority();
            session::run(
                &mut model,
                &session::Options {
                    input: args.input.clone(),
                    output: args.output.clone(),
                    rate,
                    timing,
                    seconds,
                },
            )
        }
    }
}

#[cfg(windows)]
fn raise_priority() {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
    }
    const HIGH_PRIORITY_CLASS: u32 = 0x80;
    unsafe { SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) };
}

#[cfg(not(windows))]
fn raise_priority() {}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let Err(error) = run(&cli) else {
        return ExitCode::SUCCESS;
    };
    eprintln!("\nhushward: {error:#}");
    if cfg!(windows) && std::env::args_os().len() == 1 && std::io::stdin().is_terminal() {
        eprintln!("Press Enter to close.");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    ExitCode::FAILURE
}
