use anyhow::{Context, Result, ensure};
use hound::{SampleFormat, WavReader, WavSpec, WavWriter};
use std::{
    io::BufWriter,
    path::{Path, absolute},
};
use tempfile::NamedTempFile;

pub fn read(path: &Path) -> Result<(Vec<f32>, u32)> {
    let mut reader =
        WavReader::open(path).with_context(|| format!("Open WAV file {}", path.display()))?;
    let spec = reader.spec();
    ensure!(
        (1..=32).contains(&spec.bits_per_sample),
        "{} uses {}-bit samples, which are not supported",
        path.display(),
        spec.bits_per_sample
    );
    let samples: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader.samples::<f32>().collect::<Result<_, _>>()?,
        SampleFormat::Int => {
            let scale = 1.0 / (1u32 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect::<Result<_, _>>()?
        }
    };
    let channels = spec.channels as usize;
    let mono: Vec<f32> = samples
        .chunks_exact(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect();
    ensure!(
        !mono.is_empty() && mono.iter().all(|v| v.is_finite()),
        "{} has no usable audio",
        path.display()
    );
    Ok((mono, spec.sample_rate))
}

pub fn write(path: &Path, samples: &[f32], rate: u32) -> Result<()> {
    let spec = WavSpec {
        channels: 1,
        sample_rate: rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let folder = absolute(path)?;
    let folder = folder.parent().context("Output path has no folder")?;
    let mut file = NamedTempFile::new_in(folder)
        .with_context(|| format!("Create a file in {}", folder.display()))?;
    let mut writer = WavWriter::new(BufWriter::new(file.as_file_mut()), spec)?;
    for &sample in samples {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;
    file.persist_noclobber(path)
        .with_context(|| format!("Save {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saves_whole_files_and_never_replaces_one() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("out.wav");
        write(&path, &[0.25, -0.5], 48000).unwrap();
        assert_eq!(read(&path).unwrap(), (vec![0.25, -0.5], 48000));
        assert!(write(&path, &[1.0], 48000).is_err());
        assert_eq!(read(&path).unwrap().0.len(), 2);
        assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 1);
    }

    #[test]
    fn rejects_unsupported_bit_depths() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("wide.wav");
        let mut bytes = Vec::new();
        bytes.extend(b"RIFF\x34\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0");
        bytes.extend(48000u32.to_le_bytes());
        bytes.extend(384000u32.to_le_bytes());
        bytes.extend(b"\x08\0\x40\0data\x10\0\0\0");
        bytes.extend([0; 16]);
        std::fs::write(&path, bytes).unwrap();
        assert!(read(&path).is_err());
    }
}
