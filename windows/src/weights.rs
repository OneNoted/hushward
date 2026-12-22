use anyhow::{Context, Result, ensure};
use std::{collections::HashMap, path::Path};

pub struct Weights {
    tensors: HashMap<String, Vec<f32>>,
}

impl Weights {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes =
            std::fs::read(path).with_context(|| format!("Read model {}", path.display()))?;
        ensure!(bytes.len() > 8, "Model file is empty");
        let header = u64::from_le_bytes(bytes[..8].try_into()?) as usize;
        let data = bytes.get(8 + header..).context("Model file is truncated")?;
        let text = std::str::from_utf8(&bytes[8..8 + header])?;
        let mut tensors = HashMap::new();
        let mut rest = text;
        while let Some(at) = rest.find("\"data_offsets\":[") {
            let entry = &rest[..at];
            let open = entry.rfind(":{").context("Malformed model header")?;
            let name = entry[..open]
                .trim_end_matches('"')
                .rsplit('"')
                .next()
                .context("Malformed model header")?;
            let tail = &rest[at + 16..];
            let end = tail.find(']').context("Malformed model header")?;
            let (from, to) = tail[..end]
                .split_once(',')
                .context("Malformed model header")?;
            let slice = data
                .get(from.trim().parse()?..to.trim().parse()?)
                .context("Model file is truncated")?;
            ensure!(entry[open..].contains("\"F32\""), "{name} is not FP32");
            let values = slice
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            tensors.insert(name.to_owned(), values);
            rest = &tail[end..];
        }
        Ok(Self { tensors })
    }

    pub fn get(&self, name: &str, len: usize) -> Result<&[f32]> {
        let values = self
            .tensors
            .get(name)
            .with_context(|| format!("Model has no tensor {name}"))?;
        ensure!(
            values.len() == len,
            "{name} has {} values, expected {len}",
            values.len()
        );
        Ok(values)
    }
}
