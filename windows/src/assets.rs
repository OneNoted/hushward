use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

pub struct Asset {
    file: &'static str,
    megabytes: u32,
    sha256: &'static str,
    url: &'static str,
}

pub const STUDIO: Asset = Asset {
    file: "model.safetensors",
    megabytes: 39,
    sha256: "06badaf4029b297f97f7fe48d62990b48d5482608210df577354e0d4e0ed70e1",
    url: "https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE/resolve/31f82f2efad1095034492f236e8dac9239ba713b/model.safetensors",
};

pub const REALTIME: Asset = Asset {
    file: "realtime.safetensors",
    megabytes: 54,
    sha256: "6eac4e8cc721f99a22cde7eac3c9f8e2826ced5dc8a4234fd1977de1ec0d3ade",
    url: "https://huggingface.co/nvidia/Real-time_RE-USE/resolve/4c0c186272ca853cd18d832fc5c28777b62f32d1/model.safetensors",
};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;

fn default_path(asset: &Asset) -> Result<PathBuf> {
    let base = if cfg!(windows) {
        std::env::var_os("LOCALAPPDATA").map(PathBuf::from)
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| Some(PathBuf::from(std::env::var_os("HOME")?).join(".local/share")))
    };
    Ok(base
        .context("No user data folder found; pass --model")?
        .join("hushward")
        .join(asset.file))
}

fn verified(asset: &Asset, path: &Path) -> Result<Vec<u8>> {
    let bytes = fs::read(path).with_context(|| format!("Read {}", path.display()))?;
    ensure!(
        format!("{:x}", Sha256::digest(&bytes)) == asset.sha256,
        "{} is not the expected model file. Delete it and run Hushward again to download a fresh copy",
        path.display()
    );
    Ok(bytes)
}

pub fn model(asset: &Asset, chosen: Option<PathBuf>, quiet: bool) -> Result<Vec<u8>> {
    let path = match chosen {
        Some(path) => {
            ensure!(path.is_file(), "Model not found at {}", path.display());
            path
        }
        None => default_path(asset)?,
    };
    if !path.is_file() {
        download(asset, &path, quiet)?;
    }
    verified(asset, &path)
}

fn curl() -> PathBuf {
    match std::env::var_os("SystemRoot") {
        Some(root) if cfg!(windows) => PathBuf::from(root).join("System32").join("curl.exe"),
        _ => PathBuf::from("curl"),
    }
}

fn download(asset: &Asset, path: &Path, quiet: bool) -> Result<()> {
    let folder = path.parent().context("Model path has no folder")?;
    fs::create_dir_all(folder)?;
    let partial = path.with_extension(format!("{}.part", std::process::id()));
    let mut command = Command::new(curl());
    command
        .args(["--fail", "--location", "--retry", "2", "--proto", "=https"])
        .args(["--connect-timeout", "15", "--max-time", "600"])
        .arg("--output")
        .arg(&partial)
        .arg(asset.url);
    if quiet {
        command
            .arg("--silent")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        #[cfg(windows)]
        std::os::windows::process::CommandExt::creation_flags(&mut command, CREATE_NO_WINDOW);
    } else {
        eprintln!(
            "Downloading NVIDIA RE-USE ({} MB, once)...",
            asset.megabytes
        );
        command.arg("--progress-bar");
    }
    let status = command
        .status()
        .context("curl is needed to download the model");
    let result = status.and_then(|status| {
        ensure!(
            status.success(),
            "Model download failed. Check your connection and try again"
        );
        verified(asset, &partial)?;
        fs::rename(&partial, path).context("Save the model")
    });
    if result.is_err() {
        let _ = fs::remove_file(&partial);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_other_files() {
        let path = std::env::temp_dir().join(format!("hushward-{}.bin", std::process::id()));
        fs::write(&path, b"not a model").unwrap();
        assert!(model(&STUDIO, Some(path.clone()), true).is_err());
        fs::remove_file(&path).unwrap();
        assert!(model(&STUDIO, Some(path), true).is_err());
    }
}
