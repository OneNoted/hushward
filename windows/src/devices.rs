use anyhow::{Context, Result, anyhow, bail};
use cpal::{Device, Host, traits::HostTrait};

const CABLES: [&str; 3] = ["cable input", "virtual audio driver", "virtual cable"];

fn names(devices: impl Iterator<Item = Device>) -> Vec<(String, Device)> {
    devices.map(|d| (d.to_string(), d)).collect()
}

fn inputs(host: &Host) -> Result<Vec<(String, Device)>> {
    Ok(names(host.input_devices().context("List microphones")?))
}

fn outputs(host: &Host) -> Result<Vec<(String, Device)>> {
    Ok(names(host.output_devices().context("List outputs")?))
}

fn find(devices: Vec<(String, Device)>, wanted: &str, kind: &str) -> Result<(String, Device)> {
    let lower = wanted.to_lowercase();
    if let Some(found) = devices
        .iter()
        .find(|(name, _)| name.to_lowercase() == lower)
    {
        return Ok(found.clone());
    }
    let mut matches = devices
        .into_iter()
        .filter(|(name, _)| name.to_lowercase().contains(&lower));
    let first = matches
        .next()
        .with_context(|| format!("No {kind} matches \"{wanted}\". Run `hushward devices`"))?;
    if let Some((other, _)) = matches.next() {
        bail!("\"{wanted}\" matches both \"{}\" and \"{other}\"", first.0);
    }
    Ok(first)
}

fn is_cable(name: &str) -> bool {
    let name = name.to_lowercase();
    CABLES.iter().any(|cable| name.contains(cable))
}

fn is_loopback(name: &str) -> bool {
    name.to_lowercase().contains("cable output") || is_cable(name)
}

pub fn input(host: &Host, wanted: Option<&str>) -> Result<(String, Device)> {
    if let Some(wanted) = wanted {
        return find(inputs(host)?, wanted, "microphone");
    }
    let default = host
        .default_input_device()
        .ok_or_else(|| anyhow!("No microphone found"))?;
    let name = default.to_string();
    if !is_loopback(&name) {
        return Ok((name, default));
    }
    inputs(host)?
        .into_iter()
        .find(|(name, _)| !is_loopback(name))
        .context("The only microphone is the virtual cable. Plug in a microphone or pass --input")
}

pub fn output(host: &Host, wanted: Option<&str>) -> Result<(String, Device)> {
    if let Some(wanted) = wanted {
        return find(outputs(host)?, wanted, "output");
    }
    outputs(host)?.into_iter().find(|(name, _)| is_cable(name)).context(
        "No virtual cable found. Install VB-CABLE from https://vb-audio.com/Cable/, restart Windows, \
         then run Hushward again. To listen to yourself instead, pass --output with a device from `hushward devices`",
    )
}

pub fn print(host: &Host) -> Result<()> {
    println!("Microphones (--input):");
    for (name, _) in inputs(host)? {
        println!("  {name}");
    }
    println!("Outputs (--output):");
    for (name, _) in outputs(host)? {
        let note = if is_cable(&name) {
            "  <- used by default"
        } else {
            ""
        };
        println!("  {name}{note}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recognises_the_cable_but_not_speakers() {
        assert!(is_cable("CABLE Input (VB-Audio Virtual Cable)"));
        assert!(is_loopback("CABLE Output (VB-Audio Virtual Cable)"));
        assert!(!is_cable("Speakers (Realtek(R) Audio)"));
        assert!(!is_loopback("Microphone (USB Audio Device)"));
    }
}
