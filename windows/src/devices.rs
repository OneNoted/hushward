use anyhow::{Context, Result, anyhow, bail};
use cpal::{
    Device, Host,
    traits::{DeviceTrait, HostTrait},
};

const CABLES: [&str; 3] = ["cable input", "virtual audio driver", "virtual cable"];

fn names(devices: impl Iterator<Item = Device>) -> Vec<(String, Device)> {
    devices
        .filter_map(|d| Some((d.description().ok()?.name().to_owned(), d)))
        .collect()
}

fn inputs(host: &Host) -> Result<Vec<(String, Device)>> {
    Ok(names(host.input_devices().context("List microphones")?))
}

fn outputs(host: &Host) -> Result<Vec<(String, Device)>> {
    Ok(names(host.output_devices().context("List outputs")?))
}

#[derive(Clone, Copy)]
pub enum Pick<'a> {
    Default,
    Matching(&'a str),
    Exactly(&'a str),
}

impl<'a> Pick<'a> {
    pub fn new(wanted: Option<&'a str>) -> Self {
        wanted.map_or(Self::Default, Self::Matching)
    }
}

fn exact<D>(devices: Vec<(String, D)>, wanted: &str) -> Result<(String, D)> {
    devices
        .into_iter()
        .find(|(name, _)| name == wanted)
        .with_context(|| format!("Waiting for {wanted}"))
}

fn matching<D>(devices: Vec<(String, D)>, wanted: &str, kind: &str) -> Result<(String, D)> {
    let lower = wanted.to_lowercase();
    let mut found: Vec<_> = devices
        .into_iter()
        .filter(|(name, _)| name.to_lowercase().contains(&lower))
        .collect();
    if let Some(at) = found
        .iter()
        .position(|(name, _)| name.to_lowercase() == lower)
    {
        return Ok(found.swap_remove(at));
    }
    if let [(first, _), (second, _), ..] = found.as_slice() {
        bail!("\"{wanted}\" matches both \"{first}\" and \"{second}\"");
    }
    found
        .pop()
        .with_context(|| format!("No {kind} matches \"{wanted}\". Run `hushward devices`"))
}

fn is_cable(name: &str) -> bool {
    let name = name.to_lowercase();
    CABLES.iter().any(|cable| name.contains(cable))
}

fn is_loopback(name: &str) -> bool {
    name.to_lowercase().contains("cable output") || is_cable(name)
}

pub fn input(host: &Host, pick: Pick) -> Result<(String, Device)> {
    match pick {
        Pick::Exactly(name) => return exact(inputs(host)?, name),
        Pick::Matching(wanted) => return matching(inputs(host)?, wanted, "microphone"),
        Pick::Default => {}
    }
    let default = host
        .default_input_device()
        .ok_or_else(|| anyhow!("No microphone found"))?;
    let name = default
        .description()
        .context("Read the microphone name")?
        .name()
        .to_owned();
    if !is_loopback(&name) {
        return Ok((name, default));
    }
    inputs(host)?
        .into_iter()
        .find(|(name, _)| !is_loopback(name))
        .context("The only microphone is the virtual cable. Plug in a microphone or pass --input")
}

pub fn output(host: &Host, pick: Pick) -> Result<(String, Device)> {
    match pick {
        Pick::Exactly(name) => return exact(outputs(host)?, name),
        Pick::Matching(wanted) => return matching(outputs(host)?, wanted, "output"),
        Pick::Default => {}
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

    fn devices(names: &[&str]) -> Vec<(String, usize)> {
        names
            .iter()
            .enumerate()
            .map(|(i, name)| ((*name).to_owned(), i))
            .collect()
    }

    #[test]
    fn reconnecting_never_moves_to_another_device() {
        let others = devices(&["CABLE Input 2", "Laptop Microphone"]);
        assert!(exact(others, "CABLE Input").is_err());
        let back = devices(&["CABLE Input 2", "CABLE Input"]);
        assert_eq!(exact(back, "CABLE Input").unwrap().1, 1);
    }

    #[test]
    fn partial_names_must_be_unambiguous() {
        let all = ["USB Mic", "USB Mic Pro", "Headset"];
        assert_eq!(matching(devices(&all), "head", "").unwrap().1, 2);
        assert_eq!(matching(devices(&all), "usb mic", "").unwrap().1, 0);
        assert!(matching(devices(&all), "usb", "").is_err());
        assert!(matching(devices(&all), "webcam", "").is_err());
    }
}
