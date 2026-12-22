use crate::{
    cuda::{Arg, Buffer, Gpu, Kernel, Module, Pinned},
    weights::Weights,
};
use anyhow::{Result, ensure};
use std::{path::Path, sync::Arc};

const PTX: &str = include_str!("../kernels/model.ptx");
const WIDTH: usize = 64;
const INNER: usize = 256;
const LAYERS: usize = 30;
const NORMS: usize = 18;
const STATS_BYTES: usize = 2 * WIDTH * 8;
const TILE: usize = 16;

fn transpose(values: &[f32], rows: usize) -> Vec<f32> {
    let cols = values.len() / rows;
    (0..cols)
        .flat_map(|c| (0..rows).map(move |r| values[r * cols + c]))
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvArgs {
    input: [u64; 4],
    weight: u64,
    bias: u64,
    output: u64,
    stats: u64,
    groups: i32,
    time: i32,
    freq: i32,
    out_time: i32,
    out_freq: i32,
    dilation: i32,
    stride: i32,
    pad_time: i32,
    pad_freq: i32,
    factor: i32,
    layout: i32,
}

impl Arg for ConvArgs {}

#[derive(Clone, Copy)]
struct Plane {
    at: u64,
    time: usize,
    freq: usize,
}

impl Plane {
    fn cells(self) -> usize {
        self.time * self.freq
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Dense(usize),
    Down,
    UpFreq,
    UpTime,
}

struct Conv {
    weight: Buffer,
    bias: Buffer,
    norm: Buffer,
    groups: usize,
    factor: usize,
    shape: Shape,
}

struct Kernels {
    encode: Kernel,
    conv3x3: Kernel,
    conv_down: Kernel,
    conv_freq: Kernel,
    conv_time: Kernel,
    normalize: Kernel,
    project: Kernel,
    parameters: Kernel,
    scan: Kernel,
    gate: Kernel,
    merge: Kernel,
    decode: Kernel,
}

fn norm_weights(w: &Weights, prefix: &str) -> Result<Vec<f32>> {
    Ok([
        w.get(&format!("{prefix}.1.weight"), WIDTH)?,
        w.get(&format!("{prefix}.1.bias"), WIDTH)?,
        w.get(&format!("{prefix}.2.weight"), WIDTH)?,
    ]
    .concat())
}

impl Conv {
    fn load(
        gpu: &Arc<Gpu>,
        w: &Weights,
        prefix: &str,
        conv: &str,
        groups: usize,
        shape: Shape,
    ) -> Result<Self> {
        let taps = match shape {
            Shape::Dense(_) => (3, 3),
            Shape::Down | Shape::UpFreq => (1, 3),
            Shape::UpTime => (3, 1),
        };
        let factor = match shape {
            Shape::UpFreq => 2,
            Shape::UpTime => 4,
            _ => 1,
        };
        let (inputs, size, outputs) = (groups * WIDTH, taps.0 * taps.1, factor * WIDTH);
        let raw = w.get(&format!("{prefix}.{conv}.weight"), outputs * inputs * size)?;
        let mut weight = Vec::with_capacity(raw.len());
        for r in 0..factor {
            for g in 0..groups {
                for tap in 0..size {
                    for c in 0..WIDTH {
                        for o in 0..WIDTH {
                            weight
                                .push(raw[((r * WIDTH + o) * inputs + g * WIDTH + c) * size + tap]);
                        }
                    }
                }
            }
        }
        Ok(Self {
            weight: Buffer::floats(gpu, &weight)?,
            bias: Buffer::floats(gpu, w.get(&format!("{prefix}.{conv}.bias"), outputs)?)?,
            norm: Buffer::floats(gpu, &norm_weights(w, prefix)?)?,
            groups,
            factor,
            shape,
        })
    }

    fn output(&self, time: usize, freq: usize) -> (usize, usize) {
        match self.shape {
            Shape::Dense(_) => (time, freq),
            Shape::Down => ((time - 1) / 4 + 1, (freq - 3) / 2 + 1),
            Shape::UpFreq => (time, freq * 2),
            Shape::UpTime => (time * 4, freq),
        }
    }
}

fn dense(gpu: &Arc<Gpu>, w: &Weights, prefix: &str) -> Result<Vec<Conv>> {
    (0..4)
        .map(|i| {
            let prefix = format!("{prefix}.dense_block.{i}");
            Conv::load(gpu, w, &prefix, "0", i + 1, Shape::Dense(1 << i))
        })
        .collect()
}

struct Decoder {
    dense: Vec<Conv>,
    up_freq: Conv,
    up_time: Conv,
}

impl Decoder {
    fn load(gpu: &Arc<Gpu>, w: &Weights, prefix: &str) -> Result<Self> {
        let up =
            |name: &str, shape| Conv::load(gpu, w, &format!("{prefix}.{name}"), "0.conv", 1, shape);
        Ok(Self {
            dense: dense(gpu, w, &format!("{prefix}.dense_block"))?,
            up_freq: up("up_conv1", Shape::UpFreq)?,
            up_time: up("up_conv2", Shape::UpTime)?,
        })
    }
}

struct Mamba {
    weights: Buffer,
    finish: Buffer,
}

impl Mamba {
    fn load(gpu: &Arc<Gpu>, w: &Weights, prefix: &str) -> Result<Self> {
        let project = w.get(&format!("{prefix}.output_proj.weight"), WIDTH * 2 * WIDTH)?;
        let mut packed = Vec::new();
        let mut residual = vec![0f32; WIDTH * WIDTH];
        for (d, name) in ["forward_blocks", "backward_blocks"].iter().enumerate() {
            let get = |key: &str, len| w.get(&format!("{prefix}.{name}.{key}"), len);
            for half in get("in_proj.weight", 2 * INNER * WIDTH)?.chunks_exact(INNER * WIDTH) {
                packed.extend(transpose(half, INNER));
            }
            packed.extend(transpose(get("x_proj.weight", 36 * INNER)?, 36));
            let out = get("out_proj.weight", WIDTH * INNER)?;
            for i in 0..INNER {
                for o in 0..WIDTH {
                    let sum: f64 = (0..WIDTH)
                        .map(|m| {
                            f64::from(out[m * INNER + i])
                                * f64::from(project[o * 2 * WIDTH + d * WIDTH + m])
                        })
                        .sum();
                    packed.push(sum as f32);
                }
            }
            packed.extend(
                get("A_log", INNER * 16)?
                    .iter()
                    .map(|&a| (-f64::from(a).exp() * std::f64::consts::LOG2_E) as f32),
            );
            packed.extend(get("conv1d.weight", INNER * 4)?);
            packed.extend(get("dt_proj.weight", INNER * 4)?);
            packed.extend(get("conv1d.bias", INNER)?);
            packed.extend(get("dt_proj.bias", INNER)?);
            packed.extend(get("D", INNER)?);
            for i in 0..WIDTH {
                for o in 0..WIDTH {
                    residual[i * WIDTH + o] += project[o * 2 * WIDTH + d * WIDTH + i];
                }
            }
        }
        let mut finish = residual;
        for key in ["output_proj.bias", "norm.weight", "norm.bias"] {
            finish.extend(w.get(&format!("{prefix}.{key}"), WIDTH)?);
        }
        Ok(Self {
            weights: Buffer::floats(gpu, &packed)?,
            finish: Buffer::floats(gpu, &finish)?,
        })
    }
}

#[derive(Clone, Copy)]
struct Axis {
    seqs: usize,
    len: usize,
    keep: bool,
}

struct Scratch {
    frames: usize,
    bins: usize,
    spectrum: Buffer,
    dense: Vec<Buffer>,
    up_freq: Buffer,
    up_time: [Buffer; 2],
    tokens: [Buffer; 3],
    inner: Buffer,
    ssm: Buffer,
    output: Buffer,
    pub input_host: Pinned,
    pub output_host: Pinned,
}

impl Scratch {
    fn token(&self, index: usize) -> u64 {
        self.tokens[index].at + (TILE * WIDTH * 4) as u64
    }
}

pub struct Model {
    scratch: Option<Scratch>,
    stats: Buffer,
    encode_weight: Buffer,
    encode_bias: Buffer,
    encode_norm: Buffer,
    encoder: Vec<Conv>,
    down: Conv,
    layers: Vec<[Mamba; 2]>,
    decoders: [Decoder; 2],
    heads: Buffer,
    kernels: Kernels,
    _module: Module,
    gpu: Arc<Gpu>,
}

fn blocks(items: usize, per_block: usize) -> usize {
    items.div_ceil(per_block)
}

impl Model {
    pub fn load(path: &Path, gpu: Arc<Gpu>) -> Result<Self> {
        let w = Weights::load(path)?;
        let module = Module::load(&gpu, PTX)?;
        let kernels = Kernels {
            encode: module.kernel("encode")?,
            conv3x3: module.kernel("conv3x3")?,
            conv_down: module.kernel("conv_down")?,
            conv_freq: module.kernel("conv_freq")?,
            conv_time: module.kernel("conv_time")?,
            normalize: module.kernel("normalize")?,
            project: module.kernel("project")?,
            parameters: module.kernel("parameters")?,
            scan: module.kernel("scan")?,
            gate: module.kernel("gate")?,
            merge: module.kernel("merge")?,
            decode: module.kernel("decode")?,
        };
        let first = "dense_encoder.dense_conv_1";
        let mut heads = Vec::new();
        for decoder in ["mask_decoder", "phase_decoder"] {
            heads.extend(norm_weights(&w, &format!("{decoder}.up_conv2"))?);
        }
        let outputs = [
            "mask_decoder.final_conv",
            "phase_decoder.phase_conv_r",
            "phase_decoder.phase_conv_i",
        ];
        for head in outputs {
            heads.extend(w.get(&format!("{head}.weight"), WIDTH)?);
        }
        for head in outputs {
            heads.extend(w.get(&format!("{head}.bias"), 1)?);
        }
        Ok(Self {
            scratch: None,
            stats: Buffer::new(&gpu, NORMS * STATS_BYTES)?,
            encode_weight: Buffer::floats(
                &gpu,
                &transpose(w.get(&format!("{first}.0.weight"), 2 * WIDTH)?, WIDTH),
            )?,
            encode_bias: Buffer::floats(&gpu, w.get(&format!("{first}.0.bias"), WIDTH)?)?,
            encode_norm: Buffer::floats(&gpu, &norm_weights(&w, first)?)?,
            encoder: dense(&gpu, &w, "dense_encoder.dense_block")?,
            down: Conv::load(&gpu, &w, "dense_encoder.dense_conv_2", "0", 1, Shape::Down)?,
            layers: (0..LAYERS)
                .map(|i| {
                    Ok([
                        Mamba::load(&gpu, &w, &format!("TSMamba.{i}.time_mamba"))?,
                        Mamba::load(&gpu, &w, &format!("TSMamba.{i}.freq_mamba"))?,
                    ])
                })
                .collect::<Result<_>>()?,
            decoders: [
                Decoder::load(&gpu, &w, "mask_decoder")?,
                Decoder::load(&gpu, &w, "phase_decoder")?,
            ],
            heads: Buffer::floats(&gpu, &heads)?,
            kernels,
            _module: module,
            gpu,
        })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu.name
    }

    fn reserve(&mut self, frames: usize, bins: usize) -> Result<()> {
        if self
            .scratch
            .as_ref()
            .is_some_and(|s| s.frames == frames && s.bins == bins)
        {
            return Ok(());
        }
        self.scratch = None;
        let gpu = &self.gpu;
        let (time, freq) = (frames + 2, bins + 2);
        let (low_time, low_freq) = self.down.output(time, freq);
        let plane = |cells: usize| Buffer::new(gpu, cells * WIDTH * 4);
        let tokens = || plane(low_time * low_freq + 2 * TILE);
        self.scratch = Some(Scratch {
            frames,
            bins,
            spectrum: Buffer::new(gpu, frames * bins * 8)?,
            dense: (0..5).map(|_| plane(time * freq)).collect::<Result<_>>()?,
            up_freq: plane(low_time * low_freq * 2)?,
            up_time: [
                plane(low_time * low_freq * 8)?,
                plane(low_time * low_freq * 8)?,
            ],
            tokens: [tokens()?, tokens()?, tokens()?],
            inner: Buffer::new(gpu, (2 * low_time * low_freq + TILE) * INNER * 4)?,
            ssm: Buffer::new(gpu, 2 * low_time * low_freq * 36 * 4)?,
            output: Buffer::new(gpu, frames * bins * 8)?,
            input_host: Pinned::new(gpu, frames * bins * 2)?,
            output_host: Pinned::new(gpu, frames * bins * 2)?,
        });
        Ok(())
    }

    pub fn input(&mut self, frames: usize, bins: usize) -> Result<&mut [f32]> {
        self.gpu.attach()?;
        self.reserve(frames, bins)?;
        Ok(self.scratch.as_mut().unwrap().input_host.as_mut())
    }

    pub fn run(&mut self, first: usize, count: usize) -> Result<&[f32]> {
        self.gpu.attach()?;
        let mut scratch = self.scratch.take().expect("input() reserves memory");
        let result = self.forward(&mut scratch, first, count);
        let bins = scratch.bins;
        self.scratch = Some(scratch);
        result?;
        Ok(&self.scratch.as_ref().unwrap().output_host.as_ref()[..count * bins * 2])
    }

    fn slot(&self, index: usize) -> u64 {
        assert!(index < NORMS);
        self.stats.at + (index * STATS_BYTES) as u64
    }

    fn convolve(
        &self,
        conv: &Conv,
        inputs: &[Plane],
        output: u64,
        slot: usize,
        finish: bool,
    ) -> Result<Plane> {
        let Plane { time, freq, .. } = inputs[0];
        let (stride, dilation, pad, out) = match conv.shape {
            Shape::Dense(d) => (1, d, (d, 1), (time, freq)),
            Shape::Down => (4, 1, (0, 0), conv.output(time, freq)),
            Shape::UpFreq => (1, 1, (0, 1), (time, freq)),
            Shape::UpTime => (1, 1, (1, 0), (time, freq)),
        };
        assert_eq!(inputs.len(), conv.groups);
        let mut input = [0; 4];
        for (slot, plane) in input.iter_mut().zip(inputs) {
            *slot = plane.at;
        }
        let args = ConvArgs {
            input,
            weight: conv.weight.at,
            bias: conv.bias.at,
            output,
            stats: self.slot(slot),
            groups: conv.groups as i32,
            time: time as i32,
            freq: freq as i32,
            out_time: out.0 as i32,
            out_freq: out.1 as i32,
            dilation: dilation as i32,
            stride,
            pad_time: pad.0 as i32,
            pad_freq: pad.1,
            factor: conv.factor as i32,
            layout: match conv.shape {
                Shape::UpTime => 1,
                Shape::Down => 2,
                _ => 0,
            },
        };
        let kernel = match conv.shape {
            Shape::Dense(_) => self.kernels.conv3x3,
            Shape::Down => self.kernels.conv_down,
            Shape::UpFreq => self.kernels.conv_freq,
            Shape::UpTime => self.kernels.conv_time,
        };
        let runs = conv.factor * out.0 * out.1.div_ceil(8);
        self.gpu
            .launch(kernel, (blocks(runs, 8), 1), 128, &[&args])?;
        let (time, freq) = conv.output(time, freq);
        let plane = Plane {
            at: output,
            time,
            freq,
        };
        if finish {
            self.normalize(plane, slot, &conv.norm)?;
        }
        Ok(plane)
    }

    fn normalize(&self, plane: Plane, slot: usize, norm: &Buffer) -> Result<()> {
        self.gpu.launch(
            self.kernels.normalize,
            (blocks(plane.cells(), 256), 1),
            256,
            &[
                &plane.at,
                &self.slot(slot),
                &norm.at,
                &(plane.cells() as i32),
            ],
        )
    }

    fn dense_block(
        &self,
        layers: &[Conv],
        input: Plane,
        buffers: &[Buffer],
        slot: usize,
    ) -> Result<Plane> {
        let mut inputs = vec![input];
        for (i, layer) in layers.iter().enumerate() {
            let output = self.convolve(layer, &inputs, buffers[i].at, slot + i, true)?;
            inputs.insert(0, output);
        }
        Ok(inputs[0])
    }

    fn mamba(&self, layer: &Mamba, s: &Scratch, x: u64, out: u64, axis: Axis) -> Result<()> {
        let Axis { seqs, len, keep } = axis;
        let k = &self.kernels;
        let tokens = seqs * len;
        let chunks = 1 + len.saturating_sub(TILE).div_ceil(TILE - 3);
        let tiles = tokens.div_ceil(TILE);
        let (inner, ssm, weights) = (s.inner.at, s.ssm.at, layer.weights.at);
        let [seqs_arg, len_arg, tokens_arg, chunks_arg] =
            [seqs, len, tokens, chunks].map(|v| v as i32);
        let grid = |tiles: usize| (tiles.div_ceil(4) * 8, 2);
        self.gpu.launch(
            k.project,
            grid(seqs * chunks),
            32,
            &[&x, &weights, &inner, &seqs_arg, &len_arg, &chunks_arg],
        )?;
        self.gpu.launch(
            k.parameters,
            ((tiles * 9 * 4).div_ceil(32), 2),
            32,
            &[&inner, &weights, &ssm, &tokens_arg],
        )?;
        self.gpu.launch(
            k.scan,
            (2 * seqs * 4, 1),
            64,
            &[&inner, &ssm, &weights, &seqs_arg, &len_arg],
        )?;
        self.gpu.launch(
            k.gate,
            grid(tiles),
            32,
            &[&x, &weights, &inner, &tokens_arg],
        )?;
        self.gpu.launch(
            k.merge,
            (tokens.div_ceil(8), 1),
            32,
            &[
                &x,
                &inner,
                &weights,
                &layer.finish.at,
                &out,
                &seqs_arg,
                &len_arg,
                &(keep as i32),
            ],
        )
    }

    fn forward(&self, s: &mut Scratch, first: usize, count: usize) -> Result<()> {
        ensure!(
            count > 0 && first + count <= s.frames,
            "Frame range is out of bounds"
        );
        let (time, freq) = (s.frames + 2, s.bins + 2);
        s.input_host.upload(&s.spectrum, s.frames * s.bins * 2)?;
        self.stats.zero()?;

        let encoded = Plane {
            at: s.dense[4].at,
            time,
            freq,
        };
        self.gpu.launch(
            self.kernels.encode,
            (blocks(encoded.cells(), 8), 1),
            128,
            &[
                &s.spectrum.at,
                &self.encode_weight.at,
                &self.encode_bias.at,
                &encoded.at,
                &self.slot(0),
                &(s.frames as i32),
                &(s.bins as i32),
            ],
        )?;
        self.normalize(encoded, 0, &self.encode_norm)?;
        let deep = self.dense_block(&self.encoder, encoded, &s.dense, 1)?;
        let tokens = self.convolve(&self.down, &[deep], s.token(2), 5, true)?;
        let (low_time, low_freq) = (tokens.time, tokens.freq);

        let (mut now, mut spare) = (tokens.at, s.token(1));
        let next = s.token(0);
        for (i, [time_layer, freq_layer]) in self.layers.iter().enumerate() {
            let last = i + 1 == self.layers.len();
            self.mamba(
                time_layer,
                s,
                now,
                next,
                Axis {
                    seqs: low_freq,
                    len: low_time,
                    keep: false,
                },
            )?;
            self.mamba(
                freq_layer,
                s,
                next,
                spare,
                Axis {
                    seqs: low_time,
                    len: low_freq,
                    keep: last,
                },
            )?;
            std::mem::swap(&mut now, &mut spare);
        }
        let decoded = Plane {
            at: now,
            time: low_time,
            freq: low_freq,
        };
        let mut full = decoded;
        for (d, decoder) in self.decoders.iter().enumerate() {
            let slot = 6 + d * 6;
            let deep = self.dense_block(&decoder.dense, decoded, &s.dense, slot)?;
            let wide = self.convolve(&decoder.up_freq, &[deep], s.up_freq.at, slot + 4, true)?;
            full = self.convolve(&decoder.up_time, &[wide], s.up_time[d].at, slot + 5, false)?;
        }
        self.gpu.launch(
            self.kernels.decode,
            (blocks(count * s.bins, 4 * 128), 1),
            128,
            &[
                &s.up_time[0].at,
                &s.up_time[1].at,
                &self.slot(11),
                &self.slot(17),
                &self.heads.at,
                &s.output.at,
                &(full.cells() as i32),
                &(full.freq as i32),
                &(s.bins as i32),
                &(first as i32),
                &(count as i32),
            ],
        )?;
        s.output_host.download(&s.output, count * s.bins * 2)?;
        self.gpu.sync()
    }
}
