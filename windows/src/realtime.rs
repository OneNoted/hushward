use crate::{
    dense::{Matrix, Scan, silu, softplus, supported},
    weights::Weights,
};
use anyhow::{Result, ensure};

const WIDTH: usize = 64;
const INNER: usize = 256;
const STATES: usize = 16;
const TAPS: usize = 4;
const SELECT: usize = 48;
const DEPTH: usize = 17;

pub const LAYERS: std::ops::RangeInclusive<usize> = 3..=12;

struct Norm {
    scale: Vec<f32>,
    bias: Vec<f32>,
    slope: Option<Vec<f32>>,
}

impl Norm {
    fn load(w: &Weights, norm: &str, slope: Option<&str>) -> Result<Self> {
        let slope = slope
            .map(|name| w.get(&format!("{name}.weight"), WIDTH).map(<[f32]>::to_vec))
            .transpose()?;
        Ok(Self {
            scale: w.get(&format!("{norm}.weight"), WIDTH)?.to_vec(),
            bias: w.get(&format!("{norm}.bias"), WIDTH)?.to_vec(),
            slope,
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn apply(&self, rows: &mut [f32]) {
        for row in rows.as_chunks_mut::<WIDTH>().0 {
            let mut sums = [0.0f32; 8];
            for part in row.as_chunks::<8>().0 {
                for (s, v) in sums.iter_mut().zip(part) {
                    *s += v;
                }
            }
            let mean = sums.iter().sum::<f32>() / WIDTH as f32;
            let mut squares = [0.0f32; 8];
            for part in row.as_chunks::<8>().0 {
                for (s, v) in squares.iter_mut().zip(part) {
                    *s = (v - mean).mul_add(v - mean, *s);
                }
            }
            let inverse = 1.0 / (squares.iter().sum::<f32>() / WIDTH as f32 + 1e-5).sqrt();
            for ((v, s), b) in row.iter_mut().zip(&self.scale).zip(&self.bias) {
                *v = ((*v - mean) * inverse).mul_add(*s, *b);
            }
            if let Some(slope) = &self.slope {
                for (v, a) in row.iter_mut().zip(slope) {
                    *v = if *v > 0.0 { *v } else { *v * a };
                }
            }
        }
    }
}

struct History {
    data: Vec<f32>,
    frame: usize,
    width: usize,
    depth: usize,
    at: usize,
}

impl History {
    fn new(positions: usize, width: usize, depth: usize) -> Self {
        let frame = (positions + 2) * width;
        Self {
            data: vec![0.0; frame * depth],
            frame,
            width,
            depth,
            at: 0,
        }
    }

    fn push(&mut self, values: &[f32]) {
        self.at = (self.at + 1) % self.depth;
        let start = self.at * self.frame + self.width;
        self.data[start..start + values.len()].copy_from_slice(values);
    }

    fn back(&self, steps: usize) -> &[f32] {
        let slot = (self.at + self.depth - steps) % self.depth;
        &self.data[slot * self.frame..][..self.frame]
    }
}

struct Conv {
    parts: Vec<Matrix>,
    bias: Vec<f32>,
    taps: usize,
    span: usize,
}

impl Conv {
    fn load(
        w: &Weights,
        name: &str,
        inputs: usize,
        groups: usize,
        outputs: usize,
        taps: usize,
        span: usize,
    ) -> Result<Self> {
        let total = groups * inputs;
        let raw = w.get(&format!("{name}.weight"), outputs * total * taps * span)?;
        let mut parts = Vec::new();
        for group in 0..groups {
            for tap in 0..taps {
                for shift in 0..span {
                    parts.push(Matrix::new(inputs, outputs, |o, i| {
                        raw[((o * total + group * inputs + i) * taps + tap) * span + shift]
                    }));
                }
            }
        }
        Ok(Self {
            parts,
            bias: w.get(&format!("{name}.bias"), outputs)?.to_vec(),
            taps,
            span,
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(
        &self,
        inputs: &[&History],
        dilation: usize,
        stride: usize,
        offset: usize,
        out: &mut [f32],
    ) {
        let rows = out.len() / self.bias.len();
        for row in out.chunks_exact_mut(self.bias.len()) {
            row.copy_from_slice(&self.bias);
        }
        let mut parts = self.parts.iter();
        for input in inputs {
            for tap in 0..self.taps {
                let frame = input.back((self.taps - 1 - tap) * dilation);
                for shift in 0..self.span {
                    let from = &frame[(shift + offset) * input.width..];
                    let part = parts.next().unwrap();
                    part.add_product(from, stride * input.width, rows, out);
                }
            }
        }
    }
}

struct Dense {
    layers: Vec<(Conv, Norm)>,
    past: Vec<History>,
}

impl Dense {
    fn load(w: &Weights, name: &str, positions: usize) -> Result<Self> {
        let layers = (0..4)
            .map(|i| {
                let name = format!("{name}.dense_block.{i}");
                Ok((
                    Conv::load(w, &format!("{name}.1"), WIDTH, i + 1, WIDTH, 3, 3)?,
                    Norm::load(w, &format!("{name}.2.norm"), Some(&format!("{name}.3")))?,
                ))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            past: (0..4)
                .map(|_| History::new(positions, WIDTH, DEPTH))
                .collect(),
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&mut self, x: &mut [f32]) {
        self.past[0].push(x);
        for (i, (conv, norm)) in self.layers.iter().enumerate() {
            let mut inputs = [&self.past[0]; 4];
            for (slot, past) in inputs.iter_mut().zip(self.past[..=i].iter().rev()) {
                *slot = past;
            }
            conv.run(&inputs[..=i], 1 << i, 1, 0, x);
            norm.apply(x);
            if i + 1 < self.layers.len() {
                self.past[i + 1].push(x);
            }
        }
    }
}

struct Work {
    mixed: Vec<f32>,
    inner: Vec<f32>,
    select: Vec<f32>,
    gated: Vec<f32>,
    out: Vec<f32>,
    state: Vec<f32>,
}

struct Mamba {
    enter: Matrix,
    taps: Vec<f32>,
    taps_bias: Vec<f32>,
    select: Matrix,
    rate: Vec<f32>,
    rate_bias: Vec<f32>,
    decay: Vec<f32>,
    skip: Vec<f32>,
    leave: Matrix,
}

#[derive(Clone, Copy, PartialEq)]
enum Order {
    Up,
    Down,
}

impl Mamba {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        let get = |key: &str, len| w.get(&format!("{name}.{key}"), len);
        let turned = |key: &str, columns: usize| -> Result<Vec<f32>> {
            let raw = get(key, INNER * columns)?;
            Ok((0..columns)
                .flat_map(|k| (0..INNER).map(move |c| raw[c * columns + k]))
                .collect())
        };
        let enter = get("in_proj.weight", 2 * INNER * WIDTH)?;
        let select = get("x_proj.weight", 36 * INNER)?;
        let leave = get("out_proj.weight", WIDTH * INNER)?;
        Ok(Self {
            enter: Matrix::new(WIDTH, 2 * INNER, |o, i| enter[o * WIDTH + i]),
            taps: turned("conv1d.weight", TAPS)?,
            taps_bias: get("conv1d.bias", INNER)?.to_vec(),
            select: Matrix::new(INNER, 36, |o, i| select[o * INNER + i]),
            rate: turned("dt_proj.weight", TAPS)?,
            rate_bias: get("dt_proj.bias", INNER)?.to_vec(),
            decay: turned("A_log", STATES)?.iter().map(|a| -a.exp()).collect(),
            skip: get("D", INNER)?.to_vec(),
            leave: Matrix::new(INNER, WIDTH, |o, i| leave[o * INNER + i]),
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn enter(&self, x: &[f32], rows: usize, work: &mut Work) {
        work.mixed.fill(0.0);
        self.enter.add_product(x, WIDTH, rows, &mut work.mixed);
    }

    #[target_feature(enable = "avx2,fma")]
    fn convolve(&self, out: &mut [f32], tap: usize, input: &[f32]) {
        for ((o, t), v) in out
            .iter_mut()
            .zip(&self.taps[tap * INNER..][..INNER])
            .zip(input)
        {
            *o = t.mul_add(*v, *o);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn advance(&self, row: usize, work: &mut Work, state: &mut [f32]) {
        let inner = &work.inner[row * INNER..][..INNER];
        let select = &work.select[row * SELECT..][..SELECT];
        let gate = &work.mixed[row * 2 * INNER + INNER..][..INNER];
        let out = &mut work.gated[row * INNER..][..INNER];
        let mut delta = [0.0f32; INNER];
        delta.copy_from_slice(&self.rate_bias);
        for (k, weights) in self.rate.chunks_exact(INNER).enumerate() {
            for (d, w) in delta.iter_mut().zip(weights) {
                *d = w.mul_add(select[k], *d);
            }
        }
        let mut drive = [0.0f32; INNER];
        for ((d, r), x) in delta.iter_mut().zip(&mut drive).zip(inner) {
            *d = softplus(*d);
            *r = *d * x;
        }
        let mut sum = [0.0f32; INNER];
        let scan = Scan {
            delta: &delta,
            drive: &drive,
            decay: &self.decay,
            enter: &select[TAPS..][..STATES],
            leave: &select[TAPS + STATES..][..STATES],
        };
        scan.advance(state, &mut sum);
        for i in 0..INNER {
            out[i] = self.skip[i].mul_add(inner[i], sum[i]) * silu(gate[i]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    fn choose(&self, rows: usize, work: &mut Work) {
        for v in work.inner.iter_mut() {
            *v = silu(*v);
        }
        work.select.fill(0.0);
        self.select
            .add_product(&work.inner, INNER, rows, &mut work.select);
    }

    #[target_feature(enable = "avx2,fma")]
    fn leave(&self, rows: usize, work: &mut Work) {
        work.out.fill(0.0);
        self.leave
            .add_product(&work.gated, INNER, rows, &mut work.out);
    }

    #[target_feature(enable = "avx2,fma")]
    fn sweep(&self, x: &[f32], rows: usize, order: Order, work: &mut Work) {
        self.enter(x, rows, work);
        for row in 0..rows {
            let out = &mut work.inner[row * INNER..][..INNER];
            out.copy_from_slice(&self.taps_bias);
            for tap in 0..TAPS {
                let back = TAPS - 1 - tap;
                let from = match order {
                    Order::Up if row >= back => row - back,
                    Order::Down if row + back < rows => row + back,
                    _ => continue,
                };
                self.convolve(out, tap, &work.mixed[from * 2 * INNER..][..INNER]);
            }
        }
        self.choose(rows, work);
        let mut state = std::mem::take(&mut work.state);
        state.fill(0.0);
        for step in 0..rows {
            let row = if order == Order::Up {
                step
            } else {
                rows - 1 - step
            };
            self.advance(row, work, &mut state);
        }
        work.state = state;
        self.leave(rows, work);
    }
}

struct TimeLayer {
    mamba: Mamba,
    project: Matrix,
    bias: Vec<f32>,
    norm: Norm,
    recent: Vec<f32>,
    state: Vec<f32>,
}

impl TimeLayer {
    fn load(w: &Weights, name: &str, rows: usize) -> Result<Self> {
        let project = w.get(&format!("{name}.output_proj.weight"), WIDTH * WIDTH)?;
        Ok(Self {
            mamba: Mamba::load(w, &format!("{name}.forward_blocks"))?,
            project: Matrix::new(WIDTH, WIDTH, |o, i| project[o * WIDTH + i]),
            bias: w.get(&format!("{name}.output_proj.bias"), WIDTH)?.to_vec(),
            norm: Norm::load(w, &format!("{name}.norm"), None)?,
            recent: vec![0.0; rows * (TAPS - 1) * INNER],
            state: vec![0.0; rows * STATES * INNER],
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&mut self, x: &mut [f32], work: &mut Work, next: &mut [f32]) {
        let rows = x.len() / WIDTH;
        self.mamba.enter(x, rows, work);
        for (row, recent) in self.recent.chunks_exact_mut((TAPS - 1) * INNER).enumerate() {
            let out = &mut work.inner[row * INNER..][..INNER];
            let now = &work.mixed[row * 2 * INNER..][..INNER];
            out.copy_from_slice(&self.mamba.taps_bias);
            for (tap, past) in recent.chunks_exact(INNER).enumerate() {
                self.mamba.convolve(out, tap, past);
            }
            self.mamba.convolve(out, TAPS - 1, now);
            recent.copy_within(INNER.., 0);
            recent[(TAPS - 2) * INNER..].copy_from_slice(now);
        }
        self.mamba.choose(rows, work);
        for (row, state) in self.state.chunks_exact_mut(STATES * INNER).enumerate() {
            self.mamba.advance(row, work, state);
        }
        self.mamba.leave(rows, work);
        for (o, v) in work.out.iter_mut().zip(&*x) {
            *o += v;
        }
        for row in next.chunks_exact_mut(WIDTH) {
            row.copy_from_slice(&self.bias);
        }
        self.project.add_product(&work.out, WIDTH, rows, next);
        self.norm.apply(next);
        for (v, n) in x.iter_mut().zip(&*next) {
            *v += n;
        }
    }
}

struct FreqLayer {
    mambas: [Mamba; 2],
    projects: [Matrix; 2],
    bias: Vec<f32>,
    norm: Norm,
}

impl FreqLayer {
    fn load(w: &Weights, name: &str) -> Result<Self> {
        let project = w.get(&format!("{name}.output_proj.weight"), WIDTH * 2 * WIDTH)?;
        let half =
            |side: usize| Matrix::new(WIDTH, WIDTH, |o, i| project[(2 * o + side) * WIDTH + i]);
        Ok(Self {
            mambas: [
                Mamba::load(w, &format!("{name}.forward_blocks"))?,
                Mamba::load(w, &format!("{name}.backward_blocks"))?,
            ],
            projects: [half(0), half(1)],
            bias: w.get(&format!("{name}.output_proj.bias"), WIDTH)?.to_vec(),
            norm: Norm::load(w, &format!("{name}.norm"), None)?,
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&self, x: &mut [f32], work: &mut Work, next: &mut [f32]) {
        let rows = x.len() / WIDTH;
        for row in next.chunks_exact_mut(WIDTH) {
            row.copy_from_slice(&self.bias);
        }
        let sides = self.mambas.iter().zip(&self.projects);
        for ((mamba, project), order) in sides.zip([Order::Up, Order::Down]) {
            mamba.sweep(x, rows, order, work);
            for (o, v) in work.out.iter_mut().zip(&*x) {
                *o += v;
            }
            project.add_product(&work.out, WIDTH, rows, next);
        }
        self.norm.apply(next);
        for (v, n) in x.iter_mut().zip(&*next) {
            *v += n;
        }
    }
}

struct Decoder {
    dense: Dense,
    widen: Conv,
    widen_norm: Norm,
    smooth: Conv,
    smooth_norm: Norm,
    narrow: History,
    wide: History,
    heads: Vec<(Vec<f32>, f32)>,
    x: Vec<f32>,
    pairs: Vec<f32>,
    y: Vec<f32>,
}

impl Decoder {
    fn load(w: &Weights, name: &str, heads: &[&str], rows: usize) -> Result<Self> {
        let norm = |stage: &str| {
            Norm::load(
                w,
                &format!("{name}.{stage}.1.norm"),
                Some(&format!("{name}.{stage}.2")),
            )
        };
        Ok(Self {
            dense: Dense::load(w, &format!("{name}.dense_block"), rows)?,
            widen: Conv::load(
                w,
                &format!("{name}.up_conv1.0.conv"),
                WIDTH,
                1,
                2 * WIDTH,
                1,
                3,
            )?,
            widen_norm: norm("up_conv1")?,
            smooth: Conv::load(w, &format!("{name}.up_conv2.0.conv"), WIDTH, 1, WIDTH, 3, 1)?,
            smooth_norm: norm("up_conv2")?,
            narrow: History::new(rows, WIDTH, 1),
            wide: History::new(2 * rows, WIDTH, 3),
            heads: heads
                .iter()
                .map(|head| {
                    Ok((
                        w.get(&format!("{name}.{head}.weight"), WIDTH)?.to_vec(),
                        w.get(&format!("{name}.{head}.bias"), 1)?[0],
                    ))
                })
                .collect::<Result<_>>()?,
            x: vec![0.0; rows * WIDTH],
            pairs: vec![0.0; rows * 2 * WIDTH],
            y: vec![0.0; 2 * rows * WIDTH],
        })
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&mut self, x: &[f32], out: &mut [f32]) {
        self.x.copy_from_slice(x);
        self.dense.run(&mut self.x);
        self.narrow.push(&self.x);
        self.widen.run(&[&self.narrow], 1, 1, 0, &mut self.pairs);
        self.widen_norm.apply(&mut self.pairs);
        self.wide.push(&self.pairs);
        self.smooth.run(&[&self.wide], 1, 1, 1, &mut self.y);
        self.smooth_norm.apply(&mut self.y);
        let heads = self.heads.len();
        for (row, out) in self.y.chunks_exact(WIDTH).zip(out.chunks_exact_mut(heads)) {
            for (o, (weight, bias)) in out.iter_mut().zip(&self.heads) {
                let mut sums = [0.0f32; 8];
                for (a, b) in row.as_chunks::<8>().0.iter().zip(weight.as_chunks::<8>().0) {
                    for ((s, a), b) in sums.iter_mut().zip(a).zip(b) {
                        *s = a.mul_add(*b, *s);
                    }
                }
                *o = bias + sums.iter().sum::<f32>();
            }
        }
    }
}

pub struct Realtime {
    bins: usize,
    enter: Conv,
    enter_norm: Norm,
    input: History,
    dense: Dense,
    reduce: Conv,
    reduce_norm: Norm,
    encoded: History,
    layers: Vec<(TimeLayer, FreqLayer)>,
    decoders: [Decoder; 2],
    work: Work,
    features: Vec<f32>,
    full: Vec<f32>,
    x: Vec<f32>,
    next: Vec<f32>,
    level: Vec<f32>,
    turn: Vec<f32>,
}

impl Realtime {
    pub fn load(bytes: &[u8], layers: usize, bins: usize) -> Result<Self> {
        ensure!(supported(), "This needs a CPU with AVX2 (2013 or newer)");
        ensure!(LAYERS.contains(&layers), "Layers must be 3 to 12");
        let w = Weights::parse(bytes)?;
        let positions = bins + 2;
        let rows = (positions - 3) / 2 + 1;
        let first = "dense_encoder.dense_conv_1_1";
        let last = "dense_encoder.dense_conv_2";
        let exit = layers - 1;
        Ok(Self {
            bins,
            enter: Conv::load(&w, &format!("{first}.0"), 2, 1, WIDTH, 3, 3)?,
            enter_norm: Norm::load(&w, &format!("{first}.1.norm"), Some(&format!("{first}.2")))?,
            input: History::new(positions, 2, 3),
            dense: Dense::load(&w, "dense_encoder.dense_block", positions)?,
            reduce: Conv::load(&w, &format!("{last}.0"), WIDTH, 1, WIDTH, 1, 3)?,
            reduce_norm: Norm::load(&w, &format!("{last}.1.norm"), Some(&format!("{last}.2")))?,
            encoded: History::new(positions, WIDTH, 1),
            layers: (0..layers)
                .map(|i| {
                    Ok((
                        TimeLayer::load(&w, &format!("TSMamba.{i}.time_mamba"), rows)?,
                        FreqLayer::load(&w, &format!("TSMamba.{i}.freq_mamba"))?,
                    ))
                })
                .collect::<Result<_>>()?,
            decoders: [
                Decoder::load(
                    &w,
                    &format!("mask_decoder_list.{exit}"),
                    &["final_conv"],
                    rows,
                )?,
                Decoder::load(
                    &w,
                    &format!("phase_decoder_list.{exit}"),
                    &["phase_conv_r", "phase_conv_i"],
                    rows,
                )?,
            ],
            work: Work {
                mixed: vec![0.0; rows * 2 * INNER],
                inner: vec![0.0; rows * INNER],
                select: vec![0.0; rows * SELECT],
                gated: vec![0.0; rows * INNER],
                out: vec![0.0; rows * WIDTH],
                state: vec![0.0; STATES * INNER],
            },
            features: vec![0.0; positions * 2],
            full: vec![0.0; positions * WIDTH],
            x: vec![0.0; rows * WIDTH],
            next: vec![0.0; rows * WIDTH],
            level: vec![0.0; 2 * rows],
            turn: vec![0.0; 4 * rows],
        })
    }

    pub fn step(&mut self, spectrum: &[[f32; 2]], out: &mut [[f32; 2]]) {
        assert!(spectrum.len() == self.bins && out.len() == self.bins);
        unsafe { self.run(spectrum, out) }
    }

    #[target_feature(enable = "avx2,fma")]
    fn run(&mut self, spectrum: &[[f32; 2]], out: &mut [[f32; 2]]) {
        let pairs = self.features.as_chunks_mut::<2>().0;
        for (pair, [re, im]) in pairs.iter_mut().zip(spectrum) {
            *pair = [re.hypot(*im).ln_1p(), im.atan2(*re)];
        }
        self.input.push(&self.features);
        self.enter.run(&[&self.input], 1, 1, 0, &mut self.full);
        self.enter_norm.apply(&mut self.full);
        self.dense.run(&mut self.full);
        self.encoded.push(&self.full);
        self.reduce.run(&[&self.encoded], 1, 2, 1, &mut self.x);
        self.reduce_norm.apply(&mut self.x);
        for (time, freq) in &mut self.layers {
            time.run(&mut self.x, &mut self.work, &mut self.next);
            freq.run(&mut self.x, &mut self.work, &mut self.next);
        }
        let [level, turn] = &mut self.decoders;
        level.run(&self.x, &mut self.level);
        turn.run(&self.x, &mut self.turn);
        let turns = self.turn.as_chunks::<2>().0;
        for ((out, level), [re, im]) in out.iter_mut().zip(&self.level).zip(turns) {
            let size = level.max(0.0).exp_m1();
            let length = re.hypot(*im);
            *out = if length > 0.0 {
                [size * re / length, size * im / length]
            } else {
                [size, 0.0]
            };
        }
    }
}
