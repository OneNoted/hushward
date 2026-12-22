use std::arch::x86_64::*;

pub const PANEL: usize = 16;
const ROWS: usize = 6;

pub fn supported() -> bool {
    std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma")
}

pub struct Matrix {
    data: Vec<f32>,
    inputs: usize,
    panels: usize,
}

impl Matrix {
    pub fn new(inputs: usize, outputs: usize, weight: impl Fn(usize, usize) -> f32) -> Self {
        let panels = outputs.div_ceil(PANEL);
        let mut data = Vec::with_capacity(panels * inputs * PANEL);
        for panel in 0..panels {
            for input in 0..inputs {
                for lane in 0..PANEL {
                    let output = panel * PANEL + lane;
                    data.push(if output < outputs {
                        weight(output, input)
                    } else {
                        0.0
                    });
                }
            }
        }
        Self {
            data,
            inputs,
            panels,
        }
    }

    pub fn width(&self) -> usize {
        self.panels * PANEL
    }

    #[target_feature(enable = "avx2,fma")]
    pub fn add_product(&self, x: &[f32], x_stride: usize, rows: usize, y: &mut [f32]) {
        let width = self.width();
        assert!(rows > 0 && x.len() >= (rows - 1) * x_stride + self.inputs);
        assert!(y.len() >= rows * width);
        for (panel, weight) in self.data.chunks_exact(self.inputs * PANEL).enumerate() {
            let mut row = 0;
            while row < rows {
                let count = (rows - row).min(ROWS);
                let from = unsafe { x.as_ptr().add(row * x_stride) };
                let to = unsafe { y.as_mut_ptr().add(row * width + panel * PANEL) };
                unsafe {
                    match count {
                        6 => tile::<6>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                        5 => tile::<5>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                        4 => tile::<4>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                        3 => tile::<3>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                        2 => tile::<2>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                        _ => tile::<1>(weight.as_ptr(), self.inputs, from, x_stride, to, width),
                    }
                }
                row += count;
            }
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn tile<const N: usize>(
    weight: *const f32,
    inputs: usize,
    x: *const f32,
    x_stride: usize,
    y: *mut f32,
    y_stride: usize,
) {
    unsafe {
        let mut low = [_mm256_setzero_ps(); N];
        let mut high = [_mm256_setzero_ps(); N];
        for k in 0..inputs {
            let left = _mm256_loadu_ps(weight.add(k * PANEL));
            let right = _mm256_loadu_ps(weight.add(k * PANEL + 8));
            for i in 0..N {
                let value = _mm256_broadcast_ss(&*x.add(i * x_stride + k));
                low[i] = _mm256_fmadd_ps(value, left, low[i]);
                high[i] = _mm256_fmadd_ps(value, right, high[i]);
            }
        }
        for i in 0..N {
            let at = y.add(i * y_stride);
            _mm256_storeu_ps(at, _mm256_add_ps(_mm256_loadu_ps(at), low[i]));
            let at = at.add(8);
            _mm256_storeu_ps(at, _mm256_add_ps(_mm256_loadu_ps(at), high[i]));
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn decayed(x: __m256) -> __m256 {
    let set = _mm256_set1_ps;
    let x = _mm256_max_ps(x, set(-87.0));
    let magic = set(12_582_912.0);
    let shifted = _mm256_fmadd_ps(x, set(std::f32::consts::LOG2_E), magic);
    let whole = _mm256_sub_ps(shifted, magic);
    let rest = _mm256_fnmadd_ps(whole, set(std::f32::consts::LN_2), x);
    let mut p = set(8.367_1e-3);
    p = _mm256_fmadd_ps(p, rest, set(4.191_78e-2));
    p = _mm256_fmadd_ps(p, rest, set(1.666_64e-1));
    p = _mm256_fmadd_ps(p, rest, set(4.999_9e-1));
    p = _mm256_fmadd_ps(p, rest, set(1.0));
    p = _mm256_fmadd_ps(p, rest, set(1.0));
    let power = _mm256_slli_epi32::<23>(_mm256_castps_si256(shifted));
    _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), power))
}

pub struct Scan<'a> {
    pub delta: &'a [f32],
    pub drive: &'a [f32],
    pub decay: &'a [f32],
    pub enter: &'a [f32],
    pub leave: &'a [f32],
}

impl Scan<'_> {
    #[target_feature(enable = "avx2,fma")]
    pub fn advance(&self, state: &mut [f32], sum: &mut [f32]) {
        let width = sum.len();
        let states = self.enter.len();
        assert!(width.is_multiple_of(8) && self.leave.len() == states);
        assert!(self.delta.len() == width && self.drive.len() == width);
        assert!(self.decay.len() == states * width && state.len() == states * width);
        for at in (0..width).step_by(8) {
            unsafe {
                let delta = _mm256_loadu_ps(self.delta.as_ptr().add(at));
                let drive = _mm256_loadu_ps(self.drive.as_ptr().add(at));
                let mut total = _mm256_setzero_ps();
                for n in 0..states {
                    let slot = state.as_mut_ptr().add(n * width + at);
                    let decay = _mm256_loadu_ps(self.decay.as_ptr().add(n * width + at));
                    let enter = _mm256_broadcast_ss(&self.enter[n]);
                    let leave = _mm256_broadcast_ss(&self.leave[n]);
                    let kept = decayed(_mm256_mul_ps(delta, decay));
                    let fed = _mm256_mul_ps(drive, enter);
                    let next = _mm256_fmadd_ps(kept, _mm256_loadu_ps(slot), fed);
                    _mm256_storeu_ps(slot, next);
                    total = _mm256_fmadd_ps(next, leave, total);
                }
                _mm256_storeu_ps(sum.as_mut_ptr().add(at), total);
            }
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn exp(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let shifted = x.mul_add(std::f32::consts::LOG2_E, 12_582_912.0);
    let whole = shifted - 12_582_912.0;
    let rest = whole.mul_add(2.121_944_4e-4, whole.mul_add(-0.693_359_4, x));
    let mut p = 1.987_569_1e-4f32;
    p = p.mul_add(rest, 1.398_199_9e-3);
    p = p.mul_add(rest, 8.333_452e-3);
    p = p.mul_add(rest, 4.166_579_6e-2);
    p = p.mul_add(rest, 1.666_666_5e-1);
    p = p.mul_add(rest, 0.5);
    let p = (p * rest).mul_add(rest, rest + 1.0);
    let exponent = (shifted.to_bits() as i32).wrapping_sub(0x4B40_0000 - 127);
    p * f32::from_bits((exponent as u32) << 23)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let exponent = ((bits >> 23) & 0xff) as i32 - 126;
    let part = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    let small = part < std::f32::consts::FRAC_1_SQRT_2;
    let e = (exponent - i32::from(small)) as f32;
    let m = if small { part + part - 1.0 } else { part - 1.0 };
    let z = m * m;
    let mut p = 7.037_683_6e-2f32;
    for c in [
        -1.151_461e-1,
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_8e-1,
        2.000_071_5e-1,
        -2.499_999_4e-1,
        3.333_333e-1,
    ] {
        p = p.mul_add(m, c);
    }
    let tail = e.mul_add(-2.121_944_4e-4, (p * m).mul_add(z, -0.5 * z));
    e.mul_add(0.693_359_4, m + tail)
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn softplus(x: f32) -> f32 {
    let y = exp(-x.abs());
    let u = 1.0 + y;
    let small = if u == 1.0 { y } else { ln(u) * y / (u - 1.0) };
    x.max(0.0) + small
}

#[inline]
#[target_feature(enable = "avx2,fma")]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + exp(-x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_match_the_plain_definition() {
        if !supported() {
            return;
        }
        for (rows, inputs, outputs, stride) in [(1, 5, 16, 5), (7, 64, 64, 64), (13, 33, 36, 70)] {
            let weight = |o: usize, i: usize| ((o * 31 + i * 17) % 23) as f32 * 0.1 - 1.0;
            let matrix = Matrix::new(inputs, outputs, weight);
            let x: Vec<f32> = (0..rows * stride)
                .map(|i| ((i * 13) % 29) as f32 * 0.05 - 0.7)
                .collect();
            let mut y = vec![0.5; rows * matrix.width()];
            unsafe { matrix.add_product(&x, stride, rows, &mut y) };
            for r in 0..rows {
                for o in 0..outputs {
                    let sum: f32 = (0..inputs).map(|i| x[r * stride + i] * weight(o, i)).sum();
                    assert!((y[r * matrix.width() + o] - 0.5 - sum).abs() < 1e-3);
                }
            }
        }
    }

    #[test]
    fn scan_matches_the_plain_definition() {
        if !supported() {
            return;
        }
        let vary = |i: usize, scale: f32| ((i * 37 % 101) as f32 / 50.0 - 1.0) * scale;
        let (width, states) = (16, 4);
        let delta: Vec<f32> = (0..width).map(|i| vary(i, 0.4).abs() + 0.001).collect();
        let drive: Vec<f32> = (0..width).map(|i| vary(i + 5, 0.3)).collect();
        let decay: Vec<f32> = (0..width * states)
            .map(|i| -(i as f32) * 0.7 - 0.1)
            .collect();
        let enter: Vec<f32> = (0..states).map(|i| vary(i + 9, 1.0)).collect();
        let leave: Vec<f32> = (0..states).map(|i| vary(i + 3, 1.0)).collect();
        let before: Vec<f32> = (0..width * states).map(|i| vary(i + 1, 2.0)).collect();
        let (mut state, mut sum) = (before.clone(), vec![0.0; width]);
        let scan = Scan {
            delta: &delta,
            drive: &drive,
            decay: &decay,
            enter: &enter,
            leave: &leave,
        };
        unsafe { scan.advance(&mut state, &mut sum) };
        for c in 0..width {
            let mut total = 0.0;
            for n in 0..states {
                let at = n * width + c;
                let next = (delta[c] * decay[at]).exp() * before[at] + drive[c] * enter[n];
                assert!((state[at] - next).abs() < 2e-5);
                total += next * leave[n];
            }
            assert!((sum[c] - total).abs() < 5e-5);
        }
    }

    #[test]
    fn curves_match_std() {
        if !supported() {
            return;
        }
        for i in -3000..3000 {
            let x = i as f32 * 0.01;
            unsafe {
                assert!((exp(x) / x.exp() - 1.0).abs() < 1e-6);
                let exact = if x > 20.0 {
                    x
                } else {
                    f64::from(x).exp().ln_1p() as f32
                };
                assert!((softplus(x) - exact).abs() <= 2e-6 * exact.max(1e-3));
            }
        }
    }
}
