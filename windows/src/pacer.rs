const FIRST_MARGIN_MS: usize = 15;
const LAST_MARGIN_MS: usize = 80;
const SPILL_MS: usize = 80;

pub struct Pacer {
    per_ms: usize,
    margin_ms: usize,
    level: Option<f64>,
}

pub struct Pace {
    pub silence: usize,
    pub adjust: f64,
    pub spill: bool,
}

impl Pacer {
    pub fn new(rate: usize) -> Self {
        Self {
            per_ms: rate / 1000,
            margin_ms: FIRST_MARGIN_MS,
            level: None,
        }
    }

    pub fn margin_ms(&self) -> usize {
        self.margin_ms
    }

    pub fn next(&mut self, fill: usize) -> Pace {
        let mut silence = 0;
        if fill == 0 {
            if self.level.is_some() {
                self.margin_ms = (self.margin_ms + 5).min(LAST_MARGIN_MS);
            }
            silence = self.margin_ms * self.per_ms;
            self.level = Some(silence as f64);
        }
        let target = (self.margin_ms * self.per_ms) as f64;
        let level = self.level.get_or_insert(target);
        *level += 0.1 * ((fill + silence) as f64 - *level);
        Pace {
            silence,
            adjust: 0.1 * (target - *level) / (self.per_ms * 1000) as f64,
            spill: fill > (self.margin_ms + SPILL_MS) * self.per_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn simulate(drift: f64, jitter: usize) -> (usize, usize, usize) {
        let (mut pacer, mut fill, mut gaps, mut spills, mut peak) =
            (Pacer::new(48000), 0.0f64, 0, 0, 0);
        for step in 0..180_000usize {
            let late = if jitter > 0 { step * 7919 % jitter } else { 0 } as f64;
            let before = (fill - late).max(0.0);
            let pace = pacer.next(before as usize);
            gaps += usize::from(pace.silence > 0);
            spills += usize::from(pace.spill);
            fill = before + late.min(fill) + pace.silence as f64;
            fill += 1920.0 * (1.0 + pace.adjust.clamp(-0.004, 0.004));
            if step > 1000 {
                peak = peak.max(fill as usize);
            }
            fill = (fill - 1920.0 * (1.0 + drift)).max(0.0);
        }
        (gaps, spills, peak)
    }

    #[test]
    fn two_hours_of_clock_drift_cause_no_gaps_or_growth() {
        for drift in [-300e-6, -50e-6, 0.0, 50e-6, 300e-6] {
            let (gaps, spills, peak) = simulate(drift, 300);
            assert_eq!((gaps, spills), (1, 0), "drift {drift}");
            assert!(peak < 1920 + 40 * 48, "drift {drift}: {peak}");
        }
    }

    #[test]
    fn margin_grows_when_steps_arrive_late() {
        let mut pacer = Pacer::new(48000);
        pacer.next(0);
        pacer.next(0);
        assert_eq!(pacer.margin_ms(), 20);
        for _ in 0..100 {
            pacer.next(0);
        }
        assert_eq!(pacer.margin_ms(), LAST_MARGIN_MS);
    }
}
