pub struct Aligner {
    latency: u64,
    delay: u64,
    base: Option<u64>,
    read: u64,
}

impl Aligner {
    pub fn new(latency: usize, delay: usize) -> Self {
        Self {
            latency: latency as u64,
            delay: delay as u64,
            base: None,
            read: 0,
        }
    }

    pub fn start(&mut self, position: u64) -> bool {
        let starting = self.base.is_none();
        if starting {
            self.base = Some(position);
            self.read = 0;
        }
        starting
    }

    pub fn stop(&mut self) {
        self.base = None;
    }

    pub fn settled(&self, position: u64) -> bool {
        self.base
            .is_some_and(|base| position >= base + self.latency)
    }

    pub fn wants(&self, position: u64) -> bool {
        self.settled(position)
    }

    pub fn take(&mut self, position: u64, mut pop: impl FnMut() -> Option<f32>) -> f32 {
        let Some(base) = self.base else {
            return f32::NAN;
        };
        let Some(wanted) = (position + self.delay).checked_sub(base + self.latency) else {
            return f32::NAN;
        };
        while self.read < wanted {
            if pop().is_none() {
                return f32::NAN;
            }
            self.read += 1;
        }
        match pop() {
            Some(value) => {
                self.read += 1;
                if self.settled(position) {
                    value
                } else {
                    f32::NAN
                }
            }
            None => f32::NAN,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn late_audio_is_dropped_so_timing_never_slips() {
        let (latency, delay) = (100, 20);
        let mut aligner = Aligner::new(latency, delay);
        aligner.start(1000);
        let mut queue: VecDeque<f32> = VecDeque::new();
        let mut made = 0;
        for position in 1000..3000u64 {
            let stalled = (1500..1700).contains(&position);
            while !stalled && made < position - 1000 {
                queue.push_back(made as f32);
                made += 1;
            }
            let value = aligner.take(position, || queue.pop_front());
            let source = position as i64 - 1000 - latency as i64;
            if source < 0 {
                assert!(value.is_nan());
            } else if !value.is_nan() {
                assert_eq!(value as i64, source + delay as i64);
            }
            assert!(value.is_nan() || source >= 0);
            if position > 1705 {
                assert!(!value.is_nan(), "{position}");
            }
        }
    }
}
