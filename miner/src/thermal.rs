//! Temperature guard: a backend wrapper that pauses a device above
//! `--max-temp` and resumes 5 °C below it.

use crate::backend::{Backend, Candidate, WorkUnit};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Returns °C; 0 or less means "unknown".
pub type TempReader = Box<dyn FnMut() -> i32 + Send>;

/// Resume this many degrees under the limit.
pub const HYSTERESIS: i32 = 5;

/// GPU temperature (AMD hwmon or `nvidia-smi`, first card).
pub fn gpu_reader() -> TempReader {
    #[cfg(feature = "opencl")]
    {
        Box::new(lm_miner::gpu::read_gpu_temp_c)
    }
    #[cfg(not(feature = "opencl"))]
    {
        // The CPU build has no GPU backends: the temperature is unknown.
        Box::new(|| 0)
    }
}

/// CPU package temperature (Linux sensors; unknown elsewhere).
pub fn cpu_reader() -> TempReader {
    Box::new(lm_miner::thermal::read_temp_c)
}

pub struct Guarded {
    inner: Box<dyn Backend>,
    max: i32,
    read: TempReader,
    poll: Duration,
    last: Option<i32>,
    /// When the sensor was last read: at most one read per `poll`.
    read_at: Option<Instant>,
    reads: usize,
    warned: bool,
}

impl Guarded {
    #[must_use]
    pub fn new(inner: Box<dyn Backend>, max: i32, read: TempReader, poll: Duration) -> Self {
        Self {
            inner,
            max,
            read,
            poll,
            last: None,
            read_at: None,
            reads: 0,
            warned: false,
        }
    }

    fn read(&mut self) -> Option<i32> {
        self.reads += 1;
        self.read_at = Some(Instant::now());
        let t = (self.read)();
        self.last = (t > 0).then_some(t);
        self.last
    }

    /// Last known temperature.
    #[must_use]
    pub fn temp(&self) -> Option<i32> {
        self.last
    }

    #[must_use]
    pub fn reads(&self) -> usize {
        self.reads
    }

    #[must_use]
    pub fn warned_unknown(&self) -> bool {
        self.warned
    }
}

impl Backend for Guarded {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn temp(&self) -> Option<i32> {
        self.last
    }

    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
        // Reading spawns nvidia-smi or walks hwmon: once per poll is plenty.
        let fresh = self.read_at.is_some_and(|t| t.elapsed() < self.poll);
        let temp = if fresh { self.last } else { self.read() };
        match temp {
            None => {
                if !self.warned {
                    self.warned = true;
                    crate::report::log(
                        "warning",
                        &format!(
                            "{}: temperature unknown, --max-temp guard is off",
                            self.name()
                        ),
                    );
                }
            }
            Some(t) if t > self.max => {
                crate::report::log(
                    "thermal",
                    &format!("{}: {t}°C > {}°C, pausing", self.name(), self.max),
                );
                loop {
                    if stop.load(Ordering::SeqCst) {
                        return Ok(Vec::new());
                    }
                    std::thread::sleep(self.poll);
                    match self.read() {
                        Some(t) if t > self.max - HYSTERESIS => {}
                        _ => break,
                    }
                }
                let now = self.last.map_or("unknown".into(), |t| format!("{t}°C"));
                crate::report::log(
                    "thermal",
                    &format!("{}: cooled to {now}, resuming", self.name()),
                );
            }
            Some(_) => {}
        }
        self.inner.scan(w, stop)
    }

    fn hashrate(&self) -> f64 {
        self.inner.hashrate()
    }

    fn chunk(&self) -> u64 {
        self.inner.chunk()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{Backend, Candidate, Work, WorkUnit};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;

    struct Count(Arc<AtomicUsize>);
    impl Backend for Count {
        fn name(&self) -> String {
            "dev".into()
        }
        fn scan(&mut self, _w: &WorkUnit, _s: &AtomicBool) -> Result<Vec<Candidate>, String> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(vec![])
        }
        fn hashrate(&self) -> f64 {
            5.0
        }
    }

    fn unit() -> WorkUnit {
        WorkUnit {
            job_id: "j".into(),
            data: Work::Scrypt { header: [0; 80] },
            target: [0; 32],
            start: 0,
            count: 1,
            generation: 1,
            extra: 0,
        }
    }

    fn reader(seq: Vec<i32>) -> TempReader {
        let mut i = 0;
        Box::new(move || {
            let t = seq[i.min(seq.len() - 1)];
            i += 1;
            t
        })
    }

    #[test]
    fn guard_pauses_above_max_and_resumes_below_hysteresis() {
        let scans = Arc::new(AtomicUsize::new(0));
        // 90 hot -> 78 still above 80-5 -> 74 resumes.
        let mut g = Guarded::new(
            Box::new(Count(scans.clone())),
            80,
            reader(vec![90, 78, 74, 74]),
            Duration::from_millis(1),
        );
        g.scan(&unit(), &AtomicBool::new(false)).unwrap();
        assert_eq!(scans.load(Ordering::SeqCst), 1);
        assert_eq!(g.reads(), 3, "read until cool enough");
        assert_eq!(g.temp(), Some(74));
        assert_eq!(g.hashrate(), 5.0);
    }

    #[test]
    fn guard_returns_empty_when_stopped_while_hot() {
        let scans = Arc::new(AtomicUsize::new(0));
        let mut g = Guarded::new(
            Box::new(Count(scans.clone())),
            80,
            reader(vec![95]),
            Duration::from_millis(1),
        );
        let hits = g.scan(&unit(), &AtomicBool::new(true)).unwrap();
        assert!(hits.is_empty());
        assert_eq!(scans.load(Ordering::SeqCst), 0, "no hashing while hot");
    }

    #[test]
    fn guard_reads_at_most_once_per_poll() {
        let scans = Arc::new(AtomicUsize::new(0));
        let mut g = Guarded::new(
            Box::new(Count(scans.clone())),
            80,
            reader(vec![60]),
            Duration::from_secs(3600),
        );
        for _ in 0..5 {
            g.scan(&unit(), &AtomicBool::new(false)).unwrap();
        }
        assert_eq!(scans.load(Ordering::SeqCst), 5);
        assert_eq!(g.reads(), 1, "nvidia-smi must not run on every scan");
    }

    #[test]
    fn unknown_temperature_mines_unguarded() {
        let scans = Arc::new(AtomicUsize::new(0));
        let mut g = Guarded::new(
            Box::new(Count(scans.clone())),
            80,
            reader(vec![0]),
            Duration::from_millis(1),
        );
        g.scan(&unit(), &AtomicBool::new(false)).unwrap();
        g.scan(&unit(), &AtomicBool::new(false)).unwrap();
        assert_eq!(scans.load(Ordering::SeqCst), 2);
        assert_eq!(g.temp(), None);
        assert!(g.warned_unknown());
    }
}
