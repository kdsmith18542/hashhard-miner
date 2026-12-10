//! Mining backends (one per device) and the work they scan.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// What to hash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Work {
    /// An 80-byte Scrypt header; its nonce field (76..80) is ignored.
    Scrypt { header: [u8; 80] },
    /// A LuckyHash preimage (fields108 || CompactSize || solution) at a height.
    Lucky { preimage: Vec<u8>, height: u64 },
    /// A Pearl job: each unit is mining attempts, not a nonce range.
    Pearl { job: Arc<crate::pearl::PearlJob> },
}

/// One slice of a job for one backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkUnit {
    pub job_id: String,
    pub data: Work,
    /// Share target, big-endian.
    pub target: [u8; 32],
    pub start: u64,
    pub count: u64,
    pub generation: u64,
    /// Extranonce2 for Scrypt (the submit needs it); 0 for LuckyHash.
    pub extra: u64,
}

/// A CPU-confirmed share.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub job_id: String,
    pub generation: u64,
    pub extra: u64,
    pub nonce: u64,
    pub hash: [u8; 32],
    /// Pearl: the share's PlainProof (bincode fixint bytes), already
    /// self-verified. `None` for nonce-based algorithms.
    pub payload: Option<Arc<[u8]>>,
}

/// A device that scans nonce ranges.
pub trait Backend: Send {
    fn name(&self) -> String;
    /// Scan `[start, start + count)` and return CPU-confirmed hits. Returns
    /// within about a second of `stop` being set.
    fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String>;
    /// Hashes per second over the last scan.
    fn hashrate(&self) -> f64;
    /// Nonces per work unit: about a second of work, so hits surface and
    /// stale jobs stop promptly.
    fn chunk(&self) -> u64 {
        CHUNK
    }
    /// Last temperature reading in °C, when the device is watched.
    fn temp(&self) -> Option<i32> {
        None
    }
}

/// Builds the Scrypt header for one extranonce2 (the wire layer owns en1,
/// the coinbase parts and ntime).
pub type HeaderFn = Arc<dyn Fn(u64) -> [u8; 80] + Send + Sync>;

/// Default nonces per work unit (GPU-sized).
pub const CHUNK: u64 = 1 << 20;

/// A pool job, before it is split across devices.
#[derive(Clone)]
pub struct WorkTemplate {
    pub job_id: String,
    pub target: [u8; 32],
    /// Increases with every new job.
    pub generation: u64,
    /// The pool invalidated older jobs: in-flight work stops, old hits drop.
    pub clean: bool,
    pub kind: TemplateKind,
}

#[derive(Clone)]
pub enum TemplateKind {
    Scrypt { header_for: HeaderFn, en2_max: u64 },
    Lucky { preimage: Vec<u8>, height: u64 },
    Pearl { job: Arc<crate::pearl::PearlJob> },
}

/// Where one device is inside the current job.
#[derive(Debug, Clone, Copy)]
struct Cursor {
    generation: u64,
    /// Scrypt: current extranonce2. Lucky: unused.
    en2: u64,
    /// Next nonce to hand out.
    nonce: u64,
}

struct Shared {
    template: Mutex<Option<WorkTemplate>>,
    /// Generation of the newest clean job: hits older than this are stale.
    clean_floor: AtomicU64,
    shutdown: AtomicBool,
    stops: Vec<Arc<AtomicBool>>,
    rates: Mutex<Vec<(String, f64)>>,
    temps: Mutex<Vec<Option<i32>>>,
}

/// Every device mining the current job on disjoint nonce space.
pub struct Rig {
    shared: Arc<Shared>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Rig {
    /// One worker thread per backend; hits go to `tx`.
    #[must_use]
    pub fn start(backends: Vec<Box<dyn Backend>>, tx: Sender<Candidate>) -> Self {
        let n = backends.len() as u64;
        let shared = Arc::new(Shared {
            template: Mutex::new(None),
            clean_floor: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            stops: (0..n).map(|_| Arc::new(AtomicBool::new(false))).collect(),
            rates: Mutex::new(backends.iter().map(|b| (b.name(), 0.0)).collect()),
            temps: Mutex::new(vec![None; backends.len()]),
        });
        let workers = backends
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let (shared, tx) = (shared.clone(), tx.clone());
                std::thread::spawn(move || worker(i as u64, n, b, &shared, &tx))
            })
            .collect();
        Self { shared, workers }
    }

    /// Switch every device to `t`. A clean job stops in-flight scans.
    pub fn set_work(&self, t: WorkTemplate) {
        let (generation, clean) = (t.generation, t.clean);
        *self.shared.template.lock().expect("template lock") = Some(t);
        if clean {
            self.shared
                .clean_floor
                .fetch_max(generation, Ordering::SeqCst);
            for s in &self.shared.stops {
                s.store(true, Ordering::SeqCst);
            }
        }
    }

    /// `(device name, H/s)` per device, from each one's last scan.
    #[must_use]
    pub fn hashrates(&self) -> Vec<(String, f64)> {
        self.shared.rates.lock().expect("rates lock").clone()
    }

    /// Each device's last temperature, in the order of [`Self::hashrates`].
    #[must_use]
    pub fn temps(&self) -> Vec<Option<i32>> {
        self.shared.temps.lock().expect("temps lock").clone()
    }

    /// Stop every device and wait for the workers.
    pub fn stop(self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        for s in &self.shared.stops {
            s.store(true, Ordering::SeqCst);
        }
        for w in self.workers {
            let _ = w.join();
        }
    }
}

/// The next unit for device `i` of `n`, advancing its cursor.
fn next_unit(
    t: &WorkTemplate,
    i: u64,
    n: u64,
    chunk: u64,
    c: &mut Option<Cursor>,
) -> Option<WorkUnit> {
    if c.is_none_or(|c| c.generation != t.generation) {
        let nonce = match t.kind {
            TemplateKind::Scrypt { .. } => 0,
            TemplateKind::Lucky { .. } => ((u128::from(i) << 64) / u128::from(n)) as u64,
            TemplateKind::Pearl { .. } => 0,
        };
        *c = Some(Cursor {
            generation: t.generation,
            en2: i,
            nonce,
        });
    }
    let cur = c.as_mut().expect("cursor set");
    let (data, extra, start, count) = match &t.kind {
        TemplateKind::Scrypt {
            header_for,
            en2_max,
        } => {
            if cur.nonce >= 1 << 32 {
                cur.en2 += n;
                cur.nonce = 0;
            }
            if cur.en2 >= *en2_max {
                return None; // this device's extranonce space is spent
            }
            (
                Work::Scrypt {
                    header: header_for(cur.en2),
                },
                cur.en2,
                cur.nonce,
                chunk.min((1 << 32) - cur.nonce),
            )
        }
        TemplateKind::Lucky { preimage, height } => {
            let end = ((u128::from(i + 1) << 64) / u128::from(n)).min(u128::from(u64::MAX)) as u64;
            if cur.nonce >= end || end - cur.nonce < chunk {
                return None;
            }
            (
                Work::Lucky {
                    preimage: preimage.clone(),
                    height: *height,
                },
                0,
                cur.nonce,
                chunk,
            )
        }
        // Attempts draw fresh random matrices: no space to split or spend.
        TemplateKind::Pearl { job } => (Work::Pearl { job: job.clone() }, 0, cur.nonce, 1),
    };
    cur.nonce += count;
    Some(WorkUnit {
        job_id: t.job_id.clone(),
        data,
        target: t.target,
        start,
        count,
        generation: t.generation,
        extra,
    })
}

fn worker(i: u64, n: u64, mut b: Box<dyn Backend>, sh: &Shared, tx: &Sender<Candidate>) {
    let stop = &sh.stops[i as usize];
    let mut cursor = None;
    while !sh.shutdown.load(Ordering::SeqCst) {
        let unit = {
            let t = sh.template.lock().expect("template lock");
            t.as_ref()
                .and_then(|t| next_unit(t, i, n, b.chunk().max(1), &mut cursor))
        };
        let Some(unit) = unit else {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        };
        // Reset before scanning, then skip if a clean job landed meanwhile.
        stop.store(false, Ordering::SeqCst);
        if unit.generation < sh.clean_floor.load(Ordering::SeqCst) {
            continue;
        }
        match b.scan(&unit, stop) {
            Ok(hits) => {
                let floor = sh.clean_floor.load(Ordering::SeqCst);
                for h in hits.into_iter().filter(|h| h.generation >= floor) {
                    let _ = tx.send(h);
                }
            }
            Err(e) => {
                crate::report::log("error", &format!("{}: {e}", b.name()));
                std::thread::sleep(Duration::from_secs(1));
            }
        }
        sh.rates.lock().expect("rates lock")[i as usize].1 = b.hashrate();
        sh.temps.lock().expect("temps lock")[i as usize] = b.temp();
    }
}

#[cfg(test)]
mod rig_tests {
    use super::*;
    use std::sync::atomic::Ordering;
    use std::sync::mpsc::channel;
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    /// Waits until stopped (or 100 ms), records its unit, returns one hit
    /// carrying the unit's generation.
    struct Fake {
        seen: Arc<Mutex<Vec<WorkUnit>>>,
    }

    impl Backend for Fake {
        fn name(&self) -> String {
            "fake".into()
        }
        fn scan(&mut self, w: &WorkUnit, stop: &AtomicBool) -> Result<Vec<Candidate>, String> {
            self.seen.lock().unwrap().push(w.clone());
            let t = Instant::now();
            while !stop.load(Ordering::Relaxed) && t.elapsed() < Duration::from_millis(100) {
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(vec![Candidate {
                job_id: w.job_id.clone(),
                generation: w.generation,
                extra: w.extra,
                nonce: w.start,
                hash: [0; 32],
                payload: None,
            }])
        }
        fn hashrate(&self) -> f64 {
            1.0
        }
    }

    fn lucky(gen: u64, clean: bool) -> WorkTemplate {
        WorkTemplate {
            job_id: format!("j{gen}"),
            target: [0xff; 32],
            generation: gen,
            clean,
            kind: TemplateKind::Lucky {
                preimage: vec![1, 2, 3],
                height: 5,
            },
        }
    }

    type Seen = Arc<Mutex<Vec<WorkUnit>>>;

    fn fakes(n: usize) -> (Vec<Box<dyn Backend>>, Seen) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let v = (0..n)
            .map(|_| Box::new(Fake { seen: seen.clone() }) as Box<dyn Backend>)
            .collect();
        (v, seen)
    }

    #[test]
    fn stale_candidates_are_dropped_on_clean_job() {
        let (backends, _) = fakes(2);
        let (tx, rx) = channel();
        let rig = Rig::start(backends, tx);
        rig.set_work(lucky(1, true));
        std::thread::sleep(Duration::from_millis(30)); // gen-1 scans in flight
        rig.set_work(lucky(2, true));
        let mut got = Vec::new();
        let t = Instant::now();
        while t.elapsed() < Duration::from_millis(400) {
            if let Ok(c) = rx.recv_timeout(Duration::from_millis(20)) {
                got.push(c);
            }
        }
        rig.stop();
        assert!(
            got.iter().any(|c| c.generation == 2),
            "gen 2 never mined: {got:?}"
        );
        assert!(
            got.iter().all(|c| c.generation != 1),
            "stale gen-1 hit leaked: {got:?}"
        );
    }

    #[test]
    fn devices_get_disjoint_lucky_ranges() {
        let (backends, seen) = fakes(3);
        let (tx, _rx) = channel();
        let rig = Rig::start(backends, tx);
        rig.set_work(lucky(1, true));
        std::thread::sleep(Duration::from_millis(350));
        rig.stop();
        let units = seen.lock().unwrap().clone();
        assert!(units.len() >= 6, "{}", units.len());
        for (i, a) in units.iter().enumerate() {
            assert_eq!(a.count, 1 << 20);
            for b in &units[i + 1..] {
                let overlap = a.start < b.start + b.count && b.start < a.start + a.count;
                assert!(!overlap, "{} and {} overlap", a.start, b.start);
            }
        }
    }

    #[test]
    fn devices_get_disjoint_scrypt_extranonces() {
        let (backends, seen) = fakes(3);
        let (tx, _rx) = channel();
        let rig = Rig::start(backends, tx);
        let header_for: HeaderFn = Arc::new(|en2| {
            let mut h = [0u8; 80];
            h[..8].copy_from_slice(&en2.to_le_bytes());
            h
        });
        rig.set_work(WorkTemplate {
            job_id: "s".into(),
            target: [0xff; 32],
            generation: 1,
            clean: true,
            kind: TemplateKind::Scrypt {
                header_for,
                en2_max: u64::from(u32::MAX),
            },
        });
        std::thread::sleep(Duration::from_millis(350));
        rig.stop();
        let units = seen.lock().unwrap().clone();
        assert!(units.len() >= 6);
        for (i, a) in units.iter().enumerate() {
            let Work::Scrypt { header } = &a.data else {
                panic!("lucky work")
            };
            assert_eq!(
                &header[..8],
                &a.extra.to_le_bytes(),
                "header built for its en2"
            );
            for b in &units[i + 1..] {
                let same_en2 = a.extra == b.extra;
                let overlap = a.start < b.start + b.count && b.start < a.start + a.count;
                assert!(
                    !(same_en2 && overlap),
                    "en2 {} range {} reused",
                    a.extra,
                    a.start
                );
            }
        }
        // Three devices start on three different extranonces.
        let mut first: Vec<u64> = units.iter().take(3).map(|u| u.extra).collect();
        first.sort_unstable();
        first.dedup();
        assert_eq!(first.len(), 3);
    }

    #[test]
    fn units_use_each_backends_chunk() {
        struct Small(Arc<Mutex<Vec<WorkUnit>>>);
        impl Backend for Small {
            fn name(&self) -> String {
                "small".into()
            }
            fn scan(&mut self, w: &WorkUnit, _s: &AtomicBool) -> Result<Vec<Candidate>, String> {
                self.0.lock().unwrap().push(w.clone());
                std::thread::sleep(Duration::from_millis(5));
                Ok(vec![])
            }
            fn hashrate(&self) -> f64 {
                0.0
            }
            fn chunk(&self) -> u64 {
                1000
            }
        }
        let seen: Seen = Arc::default();
        let (tx, _rx) = channel();
        let rig = Rig::start(vec![Box::new(Small(seen.clone())) as Box<dyn Backend>], tx);
        rig.set_work(lucky(1, true));
        std::thread::sleep(Duration::from_millis(100));
        rig.stop();
        let units = seen.lock().unwrap().clone();
        assert!(units.len() >= 3);
        assert!(units.iter().all(|u| u.count == 1000));
        assert_eq!(units[1].start, units[0].start + 1000, "consecutive chunks");
    }

    #[test]
    fn the_rig_reports_each_devices_temperature() {
        // The 30 s status line shows a device's last temperature reading.
        struct Warm;
        impl Backend for Warm {
            fn name(&self) -> String {
                "warm".into()
            }
            fn scan(&mut self, _w: &WorkUnit, _s: &AtomicBool) -> Result<Vec<Candidate>, String> {
                std::thread::sleep(Duration::from_millis(5));
                Ok(vec![])
            }
            fn hashrate(&self) -> f64 {
                1.0
            }
            fn temp(&self) -> Option<i32> {
                Some(66)
            }
        }
        let (mut backends, _) = fakes(1);
        backends.push(Box::new(Warm));
        let (tx, _rx) = channel();
        let rig = Rig::start(backends, tx);
        rig.set_work(lucky(1, true));
        std::thread::sleep(Duration::from_millis(250));
        let temps = rig.temps();
        rig.stop();
        assert_eq!(temps, vec![None, Some(66)]);
    }

    #[test]
    fn hashrates_name_every_device() {
        let (backends, _) = fakes(2);
        let (tx, _rx) = channel();
        let rig = Rig::start(backends, tx);
        rig.set_work(lucky(1, true));
        std::thread::sleep(Duration::from_millis(250));
        let rates = rig.hashrates();
        rig.stop();
        assert_eq!(rates.len(), 2);
        assert!(rates.iter().all(|(n, r)| n == "fake" && *r == 1.0));
    }
}
