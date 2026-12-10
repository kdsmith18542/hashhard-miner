//! Commands: mine, bench, kat, autotune, list-devices.

use crate::backend::{Backend, Rig, Work, WorkUnit};
use crate::cli::{select_devices, Args, DeviceSpec, GpuInfo};
use crate::hex::unhex;
use crate::lucky::{self, cpu::LuckyCpu};
use crate::report::{status_json, status_line, Reporter};
use crate::scrypt::{self, cpu::ScryptCpu};
use crate::thermal::{cpu_reader, gpu_reader, Guarded};
use crate::wire::{run_pools, Algo, PoolConfig};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// True in the GPU build.
pub const OPENCL: bool = cfg!(feature = "opencl");

/// Seconds between status lines.
const STATUS_EVERY: Duration = Duration::from_secs(30);

/// Every CUDA device (Pearl); empty without the `cuda` feature or driver.
#[must_use]
pub fn cuda_devices() -> Vec<crate::pearl::CudaInfo> {
    #[cfg(feature = "cuda")]
    {
        crate::pearl::cuda::cuda_devices().unwrap_or_default()
    }
    #[cfg(not(feature = "cuda"))]
    {
        Vec::new()
    }
}

/// Every OpenCL GPU (empty in the CPU build).
#[must_use]
pub fn gpus() -> Vec<GpuInfo> {
    #[cfg(feature = "opencl")]
    {
        scrypt::opencl::list_devices()
    }
    #[cfg(not(feature = "opencl"))]
    {
        Vec::new()
    }
}

fn cores() -> usize {
    std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get)
}

/// CPU thread count the default CPU fallback would use (for `device` rows).
#[must_use]
pub fn cpu_threads() -> usize {
    cores()
}

/// One backend per selected device, wrapped by the thermal guard when asked.
/// `--max-temp` can read only the first GPU's temperature (lm-miner's reader
/// at the pinned rev), so with several GPUs it would guard every card on
/// card 0's reading. Refuse rather than leave a hot card unguarded.
fn thermal_check(max_temp: Option<i32>, gpus: usize) -> Result<(), String> {
    if max_temp.is_some() && gpus > 1 {
        return Err(format!(
            "--max-temp reads only the first GPU's temperature, and {gpus} GPUs are selected: \
             run one miner per card (--device N, see --list-devices), or drop --max-temp"
        ));
    }
    Ok(())
}

pub fn build_backends(a: &Args, algo: Algo) -> Result<Vec<Box<dyn Backend>>, String> {
    if algo == Algo::Pearlhash {
        return pearl_backends(a);
    }
    if (a.gpu || !a.devices.is_empty()) && !OPENCL {
        return Err(
            "this is the CPU-only build (hashhard-miner-cpu): download hashhard-miner for GPUs"
                .into(),
        );
    }
    let specs = select_devices(a, &gpus(), cores())?;
    thermal_check(
        a.max_temp,
        specs
            .iter()
            .filter(|s| matches!(s, DeviceSpec::Gpu(_)))
            .count(),
    )?;
    let mut out: Vec<Box<dyn Backend>> = Vec::new();
    for spec in specs {
        let (b, reader): (Box<dyn Backend>, _) = match (spec, algo) {
            (DeviceSpec::Cpu { threads }, Algo::Scrypt) => {
                (Box::new(ScryptCpu::new(threads)), cpu_reader())
            }
            (_, Algo::Pearlhash) => unreachable!("Pearl devices are built by pearl_backends"),
            (DeviceSpec::Cpu { threads }, Algo::Luckyhash) => {
                (Box::new(LuckyCpu::new(threads)), cpu_reader())
            }
            (DeviceSpec::Gpu(g), algo) => (open_gpu(a, &g, algo)?, gpu_reader()),
        };
        out.push(match a.max_temp {
            Some(max) => Box::new(Guarded::new(b, max, reader, Duration::from_secs(2))),
            None => b,
        });
    }
    Ok(out)
}

#[cfg(feature = "opencl")]
fn open_gpu(a: &Args, g: &GpuInfo, algo: Algo) -> Result<Box<dyn Backend>, String> {
    use crate::scrypt::gpu::{ScryptGpuBackend, Tune};
    Ok(match algo {
        Algo::Pearlhash => return Err("Pearl runs on CUDA, not OpenCL".into()),
        Algo::Scrypt => {
            let tune = Tune {
                work_group: 64,
                lookup_gap: a.lookup_gap.unwrap_or(8),
            };
            Box::new(ScryptGpuBackend::open(
                g.index,
                a.gpu_threads.unwrap_or(7680),
                tune,
            )?)
        }
        Algo::Luckyhash => Box::new(lucky::gpu::LuckyGpu::open(
            g.platform,
            g.device,
            a.gpu_batch.unwrap_or(512),
        )?),
    })
}

#[cfg(not(feature = "opencl"))]
fn open_gpu(_a: &Args, _g: &GpuInfo, _algo: Algo) -> Result<Box<dyn Backend>, String> {
    Err("this is the CPU-only build (hashhard-miner-cpu)".into())
}

/// Ctrl-C sets the returned flag (installed once per process).
#[must_use]
pub fn stop_on_ctrl_c() -> Arc<AtomicBool> {
    let stop = Arc::new(AtomicBool::new(false));
    let s = stop.clone();
    if let Err(e) = ctrlc::set_handler(move || s.store(true, Ordering::SeqCst)) {
        crate::report::log("warning", &format!("Ctrl-C handler: {e}"));
    }
    stop
}

/// Mine until Ctrl-C.
pub fn mine(a: &Args) -> Result<(), String> {
    let algo = a.algo.ok_or("--algo is required")?;
    let backends = build_backends(a, algo)?;
    let report = Arc::new(Reporter::new(a.json));
    for b in &backends {
        report.info(&format!("device: {}", b.name()));
    }
    let (tx, rx) = channel();
    let rig = Arc::new(Rig::start(backends, tx));
    let stop = stop_on_ctrl_c();
    let ticker = {
        let (rig, report, stop) = (rig.clone(), report.clone(), stop.clone());
        std::thread::spawn(move || {
            let mut last = Instant::now();
            while !stop.load(Ordering::SeqCst) {
                std::thread::sleep(Duration::from_millis(200));
                if last.elapsed() < STATUS_EVERY {
                    continue;
                }
                last = Instant::now();
                let temps = rig.temps();
                for (i, (name, rate)) in rig.hashrates().into_iter().enumerate() {
                    let (acc, rej) = (report.accepted(), report.rejected());
                    let temp = temps.get(i).copied().flatten();
                    if report.json() {
                        println!("{}", status_json(&name, rate, acc, rej, temp));
                    } else {
                        println!("{}", status_line(&name, rate, acc, rej, temp));
                    }
                }
            }
        })
    };
    let cfg = PoolConfig {
        pools: a.pools.clone(),
        user: a.user.clone(),
        pass: a.pass.clone(),
        algo,
        silence: crate::wire::DEFAULT_SILENCE,
        failback: crate::wire::DEFAULT_FAILBACK,
    };
    run_pools(&cfg, &rig, &rx, &report, &stop);
    let _ = ticker.join();
    if let Ok(rig) = Arc::try_unwrap(rig) {
        rig.stop();
    }
    report.info(&format!(
        "stopped: {} accepted, {} rejected",
        report.accepted(),
        report.rejected()
    ));
    Ok(())
}

/// Work with an impossible target, for timing.
fn bench_unit(algo: Algo, start: u64, count: u64) -> WorkUnit {
    let data = match algo {
        Algo::Scrypt => Work::Scrypt { header: [7u8; 80] },
        Algo::Luckyhash => Work::Lucky {
            preimage: vec![7u8; lucky::FIELDS_LEN + 1],
            height: 1,
        },
        Algo::Pearlhash => Work::Pearl {
            job: Arc::new(crate::pearl::PearlJob {
                job_id: "bench".into(),
                header: crate::pearl::reference::kat_header(),
                height: 1,
                target: [0u8; 32],
            }),
        },
    };
    WorkUnit {
        job_id: "bench".into(),
        data,
        target: [0u8; 32],
        start,
        count,
        generation: 1,
        extra: 0,
    }
}

/// Hash rate of every selected device over ~`secs` each.
pub fn bench(a: &Args, secs: u64) -> Result<Vec<(String, f64)>, String> {
    let algo = a.algo.ok_or("--algo is required")?;
    let never = AtomicBool::new(false);
    let mut out = Vec::new();
    for mut b in build_backends(a, algo)? {
        // Warm-up, which also gives the backend its first rate.
        b.scan(&bench_unit(algo, 0, b.chunk().min(4096)), &never)?;
        if algo == Algo::Pearlhash {
            // Pearl has no nonces: sum each scan's work (rate × its time).
            let (t0, mut work) = (Instant::now(), 0f64);
            while t0.elapsed() < Duration::from_secs(secs) {
                let t = Instant::now();
                b.scan(&bench_unit(algo, 0, 1), &never)?;
                work += b.hashrate() * t.elapsed().as_secs_f64();
            }
            out.push((b.name(), work / t0.elapsed().as_secs_f64()));
            continue;
        }
        // Scrypt nonces are 32-bit: keep every unit inside that space so
        // each counted nonce is really hashed.
        let space = match algo {
            Algo::Scrypt => 1u64 << 32,
            Algo::Luckyhash | Algo::Pearlhash => u64::MAX,
        };
        let (t0, mut done, mut start) = (Instant::now(), 0u64, 0u64);
        while t0.elapsed() < Duration::from_secs(secs) {
            let n = b.chunk().min(space);
            if start + n > space {
                start = 0;
            }
            b.scan(&bench_unit(algo, start, n), &never)?;
            done += n;
            start += n;
        }
        let rate = done as f64 / t0.elapsed().as_secs_f64();
        out.push((b.name(), rate));
    }
    Ok(out)
}

/// One device's known-answer result, for both text and `kat` events.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KatResult {
    pub device: String,
    pub passed: bool,
    pub detail: String,
}

/// Known answers on every selected device: each must find exactly the
/// known nonce of a real block near it. Returns one result per device.
pub fn kat(a: &Args) -> Result<Vec<KatResult>, String> {
    let algo = a.algo.ok_or("--algo is required")?;
    if algo == Algo::Pearlhash {
        return pearl_kat(a);
    }
    let (data, target, nonce) = match algo {
        Algo::Pearlhash => unreachable!("handled above"),
        Algo::Scrypt => {
            let h: [u8; 80] = unhex(scrypt::GENESIS_HEADER)?
                .try_into()
                .map_err(|_| "genesis length")?;
            (
                Work::Scrypt { header: h },
                scrypt::pow_hash(&h),
                scrypt::GENESIS_NONCE,
            )
        }
        Algo::Luckyhash => (
            Work::Lucky {
                preimage: lucky::preimage(lucky::KAT1_FIELDS)?,
                height: lucky::KAT1_HEIGHT,
            },
            lucky::kat1_target(),
            lucky::KAT1_NONCE,
        ),
    };
    let never = AtomicBool::new(false);
    let mut out = Vec::new();
    for mut b in build_backends(a, algo)? {
        let device = b.name();
        let w = WorkUnit {
            job_id: "kat".into(),
            data: data.clone(),
            target,
            start: nonce - 1000,
            count: 2000,
            generation: 1,
            extra: 0,
        };
        let found: Vec<u64> = b.scan(&w, &never)?.into_iter().map(|c| c.nonce).collect();
        let (passed, detail) = if found == vec![nonce] {
            (true, "known-answer test passed".to_string())
        } else {
            (
                false,
                format!("known-answer test FAILED: found {found:?}, want [{nonce}]"),
            )
        };
        out.push(KatResult {
            device,
            passed,
            detail,
        });
    }
    Ok(out)
}

/// Pearl mines on NVIDIA GPUs through CUDA.
#[cfg(not(feature = "cuda"))]
fn pearl_backends(_a: &Args) -> Result<Vec<Box<dyn Backend>>, String> {
    Err(NO_CUDA.into())
}

#[cfg(not(feature = "cuda"))]
fn pearl_kat(_a: &Args) -> Result<Vec<KatResult>, String> {
    Err(NO_CUDA.into())
}

#[cfg(not(feature = "cuda"))]
const NO_CUDA: &str =
    "this build has no CUDA support: Pearl needs the NVIDIA (CUDA) build of hashhard-miner";

/// CUDA ordinals for Pearl: every device, or the `--device N` ones.
#[cfg(feature = "cuda")]
fn pearl_ordinals(a: &Args) -> Result<Vec<(usize, String)>, String> {
    if a.cpu {
        return Err("Pearl runs on NVIDIA GPUs only: drop --cpu".into());
    }
    let devs = crate::pearl::cuda::cuda_devices()?;
    if devs.is_empty() {
        return Err("no CUDA devices found: Pearl needs an NVIDIA GPU".into());
    }
    if a.devices.is_empty() {
        return Ok(devs.into_iter().map(|d| (d.ordinal, d.name)).collect());
    }
    a.devices
        .iter()
        .map(|s| {
            let o: usize = s.parse().map_err(|_| {
                format!("--device {s}: for pearlhash use a CUDA index from --list-devices")
            })?;
            devs.iter()
                .find(|d| d.ordinal == o)
                .map(|d| (o, d.name.clone()))
                .ok_or_else(|| format!("--device {o}: no such CUDA device (see --list-devices)"))
        })
        .collect()
}

#[cfg(feature = "cuda")]
fn pearl_backends(a: &Args) -> Result<Vec<Box<dyn Backend>>, String> {
    let dims = a.pearl_dims.unwrap_or(crate::pearl::DEFAULT_DIMS);
    let ords = pearl_ordinals(a)?;
    thermal_check(a.max_temp, ords.len())?;
    let mut out: Vec<Box<dyn Backend>> = Vec::new();
    for (o, _) in ords {
        let b: Box<dyn Backend> = Box::new(crate::pearl::gpu::PearlGpu::open(o, dims)?);
        out.push(match a.max_temp {
            Some(max) => Box::new(Guarded::new(b, max, gpu_reader(), Duration::from_secs(2))),
            None => b,
        });
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
fn pearl_kat(a: &Args) -> Result<Vec<KatResult>, String> {
    Ok(pearl_ordinals(a)?
        .into_iter()
        .map(|(o, name)| {
            let (passed, detail) = match crate::pearl::gpu::kat(o) {
                Ok(d) => (true, d),
                Err(e) => (false, format!("known-answer test FAILED: {e}")),
            };
            KatResult {
                device: format!("cuda{o} {name}"),
                passed,
                detail,
            }
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "cuda"))]
    #[test]
    fn pearlhash_without_cuda_feature_is_a_clear_error() {
        let a = Args {
            algo: Some(Algo::Pearlhash),
            gpu: true,
            ..Args::default()
        };
        let e = build_backends(&a, Algo::Pearlhash)
            .err()
            .expect("no CUDA build");
        assert!(e.contains("no CUDA support"), "{e}");
    }

    fn cpu(algo: Algo) -> Args {
        Args {
            algo: Some(algo),
            cpu: true,
            threads: Some(2),
            ..Args::default()
        }
    }

    #[test]
    fn max_temp_refuses_more_than_one_gpu() {
        assert!(thermal_check(None, 4).is_ok());
        assert!(thermal_check(Some(80), 0).is_ok());
        assert!(thermal_check(Some(80), 1).is_ok());
        let e = thermal_check(Some(80), 2).unwrap_err();
        assert!(e.contains("--device"), "{e}");
    }

    #[test]
    fn kat_passes_on_cpu_for_both_algorithms() {
        for algo in [Algo::Scrypt, Algo::Luckyhash] {
            let rows = kat(&cpu(algo)).unwrap();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].device, "cpu x2");
            assert!(rows[0].passed);
            assert_eq!(rows[0].detail, "known-answer test passed");
        }
    }

    #[test]
    fn bench_reports_a_rate_per_device() {
        let r = bench(&cpu(Algo::Scrypt), 1).unwrap();
        assert_eq!(r.len(), 1);
        // Two CPU threads cannot reach 1 MH/s of Scrypt: a larger figure
        // means nonces were counted without being hashed.
        assert!(r[0].1 > 0.0 && r[0].1 < 1e6, "implausible rate {}", r[0].1);
    }
}
