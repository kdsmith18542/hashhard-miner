//! Command line: flags, device selection and their errors.

use crate::wire::Algo;

pub const USAGE: &str = "\
hashhard-miner: CPU + GPU miner for the HashHard pools (GPL-3.0-only)

  hashhard-miner --algo scrypt    --pool hashhard.cc:3345 --user LTC_ADDR.rig --pass \"doge=D...,soq=sq1...\"
  hashhard-miner --algo scrypt    --pool stratum+ssl://hashhard.cc:3355 --user LTC_ADDR.rig --pass \"doge=D...,soq=sq1...\"
  hashhard-miner --algo luckyhash --pool hashhard.cc:3344 --user LKYL_ADDR.TRL_ADDR.rig
  hashhard-miner --algo pearlhash --pool stratum+tcp://hashhard.cc:3350 --user PRL_ADDR.rig   (NVIDIA)
  hashhard-miner --algo scrypt|luckyhash|pearlhash --bench | --kat   [device flags]
  hashhard-miner --list-devices | --autotune [--device N] | --version

pool:     --algo scrypt|luckyhash|pearlhash  --pool [stratum+tcp://|stratum+ssl://]HOST:PORT
          (repeat for failover)  --user U  --pass P
devices:  --cpu  --gpu  (both allowed; default: every GPU, else CPU)
          --threads N (CPU)  --device N|P:D (repeatable, see --list-devices)
safety:   --max-temp C (pause above C, resume at C-5)
tuning:   --lookup-gap 1|2|4|8  --gpu-threads N (scrypt)   --gpu-batch N (luckyhash)
          --pearl-dims M,N,K (pearlhash matrix sizes; NVIDIA/CUDA only)
output:   --json (one {\"v\":1,...} object per line)
";

/// Parsed flags.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Args {
    pub algo: Option<Algo>,
    pub pools: Vec<String>,
    pub user: String,
    pub pass: String,
    pub cpu: bool,
    pub gpu: bool,
    pub threads: Option<usize>,
    pub devices: Vec<String>,
    pub max_temp: Option<i32>,
    /// Pearl matrix dimensions (`--pearl-dims M,N,K`).
    pub pearl_dims: Option<crate::pearl::Dims>,
    pub lookup_gap: Option<usize>,
    pub gpu_threads: Option<usize>,
    pub gpu_batch: Option<usize>,
    pub json: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    Mine(Args),
    Bench(Args),
    Kat(Args),
    Autotune(Args),
    ListDevices(Args),
    Version,
    Help,
}

/// A usage error: message and exit code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CliError {
    pub msg: String,
    pub code: i32,
}

fn usage(msg: impl Into<String>) -> CliError {
    CliError {
        msg: msg.into(),
        code: 2,
    }
}

/// Parse `argv` (without the program name).
pub fn parse_args(argv: &[String]) -> Result<Command, CliError> {
    let mut a = Args::default();
    let (mut bench, mut kat, mut autotune, mut list, mut version) =
        (false, false, false, false, false);
    let mut it = argv.iter();
    while let Some(flag) = it.next() {
        let mut val = || {
            it.next()
                .cloned()
                .ok_or_else(|| usage(format!("{flag} needs a value")))
        };
        let num = |v: String| {
            v.parse::<usize>()
                .map_err(|_| usage(format!("{flag}: not a number: {v}")))
        };
        match flag.as_str() {
            "--algo" => {
                a.algo = Some(match val()?.as_str() {
                    "scrypt" => Algo::Scrypt,
                    "luckyhash" => Algo::Luckyhash,
                    "pearlhash" => Algo::Pearlhash,
                    other => {
                        return Err(usage(format!(
                            "unknown algorithm {other}: use --algo scrypt|luckyhash|pearlhash"
                        )))
                    }
                });
            }
            "--pool" | "-o" => a.pools.push(val()?),
            "--user" | "-u" => a.user = val()?,
            "--pass" | "-p" => a.pass = val()?,
            "--cpu" => a.cpu = true,
            "--gpu" => a.gpu = true,
            "--threads" | "-t" => a.threads = Some(num(val()?)?),
            "--device" => a.devices.push(val()?),
            "--max-temp" => {
                let v = val()?;
                a.max_temp = Some(
                    v.parse()
                        .map_err(|_| usage(format!("--max-temp: not a number: {v}")))?,
                );
            }
            "--lookup-gap" => a.lookup_gap = Some(num(val()?)?),
            "--gpu-threads" => a.gpu_threads = Some(num(val()?)?),
            "--gpu-batch" => a.gpu_batch = Some(num(val()?)?),
            "--pearl-dims" => a.pearl_dims = Some(pearl_dims(&val()?).map_err(usage)?),
            "--json" => a.json = true,
            "--bench" => bench = true,
            "--kat" => kat = true,
            "--autotune" => autotune = true,
            "--list-devices" => list = true,
            "--version" | "-V" => version = true,
            "--help" | "-h" => return Ok(Command::Help),
            other => return Err(usage(format!("unknown option {other} (see --help)"))),
        }
    }
    if version {
        return Ok(Command::Version);
    }
    if list {
        return Ok(Command::ListDevices(a));
    }
    if autotune {
        return Ok(Command::Autotune(a));
    }
    if a.algo.is_none() {
        return Err(usage(
            "choose the algorithm: --algo scrypt|luckyhash|pearlhash",
        ));
    }
    if a.algo == Some(Algo::Pearlhash) && a.cpu && !kat {
        return Err(usage(
            "Pearl mines on NVIDIA GPUs only (--cpu is for --kat)",
        ));
    }
    if bench {
        return Ok(Command::Bench(a));
    }
    if kat {
        return Ok(Command::Kat(a));
    }
    if a.pools.is_empty() {
        return Err(usage("--pool HOST:PORT is required"));
    }
    if a.user.is_empty() {
        return Err(usage("--user (your payout address) is required"));
    }
    Ok(Command::Mine(a))
}

/// `M,N,K` for `--pearl-dims`: M a multiple of the row-pattern period, N of
/// the column-pattern period, K a multiple of 1024 and at least 16 × rank.
fn pearl_dims(v: &str) -> Result<crate::pearl::Dims, String> {
    use crate::pearl::{mining_config, Dims, RANK, TEST_DIMS};
    let bad = |why: &str| format!("--pearl-dims {v}: {why} (format M,N,K)");
    let parts: Vec<usize> = v
        .split(',')
        .map(|x| x.trim().parse::<usize>())
        .collect::<Result<_, _>>()
        .map_err(|_| bad("not three numbers"))?;
    let [m, n, k] = parts[..] else {
        return Err(bad("not three numbers"));
    };
    let cfg = mining_config(&TEST_DIMS);
    let (rp, cp) = (
        cfg.rows_pattern.period() as usize,
        cfg.cols_pattern.period() as usize,
    );
    if m == 0 || m % rp != 0 {
        return Err(bad(&format!("M must be a positive multiple of {rp}")));
    }
    if n == 0 || n % cp != 0 {
        return Err(bad(&format!("N must be a positive multiple of {cp}")));
    }
    if k < 16 * RANK || k % crate::pearl::proof::CHUNK != 0 {
        return Err(bad(&format!(
            "K must be a multiple of 1024 and at least {}",
            16 * RANK
        )));
    }
    Ok(Dims { m, n, k })
}

/// One OpenCL GPU: `index` across all platforms, and its `platform:device`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub index: usize,
    pub platform: usize,
    pub device: usize,
    pub name: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceSpec {
    Cpu { threads: usize },
    Gpu(GpuInfo),
}

fn no_gpu(what: &str, gpus: &[GpuInfo]) -> String {
    format!(
        "{what} ({} GPU(s) found): run --list-devices, or mine on the CPU with --cpu \
         (on a machine without OpenCL drivers use hashhard-miner-cpu)",
        gpus.len()
    )
}

/// Devices to mine on. Default: every GPU, else the CPU with `cores` threads.
pub fn select_devices(a: &Args, gpus: &[GpuInfo], cores: usize) -> Result<Vec<DeviceSpec>, String> {
    // `--device` names a GPU, so it always implies `--gpu`.
    let (want_cpu, want_gpu) = match (a.cpu, a.gpu || !a.devices.is_empty()) {
        (false, false) => (gpus.is_empty(), !gpus.is_empty()),
        both => both,
    };
    let mut out = Vec::new();
    if want_cpu {
        out.push(DeviceSpec::Cpu {
            threads: a.threads.unwrap_or(cores).max(1),
        });
    }
    if want_gpu {
        if gpus.is_empty() {
            return Err(no_gpu("no OpenCL GPU", gpus));
        }
        if a.devices.is_empty() {
            out.extend(gpus.iter().cloned().map(DeviceSpec::Gpu));
        }
        for d in &a.devices {
            let found = match d.split_once(':') {
                Some((p, dv)) => gpus
                    .iter()
                    .find(|g| p.parse() == Ok(g.platform) && dv.parse() == Ok(g.device)),
                None => gpus.iter().find(|g| d.parse() == Ok(g.index)),
            };
            out.push(DeviceSpec::Gpu(
                found
                    .cloned()
                    .ok_or_else(|| no_gpu(&format!("no GPU {d}"), gpus))?,
            ));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::wire::Algo;

    fn argv(s: &str) -> Vec<String> {
        s.split_whitespace().map(String::from).collect()
    }

    #[test]
    fn pearlhash_parses() {
        let Command::Mine(a) = parse_args(&argv(
            "--algo pearlhash --pool stratum+tcp://hashhard.cc:3350 --user prl1pabc.rig",
        ))
        .unwrap() else {
            panic!("not a mine command")
        };
        assert_eq!(a.algo, Some(Algo::Pearlhash));
        assert_eq!(a.pearl_dims, None);
    }

    #[test]
    fn pearlhash_cpu_is_rejected_for_mining() {
        let e = parse_args(&argv("--algo pearlhash --pool h:1 --user u --cpu")).unwrap_err();
        assert!(e.msg.contains("NVIDIA GPUs only"), "{}", e.msg);
        assert!(matches!(
            parse_args(&argv("--algo pearlhash --cpu --kat")).unwrap(),
            Command::Kat(_)
        ));
    }

    #[test]
    fn pearl_dims_parse_and_reject_bad_values() {
        use crate::pearl::Dims;
        let Command::Bench(a) = parse_args(&argv(
            "--algo pearlhash --bench --pearl-dims 2560,24576,65536",
        ))
        .unwrap() else {
            panic!("not bench")
        };
        assert_eq!(
            a.pearl_dims,
            Some(Dims {
                m: 2560,
                n: 24576,
                k: 65536
            })
        );
        for bad in [
            "2560,24576",
            "2561,24576,65536",
            "2560,24577,65536",
            "2560,24576,1024",
            "2560,24576,66000",
            "a,b,c",
        ] {
            let e = parse_args(&argv(&format!(
                "--algo pearlhash --bench --pearl-dims {bad}"
            )))
            .unwrap_err();
            assert!(e.msg.contains("--pearl-dims"), "{bad}: {}", e.msg);
        }
    }

    #[test]
    fn parse_scrypt_example() {
        let c = parse_args(&argv(
            "--algo scrypt --pool hashhard.cc:3345 --user LTC_ADDR.rig --pass doge=D1,soq=sq1x,corg=C1",
        ))
        .unwrap();
        let Command::Mine(a) = c else { panic!("{c:?}") };
        assert_eq!(a.algo, Some(Algo::Scrypt));
        assert_eq!(a.pools, vec!["hashhard.cc:3345"]);
        assert_eq!(a.user, "LTC_ADDR.rig");
        assert_eq!(a.pass, "doge=D1,soq=sq1x,corg=C1");
    }

    #[test]
    fn parse_luckyhash_example() {
        let c = parse_args(&argv(
            "--algo luckyhash --pool hashhard.cc:3344 --pool backup:3344 --user LKYL.TRL.rig --cpu --threads 6 --json",
        ))
        .unwrap();
        let Command::Mine(a) = c else { panic!("{c:?}") };
        assert_eq!(a.algo, Some(Algo::Luckyhash));
        assert_eq!(a.pools.len(), 2);
        assert_eq!(a.pass, "", "default password is empty");
        assert!(a.cpu && !a.gpu && a.json);
        assert_eq!(a.threads, Some(6));
    }

    #[test]
    fn algo_required_to_mine() {
        let e = parse_args(&argv("--pool h:1 --user u")).unwrap_err();
        assert_eq!(e.code, 2);
        assert!(e.msg.contains("--algo scrypt|luckyhash"), "{}", e.msg);
        let e = parse_args(&argv("--algo sha256 --pool h:1 --user u")).unwrap_err();
        assert!(e.msg.contains("scrypt|luckyhash"), "{}", e.msg);
    }

    #[test]
    fn pool_and_user_required_to_mine() {
        assert!(parse_args(&argv("--algo scrypt --user u"))
            .unwrap_err()
            .msg
            .contains("--pool"));
        assert!(parse_args(&argv("--algo scrypt --pool h:1"))
            .unwrap_err()
            .msg
            .contains("--user"));
    }

    #[test]
    fn utility_commands_parse() {
        assert!(matches!(
            parse_args(&argv("--list-devices")).unwrap(),
            Command::ListDevices(_)
        ));
        assert!(matches!(
            parse_args(&argv("--version")).unwrap(),
            Command::Version
        ));
        assert!(matches!(
            parse_args(&argv("--algo scrypt --bench --gpu")).unwrap(),
            Command::Bench(_)
        ));
        assert!(matches!(
            parse_args(&argv("--algo luckyhash --kat")).unwrap(),
            Command::Kat(_)
        ));
        assert!(matches!(
            parse_args(&argv("--autotune --device 0")).unwrap(),
            Command::Autotune(_)
        ));
        assert!(parse_args(&argv("--bench"))
            .unwrap_err()
            .msg
            .contains("--algo"));
        assert!(parse_args(&argv("--frobnicate"))
            .unwrap_err()
            .msg
            .contains("--frobnicate"));
    }

    fn gpus() -> Vec<GpuInfo> {
        vec![GpuInfo {
            index: 0,
            platform: 0,
            device: 0,
            name: "GTX 1080".into(),
        }]
    }

    #[test]
    fn default_devices_are_every_gpu_else_cpu() {
        let a = Args::default();
        assert_eq!(
            select_devices(&a, &gpus(), 8).unwrap(),
            vec![DeviceSpec::Gpu(gpus()[0].clone())]
        );
        assert_eq!(
            select_devices(&a, &[], 8).unwrap(),
            vec![DeviceSpec::Cpu { threads: 8 }]
        );
    }

    /// `--device` names a GPU, so it implies `--gpu` even next to `--cpu`
    /// (it used to be dropped silently there).
    #[test]
    fn device_implies_gpu_even_with_cpu() {
        let a = Args {
            cpu: true,
            threads: Some(2),
            devices: vec!["0".into()],
            ..Args::default()
        };
        assert_eq!(
            select_devices(&a, &gpus(), 8).unwrap(),
            vec![
                DeviceSpec::Cpu { threads: 2 },
                DeviceSpec::Gpu(gpus()[0].clone())
            ]
        );
    }

    #[test]
    fn cpu_and_gpu_together() {
        let a = Args {
            cpu: true,
            gpu: true,
            threads: Some(3),
            ..Args::default()
        };
        let d = select_devices(&a, &gpus(), 8).unwrap();
        assert_eq!(
            d,
            vec![
                DeviceSpec::Cpu { threads: 3 },
                DeviceSpec::Gpu(gpus()[0].clone())
            ]
        );
    }

    #[test]
    fn device_by_index_or_platform_colon_device() {
        let mut g = gpus();
        g.push(GpuInfo {
            index: 1,
            platform: 1,
            device: 0,
            name: "RX".into(),
        });
        let a = Args {
            gpu: true,
            devices: vec!["1:0".into()],
            ..Args::default()
        };
        assert_eq!(
            select_devices(&a, &g, 8).unwrap(),
            vec![DeviceSpec::Gpu(g[1].clone())]
        );
        let a = Args {
            gpu: true,
            devices: vec!["1".into()],
            ..Args::default()
        };
        assert_eq!(
            select_devices(&a, &g, 8).unwrap(),
            vec![DeviceSpec::Gpu(g[1].clone())]
        );
    }

    #[test]
    fn missing_device_is_a_clean_error() {
        let a = Args {
            gpu: true,
            devices: vec!["99".into()],
            ..Args::default()
        };
        let e = select_devices(&a, &gpus(), 8).unwrap_err();
        assert!(
            e.contains("--list-devices") && e.contains("hashhard-miner-cpu"),
            "{e}"
        );
        let a = Args {
            gpu: true,
            ..Args::default()
        };
        let e = select_devices(&a, &[], 8).unwrap_err();
        assert!(
            e.contains("--list-devices") && e.contains("hashhard-miner-cpu"),
            "{e}"
        );
    }
}
