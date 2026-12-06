//! Minimal OpenCL host for the Scrypt kernel (`kernels/scrypt.cl`).
//!
//! Links the system `libOpenCL` directly (no wrapper crates, OpenCL 1.2
//! calls only, so NVIDIA Pascal works), the same approach as the sibling
//! LowMine miner. One device, one queue, one scratchpad sized for the
//! grid: `threads * 128 KiB`.

use std::ffi::{c_char, c_void, CString};
use std::ptr;

type Handle = *mut c_void;

#[link(name = "OpenCL")]
extern "C" {
    fn clGetPlatformIDs(n: u32, platforms: *mut Handle, num: *mut u32) -> i32;
    fn clGetDeviceIDs(p: Handle, ty: u64, n: u32, devices: *mut Handle, num: *mut u32) -> i32;
    fn clGetDeviceInfo(
        d: Handle,
        param: u32,
        size: usize,
        value: *mut c_void,
        ret: *mut usize,
    ) -> i32;
    fn clCreateContext(
        props: *const isize,
        n: u32,
        devices: *const Handle,
        notify: *const c_void,
        user: *mut c_void,
        err: *mut i32,
    ) -> Handle;
    fn clCreateCommandQueue(ctx: Handle, d: Handle, props: u64, err: *mut i32) -> Handle;
    fn clCreateProgramWithSource(
        ctx: Handle,
        n: u32,
        src: *const *const c_char,
        lens: *const usize,
        err: *mut i32,
    ) -> Handle;
    fn clBuildProgram(
        p: Handle,
        n: u32,
        devices: *const Handle,
        opts: *const c_char,
        notify: *const c_void,
        user: *mut c_void,
    ) -> i32;
    fn clGetProgramBuildInfo(
        p: Handle,
        d: Handle,
        param: u32,
        size: usize,
        value: *mut c_void,
        ret: *mut usize,
    ) -> i32;
    fn clCreateKernel(p: Handle, name: *const c_char, err: *mut i32) -> Handle;
    fn clCreateBuffer(
        ctx: Handle,
        flags: u64,
        size: usize,
        host: *mut c_void,
        err: *mut i32,
    ) -> Handle;
    fn clSetKernelArg(k: Handle, idx: u32, size: usize, value: *const c_void) -> i32;
    fn clEnqueueWriteBuffer(
        q: Handle,
        b: Handle,
        blocking: u32,
        off: usize,
        size: usize,
        ptr: *const c_void,
        ne: u32,
        el: *const Handle,
        ev: *mut Handle,
    ) -> i32;
    fn clEnqueueReadBuffer(
        q: Handle,
        b: Handle,
        blocking: u32,
        off: usize,
        size: usize,
        ptr: *mut c_void,
        ne: u32,
        el: *const Handle,
        ev: *mut Handle,
    ) -> i32;
    fn clEnqueueNDRangeKernel(
        q: Handle,
        k: Handle,
        dim: u32,
        off: *const usize,
        global: *const usize,
        local: *const usize,
        ne: u32,
        el: *const Handle,
        ev: *mut Handle,
    ) -> i32;
    fn clFinish(q: Handle) -> i32;
    fn clReleaseMemObject(m: Handle) -> i32;
    fn clReleaseKernel(k: Handle) -> i32;
    fn clReleaseProgram(p: Handle) -> i32;
    fn clReleaseCommandQueue(q: Handle) -> i32;
    fn clReleaseContext(c: Handle) -> i32;
}

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_NAME: u32 = 0x102B;
const CL_DEVICE_MAX_MEM_ALLOC_SIZE: u32 = 0x1010;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;
const CL_MEM_READ_WRITE: u64 = 1;
const CL_MEM_READ_ONLY: u64 = 1 << 2;

/// Scratchpad bytes per work-item with no lookup gap (N = 1024 blocks of
/// 128 bytes); a gap of g stores 1/g of that.
pub const SCRATCH_PER_THREAD: usize = 1024 * 128;

/// Kernel launch shape and time-memory trade-off (see `--autotune`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tune {
    /// Work-group size (local size).
    pub work_group: usize,
    /// Store every n-th scratchpad entry (1, 2, 4 or 8).
    pub lookup_gap: usize,
}

impl Default for Tune {
    fn default() -> Self {
        Self {
            work_group: 64,
            lookup_gap: 8,
        }
    }
}
/// Candidate slots the search kernel fills (`MAX_FOUND` in the kernel).
const MAX_FOUND: usize = 63;

const SOURCE: &str = include_str!("../../kernels/scrypt.cl");

fn check(code: i32, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("OpenCL {what} failed ({code})"))
    }
}

/// Every OpenCL GPU across all platforms, in the order `open` indexes them,
/// with its platform and its index among that platform's GPUs.
fn gpu_devices() -> Result<Vec<(usize, usize, Handle)>, String> {
    unsafe {
        let mut np = 0u32;
        check(
            clGetPlatformIDs(0, ptr::null_mut(), &mut np),
            "platform count",
        )?;
        let mut plats = vec![ptr::null_mut(); np as usize];
        check(
            clGetPlatformIDs(np, plats.as_mut_ptr(), ptr::null_mut()),
            "platforms",
        )?;
        let mut devices = Vec::new();
        for (pi, p) in plats.into_iter().enumerate() {
            let mut nd = 0u32;
            if clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, ptr::null_mut(), &mut nd) != 0 || nd == 0 {
                continue;
            }
            let mut ds = vec![ptr::null_mut(); nd as usize];
            check(
                clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, nd, ds.as_mut_ptr(), ptr::null_mut()),
                "devices",
            )?;
            devices.extend(ds.into_iter().enumerate().map(|(di, d)| (pi, di, d)));
        }
        Ok(devices)
    }
}

fn device_name(dev: Handle) -> String {
    let mut name = vec![0u8; 256];
    let mut len = 0usize;
    let ok =
        unsafe { clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, name.as_mut_ptr().cast(), &mut len) };
    if ok != 0 {
        return "unknown GPU".into();
    }
    String::from_utf8_lossy(&name[..len.saturating_sub(1)]).into_owned()
}

/// Every OpenCL GPU; empty when there is no driver or GPU.
#[must_use]
pub fn list_devices() -> Vec<crate::cli::GpuInfo> {
    gpu_devices()
        .unwrap_or_default()
        .into_iter()
        .enumerate()
        .map(|(index, (platform, device, h))| crate::cli::GpuInfo {
            index,
            platform,
            device,
            name: device_name(h),
        })
        .collect()
}

/// The GPU, its compiled kernels and buffers.
pub struct ScryptGpu {
    ctx: Handle,
    queue: Handle,
    program: Handle,
    pre: Handle,
    mix: Handle,
    search: Handle,
    digest: Handle,
    header: Handle,
    scratch: Handle,
    xbuf: Handle,
    found: Handle,
    digests: Handle,
    threads: usize,
    tune: Tune,
    pub device_name: String,
}

// The handles are only ever used from the thread that owns the miner.
unsafe impl Send for ScryptGpu {}

impl ScryptGpu {
    /// Open GPU `index` (across all platforms) with `threads` work-items
    /// per launch (a multiple of the work-group size; the scratchpad is
    /// threads * 128 KiB / lookup_gap).
    pub fn open(index: usize, threads: usize, tune: Tune) -> Result<Self, String> {
        if ![1, 2, 4, 8].contains(&tune.lookup_gap) {
            return Err("lookup gap must be 1, 2, 4 or 8".into());
        }
        if tune.work_group == 0 || threads == 0 || !threads.is_multiple_of(tune.work_group) {
            return Err(format!(
                "threads must be a positive multiple of the work-group size {}",
                tune.work_group
            ));
        }
        unsafe {
            let devices = gpu_devices()?;
            let dev = devices
                .get(index)
                .map(|d| d.2)
                .ok_or(format!("no GPU #{index} ({} found)", devices.len()))?;
            let mut name = vec![0u8; 256];
            let mut len = 0usize;
            check(
                clGetDeviceInfo(dev, CL_DEVICE_NAME, 256, name.as_mut_ptr().cast(), &mut len),
                "device name",
            )?;
            let device_name = String::from_utf8_lossy(&name[..len.saturating_sub(1)]).into_owned();
            let mut max_alloc = 0u64;
            check(
                clGetDeviceInfo(
                    dev,
                    CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                    8,
                    (&mut max_alloc as *mut u64).cast(),
                    ptr::null_mut(),
                ),
                "max alloc",
            )?;
            let scratch_bytes = threads * SCRATCH_PER_THREAD / tune.lookup_gap;
            if scratch_bytes as u64 > max_alloc {
                return Err(format!(
                    "{threads} threads need {} MiB of scratchpad; {device_name} allows {} MiB per buffer",
                    scratch_bytes >> 20,
                    max_alloc >> 20
                ));
            }
            let mut err = 0i32;
            let ctx = clCreateContext(ptr::null(), 1, &dev, ptr::null(), ptr::null_mut(), &mut err);
            check(err, "context")?;
            let queue = clCreateCommandQueue(ctx, dev, 0, &mut err);
            check(err, "queue")?;
            let src = CString::new(SOURCE).expect("kernel source has no NUL");
            let sp = src.as_ptr();
            let program = clCreateProgramWithSource(ctx, 1, &sp, ptr::null(), &mut err);
            check(err, "program")?;
            let opts =
                CString::new(format!("-cl-std=CL1.2 -D LOOKUP_GAP={}", tune.lookup_gap)).unwrap();
            if clBuildProgram(
                program,
                1,
                &dev,
                opts.as_ptr(),
                ptr::null(),
                ptr::null_mut(),
            ) != 0
            {
                let mut n = 0usize;
                clGetProgramBuildInfo(
                    program,
                    dev,
                    CL_PROGRAM_BUILD_LOG,
                    0,
                    ptr::null_mut(),
                    &mut n,
                );
                let mut log = vec![0u8; n];
                clGetProgramBuildInfo(
                    program,
                    dev,
                    CL_PROGRAM_BUILD_LOG,
                    n,
                    log.as_mut_ptr().cast(),
                    ptr::null_mut(),
                );
                return Err(format!(
                    "kernel build failed:\n{}",
                    String::from_utf8_lossy(&log)
                ));
            }
            let kname = |n: &str| CString::new(n).unwrap();
            let mut kernel = |n: &str| -> Result<Handle, String> {
                let k = clCreateKernel(program, kname(n).as_ptr(), &mut err);
                check(err, n).map(|()| k)
            };
            let pre = kernel("scrypt_pre")?;
            let mix = kernel("scrypt_mix")?;
            let search = kernel("scrypt_post_search")?;
            let digest = kernel("scrypt_post_digest")?;
            let buf = |flags: u64, size: usize, what: &str| -> Result<Handle, String> {
                let mut e = 0i32;
                let b = clCreateBuffer(ctx, flags, size, ptr::null_mut(), &mut e);
                check(e, what).map(|()| b)
            };
            let header = buf(CL_MEM_READ_ONLY, 80, "header buffer")?;
            let scratch = buf(CL_MEM_READ_WRITE, scratch_bytes, "scratchpad")?;
            let xbuf = buf(CL_MEM_READ_WRITE, threads * 128, "X buffer")?;
            let found = buf(CL_MEM_READ_WRITE, (MAX_FOUND + 1) * 4, "found buffer")?;
            let digests = buf(CL_MEM_READ_WRITE, threads * 32, "digest buffer")?;
            Ok(Self {
                ctx,
                queue,
                program,
                pre,
                mix,
                search,
                digest,
                header,
                scratch,
                xbuf,
                found,
                digests,
                threads,
                tune,
                device_name,
            })
        }
    }

    #[must_use]
    pub fn threads(&self) -> usize {
        self.threads
    }

    #[must_use]
    pub fn tune(&self) -> Tune {
        self.tune
    }

    /// Scratchpad bytes this configuration allocates.
    #[must_use]
    pub fn scratch_bytes(&self) -> usize {
        self.threads * SCRATCH_PER_THREAD / self.tune.lookup_gap
    }

    fn load_header(&self, header: &[u8; 80]) -> Result<(), String> {
        // Big-endian words for SHA-256; word 19 (the nonce) is replaced on the GPU.
        let words: Vec<u32> = header
            .chunks(4)
            .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        unsafe {
            check(
                clEnqueueWriteBuffer(
                    self.queue,
                    self.header,
                    1,
                    0,
                    80,
                    words.as_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "header write",
            )
        }
    }

    fn arg<T>(k: Handle, i: u32, v: &T) -> Result<(), String> {
        unsafe {
            check(
                clSetKernelArg(k, i, std::mem::size_of::<T>(), (v as *const T).cast()),
                "kernel arg",
            )
        }
    }

    /// Stages 1 and 2 (PBKDF2 in, ROMix), then `post`; one finish.
    fn run(&self, header: &[u8; 80], nonce_base: u32, post: Handle) -> Result<(), String> {
        self.load_header(header)?;
        Self::arg(self.pre, 0, &self.header)?;
        Self::arg(self.pre, 1, &nonce_base)?;
        Self::arg(self.pre, 2, &self.xbuf)?;
        Self::arg(self.mix, 0, &self.scratch)?;
        Self::arg(self.mix, 1, &self.xbuf)?;
        let global = self.threads;
        let local = self.tune.work_group;
        unsafe {
            for k in [self.pre, self.mix, post] {
                check(
                    clEnqueueNDRangeKernel(
                        self.queue,
                        k,
                        1,
                        ptr::null(),
                        &global,
                        &local,
                        0,
                        ptr::null(),
                        ptr::null_mut(),
                    ),
                    "kernel launch",
                )?;
            }
            check(clFinish(self.queue), "finish")
        }
    }

    /// Hash nonces `nonce_base .. nonce_base + threads`; return the nonces
    /// whose digest's top 32 bits are <= `target_hi` (candidates only:
    /// recheck each against the full target on the CPU).
    pub fn search(
        &self,
        header: &[u8; 80],
        nonce_base: u32,
        target_hi: u32,
    ) -> Result<Vec<u32>, String> {
        let zero = [0u32; MAX_FOUND + 1];
        unsafe {
            check(
                clEnqueueWriteBuffer(
                    self.queue,
                    self.found,
                    1,
                    0,
                    4,
                    zero.as_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "found reset",
            )?;
        }
        Self::arg(self.search, 0, &self.header)?;
        Self::arg(self.search, 1, &nonce_base)?;
        Self::arg(self.search, 2, &target_hi)?;
        Self::arg(self.search, 3, &self.xbuf)?;
        Self::arg(self.search, 4, &self.found)?;
        self.run(header, nonce_base, self.search)?;
        let mut out = [0u32; MAX_FOUND + 1];
        unsafe {
            check(
                clEnqueueReadBuffer(
                    self.queue,
                    self.found,
                    1,
                    0,
                    out.len() * 4,
                    out.as_mut_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "found read",
            )?;
        }
        if out[0] as usize > MAX_FOUND {
            // Only at a share difficulty far below the batch size; the rest
            // of the batch's candidates are lost, never wrongly submitted.
            crate::report::log(
                "warning",
                &format!(
                    "{} candidates in one batch, kept {MAX_FOUND}: raise the difficulty",
                    out[0]
                ),
            );
        }
        let n = (out[0] as usize).min(MAX_FOUND);
        Ok(out[1..=n].to_vec())
    }

    /// Full PoW hashes (big-endian, like `scrypt_pow::pow_hash`) of every
    /// nonce in `nonce_base .. nonce_base + threads` (known-answer tests).
    pub fn digests(&self, header: &[u8; 80], nonce_base: u32) -> Result<Vec<[u8; 32]>, String> {
        Self::arg(self.digest, 0, &self.header)?;
        Self::arg(self.digest, 1, &nonce_base)?;
        Self::arg(self.digest, 2, &self.xbuf)?;
        Self::arg(self.digest, 3, &self.digests)?;
        self.run(header, nonce_base, self.digest)?;
        let mut words = vec![0u32; self.threads * 8];
        unsafe {
            check(
                clEnqueueReadBuffer(
                    self.queue,
                    self.digests,
                    1,
                    0,
                    words.len() * 4,
                    words.as_mut_ptr().cast(),
                    0,
                    ptr::null(),
                    ptr::null_mut(),
                ),
                "digest read",
            )?;
        }
        Ok(words
            .chunks(8)
            .map(|w| {
                let mut b = [0u8; 32];
                for (i, x) in w.iter().enumerate() {
                    b[4 * i..4 * i + 4].copy_from_slice(&x.to_be_bytes());
                }
                b.reverse(); // little-endian uint256 -> big-endian
                b
            })
            .collect())
    }
}

impl Drop for ScryptGpu {
    fn drop(&mut self) {
        unsafe {
            for m in [
                self.header,
                self.scratch,
                self.xbuf,
                self.found,
                self.digests,
            ] {
                clReleaseMemObject(m);
            }
            for k in [self.pre, self.mix, self.search, self.digest] {
                clReleaseKernel(k);
            }
            clReleaseProgram(self.program);
            clReleaseCommandQueue(self.queue);
            clReleaseContext(self.ctx);
        }
    }
}
