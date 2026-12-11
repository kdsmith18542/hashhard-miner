//! CUDA devices for Pearl. `libcuda` is loaded at run time (cudarc dynamic
//! loading), so the binary starts on machines without an NVIDIA driver.

use cudarc::driver::sys::CUdevice_attribute;
use cudarc::driver::CudaContext;
use std::sync::Arc;

pub mod attempt;
pub mod commit;
pub mod gemm;

include!(concat!(env!("OUT_DIR"), "/pearl_kernels.rs"));

pub(crate) fn driver_error(e: impl std::fmt::Display) -> String {
    format!("cuda: {e}")
}

pub use super::CudaInfo;

/// Every CUDA device, or why there are none.
pub fn cuda_devices() -> Result<Vec<CudaInfo>, String> {
    // cudarc panics when libcuda cannot be loaded: turn that into an error.
    let count = std::panic::catch_unwind(CudaContext::device_count)
        .map_err(|_| {
            "no CUDA driver (libcuda.so) found: Pearl needs an NVIDIA GPU and driver".to_string()
        })?
        .map_err(driver_error)?;
    (0..count as usize)
        .map(|ordinal| {
            let ctx = CudaContext::new(ordinal).map_err(driver_error)?;
            let attr = |a| ctx.attribute(a).map(|v| v as u32).map_err(driver_error);
            Ok(CudaInfo {
                ordinal,
                name: ctx.name().map_err(driver_error)?,
                sm: (
                    attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
                    attr(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
                ),
                mem_bytes: ctx.total_mem().map_err(driver_error)? as u64,
            })
        })
        .collect()
}

/// An opened device: its context and default stream.
pub struct Device {
    pub ctx: Arc<cudarc::driver::CudaContext>,
    pub stream: Arc<cudarc::driver::CudaStream>,
}

impl Device {
    pub fn open(ordinal: usize) -> Result<Self, String> {
        let ctx = std::panic::catch_unwind(|| CudaContext::new(ordinal))
            .map_err(|_| "no CUDA driver (libcuda.so) found".to_string())?
            .map_err(driver_error)?;
        let stream = ctx.default_stream();
        Ok(Self { ctx, stream })
    }

    /// Loads one of the PTX modules `build.rs` embedded (by file stem).
    pub fn module(&self, stem: &str) -> Result<Arc<cudarc::driver::CudaModule>, String> {
        let (_, bin) = KERNELS
            .iter()
            .find(|(s, _)| *s == stem)
            .ok_or_else(|| format!("cuda: no embedded kernel {stem}"))?;
        // Tuning hook: PEARL_MODULE_<STEM>=file.cubin loads that module in
        // place of the embedded one (e.g. a SASS-edited gemm_dp4a).
        let var = format!("PEARL_MODULE_{}", stem.to_ascii_uppercase());
        let bin = match std::env::var_os(&var) {
            Some(path) => std::fs::read(&path)
                .map_err(|e| format!("{var}={}: {e}", path.to_string_lossy()))?,
            None => bin.to_vec(),
        };
        self.ctx
            .load_module(cudarc::nvrtc::Ptx::from_binary(bin))
            .map_err(driver_error)
    }

    /// Free device memory in bytes.
    pub fn free_bytes(&self) -> Result<u64, String> {
        self.ctx
            .mem_get_info()
            .map(|(free, _)| free as u64)
            .map_err(driver_error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cudarc::driver::PushKernelArg;

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn cuda_lists_the_gtx_1080() {
        let d = cuda_devices().unwrap();
        assert!(d.iter().any(|g| g.sm == (6, 1)), "{d:?}");
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn embedded_ptx_loads_and_runs() {
        let dev = Device::open(0).unwrap();
        let f = dev
            .module("probe")
            .unwrap()
            .load_function("pearl_probe")
            .unwrap();
        let mut out = dev.stream.alloc_zeros::<u32>(4).unwrap();
        let mut b = dev.stream.launch_builder(&f);
        b.arg(&mut out);
        unsafe { b.launch(cudarc::driver::LaunchConfig::for_num_elems(4)) }.unwrap();
        assert_eq!(
            dev.stream.clone_dtoh(&out).unwrap(),
            vec![0x5e41, 0x5e42, 0x5e43, 0x5e44]
        );
        assert!(dev.free_bytes().unwrap() > 0);
    }
}
