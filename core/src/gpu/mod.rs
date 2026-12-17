//! CubeCL kernels shared by the Metal and CUDA backends.
mod covariance;
mod evd;
mod similarity;
mod small;

use cubecl::{prelude::*, server::Handle};
use num_complex::Complex32 as C;
use rayon::prelude::*;

use crate::{Error, Grid, cpu, solver::Solver};

#[cfg(target_os = "macos")]
type Rt = cubecl::wgpu::WgpuRuntime;
#[cfg(target_os = "macos")]
pub const NAME: &str = "metal";
#[cfg(not(target_os = "macos"))]
type Rt = cubecl::cuda::CudaRuntime;
#[cfg(not(target_os = "macos"))]
pub const NAME: &str = "cuda";

fn arg(h: &Handle) -> ArrayArg<Rt> {
    // SAFETY: all kernel buffers contain f32 or u32 elements and have no offsets.
    unsafe { ArrayArg::from_raw_parts(h.clone(), h.size_in_used() as usize / 4) }
}

#[cfg(target_os = "macos")]
fn transfer(client: &ComputeClient<Rt>, data: &[f32]) -> Result<Handle, Error> {
    use cubecl::{
        bytes::Bytes, device::Device, device_handle::DeviceHandle, server::ComputeServer,
        wgpu::WgpuDevice,
    };

    // Send one owned buffer to the same Metal server and stream as the
    // allocation. Both create_from_slice and create clone it again on
    // this CubeCL revision, which is costly for a whole SLC tile.
    let bytes = Bytes::from_elems(data.to_vec());
    let handle = client.empty(bytes.len());
    let stream = handle.stream;
    let dst = handle
        .clone()
        .copy_descriptor([bytes.len()].into(), [1].into(), 1);
    let device = DeviceHandle::<<Rt as Runtime>::Server>::new(WgpuDevice::default().to_id());
    device.submit(move |server| server.write(vec![(dst, bytes)], stream));
    Ok(handle)
}

#[cfg(not(target_os = "macos"))]
fn transfer(client: &ComputeClient<Rt>, data: &[f32]) -> Result<Handle, Error> {
    use cudarc::driver::result::{memcpy_htod_sync, stream};

    // CubeCL 0.10 copies a slice into two temporary Vecs. Instead, write
    // directly into a fresh CubeCL allocation under its own CUDA context.
    let handle = client.empty(size_of_val(data));
    let buffer = client
        .get_resource(handle.clone())
        .map_err(|e| Error::Device(format!("{e:?}")))?;
    let ptr = buffer.resource().ptr;
    cubecl::future::block_on(client.sync()).map_err(|e| Error::Device(format!("{e:?}")))?;
    // SAFETY: the managed resource pins a unique allocation of exactly the
    // required size. The blocking closure borrows the input until the default
    // stream has completed, before any CubeCL stream can read the data.
    client
        .exclusive(|| unsafe {
            memcpy_htod_sync(ptr, data)?;
            stream::synchronize(stream::null())
        })
        .map_err(|e| Error::Device(format!("{e:?}")))?
        .map_err(|e| Error::Device(format!("CUDA upload failed: {e:?}")))?;
    Ok(handle)
}

fn upload(client: &ComputeClient<Rt>, data: &[C]) -> Result<Handle, Error> {
    // Metal may assume finite numbers during shader optimization. Remove
    // missing samples before the upload, preserving independent date masks.
    if crate::any_sample(data, |z| z.is_nan()) {
        let clean: Vec<_> = data
            .iter()
            .flat_map(|z| if z.is_nan() { [0., 0.] } else { [z.re, z.im] })
            .collect();
        return transfer(client, &clean);
    }
    // SAFETY: Complex32 is repr(C) with two consecutive f32 fields.
    let flat = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<f32>(), 2 * data.len()) };
    transfer(client, flat)
}

pub(crate) fn link(
    g: Grid,
    slcs: &[C],
    weights: Option<&[f32]>,
    device: usize,
) -> Result<Vec<f32>, Error> {
    if slcs.len() > u32::MAX as usize / 2 || g.n > 4096 || (g.opt.flatten && g.rows > 65535) {
        return Err(Error::Invalid("block exceeds CubeCL addressing limits"));
    }
    with_device(device, |client| dispatch(client, g, slcs, weights))
}

fn with_device<T>(
    device: usize,
    work: impl FnOnce(&ComputeClient<Rt>) -> Result<T, Error> + std::panic::UnwindSafe,
) -> Result<T, Error> {
    #[cfg(not(target_os = "macos"))]
    if !cubecl::cuda::install::cuda_path()
        .is_some_and(|p| p.join("include/cuda_runtime.h").exists())
    {
        return Err(Error::Device(
            "set CUDA_PATH to the toolkit containing include/cuda_runtime.h".into(),
        ));
    }
    // The runtime can panic on initialization and shader compilation failures.
    std::panic::catch_unwind(|| work(&client(device)?)).unwrap_or_else(|e| {
        let message = e
            .downcast_ref::<String>()
            .map(String::as_str)
            .or_else(|| e.downcast_ref::<&str>().copied())
            .unwrap_or("GPU runtime panic");
        Err(Error::Device(message.into()))
    })
}

fn client(device: usize) -> Result<ComputeClient<Rt>, Error> {
    #[cfg(target_os = "macos")]
    let client = {
        if device != 0 {
            return Err(Error::Invalid("Metal uses the default device (index 0)"));
        }
        Rt::client(&Default::default())
    };
    #[cfg(not(target_os = "macos"))]
    let client = {
        check_cuda(device)?;
        Rt::client(&cubecl::cuda::CudaDevice { index: device })
    };
    Ok(client)
}

const MATRIX_BUDGET: usize = 96 * 1024 * 1024;

struct Batch<'a> {
    client: &'a ComputeClient<Rt>,
    grid: Grid,
    count: usize,
    params: Handle,
    weights: Handle,
    weighted: bool,
}

impl<'a> Batch<'a> {
    fn new(
        client: &'a ComputeClient<Rt>,
        grid: Grid,
        weights: Option<&[f32]>,
        start: usize,
        count: usize,
        preliminary: bool,
    ) -> Result<Self, Error> {
        let g = grid;
        let [sy, sx] = g.opt.strides;
        let (lag, reference) = if preliminary {
            (g.n, 0)
        } else {
            (g.opt.lag.unwrap_or(g.n).min(g.n), g.opt.reference)
        };
        let params = [
            g.rows,
            g.cols,
            sy,
            sx,
            g.h,
            g.w,
            g.out_cols,
            g.n,
            start,
            lag,
            reference,
            g.width(),
            g.opt.nearest,
        ]
        .map(|x| x as u32);
        let params = client.create_from_slice(u32::as_bytes(&params));
        let w = weights.map_or(&[1.][..], |w| {
            &w[start * g.h * g.w..(start + count) * g.h * g.w]
        });
        Ok(Self {
            client,
            grid,
            count,
            params,
            weights: transfer(client, w)?,
            weighted: weights.is_some(),
        })
    }

    fn groups(&self) -> CubeCount {
        CubeCount::Static(self.count as u32, 1, 1)
    }

    fn matrices(&self, data: &Handle, original: Option<&Handle>) -> Handle {
        let n = self.grid.n;
        let bytes = self.count * n * n * 8;
        let scatter = self.client.empty(bytes);
        let c = self.client.empty(bytes);
        if cfg!(target_os = "macos") && n > covariance::TILE && n < 2 * covariance::TILE {
            covariance::short_scatter::launch::<Rt>(
                self.client,
                self.groups(),
                CubeDim::new_2d(covariance::SHORT_LANES as u32, n as u32),
                arg(data),
                arg(&self.weights),
                arg(&self.params),
                arg(&scatter),
                self.weighted,
                self.grid.h,
                self.grid.w,
            );
        } else {
            let tiles = n.div_ceil(covariance::TILE) as u32;
            covariance::scatter::launch::<Rt>(
                self.client,
                CubeCount::Static(self.count as u32, tiles, tiles),
                CubeDim::new_2d(covariance::THREADS_X as u32, covariance::THREADS_Y as u32),
                arg(data),
                arg(&self.weights),
                arg(&self.params),
                arg(&scatter),
                self.weighted,
                self.grid.h,
                self.grid.w,
            );
        }
        covariance::normalize::launch::<Rt>(
            self.client,
            self.groups(),
            CubeDim::new_1d(128),
            arg(&scatter),
            arg(original.unwrap_or(&scatter)),
            arg(&c),
            arg(&self.params),
            original.is_some(),
        );
        c
    }

    fn power(&self, c: &Handle, result: &Handle, preliminary: bool) {
        let bytes = c.size_in_used() as usize;
        let wt = self.client.empty(bytes);
        let opt = self.grid.opt;
        let prepared = !preliminary && (!opt.use_evd || opt.crlb_looks.is_some());
        let matrix = if prepared {
            let settings = [
                opt.beta,
                opt.threshold,
                opt.crlb_looks.unwrap_or(1.),
                crate::solver::JITTER as f32,
                crate::solver::SHIFT as f32,
            ];
            let settings = self.client.create_from_slice(f32::as_bytes(&settings));
            let matrix = self.client.empty(bytes);
            small::prepare::launch::<Rt>(
                self.client,
                self.groups(),
                CubeDim::new_1d(128),
                arg(c),
                arg(&self.params),
                arg(&settings),
                arg(&matrix),
                arg(&wt),
                arg(result),
                !opt.use_evd,
                opt.crlb_looks.is_some(),
                self.grid.n.next_multiple_of(8).pow(2),
            );
            matrix
        } else {
            evd::weight::launch::<Rt>(
                self.client,
                self.groups(),
                CubeDim::new_1d(128),
                arg(c),
                arg(&wt),
                arg(&self.params),
            );
            wt.clone()
        };
        evd::power::launch::<Rt>(
            self.client,
            self.groups(),
            CubeDim::new_1d(32),
            arg(&wt),
            arg(&matrix),
            arg(&self.params),
            arg(result),
            opt.evd_max_updates,
            opt.evd_tolerance_squared(),
            self.grid.n.div_ceil(32),
            preliminary,
            prepared,
        );
    }

    fn finish(&self, c: Handle, dst: &mut [f32]) -> Result<(), Error> {
        let g = self.grid;
        let read = |h| {
            self.client
                .flush()
                .map_err(|e| Error::Device(format!("{e:?}")))?;
            self.client
                .read_one(h)
                .map_err(|e| Error::Device(format!("{e:?}")))
        };
        let on_gpu = (g.opt.use_evd && g.opt.crlb_looks.is_none()) || g.n <= small::MAX_DATES;
        let mut retry = Vec::new();
        if on_gpu {
            let result = self.client.empty(size_of_val(dst));
            self.power(&c, &result, false);
            evd::metrics::launch::<Rt>(
                self.client,
                self.groups(),
                CubeDim::new_1d(128),
                arg(&c),
                arg(&self.params),
                arg(&result),
            );
            dst.copy_from_slice(f32::from_bytes(&read(result)?));
            for (i, pix) in dst.chunks_exact_mut(g.width()).enumerate() {
                if pix[3 * g.n + 2] == small::RETRY {
                    retry.push(i as u32);
                    continue;
                }
                if pix[3 * g.n + 2] < 0. {
                    pix[..2 * g.n].fill(f32::NAN);
                    pix[3 * g.n] = f32::NAN;
                    if pix[3 * g.n + 2] < -1. {
                        pix[3 * g.n + 1] = f32::NAN;
                    }
                    if pix[3 * g.n + 2] != -2. {
                        pix[2 * g.n..3 * g.n].fill(f32::NAN);
                    }
                    pix[3 * g.n + 2] = 0.;
                }
            }
            if retry.is_empty() {
                return Ok(());
            }
        }

        // Large stacks and rejected pivots use the double-precision solves.
        let packed = on_gpu && retry.len() * 2 < self.count;
        let values = if packed {
            let width = 2 * g.n * g.n;
            let subset = self.client.empty(retry.len() * width * size_of::<f32>());
            let indices = self.client.create_from_slice(u32::as_bytes(&retry));
            small::gather::launch::<Rt>(
                self.client,
                CubeCount::Static(retry.len() as u32, 1, 1),
                CubeDim::new_1d(128),
                arg(&c),
                arg(&indices),
                arg(&subset),
                width as u32,
            );
            read(subset)?
        } else {
            read(c)?
        };
        let raw = f32::from_bytes(&values);
        dst.par_chunks_mut(g.width()).enumerate().for_each_init(
            || (vec![C::ZERO; g.n * g.n], Solver::new(g.n)),
            |(c, solver), (p, dst)| {
                if on_gpu && dst[3 * g.n + 2] != small::RETRY {
                    return;
                }
                let p = if packed {
                    // Indices were collected in ascending pixel order.
                    retry
                        .binary_search(&(p as u32))
                        .expect("missing retry index")
                } else {
                    p
                };
                dst.fill(0.);
                for (i, z) in c.iter_mut().enumerate() {
                    let k = 2 * (p * g.n * g.n + i);
                    *z = C::new(raw[k], raw[k + 1]);
                }
                cpu::finish(c, solver, g.opt, dst);
            },
        );
        Ok(())
    }
}

fn dispatch(
    client: &ComputeClient<Rt>,
    g: Grid,
    slcs: &[C],
    weights: Option<&[f32]>,
) -> Result<Vec<f32>, Error> {
    let input = upload(client, slcs)?;
    // Bound both the Gram matrix and optional weight buffers per launch.
    let batch = (MATRIX_BUDGET / (g.n * g.n * 8))
        .min(MATRIX_BUDGET / (g.h * g.w * 4))
        .clamp(1, 65535);
    let flat = if g.opt.flatten {
        let estimates = client.empty(g.pixels() * g.n * 8);
        for start in (0..g.pixels()).step_by(batch) {
            let count = batch.min(g.pixels() - start);
            let b = Batch::new(client, g, weights, start, count, true)?;
            b.power(&b.matrices(&input, None), &estimates, true);
        }
        let flat = client.empty(size_of_val(slcs));
        let [sy, sx] = g.opt.strides;
        let shape = [g.rows, g.cols, sy, sx, g.h, g.w, g.out_cols, g.n].map(|x| x as u32);
        let params = client.create_from_slice(u32::as_bytes(&shape));
        covariance::flatten::launch::<Rt>(
            client,
            CubeCount::Static(g.cols.div_ceil(256) as u32, g.rows as u32, g.n as u32),
            CubeDim::new_1d(256),
            arg(&input),
            arg(&estimates),
            arg(&flat),
            arg(&params),
        );
        Some(flat)
    } else {
        None
    };
    let mut out = vec![0.; g.pixels() * g.width()];
    for (i, dst) in out.chunks_mut(batch * g.width()).enumerate() {
        let b = Batch::new(client, g, weights, i * batch, dst.len() / g.width(), false)?;
        let mut c = b.matrices(&input, None);
        if let Some(flat) = &flat {
            c = b.matrices(flat, Some(&c));
        }
        b.finish(c, dst)?;
    }
    Ok(out)
}
// Keep initialization failures on the calling thread. In particular an older
// CUDA 12 driver may crash loading a CUBIN built with a system CUDA 13 NVRTC.
#[cfg(not(target_os = "macos"))]
fn check_cuda(device: usize) -> Result<(), Error> {
    use cudarc::{driver, nvrtc};
    use std::sync::OnceLock;
    static CHECK: OnceLock<Result<usize, String>> = OnceLock::new();
    let count = CHECK.get_or_init(|| {
        // SAFETY: probe the installed CUDA libraries with cudarc's loader.
        if !unsafe {driver::sys::is_culib_present() && nvrtc::sys::is_culib_present()} {
            return Err("libcuda and libnvrtc must be on the library search path".into());
        }
        driver::result::init().map_err(|e| format!("CUDA initialization: {e:?}"))?;
        let mut version = 0;
        let mut major = 0;
        let mut minor = 0;
        // SAFETY: version queries write only to the provided stack integers.
        unsafe {
            driver::sys::cuDriverGetVersion(&mut version).result().map_err(|e|format!("{e:?}"))?;
            nvrtc::sys::nvrtcVersion(&mut major, &mut minor).result().map_err(|e|format!("{e:?}"))?;
        }
        if major > version / 1000 {
            return Err(format!("NVRTC {major}.{minor} exceeds CUDA driver {}. Select a matching libnvrtc via LD_LIBRARY_PATH.", version / 1000));
        }
        driver::result::device::get_count().map(|v|v as usize).map_err(|e|format!("{e:?}"))
    }).as_ref().map_err(|e|Error::Device(e.clone()))?;
    if device >= *count {
        return Err(Error::Device(format!(
            "requested CUDA device {device}, found {count} visible"
        )));
    }
    Ok(())
}

pub(crate) fn similarities(
    request: &crate::spatial::Similarity<'_>,
    device: usize,
) -> Result<Vec<f32>, Error> {
    let pixels = request.mask.len();
    let count = request.offsets.len();
    let rows = pixels / request.cols;
    let dates = request.pairs.len();
    if count > 4096
        || rows > 65535
        || request.cols > 65535
        || dates > 65535
        || pixels * dates > (u32::MAX / 2) as usize
        || request.phases.len() > (u32::MAX / 2) as usize
    {
        return Err(Error::Invalid(
            "similarity search exceeds CubeCL addressing or shared memory limits",
        ));
    }
    with_device(device, |client| {
        let data = upload(client, request.phases)?;
        let mask: Vec<_> = request.mask.iter().copied().map(u32::from).collect();
        let valid = client.create_from_slice(u32::as_bytes(&mask));
        let pairs = client.create_from_slice(u32::as_bytes(request.pairs.as_flattened()));
        let offsets = client.create_from_slice(i32::as_bytes(request.offsets.as_flattened()));
        let shape = [rows, request.cols, count, dates].map(|v| v as u32);
        let params = client.create_from_slice(u32::as_bytes(&shape));
        let phases = client.empty(pixels * dates * 8);
        let result = client.empty(pixels * 4);
        similarity::prepare::launch::<Rt>(
            client,
            CubeCount::Static(pixels.div_ceil(256) as u32, dates as u32, 1),
            CubeDim::new_1d(256),
            arg(&data),
            arg(&pairs),
            arg(&phases),
            pixels as u32,
        );
        let padded = count.next_power_of_two();
        similarity::reduce::launch::<Rt>(
            client,
            CubeCount::Static(request.cols as u32, rows as u32, 1),
            CubeDim::new_1d(padded.clamp(32, 128) as u32),
            arg(&phases),
            arg(&offsets),
            arg(&valid),
            arg(&params),
            arg(&result),
            padded,
            request.median,
        );
        client
            .flush()
            .map_err(|e| Error::Device(format!("{e:?}")))?;
        let values = client
            .read_one(result)
            .map_err(|e| Error::Device(format!("{e:?}")))?;
        Ok(f32::from_bytes(&values)
            .iter()
            .map(|&v| if v < -1.5 { f32::NAN } else { v })
            .collect())
    })
}
