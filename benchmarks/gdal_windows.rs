//! Independent Rust control for the Python GDAL binding benchmark.
//! Build with rustc as described in raster_io.py. No Python or Cargo dependencies.
use std::ffi::{CString, c_char, c_int, c_void};
use std::time::Instant;

#[link(name = "gdal")]
unsafe extern "C" {
    fn GDALAllRegister();
    fn GDALOpen(path: *const c_char, access: c_int) -> *mut c_void;
    fn GDALGetRasterXSize(ds: *mut c_void) -> c_int;
    fn GDALGetRasterYSize(ds: *mut c_void) -> c_int;
    fn GDALGetRasterCount(ds: *mut c_void) -> c_int;
    fn GDALDatasetRasterIO(
        ds: *mut c_void,
        rw: c_int,
        x: c_int,
        y: c_int,
        width: c_int,
        height: c_int,
        data: *mut c_void,
        out_width: c_int,
        out_height: c_int,
        dtype: c_int,
        bands: c_int,
        map: *mut c_int,
        pixel_space: c_int,
        line_space: c_int,
        band_space: c_int,
    ) -> c_int;
    fn GDALClose(ds: *mut c_void) -> c_int;
}

struct Dataset(*mut c_void);

impl Dataset {
    fn open(path: &CString) -> Self {
        // SAFETY: GDAL is registered and the path stays valid for this call.
        let handle = unsafe { GDALOpen(path.as_ptr(), 0) };
        assert!(!handle.is_null(), "GDAL could not open the VRT");
        Self(handle)
    }

    fn shape(&self) -> (i32, i32, i32) {
        // SAFETY: the handle is valid until Drop.
        unsafe {
            (
                GDALGetRasterXSize(self.0),
                GDALGetRasterYSize(self.0),
                GDALGetRasterCount(self.0),
            )
        }
    }

    fn read(&self, x: i32, y: i32, w: i32, h: i32, bands: i32) -> Vec<[f32; 2]> {
        let len = usize::try_from(i64::from(w) * i64::from(h))
            .unwrap()
            .checked_mul(bands as usize)
            .unwrap();
        let mut data = vec![[0f32; 2]; len];
        // SAFETY: request all bands into an exact CFloat32 (GDAL type 10)
        // buffer. Zero spacing means contiguous band-major data.
        let err = unsafe {
            GDALDatasetRasterIO(
                self.0,
                0,
                x,
                y,
                w,
                h,
                data.as_mut_ptr().cast(),
                w,
                h,
                10,
                bands,
                std::ptr::null_mut(),
                0,
                0,
                0,
            )
        };
        assert_eq!(err, 0, "GDALDatasetRasterIO");
        data
    }
}

impl Drop for Dataset {
    fn drop(&mut self) {
        // SAFETY: this is the only owner of the dataset.
        unsafe {
            GDALClose(self.0);
        }
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let path = CString::new(args[1].as_bytes()).unwrap();
    let step: usize = args[2].parse().unwrap();
    let reuse = args[3] == "reuse";
    // SAFETY: run once before opening any handles.
    unsafe { GDALAllRegister() };
    let (width, height, bands) = Dataset::open(&path).shape();
    let mut samples = Vec::new();
    let start = Instant::now();
    let mut ds = None;
    for y in (0..height).step_by(step) {
        for x in (0..width).step_by(step) {
            let w = (width - x).min(step as i32);
            let h = (height - y).min(step as i32);
            let data = ds
                .get_or_insert_with(|| Dataset::open(&path))
                .read(x, y, w, h, bands);
            for band in data.chunks_exact((w * h) as usize) {
                for i in [0, band.len() / 2, band.len() - 1] {
                    samples.extend(band[i].map(f32::to_bits));
                }
            }
            if !reuse {
                ds = None;
            }
        }
    }
    drop(ds);
    println!("{}", start.elapsed().as_secs_f64());
    println!("{samples:?}");
}
