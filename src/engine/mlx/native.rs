//! The C++ adapter owns the MLX arrays. No Rust buffer outlives a synchronous call.
use crate::{Result, inference::inference_error};
use libloading::Library;
use std::{
    ffi::{CStr, CString, c_char, c_int, c_void},
    path::Path,
    ptr::NonNull,
};

type Open = unsafe extern "C" fn(
    *const c_char,
    c_int,
    c_int,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type Predict = unsafe extern "C" fn(
    *const c_void,
    *const u32,
    *const u32,
    c_int,
    c_int,
    *mut f32,
    usize,
    *mut c_char,
    usize,
) -> c_int;
type Close = unsafe extern "C" fn(*mut c_void);

pub(super) struct Model {
    handle: NonNull<c_void>,
    predict: Predict,
    close: Close,
    pub(super) width: usize,
    _library: Library,
}

// The adapter serializes all MLX calls (including construction and destruction)
// under one mutex. The model is immutable and has no thread-affine state.
unsafe impl Send for Model {}
unsafe impl Sync for Model {}

fn checked(f: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
    let mut error = [0; 512];
    if f(error.as_mut_ptr(), error.len()) == 0 {
        return Ok(());
    }
    error[511] = 0;
    Err(inference_error(
        unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy(),
    ))
}

impl Model {
    pub(super) fn open(lib: &Path, path: &Path, decision: Option<[u32; 2]>) -> Result<Self> {
        let file = CString::new(path.as_os_str().as_encoded_bytes()).map_err(inference_error)?;
        let [no, yes] = decision
            .map(|ids| ids.map(|x| x as c_int))
            .unwrap_or([-1; 2]);
        // Resolve the entire ABI before allocating a handle. Keep the library
        // loaded through close, including on a partial two-role startup.
        unsafe {
            let library = Library::new(lib).map_err(inference_error)?;
            let open = *library
                .get::<Open>(b"memoryh_mlx_open_v1")
                .map_err(inference_error)?;
            let predict = *library
                .get::<Predict>(b"memoryh_mlx_predict_v1")
                .map_err(inference_error)?;
            let close = *library
                .get::<Close>(b"memoryh_mlx_close_v1")
                .map_err(inference_error)?;
            let mut raw = std::ptr::null_mut();
            checked(|err, size| open(file.as_ptr(), no, yes, &mut raw, err, size))?;
            Ok(Self {
                handle: NonNull::new(raw).ok_or_else(|| inference_error("null MLX model"))?,
                predict,
                close,
                width: if decision.is_some() {
                    1
                } else {
                    super::DIMENSION
                },
                _library: library,
            })
        }
    }

    pub(super) fn batch(
        &self,
        rows: &[Vec<u32>],
        indices: &[usize],
        width: usize,
    ) -> Result<Vec<f32>> {
        let mut tokens = vec![0; indices.len() * width];
        let mut last = Vec::with_capacity(indices.len());
        for (i, &index) in indices.iter().enumerate() {
            let ids = &rows[index];
            let end = i * width + ids.len();
            tokens[i * width..end].copy_from_slice(ids);
            last.push((end - 1) as u32);
        }
        let mut out = vec![0.; indices.len() * self.width];
        // Tokens are right-padded to rows * width. The adapter checks the
        // output size before copying and retains none of these pointers.
        checked(|err, size| unsafe {
            (self.predict)(
                self.handle.as_ptr(),
                tokens.as_ptr(),
                last.as_ptr(),
                indices.len() as c_int,
                width as c_int,
                out.as_mut_ptr(),
                out.len(),
                err,
                size,
            )
        })?;
        Ok(out)
    }
}

impl Drop for Model {
    fn drop(&mut self) {
        unsafe { (self.close)(self.handle.as_ptr()) }
    }
}
