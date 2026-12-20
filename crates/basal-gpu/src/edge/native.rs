//! Private binding to upstream native/edge/include/basal_edge.h, ABI v1.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use anyhow::{ensure, Context, Result};
use basal_core::architecture::GemmaConfig;
use basal_core::pack::Packed;
use libloading::Library;

const ABI: c_int = 1;
const MESSAGE_LEN: usize = 4096;

#[repr(C)]
struct Params {
    device: *const c_char,
    n_threads: c_int,
    gpu_budget_mb: i64,
    host_tables: c_int,
    max_batch_tokens: c_int,
}

type Version = unsafe extern "C" fn() -> c_int;
type Load = unsafe extern "C" fn(*const c_char, *const Params, *mut c_char, usize) -> *mut c_void;
type Info = unsafe extern "C" fn(*const c_void, *mut c_int, *mut c_int, *mut c_int, *mut c_char, usize) -> c_int;
type Forward =
    unsafe extern "C" fn(*mut c_void, *const i32, *const i32, *const u8, c_int, *mut f32, *mut c_char, usize) -> c_int;
type HeadRows = unsafe extern "C" fn(*mut c_void, *const i32, c_int, *mut f32) -> c_int;
type Free = unsafe extern "C" fn(*mut c_void);

pub(super) struct Model {
    handle: NonNull<c_void>,
    forward: Forward,
    head_rows: HeadRows,
    free: Free,
    _library: Library,
    hidden: usize,
    vocab: u32,
}

// SAFETY: ABI v1 has no thread affinity. The unique handle and its library move together,
// and synchronous calls finish before a move or destruction on another thread.
unsafe impl Send for Model {}
// SAFETY: No handle or symbol escapes. Shared borrows only read Rust metadata. All native calls
// on a published handle (including free) require exclusive access for the entire call.
unsafe impl Sync for Model {}

impl Drop for Model {
    fn drop(&mut self) {
        // SAFETY: The handle is owned exactly once, no call is in progress, and the library
        // containing this destructor is still loaded until after Drop returns.
        unsafe { (self.free)(self.handle.as_ptr()) };
    }
}

fn message(buf: &[u8]) -> String {
    CStr::from_bytes_until_nul(buf)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unterminated basal-edge message".to_owned())
}

fn library() -> Result<Library> {
    // Dynamic ggml registers Vulkan even on CPU. Keep its first load from calling
    // setenv while other threads may read the process environment.
    #[cfg(unix)]
    ensure!(
        std::env::var_os("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT").is_some()
            || std::env::var_os("BASAL_EDGE_VULKAN_INTEGER_DOT").is_some_and(|v| v == "1"),
        "set GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 before starting basal-edge"
    );
    let path = PathBuf::from(
        std::env::var_os("BASAL_EDGE_LIB").context("set BASAL_EDGE_LIB to a trusted absolute library path")?,
    );
    ensure!(path.is_absolute(), "BASAL_EDGE_LIB must be an absolute path");
    ensure!(
        path.metadata().context("cannot inspect BASAL_EDGE_LIB")?.is_file(),
        "BASAL_EDGE_LIB must be a regular file"
    );
    // SAFETY: The operator explicitly selects a trusted runtime and dependencies, including their
    // initializers and destructors. No search relative to the model or the working directory.
    let lib = unsafe { Library::new(&path) }.context("cannot load BASAL_EDGE_LIB")?;
    // SAFETY: The version query has the fixed no-argument C signature and is called with the library live.
    let version = unsafe { lib.get::<Version>(b"basal_edge_abi_version\0")?() };
    ensure!(version == ABI, "basal-edge ABI {version}, expected {ABI}");
    Ok(lib)
}

impl Model {
    pub(super) fn load(
        path: &Path,
        cfg: &GemmaConfig,
        device: &str,
        threads: usize,
        gpu_mb: u64,
        batch_tokens: usize,
    ) -> Result<(Self, String)> {
        let path = CString::new(path.to_str().context("Edge GGUF path must be UTF-8")?)?;
        let device = CString::new(device)?;
        let params = Params {
            device: device.as_ptr(),
            n_threads: threads.try_into().context("Edge thread count exceeds C int")?,
            gpu_budget_mb: gpu_mb.try_into().context("Edge GPU budget exceeds int64")?,
            host_tables: 1,
            max_batch_tokens: batch_tokens.try_into().context("Edge batch token limit exceeds C int")?,
        };
        let lib = library()?;
        // SAFETY: All signatures match the checked ABI v1 header. Resolve every symbol before
        // allocating a model. The resulting pointers stay private and cannot outlive the library.
        let (load, info, forward, head_rows, free) = unsafe {
            (
                *lib.get::<Load>(b"basal_edge_load\0")?,
                *lib.get::<Info>(b"basal_edge_info\0")?,
                *lib.get::<Forward>(b"basal_edge_forward\0")?,
                *lib.get::<HeadRows>(b"basal_edge_head_rows\0")?,
                *lib.get::<Free>(b"basal_edge_free\0")?,
            )
        };
        let mut err = [0u8; MESSAGE_LEN];
        // SAFETY: Both NUL-terminated strings and the repr(C) params live through load, which
        // borrows them synchronously. The writable error buffer is exclusive and sized in bytes.
        let raw = unsafe { load(path.as_ptr(), &params, err.as_mut_ptr().cast(), err.len()) };
        let handle = NonNull::new(raw).with_context(|| format!("basal-edge load failed: {}", message(&err)))?;
        let model =
            Self { handle, forward, head_rows, free, _library: lib, hidden: cfg.hidden, vocab: cfg.vocab as u32 };
        let (mut hidden, mut layers, mut vocab) = (0, 0, 0);
        let mut desc = [0u8; MESSAGE_LEN];
        // SAFETY: The model is live and not shared yet. Each output is a distinct, correctly
        // sized writable buffer borrowed only during this call.
        let rc = unsafe {
            info(model.handle.as_ptr(), &mut hidden, &mut layers, &mut vocab, desc.as_mut_ptr().cast(), desc.len())
        };
        ensure!(rc == 0, "basal-edge info failed ({rc})");
        ensure!(
            (hidden, layers, vocab) == (cfg.hidden as c_int, cfg.layers.len() as c_int, cfg.vocab as c_int),
            "Edge GGUF dimensions (hidden={hidden}, layers={layers}, vocab={vocab}) differ from config.json ({}, {}, {})",
            cfg.hidden, cfg.layers.len(), cfg.vocab
        );
        Ok((model, message(&desc)))
    }

    pub(super) fn validate_ids(&self, tokens: &[u32], codes: &[u32]) -> Result<()> {
        ensure!(tokens.iter().all(|&id| id < self.vocab), "Edge prompt token outside vocabulary");
        ensure!(codes.iter().all(|&id| id < self.vocab), "Edge code outside vocabulary");
        Ok(())
    }

    pub(super) fn hidden(&self) -> usize {
        self.hidden
    }

    fn output(&self, n: usize) -> Result<Vec<f32>> {
        let len = n.checked_mul(self.hidden).context("Edge output size overflow")?;
        let mut out = Vec::new();
        out.try_reserve_exact(len).context("cannot allocate Edge FP32 output")?;
        out.resize(len, f32::NAN);
        Ok(out)
    }

    pub(super) fn forward(&mut self, rows: &[&Packed], batch: &[usize], tokens: usize) -> Result<Vec<f32>> {
        let n = c_int::try_from(batch.len())?;
        let mut ids = Vec::with_capacity(tokens);
        let mut lengths = Vec::with_capacity(batch.len());
        let mut directions = Vec::with_capacity(batch.len());
        for &i in batch {
            let row = rows[i];
            ids.extend(row.ids.iter().map(|&id| id as i32));
            lengths.push(i32::try_from(row.ids.len())?);
            directions.push(u8::from(row.two_way));
        }
        let mut out = self.output(batch.len())?;
        let mut err = [0u8; MESSAGE_LEN];
        // SAFETY: We have exclusive model access. The n lengths exactly cover ids and each has
        // one direction. All buffers stay live through this synchronous call, with distinct writable
        // storage for n * hidden FP32 values (width checked by info) and err.len() bytes.
        let rc = unsafe {
            (self.forward)(
                self.handle.as_ptr(),
                ids.as_ptr(),
                lengths.as_ptr(),
                directions.as_ptr(),
                n,
                out.as_mut_ptr(),
                err.as_mut_ptr().cast(),
                err.len(),
            )
        };
        ensure!(rc == 0, "basal-edge forward failed ({rc}): {}", message(&err));
        ensure!(out.iter().all(|x| x.is_finite()), "non-finite Edge hidden state");
        Ok(out)
    }

    pub(super) fn head_rows(&mut self, codes: &[u32]) -> Result<Vec<f32>> {
        let n = c_int::try_from(codes.len())?;
        let ids: Vec<_> = codes.iter().map(|&id| id as i32).collect();
        let mut out = self.output(ids.len())?;
        // SAFETY: The model is exclusively borrowed, ids holds n in-range indices, and out
        // has room for n * hidden FP32 values. Neither buffer is retained by ABI v1.
        let rc = unsafe { (self.head_rows)(self.handle.as_ptr(), ids.as_ptr(), n, out.as_mut_ptr()) };
        ensure!(rc == 0, "basal-edge head rows failed ({rc})");
        Ok(out)
    }
}
