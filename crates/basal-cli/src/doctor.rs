//! `basal doctor`: what this machine has for `basal serve` and what is missing, without loading a model.
//!
//! Checks the build, the system, the Edge files or GPU (Apple Silicon and Metal; on Linux the NVIDIA driver,
//! compute capability and CUDA libraries), the server configuration `basal serve` would use, whether its models are
//! cached or how much has to be downloaded, the free disk space and memory for them, the Hugging Face Hub and the port.
//! Every finding that needs action comes with the way to fix it.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::benchmark::WeightBytes;
use crate::config::{self, short_revision, ServeConfig};
use crate::models::CatalogEntry;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Level {
    Ok,
    Info,
    Warn,
    Fail,
}

impl Level {
    fn tag(self) -> &'static str {
        match self {
            Level::Ok => "ok",
            Level::Info => "info",
            Level::Warn => "warn",
            Level::Fail => "FAIL",
        }
    }
}

struct Check {
    area: &'static str,
    level: Level,
    what: String,
    fix: Option<String>,
}

#[derive(Default)]
struct Report(Vec<Check>);

impl Report {
    fn add(&mut self, area: &'static str, level: Level, what: impl Into<String>, fix: Option<String>) {
        self.0.push(Check { area, level, what: what.into(), fix });
    }
    fn ok(&mut self, area: &'static str, what: impl Into<String>) {
        self.add(area, Level::Ok, what, None);
    }
    fn info(&mut self, area: &'static str, what: impl Into<String>) {
        self.add(area, Level::Info, what, None);
    }
    fn warn(&mut self, area: &'static str, what: impl Into<String>, fix: impl Into<String>) {
        self.add(area, Level::Warn, what, Some(fix.into()));
    }
    fn fail(&mut self, area: &'static str, what: impl Into<String>, fix: impl Into<String>) {
        self.add(area, Level::Fail, what, Some(fix.into()));
    }
}

/// Lowest NVIDIA driver that loads the PTX of the CUDA 12.9 toolkit the Linux builds use.
const MIN_DRIVER: (u32, u32) = (575, 51);
/// Lowest compute capability of the kernels (mma.sync m16n8k16 with f16 operands, cp.async).
const MIN_COMPUTE_CAP: (u32, u32) = (8, 0);
/// Libraries the CUDA build links besides the driver's libcuda.so.1 (cuBLAS and cuBLASLt for GEMM, cuRAND and the
/// runtime through candle); `basal setup` installs them.
pub const CUDA_RUNTIME_LIBS: [&str; 4] = ["libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12", "libcurand.so.10"];

const GB: f64 = 1e9;
/// memory sizes (RAM, GPU) in GiB, as the systems report them
const GIB: f64 = (1u64 << 30) as f64;

/// Run the checks; prints the report (text or `--json`) and returns false when something blocks `basal serve`.
pub fn run(file: Option<PathBuf>, model_refs: &[String], as_json: bool) -> Result<bool> {
    let mut r = Report::default();
    build(&mut r);
    system(&mut r);
    if let Some(c) = configuration(&mut r, file, model_refs) {
        // Even when Edge selects a GPU, its ggml modules have their own runtime requirements.
        let gpus = if c.models.iter().any(|m| !m.model_options.is_edge()) { gpu(&mut r) } else { None };
        if c.models.iter().any(|m| m.model_options.is_edge()) {
            edge_library(&mut r);
            if c.batches.enabled {
                r.fail("config", "Edge does not support background batches", "disable `batches.enabled`");
            }
        }
        models(&mut r, &c, gpus.as_deref());
        port(&mut r, &c);
    }
    let worst = r.0.iter().map(|c| c.level).max().unwrap_or(Level::Ok);
    if as_json {
        let checks: Vec<Value> =
            r.0.iter()
                .map(|c| {
                    let fix = c.fix.as_deref().map(crate::term::plain);
                    json!({"area": c.area, "level": c.level.tag().to_lowercase(), "what": crate::term::plain(&c.what), "fix": fix})
                })
                .collect();
        println!("{}", serde_json::to_string_pretty(&json!({"ok": worst < Level::Fail, "checks": checks}))?);
    } else {
        use crate::term::{paint, rich, tilde, Stream::Stdout as O, Style};
        let mark = |l: Level| match l {
            Level::Ok => paint(O, Style::Green, "✓"),
            Level::Info => paint(O, Style::Cyan, "·"),
            Level::Warn => paint(O, Style::Yellow, "!"),
            Level::Fail => paint(O, Style::Red, "✗"),
        };
        let mut area = "";
        for c in &r.0 {
            if c.area != area {
                area = c.area;
                println!("{}", paint(O, Style::Bold, area));
            }
            let base = match c.level {
                Level::Fail => Some(Style::Red),
                Level::Warn => Some(Style::Yellow),
                _ => None,
            };
            println!("  {} {}", mark(c.level), rich(O, base, &tilde(&c.what)));
            if let Some(f) = &c.fix {
                println!("    {} {}", paint(O, Style::Dim, "→"), rich(O, None, &tilde(f)));
            }
        }
        println!();
        let (style, line) = match worst {
            Level::Fail => (Style::Red, "✗ `basal serve` cannot run here yet: fix the ✗ lines above."),
            Level::Warn => (Style::Yellow, "! No blockers found for `basal serve`. Check the warnings above."),
            _ => (Style::Green, "✓ No blockers found for `basal serve`."),
        };
        println!("{}", rich(O, Some(style), line));
    }
    Ok(worst < Level::Fail)
}

fn command(cmd: &str, args: &[&str]) -> Option<String> {
    let out = std::process::Command::new(cmd).args(args).output().ok()?;
    out.status.success().then(|| String::from_utf8_lossy(&out.stdout).trim().to_string())
}

fn build(r: &mut Report) {
    r.ok("basal", format!("basal {}", crate::version()));
    // the binary itself (Homebrew links bin/basal to Cellar/basal-rs/<version>/bin/basal)
    let exe = std::env::current_exe().ok().map(|e| e.canonicalize().unwrap_or(e));
    let how = match exe.as_deref().map(Path::to_string_lossy) {
        Some(p) if p == "/usr/local/bin/basal" && Path::new("/.dockerenv").exists() => {
            "container image (update: `docker compose pull`)".to_string()
        }
        Some(p) if p.contains("/Cellar/") => "with Homebrew (update: `brew upgrade basal-rs`)".to_string(),
        Some(p) => p.to_string(),
        None => "unknown location".to_string(),
    };
    r.info("basal", format!("installed: {how}"));
    if let Some(v) = crate::update::notice() {
        r.warn("basal", format!("version {v} is available"), crate::update::how());
    }
}

/// Inspect the path without loading any operator-supplied code.
fn edge_library(r: &mut Report) {
    let path = std::env::var_os("BASAL_EDGE_LIB").map(PathBuf::from);
    if let Some(path) = path.filter(|p| p.is_absolute() && p.is_file()) {
        r.info("edge", format!("BASAL_EDGE_LIB={} (ABI and backend availability unchecked)", crate::term::P(&path)));
    } else {
        r.fail(
            "edge",
            "BASAL_EDGE_LIB must be an absolute path to a regular file",
            "set BASAL_EDGE_LIB to a trusted basal-edge ABI 1 library with its ggml modules (docs/EDGE.md)",
        );
    }
    #[cfg(unix)]
    if std::env::var_os("GGML_VK_DISABLE_INTEGER_DOT_PRODUCT").is_none()
        && std::env::var_os("BASAL_EDGE_VULKAN_INTEGER_DOT").is_none_or(|v| v != "1")
    {
        r.fail(
            "edge",
            "Edge requires a preset Vulkan policy before backend registration, even for CPU",
            "set GGML_VK_DISABLE_INTEGER_DOT_PRODUCT=1 before starting the server",
        );
    }
}

fn system(r: &mut Report) {
    let (os, arch) = (std::env::consts::OS, std::env::consts::ARCH);
    let name = if os == "macos" {
        command("sw_vers", &["-productVersion"]).map(|v| format!("macOS {v}"))
    } else {
        std::fs::read_to_string("/etc/os-release").ok().and_then(|s| {
            s.lines().find_map(|l| l.strip_prefix("PRETTY_NAME=").map(|v| v.trim_matches('"').to_string()))
        })
    };
    r.ok("system", format!("{} ({arch})", name.unwrap_or_else(|| os.to_string())));
    if os == "linux" {
        if let Some(v) = command("getconf", &["GNU_LIBC_VERSION"]) {
            r.info("system", v);
        }
    }
    if let Some(b) = memory_bytes() {
        r.ok("system", format!("memory {:.1} GiB", b as f64 / GIB));
    }
}

fn memory_bytes() -> Option<u64> {
    if cfg!(target_os = "macos") {
        command("sysctl", &["-n", "hw.memsize"])?.parse().ok()
    } else {
        let m = std::fs::read_to_string("/proc/meminfo").ok()?;
        let kb: u64 =
            m.lines().find_map(|l| l.strip_prefix("MemTotal:"))?.trim().trim_end_matches("kB").trim().parse().ok()?;
        Some(kb * 1024)
    }
}

/// A GPU `basal serve` selects with the `device` number of a model.
struct Gpu {
    name: String,
    /// memory available to the models (bytes), when known
    memory: Option<u64>,
    /// CUDA compute capability
    cap: Option<(u32, u32)>,
    /// CUDA streaming multiprocessors
    sms: Option<u32>,
}

/// GPU checks; returns the GPUs by `device` number, None when the numbers are unknown. CUDA: the devices the driver
/// shows this process, by ordinal (the numbering of `basal serve` started with the same environment).
fn gpu(r: &mut Report) -> Option<Vec<Gpu>> {
    if let Some(b) = crate::paths::cuda_binary() {
        r.info("gpu", format!("GPU commands run the CUDA build {}", crate::term::P(&b)));
    } else if basal_gpu::BUILD_BACKEND == "no GPU backend" {
        r.fail(
            "gpu",
            "this build has no GPU backend",
            "use a release package or the container image, or build with --features basal-cli/cuda",
        );
    }
    #[cfg(all(feature = "intel", not(feature = "cuda"), not(target_os = "macos")))]
    return intel_gpu(r).map(|g| vec![g]);
    #[cfg(not(all(feature = "intel", not(feature = "cuda"), not(target_os = "macos"))))]
    candle_gpu(r)
}

/// The Intel Vulkan device the backend selects and its heap budget, queried through one device.
#[cfg(all(feature = "intel", not(feature = "cuda"), not(target_os = "macos")))]
fn intel_gpu(r: &mut Report) -> Option<Gpu> {
    let info = match basal_gpu::intel::info() {
        Ok(info) => info,
        Err(e) => {
            r.fail("gpu", format!("{e:#}"), "install Vulkan loader and Intel Mesa driver (Arch: vulkan-intel)");
            return None;
        }
    };
    r.ok("gpu", format!("{}; Intel Vulkan, {}", info.name, info.driver));
    let memory = match info.memory {
        Ok(memory) => {
            if memory.unified {
                r.info("gpu", "GPU shares host RAM; weights and activations compete with the desktop");
            }
            r.info("gpu", format!("Vulkan heap budget: {:.1} GiB available", memory.available_bytes as f64 / GIB));
            Some(memory.available_bytes)
        }
        Err(e) => {
            r.warn(
                "gpu",
                format!("Vulkan memory telemetry unavailable: {e:#}"),
                "update the Intel Vulkan driver to support VK_EXT_memory_budget",
            );
            None
        }
    };
    Some(Gpu { name: info.name, memory, cap: None, sms: None })
}

/// Metal or NVIDIA CUDA checks.
#[cfg_attr(
    all(feature = "intel", not(feature = "cuda"), not(target_os = "macos")),
    expect(dead_code, reason = "the Intel build checks its Vulkan device instead")
)]
fn candle_gpu(r: &mut Report) -> Option<Vec<Gpu>> {
    if cfg!(target_os = "macos") {
        if std::env::consts::ARCH != "aarch64" {
            r.fail("gpu", "Intel Mac: the Metal backend needs Apple Silicon (M1 or newer)", "use an Apple Silicon Mac");
            return None;
        }
        #[cfg(target_os = "macos")]
        match basal_gpu::metal_info() {
            Some((name, ws)) => {
                r.ok("gpu", format!("{name}, Metal; recommended working set {:.1} GiB", ws as f64 / GIB));
                return Some(vec![Gpu { name, memory: Some(ws), cap: None, sms: None }]);
            }
            None => r.fail("gpu", "no Metal device", "Metal is part of macOS on Apple Silicon; check the system"),
        }
        return None;
    }
    if std::env::consts::OS != "linux" {
        r.fail("gpu", "no GPU backend for this system", "basal-rs runs on macOS (Apple Silicon) and Linux (NVIDIA)");
        return None;
    }
    let q = command(
        "nvidia-smi",
        &["--query-gpu=name,driver_version,compute_cap,memory.total", "--format=csv,noheader,nounits"],
    );
    let Some(q) = q else {
        r.fail(
            "gpu",
            "no NVIDIA driver (nvidia-smi not found or failing)",
            format!("install the NVIDIA driver {}.{} or newer", MIN_DRIVER.0, MIN_DRIVER.1),
        );
        cuda_libs(r);
        return None;
    };
    // the inventory of the machine, numbered as nvidia-smi numbers it (not necessarily as CUDA does)
    let mut caps = Vec::new();
    for (i, line) in q.lines().enumerate() {
        let f: Vec<&str> = line.split(',').map(str::trim).collect();
        if f.len() < 4 {
            continue;
        }
        let (name, driver, cap, mem_mib) = (f[0], f[1], f[2], f[3]);
        let mem = mem_mib.parse::<u64>().ok().map(|m| m * 1024 * 1024);
        r.ok(
            "gpu",
            format!("nvidia-smi GPU {i}: {name}, {:.1} GiB, compute capability {cap}", mem.unwrap_or(0) as f64 / GIB),
        );
        caps.push(version_pair(cap));
        // one driver serves every GPU
        if i == 0 {
            let d = version_pair(driver);
            if d.is_some_and(|d| d >= MIN_DRIVER) {
                r.ok("gpu", format!("driver {driver}"));
            } else {
                r.fail(
                    "gpu",
                    format!(
                        "driver {driver}: the kernels (CUDA 12.9 PTX) need {}.{} or newer",
                        MIN_DRIVER.0, MIN_DRIVER.1
                    ),
                    "update the NVIDIA driver",
                );
            }
        }
    }
    // every GPU of the machine is too old, so none the process may see runs the kernels
    if !caps.is_empty() && caps.iter().all(|c| c.is_some_and(|c| c < MIN_COMPUTE_CAP)) {
        r.fail("gpu", min_cap_message("every GPU"), "use a newer GPU");
    }
    let devices = cuda_devices(r);
    cuda_libs(r);
    devices
}

fn min_cap_message(what: &str) -> String {
    format!(
        "{what}: the kernels need compute capability {}.{} or newer (A100, RTX 30xx and later)",
        MIN_COMPUTE_CAP.0, MIN_COMPUTE_CAP.1
    )
}

/// The CUDA devices of this process by ordinal, as `basal serve` started with the same environment numbers them;
/// None when the driver cannot be asked.
fn cuda_devices(r: &mut Report) -> Option<Vec<Gpu>> {
    for var in ["CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER"] {
        if let Some(v) = std::env::var_os(var) {
            r.info("gpu", format!("{var}={}", v.to_string_lossy()));
        }
    }
    let devices = match query_cuda_devices() {
        Ok(d) => d,
        Err(e) => {
            r.warn(
                "gpu",
                format!("CUDA devices unknown: {e:#}"),
                "the memory and compute capability of each model's `device` are not checked; check the NVIDIA \
                 driver (libcuda.so.1)",
            );
            return None;
        }
    };
    if devices.is_empty() {
        r.warn("gpu", "the CUDA driver shows this process no GPU", "check CUDA_VISIBLE_DEVICES");
    }
    for (i, d) in devices.iter().enumerate() {
        let cap = d.cap.map_or_else(|| "unknown".to_string(), |(a, b)| format!("{a}.{b}"));
        let mem = d.memory.map_or_else(|| "memory unknown".to_string(), |m| format!("{:.1} GiB", m as f64 / GIB));
        r.ok("gpu", format!("CUDA device {i}: {}, {mem}, compute capability {cap}", d.name));
    }
    Some(devices)
}

/// The devices from the CUDA driver API (libcuda.so.1, the driver's own library), which applies
/// `CUDA_VISIBLE_DEVICES` and `CUDA_DEVICE_ORDER` as the CUDA build does; no context is created.
fn query_cuda_devices() -> Result<Vec<Gpu>> {
    use std::ffi::{c_char, c_int, c_uint, CStr};
    // CUresult and CUdevice_attribute are C enums, CUdevice an int (cuda.h)
    type CuResult = c_uint;
    type CuDevice = c_int;
    const SUCCESS: CuResult = 0;
    const ERROR_NO_DEVICE: CuResult = 100;
    const CAP_MAJOR: c_uint = 75;
    const CAP_MINOR: c_uint = 76;
    const MULTIPROCESSORS: c_uint = 16;
    // SAFETY: loads the NVIDIA driver library by its fixed name. The handle is leaked: cuInit may start driver threads
    // running the library's code, so it must stay mapped for the rest of the process.
    let lib: &'static libloading::Library =
        Box::leak(Box::new(unsafe { libloading::Library::new("libcuda.so.1") }.context("loading libcuda.so.1")?));
    // SAFETY: the signatures of the CUDA driver API (cuda.h, a stable C ABI); cuDeviceTotalMem_v2 is the size_t
    // variant cuda.h maps cuDeviceTotalMem to. The library stays loaded (above), so the functions stay valid.
    let (init, count, get, name, total_mem, attribute) = unsafe {
        (
            *lib.get::<unsafe extern "C" fn(c_uint) -> CuResult>(b"cuInit\0")?,
            *lib.get::<unsafe extern "C" fn(*mut c_int) -> CuResult>(b"cuDeviceGetCount\0")?,
            *lib.get::<unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult>(b"cuDeviceGet\0")?,
            *lib.get::<unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult>(b"cuDeviceGetName\0")?,
            *lib.get::<unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult>(b"cuDeviceTotalMem_v2\0")?,
            *lib.get::<unsafe extern "C" fn(*mut c_int, c_uint, CuDevice) -> CuResult>(b"cuDeviceGetAttribute\0")?,
        )
    };
    let check = |what: &str, res: CuResult| {
        anyhow::ensure!(res == SUCCESS, "{what}: CUDA driver error {res}");
        Ok(())
    };
    // SAFETY: cuInit takes flags (0, the only valid value) and may be called any number of times
    match unsafe { init(0) } {
        SUCCESS => {}
        // CUDA_VISIBLE_DEVICES hides every GPU, or there is none
        ERROR_NO_DEVICE => return Ok(Vec::new()),
        res => check("cuInit", res)?,
    }
    let mut n: c_int = 0;
    // SAFETY: the driver is initialised; `n` is a valid out-pointer for the call
    check("cuDeviceGetCount", unsafe { count(&mut n) })?;
    (0..n)
        .map(|ordinal| {
            let mut dev: CuDevice = 0;
            // SAFETY: ordinal in 0..count; `dev` is a valid out-pointer
            check("cuDeviceGet", unsafe { get(&mut dev, ordinal) })?;
            let mut buf = [0u8; 256];
            // SAFETY: `buf` is writable for the length passed (256 fits c_int); the driver writes at most that many
            // bytes. The name is read up to the first NUL inside `buf` below, so a missing terminator is harmless.
            check("cuDeviceGetName", unsafe { name(buf.as_mut_ptr().cast(), 256, dev) })?;
            let name = CStr::from_bytes_until_nul(&buf)
                .map_or_else(|_| String::from_utf8_lossy(&buf).into_owned(), |s| s.to_string_lossy().into_owned());
            let mut bytes = 0usize;
            // SAFETY: `dev` from cuDeviceGet; `bytes` is a valid out-pointer
            let res = unsafe { total_mem(&mut bytes, dev) };
            let memory = (res == SUCCESS).then_some(bytes as u64);
            let attr = |a: c_uint| {
                let mut v: c_int = 0;
                // SAFETY: `dev` from cuDeviceGet, `a` a valid attribute; `v` is a valid out-pointer
                (unsafe { attribute(&mut v, a, dev) } == SUCCESS).then(|| u32::try_from(v).ok()).flatten()
            };
            let cap = attr(CAP_MAJOR).zip(attr(CAP_MINOR));
            Ok(Gpu { name, memory, cap, sms: attr(MULTIPROCESSORS) })
        })
        .collect()
}

fn version_pair(v: &str) -> Option<(u32, u32)> {
    let mut it = v.split('.');
    Some((it.next()?.parse().ok()?, it.next().unwrap_or("0").parse().ok()?))
}

/// Linux: the shared libraries the CUDA build needs, found as the dynamic loader would find them or installed by
/// `basal setup`; then whether the CUDA build of the package starts with them.
fn cuda_libs(r: &mut Report) {
    // SAFETY: only the known NVIDIA driver library is loaded and no symbols are retained after it is dropped.
    if unsafe { libloading::Library::new("libcuda.so.1") }.is_ok() {
        r.ok("cuda", "libcuda.so.1 (driver)");
    } else {
        r.fail("cuda", "libcuda.so.1 not found", "part of the NVIDIA driver: install the driver");
    }
    let managed = crate::setup::cuda_lib_dir();
    let mut missing = Vec::new();
    for lib in CUDA_RUNTIME_LIBS {
        if managed.join(lib).exists() {
            r.ok("cuda", format!("{lib} ({})", crate::term::P(&managed)));
        // SAFETY: lib is one of the fixed NVIDIA runtime library names; no symbols outlive this probe.
        } else if unsafe { libloading::Library::new(lib) }.is_ok() {
            r.ok("cuda", format!("{lib} (system)"));
        } else {
            missing.push(lib);
        }
    }
    if !missing.is_empty() {
        r.fail(
            "cuda",
            format!("not found: {}", missing.join(", ")),
            "`basal setup` (downloads the CUDA 12.9 libraries from NVIDIA, ~1 GB, into the user data directory)",
        );
        return;
    }
    if let Some(b) = crate::paths::cuda_binary() {
        match crate::cuda_command(&b).arg("--version").output() {
            Ok(o) if o.status.success() => {
                r.ok("cuda", format!("CUDA build starts: {}", String::from_utf8_lossy(&o.stdout).trim()))
            }
            Ok(o) => r.fail(
                "cuda",
                format!("CUDA build does not start: {}", String::from_utf8_lossy(&o.stderr).trim()),
                "`basal setup --force`; check that the package matches this system (glibc 2.28 or newer)",
            ),
            Err(e) => r.fail("cuda", format!("{}: {e}", crate::term::P(&b)), "reinstall basal"),
        }
    }
}

/// The configuration `basal serve` would use with the same `--config` / `--model`.
fn configuration(r: &mut Report, file: Option<PathBuf>, model_refs: &[String]) -> Option<ServeConfig> {
    match config::select(file, model_refs) {
        Ok((config::Source::File(p), c)) => {
            r.ok("config", format!("{} ({} model(s))", crate::term::P(&p), c.models.len()));
            Some(c)
        }
        Ok((config::Source::Models, c)) => {
            let ms: Vec<String> = c.models.iter().map(config::describe).collect();
            r.ok("config", format!("--model {}", ms.join(", ")));
            Some(c)
        }
        Ok((config::Source::Builtin, c)) => {
            r.info(
                "config",
                format!(
                    "no `--model` and no {} here: `basal serve` serves {} (`basal init` writes {0})",
                    crate::paths::CONFIG_NAME,
                    crate::models::default_model().repo
                ),
            );
            Some(c)
        }
        Err(e) => {
            let fix = if model_refs.is_empty() {
                "fix the file, write a new one (`basal init --force`) or give the model: `basal serve --model 2.0-4.5B`"
            } else {
                "`--model` takes 2.0-mini/2.0-4.5B/2.0-max, omni-mini/omni-max, a name (owner Remek), \
                 owner/name, each with @revision, or a model directory; mini/4.5B/max select basal-1.5"
            };
            r.fail("config", format!("{e:#}"), fix);
            None
        }
    }
}

/// A missing estimate must not hide a capacity warning for the other models.
#[derive(Default)]
struct WeightTotal {
    known: u64,
    incomplete: bool,
}

impl WeightTotal {
    fn add(&mut self, bytes: Option<u64>) {
        // A missing checkpoint size is represented by zero, including proportional split estimates.
        match bytes {
            Some(n) if n > 0 => self.known = self.known.saturating_add(n),
            _ => self.incomplete = true,
        }
    }

    fn report_gap(&self, r: &mut Report, memory: &str) {
        if !self.incomplete {
            return;
        }
        if self.known == 0 {
            r.info("models", format!("{memory}: weight estimate unavailable"));
        } else {
            let known = self.known as f64 / GIB;
            r.info("models", format!("{memory}: incomplete estimate, known weights alone ~{known:.2} GiB"));
        }
    }
}

fn models(r: &mut Report, c: &ServeConfig, gpus: Option<&[Gpu]>) {
    let mut download = 0u64;
    let mut manifest_names = Vec::new();
    let mut resident = std::collections::BTreeMap::<usize, WeightTotal>::new();
    let mut host = WeightTotal::default();
    let mut repos = Vec::new();
    // replica groups and layer splits (several devices) whose GPUs are compared below
    let mut groups: Vec<(String, config::Placement)> = Vec::new();
    // the backend of `basal serve`: this build's, or the CUDA build of the Linux package
    let cuda = cfg!(feature = "cuda") || crate::paths::cuda_binary().is_some();
    for m in &c.models {
        let mut snapshot = match (&m.path, &m.repo) {
            (None, Some(repo)) => config::cached_snapshot(repo, m.revision.as_deref()),
            _ => None,
        };
        let name = manifest_name(r, m, snapshot.as_deref());
        // Before download, the repository identifies a catalog entry. Routing always requires the actual manifest.
        let entry = match &name {
            Some(name) => crate::models::by_name(name),
            None => m.repo.as_deref().and_then(crate::models::by_repo),
        };
        let mut configured = m.clone();
        let gpu = gpus.and_then(|gs| gs.get(m.device()));
        let hardware = gpu.and_then(|gpu| gpu.cap.zip(gpu.memory));
        if let (true, Some(entry), Some((cap, bytes))) = (cuda, entry, hardware) {
            configured.select_omni(entry.id, cap, bytes);
        }
        let m = &configured;
        if let (Some(routing), Some(name)) = (&c.routing, name) {
            if let Err(e) = routing.validate_model_options(&name, m) {
                r.fail("models", format!("{e:#}"), "correct this model's options or remove it from the cascade");
            }
            manifest_names.push(name);
        }
        let options = &m.model_options;
        if options.omni_document {
            let weights = if options.is_w8a16() { "W8A16" } else { "BF16" };
            r.info("models", format!("{}: Omni document profile, {weights}, host tables", config::describe(m)));
        } else if cuda && hardware.is_none() && m.recheck.is_some() && entry.is_some_and(|e| m.supports_omni(e.id)) {
            r.warn(
                "models",
                format!("{}: cannot confirm the Omni profile for recheck", config::describe(m)),
                "check the selected GPU's compute capability and total memory",
            );
        } else if m.recheck.is_some() {
            r.fail(
                "models",
                format!("{}: recheck requires the Omni document profile", config::describe(m)),
                "check the CUDA device, BF16 and host tables or remove recheck",
            );
        }
        let table_estimate = if options.is_edge() || options.wants_tables() {
            if options.is_w8a16() && !cuda {
                r.fail("models", format!("{}: int8 requires CUDA", config::describe(m)), "use dense weights");
                continue;
            }
            if options.wants_tables() && !cuda && !basal_gpu::METAL_BACKEND {
                r.fail(
                    "models",
                    format!("{}: table offload requires CUDA or Metal", config::describe(m)),
                    "use a CUDA or Metal build",
                );
                continue;
            }
            let dir = m.path.as_deref().or(snapshot.as_deref());
            let capacity = gpu.and_then(|gpu| gpu.memory);
            match check_omni(r, m, entry, dir, capacity, &mut repos) {
                Ok(_) if options.is_edge() => continue,
                Ok(bytes) => bytes,
                Err(e) => {
                    r.fail(
                        "models",
                        format!("{}: {e:#}", config::describe(m)),
                        "check model files and mode in docs/EDGE.md",
                    );
                    continue;
                }
            }
        } else {
            None
        };
        if entry.is_some_and(|e| e.id == crate::models::ModelId::OmniPico) && m.dtype != "auto" {
            if let Err(e) = basal_gpu::Precision::parse(&m.dtype).and_then(config::check_pico_precision) {
                r.fail("models", format!("{}: {e:#}", config::describe(m)), "use dtype auto");
                continue;
            }
        }
        let packed = entry.filter(|e| e.requires_u1());
        if let Some(entry) = packed {
            if let Err(e) = m.check_compact(entry.name(), cuda) {
                r.fail(
                    "models",
                    format!("{}: {e:#}", config::describe(m)),
                    "use one CUDA or Metal device with dtype auto or bf16 and the default Compact settings",
                );
                continue;
            }
        }
        // the check `basal serve` makes before any download (with its default kernel set, fused)
        let checked = config::check_quantization(&config::describe(m), &m.quantization, &m.dtype, "fused", cuda);
        let quantization = match checked {
            Ok(q) => q,
            Err(e) => {
                r.fail("models", format!("{e:#}"), quantization_fix(&m.quantization));
                continue;
            }
        };
        let placement = match m.placement() {
            Ok(p) => p,
            Err(e) => {
                r.fail(
                    "models",
                    format!("{}: {e:#}", config::describe(m)),
                    "`device: N` for one GPU, `replica_devices: [N, M]` (distinct CUDA devices) for replicas, or \
                     `layer_split: [{device: N, layers: K}, ...]` for one model over several GPUs",
                );
                continue;
            }
        };
        // the static checks `basal serve` makes of a layer split before any download
        if let Some(split) = placement.split() {
            if let Err(e) = config::check_layer_split(&config::describe(m), split, &m.dtype, "fused", cuda) {
                r.fail(
                    "models",
                    format!("{e:#}"),
                    "`layer_split` runs on the CUDA build with `dtype: f16`; otherwise give the model one `device`",
                );
                continue;
            }
        }
        if placement.shared_devices().is_some() {
            groups.push((config::describe(m), placement.clone()));
        }
        // the checkpoint is loaded on every device of the model
        let mut bytes = 0u64;
        // q8_0 / q4_k: the weight estimate needs the model's config.json (local or cached)
        let mut model_dir = None;
        let settings = m.model_options.varloop();
        if packed.is_some() || settings != basal_core::calibration::VarLoopSettings::default() {
            let checked = m.path.as_deref().or(snapshot.as_deref()).map(|dir| -> Result<()> {
                settings.check_checkpoint(dir)?;
                if let Some(entry) = packed {
                    check_packed_files(dir, entry)?;
                }
                Ok(())
            });
            match checked {
                Some(Ok(())) => (),
                Some(Err(error)) => {
                    // The Hub can return a partial snapshot. A local path must already be complete.
                    let missing = error
                        .downcast_ref::<std::io::Error>()
                        .is_some_and(|e| e.kind() == std::io::ErrorKind::NotFound);
                    if m.path.is_some() || !missing {
                        r.fail(
                            "models",
                            format!("{}: {error:#}", config::describe(m)),
                            "check VarLoop settings and restore Cortex files from the same checkpoint revision",
                        );
                        continue;
                    }
                    snapshot = None;
                }
                None => r.info(
                    "models",
                    format!("{}: VarLoop metadata unavailable, checked at load time", config::describe(m)),
                ),
            }
        }
        let snapshot = snapshot.filter(|dir| config::has_model_files(dir));
        match (&m.path, &m.repo) {
            (Some(p), _) => match basal_core::checkpoint::bytes(p) {
                Ok(md) => {
                    bytes += md;
                    model_dir = Some(p.clone());
                    r.ok("models", format!("{}: local, {:.1} GB", crate::term::P(&p), md as f64 / GB));
                }
                Err(_) => r.fail(
                    "models",
                    format!("{}: no complete safetensors checkpoint", crate::term::P(&p)),
                    "a model directory holds config.json, basal.json, tokenizer.json and model.safetensors; or use a repository",
                ),
            },
            (None, Some(repo)) => {
                let size = config::known_size_gb(m).map(|g| (g * GB) as u64);
                let at = m.revision.as_deref().unwrap_or("main");
                match snapshot {
                    Some(dir) => {
                        let b = basal_core::checkpoint::bytes(&dir).unwrap_or(0);
                        bytes += b;
                        r.ok("models", format!("{repo}@{}: cached, {:.1} GB", short_revision(at), b as f64 / GB));
                        model_dir = Some(dir);
                    }
                    None => {
                        download += size.unwrap_or(0);
                        bytes += size.unwrap_or(0);
                        repos.push((repo.clone(), at.to_string()));
                        r.info(
                            "models",
                            match size {
                                Some(s) => format!(
                                    "{repo}@{}: {:.1} GB to download at the first start",
                                    short_revision(at),
                                    s as f64 / GB
                                ),
                                None => format!("{repo}@{}: to download at the first start", short_revision(at)),
                            },
                        );
                    }
                }
            }
            _ => {}
        }
        if m.model_options.gemma_host_layers.unwrap_or(0) > 0 {
            let check = || -> Result<()> {
                anyhow::ensure!(placement.split().is_none(), "gemma_host_layers is incompatible with layer_split");
                if let Some(dir) = model_dir.as_deref() {
                    let two_way = basal_core::manifest::TwoWay::load(dir)?.is_some();
                    m.model_options.check_host_layers(&architecture(dir)?, two_way)?;
                }
                Ok(())
            };
            if let Err(e) = check() {
                r.fail(
                    "models",
                    format!("{}: {e:#}", config::describe(m)),
                    "remove gemma_host_layers or select a valid layer count for a two-way Gemma model on one device",
                );
                continue;
            }
        }
        let checkpoint = bytes;
        if quantization != basal_gpu::Quantization::None {
            bytes = quantized_bytes(r, m, model_dir.as_deref(), bytes, quantization);
        }
        match placement.split() {
            None => {
                let estimate = if options.wants_tables() {
                    table_estimate
                } else if (cuda || basal_gpu::METAL_BACKEND) && quantization == basal_gpu::Quantization::None {
                    gpu_weight_bytes(r, m, model_dir.as_deref(), packed, bytes)
                        .inspect_err(|e| {
                            let message = format!("{}: weight estimate unavailable ({e:#})", config::describe(m));
                            if packed.is_some() && model_dir.is_some() {
                                r.fail("models", message, "check the packed model metadata and dtype");
                            } else {
                                r.info("models", message);
                            }
                        })
                        .ok()
                } else {
                    Some(WeightBytes::gpu_only(bytes))
                };
                for d in placement.instances().into_iter().flatten() {
                    // Only Metal allocations count towards its recommended working set.
                    resident.entry(d).or_default().add(estimate.map(|b| b.gpu));
                    if basal_gpu::METAL_BACKEND {
                        // Both CPU and GPU allocations use the same physical RAM.
                        host.add(estimate.map(|b| b.gpu.saturating_add(b.host)));
                    } else if m.model_options.gemma_host_layers.unwrap_or(0) > 0 {
                        host.add(estimate.map(|b| b.host));
                    }
                }
            }
            // each stage holds its part of the weights
            Some(split) => {
                for (d, b) in split_bytes(r, m, split, model_dir.as_deref(), checkpoint, bytes, quantization) {
                    resident.entry(d).or_default().add(Some(b));
                }
            }
        }
    }
    for (model, placement) in &groups {
        let Some(devices) = placement.shared_devices() else { continue };
        let split = placement.split().is_some();
        if !cuda {
            // a layer split was refused above without the CUDA backend
            r.fail(
                "models",
                format!("{model}: replicas on devices {devices:?} need the CUDA build"),
                "remove `replica_devices` from the configuration",
            );
            continue;
        }
        // missing devices are reported per device below; GPUs of unknown type are not compared
        let Some(gpus) = gpus else { continue };
        let Some(kinds) = devices.iter().map(|&d| gpus.get(d)).collect::<Option<Vec<_>>>() else { continue };
        let kind = |g: &Gpu| (g.name.clone(), g.cap, g.sms);
        if kinds.iter().any(|g| kind(g) != kind(kinds[0])) {
            let listed: Vec<String> = devices
                .iter()
                .zip(&kinds)
                .map(|(d, g)| {
                    let cap = g.cap.map_or_else(|| "unknown".to_string(), |(a, b)| format!("{a}.{b}"));
                    let sms = g.sms.map_or_else(|| "unknown".to_string(), |n| n.to_string());
                    format!("device {d}: {}, compute capability {cap}, {sms} SMs", g.name)
                })
                .collect();
            if split {
                r.fail(
                    "models",
                    format!("{model}: a layer split needs GPUs of one type ({})", listed.join("; ")),
                    "list devices of one GPU type in `layer_split`; models of their own may use other GPUs",
                );
            } else {
                r.fail(
                    "models",
                    format!("{model}: replicas need GPUs of one type ({})", listed.join("; ")),
                    "list devices of one GPU type in `replica_devices`; models of their own may use other GPUs",
                );
            }
        } else if split {
            r.ok("models", format!("{model}: layer split over devices {devices:?} ({})", kinds[0].name));
        } else {
            r.ok("models", format!("{model}: {} replicas on devices {devices:?} ({})", devices.len(), kinds[0].name));
        }
    }
    host.report_gap(r, if basal_gpu::METAL_BACKEND { "Unified memory" } else { "Host RAM" });
    if host.known > 0 {
        if let Some(total) = memory_bytes().filter(|&total| host.known > total) {
            let (weights, advice) = if basal_gpu::METAL_BACKEND {
                ("CPU and GPU weights", "serve fewer or smaller models")
            } else {
                ("offloaded weights", "lower `gemma_host_layers` or serve fewer replicas or models")
            };
            r.warn(
                "models",
                format!(
                    "{weights} alone need ~{:.2} GiB of RAM, {:.2} GiB installed",
                    host.known as f64 / GIB,
                    total as f64 / GIB
                ),
                advice,
            );
        }
    }
    let several = resident.keys().any(|&d| d > 0);
    for (&device, resident) in &resident {
        resident.report_gap(r, &format!("GPU memory on device {device}"));
        if device > 0 && !cuda {
            r.fail(
                "models",
                format!("device {device}: this build's GPU backend runs on device 0 only"),
                "remove `device` from the configuration (several devices need the CUDA build)",
            );
            continue;
        }
        // numbering unknown (no GPU found, or the CUDA driver cannot be asked): reported in the GPU checks
        let Some(gpus) = gpus else { continue };
        let Some(g) = gpus.get(device) else {
            r.fail(
                "models",
                format!("device {device}: this process sees {} GPU(s), numbered from 0", gpus.len()),
                if cuda {
                    "set `device` of the model to one of the CUDA devices above (CUDA_VISIBLE_DEVICES selects and \
                     renumbers them)"
                } else {
                    "remove `device` from the configuration"
                },
            );
            continue;
        };
        let on = if several { format!(" on device {device} ({})", g.name) } else { String::new() };
        if g.cap.is_some_and(|c| c < MIN_COMPUTE_CAP) {
            r.fail("models", min_cap_message(&format!("device {device} ({})", g.name)), "give the models a newer GPU");
        }
        let Some(b) = g.memory else { continue };
        // Allow a rough margin for activations and caches.
        let need = resident.known as f64 * 1.1;
        if need > b as f64 {
            let models = if resident.incomplete { "known models alone" } else { "models" };
            r.warn(
                "models",
                format!("{models}{on} need ~{:.1} GiB of GPU memory, {:.1} GiB available", need / GIB, b as f64 / GIB),
                if cuda {
                    "serve fewer or smaller models (`basal serve --model mini`) or spread them over GPUs \
                     (`device` per model)"
                } else {
                    "serve fewer or smaller models (`basal serve --model mini`)"
                },
            );
        } else if !resident.incomplete && resident.known > 0 {
            r.ok("models", format!("GPU memory{on}: ~{:.1} of {:.1} GiB", need / GIB, b as f64 / GIB));
        }
    }
    if download > 0 {
        let dir = hf_cache_dir();
        match free_bytes(&dir) {
            Some(free) if free < download + download / 10 => r.fail(
                "disk",
                format!(
                    "{}: {:.1} GB free, {:.1} GB to download",
                    crate::term::P(&dir),
                    free as f64 / GB,
                    download as f64 / GB
                ),
                "free disk space or set `HF_HOME` to a larger disk",
            ),
            Some(free) => r.ok("disk", format!("{}: {:.1} GB free", crate::term::P(&dir), free as f64 / GB)),
            None => {}
        }
    }
    if !repos.is_empty() {
        hub(r, &repos);
    }
    if cfg!(feature = "cuda") && !resident.is_empty() {
        let gpus = crate::config::bundled_gpus();
        let built_in = if gpus.is_empty() { "none".to_string() } else { gpus.join(", ") };
        r.info("models", format!("GEMM tables: {}; built in for: {built_in}", crate::term::P(&c.gemm_cache)));
    }
    check_routing(r, c, &manifest_names);
}

/// Inspect the file header only. The server verifies the content digest and loads the native library.
fn edge_gguf(path: &Path) -> Result<u64> {
    use std::io::Read;
    let meta = path.metadata()?;
    anyhow::ensure!(meta.is_file(), "expected a regular file");
    let mut magic = [0; 4];
    std::fs::File::open(path)?.read_exact(&mut magic)?;
    anyhow::ensure!(&magic == b"GGUF", "missing GGUF signature");
    Ok(meta.len())
}

/// Edge consumes just the base model metadata. Table offload also needs the normal checkpoint checks.
fn check_omni(
    r: &mut Report,
    m: &config::ModelConfig,
    entry: Option<&CatalogEntry>,
    dir: Option<&Path>,
    capacity: Option<u64>,
    repos: &mut Vec<(String, String)>,
) -> Result<Option<WeightBytes>> {
    m.check_serving_mode()?;
    let opts = &m.model_options;
    let model = config::describe(m);
    anyhow::ensure!(m.path.is_some() != m.repo.is_some(), "give exactly one of path or repo");
    anyhow::ensure!(m.revision.is_none() || m.repo.is_some(), "revision needs repo");
    anyhow::ensure!(!crate::row_fp8() && !crate::fused_u1(), "unset BASAL_GEMMA_FP8 and BASAL_U1_GEMM for Omni");
    let expected_shape = match entry {
        Some(model) => Some(opts.omni_shape(model.name())?),
        None if dir.is_none_or(|d| !d.join("basal.json").is_file()) => None,
        None => anyhow::bail!("Edge and table offload require Omni 2.0 Nano or Mini (excluding Preview)"),
    };
    if let Some(path) = &opts.calibration {
        anyhow::ensure!(path.is_file(), "missing calibration file {}", crate::term::P(path));
    }
    if opts.is_edge() {
        i32::try_from(opts.edge_threads.unwrap_or(0)).context("edge_threads exceeds C int")?;
        i32::try_from(opts.edge_batch_tokens.unwrap_or(0)).context("edge_batch_tokens exceeds C int")?;
        i64::try_from(opts.edge_gpu_mb.unwrap_or(0)).context("edge_gpu_mb exceeds int64")?;
        let path = opts.gguf.as_deref().context("missing gguf")?;
        let size = edge_gguf(path).with_context(|| format!("checking GGUF {}", crate::term::P(path)))?;
        let device = opts.edge_device.as_deref().unwrap_or("auto");
        r.info(
            "models",
            format!(
                "{model}: Edge device requested: {device}, local GGUF {:.2} GB (excluded from memory estimates)",
                size as f64 / GB
            ),
        );
    }
    let tables = if opts.table_offload.as_deref() == Some("auto") {
        capacity.map(crate::omni::auto_table_offload)
    } else {
        Some(opts.wants_tables())
    };
    anyhow::ensure!(
        !opts.is_w8a16() || tables != Some(false),
        "W8A16 needs active host tables. Set `table_offload: on` above 10 GiB"
    );
    let auto_calibration = (opts.is_w8a16() && !opts.no_calibration && opts.calibration.is_none())
        .then_some("CALIBRATION.int8_w8a16.json");
    let mut files = config::MODEL_METADATA.into_iter().chain(auto_calibration);
    if let Some(missing) = files.find(|f| dir.is_none_or(|d| !d.join(f).is_file())) {
        let repo = m.repo.as_ref().with_context(|| format!("missing {missing}"))?;
        // A missing checkpoint already schedules the Hub check below.
        if opts.is_edge() || dir.is_some_and(config::has_model_files) {
            r.info("models", format!("{model}: metadata to download at first start (missing {missing})"));
            repos.push((repo.clone(), m.revision.as_deref().unwrap_or("main").to_owned()));
        }
        return Ok(None);
    }
    let dir = dir.context("missing model metadata")?;
    let arch = architecture(dir)?;
    let basal_core::architecture::Architecture::Gemma4(cfg) = &arch else {
        anyhow::bail!("Edge and table offload require Gemma 4");
    };
    anyhow::ensure!(
        expected_shape == Some((cfg.hidden, cfg.layers.len()))
            && !cfg.text_only
            && !cfg.unified
            && cfg.moe.is_none()
            && basal_core::manifest::TwoWay::load(dir)?
                .is_some_and(|limits| !opts.is_edge() || limits.max_prompt <= 4096),
        "expected the two-way Omni 2.0 Nano or Mini base model metadata"
    );
    if opts.is_edge() {
        r.ok("models", format!("{model}: Edge metadata available locally"));
        return Ok(None);
    }
    let Some(tables) = tables else {
        r.info("models", format!("{model}: cannot resolve table_offload auto without GPU capacity"));
        return Ok(None);
    };
    let precision = basal_gpu::model_precision(m.model_options.effective_dtype(&m.dtype), &arch)?;
    let (mode, bytes) = if tables {
        let mode = if opts.is_w8a16() { "W8A16 with host tables" } else { "dense with host tables" };
        (mode, crate::benchmark::gemma_table_bytes(cfg, opts.is_w8a16())?)
    } else {
        ("table_offload auto off above 10 GiB", crate::benchmark::gemma_decoder_bytes(cfg, None, 0, precision)?)
    };
    r.info(
        "models",
        format!(
            "{model}: {mode}, decoder matrices ~{:.2} GiB on GPU \
             (estimate excludes norms, OS page cache and temporary buffers)",
            bytes.gpu as f64 / GIB
        ),
    );
    Ok(Some(bytes))
}

/// Read only the identity used for placement and routing. A full manifest can hash checkpoint weights.
fn manifest_name(r: &mut Report, model: &config::ModelConfig, snapshot: Option<&Path>) -> Option<String> {
    let dir = model.path.as_deref().or_else(|| snapshot.filter(|d| d.join("basal.json").is_file()))?;
    match crate::omni::manifest_name(dir) {
        Ok(name) => Some(name),
        Err(e) => {
            r.fail(
                "models",
                format!("{}: cannot identify model ({e:#})", config::describe(model)),
                "provide a valid basal.json with the physical model name",
            );
            None
        }
    }
}

fn check_routing(r: &mut Report, c: &ServeConfig, names: &[String]) {
    let Some(routing) = &c.routing else { return };
    let fix = "use exact names from basal.json in levels and default_model, keep cascade names distinct";
    let missing = c.models.len() - names.len();
    if missing == 0 {
        match routing.validate_models(names, c.default_model.as_deref(), c.max_inflight) {
            Ok(()) => r.ok("routing", format!("resolved model names for {} cascade(s)", routing.cascades.len())),
            Err(e) => r.fail("routing", format!("{e:#}"), fix),
        }
        return;
    }
    let available = match routing.available_models(names) {
        Ok(available) => available,
        Err(e) => {
            r.fail("routing", format!("{e:#}"), fix);
            return;
        }
    };
    let unresolved: std::collections::BTreeSet<&str> = routing
        .cascades
        .values()
        .flat_map(|c| &c.levels)
        .map(|l| l.model.as_str())
        .chain(c.default_model.as_deref())
        .filter(|&required| !available.contains(required))
        .collect();
    if unresolved.len() > missing {
        r.fail("routing", format!("too few configured models to resolve {unresolved:?}"), fix);
        return;
    }
    let gap = if unresolved.is_empty() {
        "cannot exclude additional name conflicts".to_owned()
    } else {
        format!("cannot verify name conflicts or the names and options of {unresolved:?}")
    };
    r.warn(
        "routing",
        format!("{missing} manifest(s) unavailable, {gap}"),
        "make the missing basal.json files available locally and run `basal doctor` again",
    );
}

/// Edge ships its packed projections separately. Only the exact cache selected by the GPU loader counts.
fn check_packed_files(dir: &Path, entry: &CatalogEntry) -> Result<()> {
    let check = |file: &str| -> Result<()> {
        let meta = dir.join(file).metadata().with_context(|| format!("checking {file}"))?;
        anyhow::ensure!(meta.is_file(), "expected a file for {file}");
        Ok(())
    };
    check("u1a16_gauge_meta.json")?;
    if !entry.name().ends_with("-edge") {
        return Ok(());
    }
    let basal_core::architecture::Architecture::Gemma4(cfg) = architecture(dir)? else {
        anyhow::bail!("Edge requires Gemma 4");
    };
    let gauge = basal_core::manifest::U1Gauge::load(dir, &cfg)?.context("missing U1 gauge")?;
    anyhow::ensure!(gauge.name() == entry.name(), "U1 metadata does not match the Cortex checkpoint");
    check(&format!("u1_a16_cache_{}_emb0.safetensors", gauge.spec()))
}

/// For packed or host-backed models the download size cannot stand in for resident weights.
fn gpu_weight_bytes(
    r: &mut Report,
    m: &config::ModelConfig,
    dir: Option<&Path>,
    packed: Option<&CatalogEntry>,
    checkpoint: u64,
) -> Result<WeightBytes> {
    let host_layers = m.model_options.gemma_host_layers.unwrap_or(0);
    let Some(dir) = dir else {
        anyhow::ensure!(host_layers == 0 && packed.is_none() && checkpoint > 0, "model metadata not downloaded");
        return Ok(WeightBytes::gpu_only(checkpoint));
    };
    if !basal_gpu::METAL_BACKEND && basal_core::manifest::TwoWay::load(dir)?.is_none() {
        anyhow::ensure!(packed.is_none(), "packed Cortex requires two_way");
        return Ok(WeightBytes::gpu_only(checkpoint));
    }
    let arch = architecture(dir)?;
    let basal_core::architecture::Architecture::Gemma4(cfg) = &arch else {
        anyhow::ensure!(packed.is_none(), "packed Cortex requires Gemma 4");
        return Ok(WeightBytes::gpu_only(checkpoint));
    };
    let gauge = basal_core::manifest::U1Gauge::load(dir, cfg)?;
    if let Some(entry) = packed {
        anyhow::ensure!(
            gauge.as_ref().is_some_and(|g| g.name() == entry.name()),
            "U1 metadata does not match the Cortex checkpoint"
        );
    }
    // Gemma auto selects BF16 or FP16, both with the same storage size.
    let precision = basal_gpu::model_precision(m.model_options.effective_dtype(&m.dtype), &arch)?;
    let bytes = crate::benchmark::gemma_decoder_bytes(cfg, gauge.as_ref(), host_layers, precision)?;
    if basal_gpu::METAL_BACKEND && m.media {
        return bytes.with_metal_encoders(checkpoint);
    }
    r.info(
        "models",
        format!(
            "{}: decoder matrices per replica ~{:.2} GiB on GPU, ~{:.2} GiB in host RAM \
             (excludes media, VarLoop, norms and temporary buffers)",
            config::describe(m),
            bytes.gpu as f64 / GIB,
            bytes.host as f64 / GIB
        ),
    );
    Ok(bytes)
}

fn architecture(dir: &Path) -> Result<basal_core::architecture::Architecture> {
    let text = std::fs::read_to_string(dir.join("config.json")).context("reading config.json")?;
    basal_core::architecture::Architecture::parse(&serde_json::from_str(&text).context("parsing config.json")?)
}

const QUANTIZATION_FIX: &str =
    "`quantization: q8_0` runs on CUDA with `dtype: f16`; otherwise use `quantization: none` (default)";
const QUANTIZATION_FIX_Q4K: &str =
    "`quantization: q4_k` runs on CUDA with `dtype: f16`; otherwise use `quantization: none` (default)";

/// The fix of a rejected `quantization`: the q4_k text for `q4_k`, otherwise the q8_0 one (also for unknown values).
fn quantization_fix(quantization: &str) -> &'static str {
    match quantization.parse() {
        Ok(basal_gpu::Quantization::Q4K) => QUANTIZATION_FIX_Q4K,
        _ => QUANTIZATION_FIX,
    }
}

/// Estimated GPU bytes of a quantized model's weights (format arithmetic over its config.json); the checkpoint size
/// when the configuration is not on this machine yet. `q4_k` with a known configuration whose projection K is not a
/// multiple of 256 fails (the load would); every other estimate error is information, as for `q8_0`.
fn quantized_bytes(
    r: &mut Report,
    m: &config::ModelConfig,
    dir: Option<&Path>,
    checkpoint: u64,
    q: basal_gpu::Quantization,
) -> u64 {
    let cfg = model_config(dir);
    if let (Ok(cfg), basal_gpu::Quantization::Q4K, Some(block)) = (&cfg, q, q.block_values()) {
        if let Some((n, k)) = basal_gpu::projection_shapes(cfg).into_iter().find(|&(_, k)| !k.is_multiple_of(block)) {
            r.fail(
                "models",
                format!(
                    "{}: quantization q4_k needs every projection K to be a multiple of {block}; projection {n}x{k} \
                     is not",
                    config::describe(m)
                ),
                "use `quantization: none` (default) for this model, or `q8_0` when every projection K is a multiple \
                 of 32",
            );
            return checkpoint;
        }
    }
    let estimate = cfg.and_then(|cfg| basal_gpu::estimated_weight_bytes(&cfg, checkpoint, q));
    match estimate {
        Ok(b) => {
            r.ok("models", format!("{}: {q} weights ~{:.1} GB (estimate)", config::describe(m), b as f64 / GB));
            b
        }
        Err(e) => {
            r.info(
                "models",
                format!(
                    "{}: {q} weight estimate unavailable ({e:#}); the checkpoint size is used",
                    config::describe(m)
                ),
            );
            checkpoint
        }
    }
}

/// The configuration (`config.json`) of a model directory on this machine.
fn model_config(dir: Option<&Path>) -> Result<basal_core::manifest::LlamaConfig> {
    let d = dir.context("not downloaded yet")?;
    let text = std::fs::read_to_string(d.join("config.json")).context("reading config.json")?;
    basal_core::manifest::parse_config(&serde_json::from_str(&text).context("parsing config.json")?)
}

/// Estimated GPU bytes of each stage of a layer split (format arithmetic): with the model's configuration the layers'
/// share plus the embedding on the first and lm_head and norm on the last stage
/// ([`basal_gpu::estimated_stage_weight_bytes`]), after checking that the split covers the model's layers; without
/// it, `total` (the whole model's estimate) in proportion to the stages' layer counts.
fn split_bytes(
    r: &mut Report,
    m: &config::ModelConfig,
    split: &basal_gpu::LayerSplit,
    dir: Option<&Path>,
    checkpoint: u64,
    total: u64,
    q: basal_gpu::Quantization,
) -> Vec<(usize, u64)> {
    let stages = split.stages();
    let proportional = || {
        let layers: u128 = stages.iter().map(|s| s.layers as u128).sum();
        stages
            .iter()
            .map(|s| {
                (s.device, u64::try_from(u128::from(total) * s.layers as u128 / layers.max(1)).unwrap_or(u64::MAX))
            })
            .collect::<Vec<_>>()
    };
    let cfg = dir.context("not downloaded yet").and_then(architecture);
    let Ok(cfg) = cfg else { return proportional() };
    if let basal_core::architecture::Architecture::Gemma4(gemma) = &cfg {
        if q != basal_gpu::Quantization::None {
            r.fail(
                "models",
                format!("{}: Gemma layer split needs quantization none", config::describe(m)),
                "use `quantization: none`",
            );
            return proportional();
        }
        if let Err(e) = basal_gpu::RuntimeBackend::check_gemma_split(gemma) {
            r.fail(
                "models",
                format!("{}: {e:#}", config::describe(m)),
                "use one device or replicas for this Gemma configuration",
            );
            return proportional();
        }
    }
    if let Err(e) = config::check_split_coverage(&config::describe(m), split, cfg.num_layers()) {
        r.fail(
            "models",
            format!("{e:#}"),
            format!("give `layer_split` layer counts that add up to the model's {} layers", cfg.num_layers()),
        );
        return proportional();
    }
    let last = stages.len().saturating_sub(1);
    let estimates = stages
        .iter()
        .enumerate()
        .map(|(i, s)| {
            match &cfg {
                basal_core::architecture::Architecture::Qwen35(_) => {
                    anyhow::bail!("Qwen3.5 does not support layer split")
                }
                basal_core::architecture::Architecture::Llama(c) => {
                    basal_gpu::estimated_stage_weight_bytes(c, checkpoint, q, s.layers, i == 0, i == last)
                }
                basal_core::architecture::Architecture::Gemma4(c) => {
                    basal_gpu::RuntimeBackend::estimated_gemma_stage_bytes(
                        dir.context("downloaded model directory")?,
                        c,
                        split.ranges(c.layers.len())?[i].clone(),
                        m.media,
                    )
                }
            }
            .map(|b| (s.device, b))
        })
        .collect::<Result<Vec<_>>>();
    match estimates {
        Ok(e) => {
            let per: Vec<String> = e.iter().map(|(d, b)| format!("device {d} ~{:.1} GB", *b as f64 / GB)).collect();
            r.ok(
                "models",
                format!("{}: layer split {split}, weights {} (estimate)", config::describe(m), per.join(", ")),
            );
            e
        }
        Err(e) => {
            r.info(
                "models",
                format!(
                    "{}: layer split weight estimate unavailable ({e:#}); shares of the whole",
                    config::describe(m)
                ),
            );
            proportional()
        }
    }
}

/// The Hugging Face cache (hf-hub: HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub).
fn hf_cache_dir() -> PathBuf {
    if let Some(p) = std::env::var_os("HF_HUB_CACHE") {
        return PathBuf::from(p);
    }
    match std::env::var_os("HF_HOME") {
        Some(h) => PathBuf::from(h).join("hub"),
        None => PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache/huggingface/hub"),
    }
}

/// Free space of the file system holding `p` (or its nearest existing ancestor).
fn free_bytes(p: &Path) -> Option<u64> {
    let mut d = p;
    while !d.exists() {
        d = d.parent()?;
    }
    let c = std::ffi::CString::new(d.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs is a C struct of integers, for which an all-zero representation is valid.
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: a NUL-terminated path and a zeroed statvfs the call fills.
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
}

/// The Hugging Face Hub serves the models still to be downloaded.
fn hub(r: &mut Report, repos: &[(String, String)]) {
    let token = std::env::var("HF_TOKEN").ok().filter(|t| !t.is_empty());
    let rt = match tokio::runtime::Builder::new_current_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(_) => return,
    };
    let _guard = rt.enter(); // the client's connector needs the runtime
    let client = match reqwest::Client::builder().timeout(std::time::Duration::from_secs(10)).build() {
        Ok(c) => c,
        Err(_) => return,
    };
    for (repo, at) in repos {
        let url = format!("https://huggingface.co/api/models/{repo}/revision/{at}");
        let mut req = client.get(&url);
        if let Some(t) = &token {
            req = req.bearer_auth(t);
        }
        match rt.block_on(req.send()) {
            Ok(resp) if resp.status().is_success() => {
                r.ok("network", format!("huggingface.co serves {repo}@{}", short_revision(at)))
            }
            Ok(resp) if resp.status().as_u16() == 401 || resp.status().as_u16() == 403 => r.fail(
                "network",
                format!("{repo}: access refused ({})", resp.status()),
                "set `HF_TOKEN` to a token with access to the repository",
            ),
            Ok(resp) => {
                r.fail("network", format!("{repo}@{at}: {}", resp.status()), "check the repository and revision")
            }
            Err(e) => r.fail(
                "network",
                format!("huggingface.co not reachable ({e})"),
                "check the network or proxy (`HTTPS_PROXY`); models can also be given as local paths",
            ),
        }
    }
}

/// The address `basal serve` would listen on is free.
fn port(r: &mut Report, c: &ServeConfig) {
    let addr = std::env::var("BASAL_ADDR").ok().and_then(|v| v.parse().ok()).unwrap_or(c.addr);
    match std::net::TcpListener::bind(addr) {
        Ok(_) => r.ok("server", format!("{addr} is free")),
        Err(e) => r.warn(
            "server",
            format!("{addr}: {e}"),
            "another process listens there (`basal serve` already running?); set `addr` in the configuration or `BASAL_ADDR`",
        ),
    }
}
