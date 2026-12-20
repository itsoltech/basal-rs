//! Explicit opt-in to basal-engine's console scripts. No Python on the native serving path.

use std::ffi::OsString;
use std::path::PathBuf;
use std::process;

use anyhow::{ensure, Context, Result};

#[derive(clap::Subcommand)]
#[command(defer = true)]
pub(crate) enum Command {
    /// Route requests across replicas or start a replica per GPU (Python)
    Router(Arguments),
    /// Fit temperatures and certify thresholds from labelled requests (Python)
    Calibrate(Arguments),
    /// Fit or evaluate decision rules for noul and score (Python)
    FitDecisions(Arguments),
    /// Join sampled decision logs with reviewers' labels (Python)
    Feedback(Arguments),
    /// Train LoRA on labelled decisions and write a merged checkpoint (Python)
    Finetune(Arguments),
    /// Check a live server against reference probabilities (Python)
    Selfcheck(Arguments),
    /// Measure latency and throughput across inference modes (Python, basal-bench)
    BenchUpstream(Arguments),
    /// Compare inference backends on the same prompts (Python)
    Agree(Arguments),
    /// Measure HTTP latency, throughput or determinism (Python)
    Loadtest(Arguments),
    /// Stream JSONL requests to a running server and write JSONL answers (Python)
    Run(Arguments),
    /// Bridge MCP over stdio to a running server (Python, basal-mcp)
    McpUpstream(Arguments),
    /// Convert a checkpoint to GGUF or fix an existing GGUF tokenizer (Python)
    ExportGguf(Arguments),
    /// Prepare compiled CUDA graph kernels for serve-upstream (Python, basal-prepare)
    PrepareUpstream(Arguments),
    /// Attach a compatible chat model for typed decisions (Python)
    Attach(Arguments),
    /// Inspect prompts, layer readouts and decisions in a local web UI (Python)
    Viz(Arguments),
    /// Interpolate compatible checkpoints (Python)
    Interpolate(Arguments),
    /// Build a document tree including PDF, search it or calibrate retrieval (Python)
    Navigate(Arguments),
    /// Merge a PEFT or mlx-lm LoRA adapter into a checkpoint (Python)
    FuseAdapter(Arguments),
    /// Fold a calibration temperature into a checkpoint (Python)
    FoldTemperature(Arguments),
    /// Run basal-engine 3.0.7 directly (Python, including Edge, W8A16, FP8, dual reading, LoopCD, adapters and reread)
    ServeUpstream(Arguments),
}

pub(crate) const VERSION: &str = "3.0.7";
pub(crate) const RELEASE_DATE: &str = "2026-12-18";

const SETUP: &str =
    "Set BASAL_PYTHON to the absolute path of a Python interpreter with basal-engine==3.0.7 and basal-sdk==3.0.7. \
                     Then use --help for the upstream options. See docs/TOOLS.md.";

#[derive(clap::Args)]
#[command(
    mut_args = |arg| if arg.is_global_set() { arg.hide(true) } else { arg },
    disable_help_flag = std::env::var_os("BASAL_PYTHON").is_some(),
    after_help = SETUP
)]
pub(crate) struct Arguments {
    /// Arguments passed directly to the upstream command, including its own -- separator
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    args: Vec<OsString>,
}

impl Command {
    pub(crate) fn run(self) -> Result<()> {
        let (name, args) = match self {
            Self::Router(a) => ("router", a),
            Self::Calibrate(a) => ("calibrate", a),
            Self::FitDecisions(a) => ("fit-decisions", a),
            Self::Feedback(a) => ("feedback", a),
            Self::Finetune(a) => ("finetune", a),
            Self::Selfcheck(a) => ("selfcheck", a),
            Self::BenchUpstream(a) => ("bench-upstream", a),
            Self::Agree(a) => ("agree", a),
            Self::Loadtest(a) => ("loadtest", a),
            Self::Run(a) => ("run", a),
            Self::McpUpstream(a) => ("mcp-upstream", a),
            Self::ExportGguf(a) => ("export-gguf", a),
            Self::PrepareUpstream(a) => ("prepare-upstream", a),
            Self::Attach(a) => ("attach", a),
            Self::Viz(a) => ("viz", a),
            Self::Interpolate(a) => ("interpolate", a),
            Self::Navigate(a) => ("navigate", a),
            Self::FuseAdapter(a) => ("fuse-adapter", a),
            Self::FoldTemperature(a) => ("fold-temperature", a),
            Self::ServeUpstream(a) => ("serve-upstream", a),
        };
        let python = PathBuf::from(std::env::var_os("BASAL_PYTHON").context(SETUP)?);
        ensure!(python.is_absolute(), "BASAL_PYTHON must be an absolute path to the Python executable");
        #[cfg(windows)]
        ensure!(
            python.extension().and_then(|ext| ext.to_str()).is_some_and(|ext| ext.eq_ignore_ascii_case("exe")),
            "BASAL_PYTHON must name an .exe"
        );

        let mut cmd = process::Command::new(python);
        let script = name.strip_suffix("-upstream").unwrap_or(name);
        cmd.args(["-I", "-c", LAUNCH, VERSION])
            .arg(format!("basal-{script}"))
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            // Upstream starts further interpreters (router replicas, adapters and sidecars).
            .env_remove("PYTHONPATH")
            .env_remove("PYTHONHOME")
            .env("PYTHONNOUSERSITE", "1");
        // The GGUF converter runs by filename and may import modules from its own source directory.
        if script != "export-gguf" {
            cmd.env("PYTHONSAFEPATH", "1");
        }
        args.forward(name, &mut cmd)?;

        // Keep the terminal, PID, signal handling (including Ctrl-C) and exit status of the console script.
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            Err(cmd.exec()).context("starting the upstream command with BASAL_PYTHON")
        }
        #[cfg(not(unix))]
        {
            let status = cmd.status().context("running the upstream command with BASAL_PYTHON")?;
            process::exit(status.code().unwrap_or(1));
        }
    }
}

impl Arguments {
    fn forward(self, name: &str, cmd: &mut process::Command) -> Result<()> {
        // Clap consumes a leading '--' and any preceding global options (including --log-decisions).
        // Recover the original prefix, bounded by the parsed suffix so a value cannot select a script.
        let argv = std::env::args_os();
        let prefix_len = argv.len().saturating_sub(self.args.len());
        let mut prefix = argv.take(prefix_len).skip(1);
        while let Some(arg) = prefix.next() {
            if arg == name {
                cmd.args(prefix).args(self.args);
                return Ok(());
            }
            if arg == "--log-decisions" {
                prefix.next(); // The file name can itself be the subcommand name.
            }
        }
        anyhow::bail!("could not locate the upstream command in the arguments")
    }
}

// Use the entry point of this exact distribution in this interpreter. Never search PATH for basal-*.
const LAUNCH: &str = r#"
import sys
from importlib import import_module, metadata

required = sys.argv.pop(1)

def checked(package, module):
    try:
        dist = metadata.distribution(package)
    except metadata.PackageNotFoundError:
        sys.exit(f"{sys.executable}: missing {package}=={required} (see docs/TOOLS.md)")
    if dist.version != required:
        sys.exit(f"{sys.executable}: need {package}=={required}, found {dist.version}")
    version = getattr(import_module(module), "__version__", None)
    if version != dist.version:
        sys.exit(f"{sys.executable}: {package}=={dist.version} but {module} reports {version!r}")
    return dist

sys.argv.pop(0)
engine = checked("basal-engine", "basal")
checked("basal-sdk", "basal_sdk")
if import_module("basal.cli").mixed_install():
    sys.exit(f"{sys.executable}: basal and basal-engine share files, use a clean environment (see docs/TOOLS.md)")
entries = engine.entry_points.select(group="console_scripts", name=sys.argv[0])
if len(entries) != 1:
    sys.exit(f"{sys.executable}: expected one {sys.argv[0]} entry point in basal-engine=={required}")
entry, = entries
sys.exit(entry.load()())
"#;
