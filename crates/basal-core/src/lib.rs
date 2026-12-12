//! Backend-independent core of basal-rs: TypeSafe System One contract, the basal-1.0 prompt and letter-readout
//! protocol, shared-prefix packing and decision math.

pub mod architecture;
mod budget;
pub mod calibration;
pub mod checkpoint;
pub mod decision;
pub mod early_exit;
pub mod engine;
pub mod evidence;
pub mod execution;
pub mod gate;
mod gates;
pub mod large_choice;
pub mod manifest;
pub mod media;
mod options;
pub mod overflow;
pub mod pack;
pub mod planner;
pub mod prompt;
pub mod pyjson;
pub mod rank;
pub mod ranking;
pub mod request;
pub mod reread;
pub mod risk;
pub mod rules;
pub mod sets;
pub mod systemone;
pub mod thinking;
pub mod tokenize;
pub mod tools;
mod trace;

pub use engine::{Backend, Batching, CacheStats, DeviceHealth, Engine, ItemResult, Prepared};
pub use execution::{BackgroundSupport, ExecutionError, Interrupted, StopReason, StopToken, WorkClass};
pub use manifest::ModelManifest;
pub use planner::{PlanBudget, PlanCaps, PlanContext, PlanError, PlanOptions, RequestPlanner};
pub use request::{DecideError, Item, QType};
