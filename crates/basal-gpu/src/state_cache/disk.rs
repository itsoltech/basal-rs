//! Private, exclusively locked directory. All file operations use the checked directory descriptor.
//! The GPU lane stages only host bytes. A bounded worker writes and syncs files, then drains on drop.

use std::collections::{HashSet, VecDeque};
use std::fs::{File, Metadata, TryLockError};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{sync_channel, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::SystemTime;

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Tensor};
use rustix::fs::{self, AtFlags, Dir, Mode, OFlags};
use rustix::io::Errno;
use rustix::process::geteuid;
use sha2::{Digest, Sha256};

use super::{layers_per_chunk, longest_prefix, prefix_bytes, GpuBackend, LayerKv, StateStore};
use crate::cleanup_note;

const MAGIC: &[u8; 8] = b"BASALKV1";
const HEADER: usize = MAGIC.len() + 32 + 8;
const DIGEST: usize = 32;
const MAX_PENDING: usize = 4;
const MAX_PENDING_BYTES: u64 = 256 << 20;
const RESERVE_BYTES: u64 = 1 << 30;

pub(super) struct Disk {
    files: Arc<Files>,
    sender: Option<SyncSender<WriteJob>>,
    worker: Option<JoinHandle<()>>,
}

struct Files {
    dir: File,
    signature: [u8; 32],
    budget: u64,
    per_token: usize,
    index: Mutex<Index>,
    warned: AtomicBool,
}

#[derive(Default)]
struct Index {
    lru: VecDeque<Arc<Record>>,
    used: u64,
    pending: HashSet<String>,
    queued: u64,
}

struct Record {
    name: String,
    bytes: u64,
    /// Empty for a different signature. Such files count towards the directory's budget.
    ids: Vec<u32>,
}

struct WriteJob {
    record: Arc<Record>,
    data: Vec<u8>,
}

fn private_directory(path: &Path) -> Result<File> {
    ensure!(!path.as_os_str().is_empty(), "expected a private directory");
    let flags = OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let mut dir = File::from(fs::open("/", flags, Mode::empty())?);
    for component in std::path::absolute(path)?.components() {
        if matches!(component, Component::RootDir | Component::CurDir) {
            continue;
        }
        let parent = dir.metadata()?;
        ensure!(
            parent.mode() & 0o002 == 0 || parent.mode() & 0o1000 != 0,
            "a directory above the cache is world-writable without the sticky bit"
        );
        if (parent.mode() & 0o020 != 0 && parent.mode() & 0o1000 == 0)
            || (parent.uid() != 0 && parent.uid() != geteuid().as_raw())
        {
            cleanup_note(format_args!("--state-cache-dir: another user or group may replace a parent of the cache"));
        }
        let name = component.as_os_str();
        let fd = match fs::openat(&dir, name, flags, Mode::empty()) {
            Err(Errno::NOENT) => {
                fs::mkdirat(&dir, name, Mode::RWXU)?;
                fs::openat(&dir, name, flags, Mode::empty())?
            }
            result => result.context("opening cache directory without following symlinks")?,
        };
        dir = File::from(fd);
    }
    let st = dir.metadata()?;
    ensure!(
        st.uid() == geteuid().as_raw() && st.mode() & 0o077 == 0,
        "cache directory must belong to this user and be private (0700)"
    );
    Ok(dir)
}

fn private_file(dir: &File, name: &str) -> Result<(File, Metadata)> {
    let flags = OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC;
    let f = File::from(fs::openat(dir, name, flags, Mode::empty())?);
    let st = f.metadata()?;
    ensure!(
        st.is_file() && st.uid() == geteuid().as_raw() && st.mode() & 0o177 == 0 && st.nlink() == 1,
        "cache file is not a private regular file"
    );
    Ok((f, st))
}

fn name_for(header: &[u8]) -> String {
    format!("basal-kv1-{:x}.state", Sha256::digest(header))
}

fn owned_name(name: &str) -> bool {
    name.strip_prefix("basal-kv1-")
        .and_then(|s| s.strip_suffix(".state"))
        .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

impl Disk {
    pub(super) fn open(
        path: &Path,
        budget: u64,
        identity: &str,
        bits: usize,
        backend: &GpuBackend,
    ) -> Result<Option<Self>> {
        ensure!(budget > 0 && !identity.trim().is_empty(), "expected a positive disk budget and model identity");
        let dir = private_directory(path)?;
        match dir.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                cleanup_note(format_args!("--state-cache-dir is in use, continuing with memory cache only"));
                return Ok(None);
            }
            Err(e) => return Err(e).context("locking state cache directory"),
        }
        let c = &backend.cfg;
        let mut hash = Sha256::new();
        hash.update(MAGIC);
        hash.update(format!(
            "{}|{}|{:?}|{:?}|{:?}|{}|{}|{}|{}|{bits}|",
            env!("CARGO_PKG_VERSION"),
            crate::BUILD_BACKEND,
            backend.precision,
            backend.quantization,
            backend.numerics,
            c.kv_heads,
            c.head_dim,
            c.num_layers,
            backend.attention_kernel()?
        ));
        #[cfg(feature = "cuda")]
        hash.update(format!("{}|{:?}|", crate::gpu_identity(backend.stages[0].device)?, crate::cublaslt_version()));
        #[cfg(target_os = "macos")]
        hash.update(format!("{}|", crate::metal_info().context("identifying Metal GPU")?.0));
        hash.update(identity.as_bytes());
        let files = Arc::new(Files {
            dir,
            budget,
            per_token: prefix_bytes(c, 1, false),
            signature: hash.finalize().into(),
            index: Mutex::default(),
            warned: AtomicBool::new(false),
        });
        files.scan(c.max_positions)?;
        files.make_room(0)?;
        let (sender, receiver) = sync_channel::<WriteJob>(MAX_PENDING);
        let writer = Arc::clone(&files);
        let worker = std::thread::Builder::new()
            .name("basal-state-writer".into())
            .spawn(move || {
                let mut leftover = None;
                for job in receiver {
                    if let Err(e) = writer.write(&job, &mut leftover) {
                        writer.warn(&e);
                    }
                    writer.complete(&job.record);
                }
            })
            .context("starting state cache writer")?;
        Ok(Some(Self { files, sender: Some(sender), worker: Some(worker) }))
    }

    pub(super) fn budget(&self) -> u64 {
        self.files.budget
    }

    /// Check the queue before any device copy. One state larger than the queue's byte limit is
    /// allowed only by itself. A dropped or failed write never invalidates the in-memory state.
    pub(super) fn save(&self, ids: &[u32], kv: &[(Tensor, Tensor)]) {
        let Some(sender) = &self.sender else { return };
        let f = &self.files;
        let bytes = f.size(ids.len()) as u64;
        if bytes > f.budget {
            return;
        }
        let mut data = f.header(ids);
        let record = Arc::new(Record { name: name_for(&data), ids: ids.to_vec(), bytes });
        {
            let mut index = f.lock();
            if index.pending.len() >= MAX_PENDING
                || (index.queued != 0 && index.queued.saturating_add(bytes) > MAX_PENDING_BYTES)
                || index.lru.iter().any(|e| e.name == record.name)
                || !index.pending.insert(record.name.clone())
            {
                return;
            }
            index.queued += bytes;
        }
        let stage = || -> Result<Vec<u8>> {
            data.try_reserve_exact(bytes as usize - data.len())?;
            for chunk in kv.chunks(layers_per_chunk(kv)) {
                let tensors = chunk.iter().flat_map(|(k, v)| [k, v]).collect::<Vec<_>>();
                Tensor::cat(&tensors, 0)?.write_bytes(&mut data)?;
            }
            ensure!(data.len() + DIGEST == bytes as usize, "unexpected captured state size");
            Ok(data)
        };
        let result = stage().and_then(|data| {
            sender
                .try_send(WriteJob { record: Arc::clone(&record), data })
                .map_err(|_| anyhow::anyhow!("state writer unavailable"))
        });
        if let Err(e) = result {
            f.complete(&record);
            f.warn(&e);
        }
    }

    /// A file never supplies a tensor shape. The model and the exact matched token count determine
    /// every size before allocations, and the entire digest is checked before any device upload.
    pub(super) fn load(
        &self,
        ids: &[u32],
        matched: usize,
        backend: &GpuBackend,
        store: &StateStore,
    ) -> Result<Option<(usize, LayerKv)>> {
        let f = &self.files;
        let record = {
            let mut index = f.lock();
            let candidates = index.lru.iter().map(|r| r.ids.as_slice());
            let Some(i) =
                longest_prefix(ids, matched + 1, candidates, |n| store.bytes(backend, n) <= backend.state_cache_bytes)
            else {
                return Ok(None);
            };
            let record = index.lru.remove(i).context("indexed disk state")?;
            index.lru.push_back(Arc::clone(&record));
            record
        };
        let data = match f.read(&record) {
            Ok(data) => data,
            Err(e) => {
                f.warn(&e);
                return Ok(None);
            }
        };
        let n = record.ids.len();
        let c = &backend.cfg;
        let raw = &data[HEADER + 4 * n..data.len() - DIGEST];
        let flat = Tensor::from_raw_buffer(
            raw,
            DType::F32,
            &[c.num_layers, 2, c.kv_heads, n, c.head_dim],
            backend.first_device(),
        )?;
        let mut kv = Vec::with_capacity(c.num_layers);
        for layer in 0..c.num_layers {
            let pair = flat.get(layer)?;
            kv.push((pair.narrow(0, 0, 1)?, pair.narrow(0, 1, 1)?));
        }
        Ok(Some((n, kv)))
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        self.sender.take();
        if self.worker.take().is_some_and(|worker| worker.join().is_err()) {
            cleanup_note(format_args!("state cache writer panicked, pending writes may have been lost"));
        }
    }
}

impl Files {
    fn lock(&self) -> MutexGuard<'_, Index> {
        self.index.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn warn(&self, e: &anyhow::Error) {
        if !self.warned.swap(true, Ordering::Relaxed) {
            cleanup_note(format_args!("disk state cache operation skipped ({e:#}), later errors suppressed"));
        }
    }

    fn complete(&self, record: &Record) {
        let mut index = self.lock();
        index.pending.remove(&record.name);
        index.queued -= record.bytes;
    }

    fn size(&self, n: usize) -> usize {
        HEADER + n * (4 + self.per_token) + DIGEST
    }

    fn header(&self, ids: &[u32]) -> Vec<u8> {
        let mut data = Vec::with_capacity(HEADER + 4 * ids.len());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&self.signature);
        data.extend_from_slice(&(ids.len() as u64).to_le_bytes());
        data.extend(ids.iter().flat_map(|t| t.to_le_bytes()));
        data
    }

    /// Rebuild the index without reading tensor payloads. Files of other configurations are evicted
    /// before the current one. Foreign names, links and non-private files are never removed.
    fn scan(&self, max_tokens: usize) -> Result<()> {
        let mut records = Vec::new();
        for entry in Dir::read_from(&self.dir)? {
            let entry = entry?;
            let Ok(name) = entry.file_name().to_str() else { continue };
            let owned = name.strip_suffix(".tmp").unwrap_or(name);
            if !owned_name(owned) {
                continue;
            }
            let Ok((mut file, st)) = private_file(&self.dir, name) else { continue };
            if name != owned {
                fs::unlinkat(&self.dir, name, AtFlags::empty())?;
                continue;
            }
            let ids = match self.scan_header(&mut file, name, st.len(), max_tokens) {
                Ok(ids) => ids,
                Err(e) => {
                    self.warn(&e);
                    // The file is in our reserved namespace and private, but it can never be used.
                    // Leave room for a valid capture under the same name.
                    if e.downcast_ref::<std::io::Error>().is_none_or(|e| e.kind() == std::io::ErrorKind::UnexpectedEof)
                    {
                        fs::unlinkat(&self.dir, name, AtFlags::empty())?;
                        continue;
                    }
                    Vec::new()
                }
            };
            records.push((st.modified()?, Record { name: name.to_owned(), bytes: st.len(), ids }));
        }
        records.sort_by_key(|(time, r)| (!r.ids.is_empty(), *time));
        let mut index = self.lock();
        for (_, record) in records {
            index.used = index.used.checked_add(record.bytes).context("disk cache size overflow")?;
            index.lru.push_back(Arc::new(record));
        }
        Ok(())
    }

    fn scan_header(&self, file: &mut File, name: &str, bytes: u64, max_tokens: usize) -> Result<Vec<u32>> {
        let mut raw = [0; HEADER];
        file.read_exact(&mut raw)?;
        ensure!(&raw[..8] == MAGIC, "unknown state file format");
        if raw[8..40] != self.signature {
            return Ok(Vec::new());
        }
        let n = usize::try_from(u64::from_le_bytes(raw[40..].try_into()?))?;
        ensure!(n > 0 && n <= max_tokens && bytes == self.size(n) as u64, "invalid state file length");
        let mut ids = vec![0u8; n * 4];
        file.read_exact(&mut ids)?;
        let key = Sha256::new().chain_update(raw).chain_update(&ids).finalize();
        ensure!(format!("basal-kv1-{key:x}.state") == name, "state key mismatch");
        Ok(ids.as_chunks::<4>().0.iter().map(|b| u32::from_le_bytes(*b)).collect())
    }

    fn read(&self, record: &Arc<Record>) -> Result<Vec<u8>> {
        let (mut file, st) = private_file(&self.dir, &record.name).inspect_err(|e| {
            if e.downcast_ref::<Errno>() == Some(&Errno::NOENT) {
                self.forget(record);
            }
        })?;
        if st.len() != record.bytes {
            self.remove(record)?;
            anyhow::bail!("state file size changed");
        }
        let mut data = Vec::new();
        data.try_reserve_exact(record.bytes as usize)?;
        data.resize(record.bytes as usize, 0);
        file.read_exact(&mut data)?;
        let (body, digest) = data.split_at(data.len() - DIGEST);
        if !body.starts_with(&self.header(&record.ids)) || Sha256::digest(body)[..] != *digest {
            self.remove(record)?;
            anyhow::bail!("state file integrity check failed");
        }
        if let Err(e) = file.set_modified(SystemTime::now()) {
            self.warn(&e.into());
        }
        Ok(data)
    }

    fn make_room(&self, bytes: u64) -> Result<()> {
        loop {
            let victim = {
                let index = self.lock();
                if index.used <= self.budget - bytes {
                    return Ok(());
                }
                Arc::clone(index.lru.front().context("missing disk LRU entry")?)
            };
            self.remove(&victim)?;
        }
    }

    /// The writer can evict a file while the GPU lane has it open. Only remove the indexed
    /// generation once. No new file can be queued for this key while it is in the index.
    fn remove(&self, record: &Arc<Record>) -> Result<()> {
        self.unlink(&record.name)?;
        self.forget(record);
        Ok(())
    }

    fn unlink(&self, name: &str) -> Result<()> {
        match private_file(&self.dir, name) {
            Ok(_) => match fs::unlinkat(&self.dir, name, AtFlags::empty()) {
                Ok(()) | Err(Errno::NOENT) => Ok(()),
                Err(e) => Err(e.into()),
            },
            Err(e) if e.downcast_ref::<Errno>() == Some(&Errno::NOENT) => Ok(()),
            Err(e) => Err(e),
        }
    }

    fn forget(&self, record: &Arc<Record>) {
        let mut index = self.lock();
        if let Some(i) = index.lru.iter().position(|entry| Arc::ptr_eq(entry, record)) {
            index.lru.remove(i);
            index.used -= record.bytes;
        }
    }

    fn check_space(&self, bytes: u64) -> Result<()> {
        let st = fs::fstatvfs(&self.dir)?;
        ensure!(
            st.f_bavail.saturating_mul(st.f_frsize).saturating_sub(bytes) >= RESERVE_BYTES,
            "state write would leave under 1 GiB free"
        );
        Ok(())
    }

    fn write(&self, job: &WriteJob, leftover: &mut Option<String>) -> Result<()> {
        // The single writer may stage one extra file outside the retained-data budget.
        // A failed cleanup must never allow unindexed files to accumulate.
        if let Some(name) = leftover.as_deref() {
            self.unlink(name)?;
            *leftover = None;
        }
        let record = &job.record;
        self.check_space(record.bytes)?;
        let tmp = format!("{}.tmp", record.name);
        let flags = OFlags::CREATE | OFlags::EXCL | OFlags::WRONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC;
        let mut file = File::from(fs::openat(&self.dir, tmp.as_str(), flags, Mode::RUSR | Mode::WUSR)?);
        let mut staged = tmp.as_str();
        let publish = || -> Result<()> {
            file.write_all(&job.data)?;
            file.write_all(&Sha256::digest(&job.data))?;
            file.sync_all()?;
            drop(file);
            // Check actual allocation while a rejected file still has its temporary name.
            self.check_space(0)?;
            // No overwrite, including for a file refused at startup.
            fs::renameat_with(&self.dir, staged, &self.dir, record.name.as_str(), fs::RenameFlags::NOREPLACE)?;
            staged = record.name.as_str();
            // Only the writer adds entries. Readers cannot see the new file until it fits.
            self.make_room(record.bytes)
        };
        if let Err(e) = publish() {
            if let Err(cleanup) = self.unlink(staged) {
                *leftover = Some(staged.to_owned());
                return Err(e).context(format!("state write cleanup failed ({cleanup:#})"));
            }
            return Err(e);
        }
        {
            let mut index = self.lock();
            index.used += record.bytes;
            index.lru.push_back(Arc::clone(record));
        }
        self.dir.sync_all()?;
        Ok(())
    }
}
