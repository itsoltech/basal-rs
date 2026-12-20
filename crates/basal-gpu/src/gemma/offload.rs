//! BF16 checkpoint tables shared across forks. Read just the requested rows
//! through the host page cache, without pinning a full vocabulary in RAM.

use std::fs::File;
use std::os::unix::fs::FileExt;

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device, Tensor};

/// One reusable host buffer per lookup, including long whole-prompt PLE reads.
pub(super) const TILE_BYTES: usize = 4 << 20;

pub(super) struct Table {
    file: File,
    start: u64,
    vocab: usize,
    width: usize,
    storage: DType,
}

impl Table {
    /// The caller checks the BF16 dtype and shape against the mapped shard.
    /// Keep a descriptor for positional reads after the loader drops that mapping.
    pub(super) fn new(
        reader: &crate::TensorReader,
        name: &str,
        [vocab, width]: [usize; 2],
        storage: DType,
    ) -> Result<Self> {
        let &(begin, end) = reader.ranges.get(name).with_context(|| format!("missing Gemma table {name}"))?;
        let row_bytes = width.checked_mul(2).context("Gemma row size overflow")?;
        let table_bytes = usize::try_from(end - begin)?;
        ensure!(
            (1..=TILE_BYTES).contains(&row_bytes) && vocab.checked_mul(row_bytes) == Some(table_bytes),
            "invalid Gemma table size for {name}"
        );
        // TensorReader bounds the entire byte range by the file size.
        let file = reader.file.try_clone().with_context(|| format!("retaining Gemma table {name}"))?;
        Ok(Self { file, start: reader.base + begin, vocab, width, storage })
    }

    pub(super) fn rows(&self, ids: &[u32], dev: &Device) -> Result<Tensor> {
        ensure!(!ids.is_empty() && ids.iter().all(|&id| (id as usize) < self.vocab), "Gemma table row out of range");
        ensure!(ids.len() <= i32::MAX as usize / self.width, "Gemma table lookup exceeds device indexing range");
        let stride = self.width * 2;
        let tile = TILE_BYTES / stride;
        let mut buffer = vec![0; tile.min(ids.len()) * stride];
        let mut upload = |ids: &[u32]| -> Result<Tensor> {
            let bytes = &mut buffer[..ids.len() * stride];
            for (&id, row) in ids.iter().zip(bytes.chunks_exact_mut(stride)) {
                self.file
                    .read_exact_at(row, self.start + u64::from(id) * stride as u64)
                    .context("reading Gemma embedding row")?;
            }
            let rows = Tensor::from_raw_buffer(bytes, DType::BF16, &[ids.len(), self.width], dev)?;
            // Finish the upload before reusing or releasing the host tile.
            dev.synchronize()?;
            // Preserve the resident storage rounding, including FP16 before FP32 code readout.
            Ok(rows.to_dtype(self.storage)?)
        };
        if ids.len() <= tile {
            return upload(ids);
        }
        let rows = Tensor::zeros((ids.len(), self.width), self.storage, dev)?;
        for (i, chunk) in ids.chunks(tile).enumerate() {
            rows.slice_set(&upload(chunk)?, 0, i * tile)?;
        }
        Ok(rows)
    }
}
