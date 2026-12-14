//! Bounded background `NVMe` SSD writer overlapping single-pass `.safetensors` + Blake3 I/O
//! with GPU prefill of the next chunk while returning tensor handles to the main thread for `Drop`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::{self, JoinHandle};

use oxil_backend::PreparedSafetensorsShard;

use crate::KvError;
use crate::nvme_codec::{BoundaryDiskManifest, ChunkDiskManifest};
use crate::nvme_store::io_err;

const WRITER_QUEUE_CAPACITY: usize = 2;

pub(crate) enum ManifestDraft {
    Chunk(ChunkDiskManifest),
    Boundary(BoundaryDiskManifest),
}

pub(crate) struct WriteJob {
    pub shard: Option<PreparedSafetensorsShard>,
    pub st_tmp: PathBuf,
    pub st_path: PathBuf,
    pub json_tmp: PathBuf,
    pub json_path: PathBuf,
    pub manifest: ManifestDraft,
}

struct WriteDone {
    shard: Option<PreparedSafetensorsShard>,
    result: Result<u64, KvError>,
}

pub(crate) struct AsyncNvmeWriter {
    tx: Option<SyncSender<WriteJob>>,
    done_rx: Receiver<WriteDone>,
    in_flight: usize,
    disk_bytes: Arc<AtomicU64>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncNvmeWriter {
    pub(crate) fn spawn(disk_bytes: Arc<AtomicU64>) -> Self {
        let (tx, rx) = mpsc::sync_channel::<WriteJob>(WRITER_QUEUE_CAPACITY);
        let (done_tx, done_rx) = mpsc::channel::<WriteDone>();
        let counter = Arc::clone(&disk_bytes);
        let handle = thread::Builder::new()
            .name("oxil-nvme-writer".into())
            .spawn(move || worker_loop(&rx, &done_tx, &counter))
            .ok();
        Self {
            tx: handle.as_ref().map(|_| tx),
            done_rx,
            in_flight: 0,
            disk_bytes,
            handle,
        }
    }

    pub(crate) fn submit(&mut self, job: WriteJob) -> Result<u64, KvError> {
        let (completed, _) = self.drain_nonblocking()?;
        let Some(tx) = self.tx.as_ref() else {
            let added = execute_job_sync(job)?;
            if added > 0 {
                self.disk_bytes.fetch_add(added, Ordering::AcqRel);
            }
            return Ok(completed + added);
        };
        tx.send(job)
            .map_err(|_| KvError::Io("NVMe background writer channel closed".into()))?;
        self.in_flight += 1;
        Ok(completed)
    }

    pub(crate) fn flush(&mut self) -> Result<u64, KvError> {
        let mut total = 0u64;
        let mut first_err: Option<KvError> = None;
        while self.in_flight > 0 {
            if let Ok(done) = self.done_rx.recv() {
                self.in_flight -= 1;
                drop(done.shard);
                match done.result {
                    Ok(bytes) => total += bytes,
                    Err(e) if first_err.is_none() => first_err = Some(e),
                    Err(_) => {}
                }
            } else {
                self.in_flight = 0;
                if first_err.is_none() {
                    first_err = Some(KvError::Io("NVMe background writer exited early".into()));
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(total),
        }
    }

    pub(crate) fn drain_nonblocking(&mut self) -> Result<(u64, usize), KvError> {
        let mut total = 0u64;
        let mut drained = 0usize;
        let mut first_err: Option<KvError> = None;
        loop {
            match self.done_rx.try_recv() {
                Ok(done) => {
                    self.in_flight = self.in_flight.saturating_sub(1);
                    drop(done.shard);
                    drained += 1;
                    match done.result {
                        Ok(bytes) => total += bytes,
                        Err(e) if first_err.is_none() => first_err = Some(e),
                        Err(_) => {}
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    self.in_flight = 0;
                    break;
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok((total, drained)),
        }
    }
}

impl Drop for AsyncNvmeWriter {
    fn drop(&mut self) {
        let _ = self.flush();
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn worker_loop(rx: &Receiver<WriteJob>, done_tx: &mpsc::Sender<WriteDone>, disk_bytes: &AtomicU64) {
    while let Ok(job) = rx.recv() {
        let WriteJob {
            shard,
            st_tmp,
            st_path,
            json_tmp,
            json_path,
            manifest,
        } = job;
        let result = write_files(
            shard.as_ref(),
            &st_tmp,
            &st_path,
            &json_tmp,
            &json_path,
            manifest,
        );
        if let Ok(added) = result
            && added > 0
        {
            disk_bytes.fetch_add(added, Ordering::AcqRel);
        }
        if done_tx.send(WriteDone { shard, result }).is_err() {
            break;
        }
    }
}

fn execute_job_sync(job: WriteJob) -> Result<u64, KvError> {
    let WriteJob {
        shard,
        st_tmp,
        st_path,
        json_tmp,
        json_path,
        manifest,
    } = job;
    write_files(
        shard.as_ref(),
        &st_tmp,
        &st_path,
        &json_tmp,
        &json_path,
        manifest,
    )
}

fn write_files(
    shard: Option<&PreparedSafetensorsShard>,
    st_tmp: &PathBuf,
    st_path: &PathBuf,
    json_tmp: &PathBuf,
    json_path: &PathBuf,
    mut manifest: ManifestDraft,
) -> Result<u64, KvError> {
    let mut total_bytes = 0u64;
    if let Some(prepared) = shard {
        let mut hasher = blake3::Hasher::new();
        let st_bytes = prepared.write_and_hash(st_tmp, |chunk| {
            hasher.update(chunk);
        })?;
        let digest = hasher.finalize().to_hex().to_string();
        fs::rename(st_tmp, st_path).map_err(io_err)?;
        total_bytes += st_bytes;
        match &mut manifest {
            ManifestDraft::Chunk(m) => m.safetensors_blake3 = digest,
            ManifestDraft::Boundary(m) => m.safetensors_blake3 = Some(digest),
        }
    }

    let json_bytes = match &manifest {
        ManifestDraft::Chunk(m) => serde_json::to_vec(m),
        ManifestDraft::Boundary(m) => serde_json::to_vec(m),
    }
    .map_err(|e| KvError::Io(e.to_string()))?;
    fs::write(json_tmp, &json_bytes).map_err(io_err)?;
    fs::rename(json_tmp, json_path).map_err(io_err)?;
    Ok(total_bytes + u64::try_from(json_bytes.len()).unwrap_or(0))
}
