//! Filesystem primitives shared by both `NVMe` stores: atomic temp + rename writes, Blake3
//! verification, directory scans, in-memory LRU ordering, a bounded background writer, and a
//! scoped parallel map. Reads never touch file metadata.

use std::fs::{self, File, Metadata};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::KvError;
use crate::types::{ChunkHash, PageId};

#[allow(clippy::needless_pass_by_value)]
pub(crate) fn io_err(err: std::io::Error) -> KvError {
    KvError::Io(err.to_string())
}

/// Unique, monotonically increasing in-memory LRU stamp on the `mtime` nanosecond scale.
pub(crate) fn next_stamp() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    let now = stamp_of(SystemTime::now());
    let mut prev = LAST.load(Ordering::Relaxed);
    loop {
        let next = now.max(prev.saturating_add(1));
        match LAST.compare_exchange_weak(prev, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return next,
            Err(seen) => prev = seen,
        }
    }
}

/// Converts a filesystem time into the [`next_stamp`] scale.
pub(crate) fn stamp_of(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

/// Picks least-recently-stamped keys from `(key, stamp, bytes)` until `total <= max` (`0` = none).
pub(crate) fn lru_victims<K>(mut entries: Vec<(K, u64, u64)>, mut total: u64, max: u64) -> Vec<K> {
    if max == 0 || total <= max {
        return Vec::new();
    }
    entries.sort_by_key(|e| e.1);
    let mut victims = Vec::new();
    for (key, _, bytes) in entries {
        if total <= max {
            break;
        }
        total = total.saturating_sub(bytes);
        victims.push(key);
    }
    victims
}

/// Every regular file below `dir`, with metadata. A missing directory yields nothing.
pub(crate) fn walk_files(dir: &Path) -> Vec<(PathBuf, Metadata)> {
    let mut out = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    for entry in entries.flatten() {
        match entry.metadata() {
            Ok(m) if m.is_dir() => out.extend(walk_files(&entry.path())),
            Ok(m) => out.push((entry.path(), m)),
            Err(_) => {}
        }
    }
    out
}

/// Total size of the files below `dir`.
pub(crate) fn dir_bytes(dir: &Path) -> u64 {
    walk_files(dir).iter().map(|(_, m)| m.len()).sum()
}

/// Writes `final_path` through `tmp_path` + `rename`, removing the temp file on any failure.
/// No `fsync`: torn files are caught by the Blake3 check on read.
pub(crate) fn write_atomic<T>(
    tmp_path: &Path,
    final_path: &Path,
    write: impl FnOnce(&Path) -> Result<T, KvError>,
) -> Result<T, KvError> {
    let res = write(tmp_path).and_then(|v| {
        fs::rename(tmp_path, final_path).map_err(io_err)?;
        Ok(v)
    });
    if res.is_err() {
        let _ = fs::remove_file(tmp_path);
    }
    res
}

pub(crate) fn verify_file_digest(
    path: &Path,
    expected: &str,
    hash: ChunkHash,
) -> Result<(), KvError> {
    let mut file = File::open(path).map_err(io_err)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(io_err)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hasher.finalize().to_hex();
    if actual.as_str() == expected {
        return Ok(());
    }
    let mut id_bytes = [0u8; 8];
    id_bytes.copy_from_slice(&hash.as_bytes()[..8]);
    Err(KvError::CorruptedPage {
        page: PageId(u64::from_le_bytes(id_bytes)),
        reason: format!(
            "blake3 mismatch for {}: expected {expected}, got {actual}",
            path.display()
        ),
    })
}

/// Runs `f(index, item)` over `items` on up to `max_threads` scoped threads, preserving order.
pub(crate) fn par_map<T: Sync, R: Send>(
    items: &[T],
    max_threads: usize,
    f: impl Fn(usize, &T) -> Result<R, KvError> + Sync,
) -> Vec<Result<R, KvError>> {
    let workers = thread::available_parallelism()
        .map_or(4, usize::from)
        .min(max_threads)
        .min(items.len());
    if workers <= 1 {
        return items.iter().enumerate().map(|(i, t)| f(i, t)).collect();
    }
    let stride = items.len().div_ceil(workers);
    let f = &f;
    thread::scope(|scope| {
        let handles: Vec<_> = items
            .chunks(stride)
            .enumerate()
            .map(|(w, slice)| {
                let run = move || {
                    let base = w * stride;
                    let it = slice.iter().enumerate();
                    it.map(|(i, t)| f(base + i, t)).collect::<Vec<_>>()
                };
                (slice.len(), scope.spawn(run))
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|(len, h)| {
                h.join().unwrap_or_else(|_| {
                    let lost = || Err(KvError::Io("parallel I/O thread panicked".into()));
                    (0..len).map(|_| lost()).collect()
                })
            })
            .collect()
    })
}

type Done<D> = Result<D, KvError>;

/// Bounded single-thread writer. Results (which may own GPU handles) return to the caller's
/// thread for `Drop`. Falls back to inline execution if the thread cannot be spawned.
pub(crate) struct BackgroundWriter<J, D> {
    tx: Option<SyncSender<J>>,
    done_rx: Receiver<Done<D>>,
    run: std::sync::Arc<dyn Fn(J) -> Done<D> + Send + Sync>,
    in_flight: usize,
    handle: Option<JoinHandle<()>>,
}

impl<J: Send + 'static, D: Send + 'static> BackgroundWriter<J, D> {
    pub(crate) fn spawn(
        name: &str,
        queue: usize,
        run: impl Fn(J) -> Done<D> + Send + Sync + 'static,
    ) -> Self {
        let run: std::sync::Arc<dyn Fn(J) -> Done<D> + Send + Sync> = std::sync::Arc::new(run);
        let (tx, rx) = mpsc::sync_channel::<J>(queue);
        let (done_tx, done_rx) = mpsc::channel();
        let job_run = std::sync::Arc::clone(&run);
        let handle = thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    if done_tx.send(job_run(job)).is_err() {
                        break;
                    }
                }
            })
            .ok();
        Self {
            tx: handle.as_ref().map(|_| tx),
            done_rx,
            run,
            in_flight: 0,
            handle,
        }
    }

    /// Queues `job` (blocking when the queue is full) after reaping finished ones.
    pub(crate) fn submit(&mut self, job: J) -> Result<(), KvError> {
        self.drain_nonblocking()?;
        let Some(tx) = self.tx.as_ref() else {
            return (self.run)(job).map(drop);
        };
        tx.send(job)
            .map_err(|_| KvError::Io("NVMe background writer channel closed".into()))?;
        self.in_flight += 1;
        Ok(())
    }

    /// Waits for every queued job, reporting the first failure.
    pub(crate) fn flush(&mut self) -> Result<(), KvError> {
        let mut first_err = None;
        while self.in_flight > 0 {
            let Ok(done) = self.done_rx.recv() else {
                self.in_flight = 0;
                first_err.get_or_insert(KvError::Io("NVMe background writer exited early".into()));
                break;
            };
            self.in_flight -= 1;
            if let Err(e) = done {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(()), Err)
    }

    /// Reaps finished jobs without blocking, returning how many there were.
    pub(crate) fn drain_nonblocking(&mut self) -> Result<usize, KvError> {
        let (mut drained, mut first_err) = (0, None);
        while let Ok(done) = self.done_rx.try_recv() {
            self.in_flight = self.in_flight.saturating_sub(1);
            drained += 1;
            if let Err(e) = done {
                first_err.get_or_insert(e);
            }
        }
        first_err.map_or(Ok(drained), Err)
    }
}

impl<J, D> Drop for BackgroundWriter<J, D> {
    fn drop(&mut self) {
        // Closing the channel lets the worker finish every queued job before exiting.
        self.tx.take();
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}
