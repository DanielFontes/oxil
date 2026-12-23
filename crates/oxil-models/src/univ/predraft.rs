//! Overlap the next commit + draft with CPU token routing and stream delivery.
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::Instant;

use super::{DirectUnivEngine, ModelError};

type Output = Result<(Vec<u32>, f64), ModelError>;

#[derive(Clone, Copy)]
pub(super) struct Job {
    pub count: u32,
    pub anchor: u32,
    pub width: u32,
}

impl Job {
    pub fn run(self, engine: &DirectUnivEngine) -> Output {
        let start = Instant::now();
        let tokens = engine
            .dflash_commit_and_draft(self.count, self.anchor, self.width)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        Ok((tokens, start.elapsed().as_secs_f64() * 1000.0))
    }
}

pub(super) struct Worker {
    jobs: SyncSender<Job>,
    results: Receiver<Output>,
}

pub(super) struct Pending<'a>(&'a Receiver<Output>);

impl Worker {
    pub fn start(&self, job: Job) -> Result<Pending<'_>, ModelError> {
        self.jobs
            .send(job)
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?;
        Ok(Pending(&self.results))
    }
}

impl Pending<'_> {
    pub fn finish(self) -> Output {
        self.0
            .recv()
            .map_err(|e| ModelError::InvalidShape(e.to_string()))?
    }
}

pub(super) fn with_worker<T>(
    engine: &DirectUnivEngine,
    enabled: bool,
    decode: impl FnOnce(Option<&Worker>) -> T,
) -> T {
    if !enabled {
        return decode(None);
    }
    std::thread::scope(|scope| {
        let (jobs, queue) = sync_channel::<Job>(1);
        let (send, results) = sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("oxil-predraft".into())
            .spawn_scoped(scope, move || {
                while let Ok(job) = queue.recv() {
                    if send.send(job.run(engine)).is_err() {
                        break;
                    }
                }
            });
        if worker.is_err() {
            return decode(None);
        }
        // Drop the channels before joining, including on an early return or unwind.
        decode(Some(&Worker { jobs, results }))
    })
}
