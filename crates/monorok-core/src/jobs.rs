//! Safe Rust parallel job executor, persistent parked worker pool (`PersistentJobPool`), and DAG
//! task-graph scheduler (`JOB-001`..`JOB-004`, `DET-004`).

use std::collections::{BTreeMap, VecDeque};
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// 128-byte cache-line padding preventing false sharing across two adjacent x86-64 / ARM64
/// spatial prefetcher cache lines (`JOB-001`).
#[repr(align(128))]
#[derive(Debug)]
struct CachePadded<T>(T);

/// Adaptive spin count before parking on a `Condvar` to cut micro-wave wakeup latency while
/// preserving 0% idle CPU burn.
const ADAPTIVE_SPIN_ITERS: u32 = 64;

/// Actionable task-graph validation error (`GEN-010`, `JOB-002`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TaskGraphError {
    InvalidTaskId { id: usize, count: usize },
    SelfDependency { id: usize },
    CycleDetected { completed: usize, total: usize },
}

impl fmt::Display for TaskGraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTaskId { id, count } => write!(
                f,
                "task id {id} is out of bounds for TaskGraph with {count} tasks"
            ),
            Self::SelfDependency { id } => {
                write!(f, "task {id} cannot depend on itself in TaskGraph")
            }
            Self::CycleDetected { completed, total } => write!(
                f,
                "dependency cycle detected in TaskGraph: only {completed} of {total} tasks were schedulable"
            ),
        }
    }
}

impl Error for TaskGraphError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TaskId(pub usize);

type BoxedJob = Box<dyn FnOnce() + Send + 'static>;

struct PersistentQueueState {
    high_priority: VecDeque<BoxedJob>,
    low_priority: VecDeque<BoxedJob>,
    shutdown: bool,
}

struct PersistentPoolInner {
    pending_jobs: CachePadded<AtomicUsize>,
    shutdown_flag: AtomicBool,
    state: Mutex<PersistentQueueState>,
    cv: Condvar,
}

impl PersistentPoolInner {
    #[inline]
    fn notify_workers(&self, wake_n: usize, total_workers: usize) {
        if wake_n == 0 {
            return;
        }
        if wake_n == 1 {
            self.cv.notify_one();
        } else if wake_n < total_workers {
            for _ in 0..wake_n {
                self.cv.notify_one();
            }
        } else {
            self.cv.notify_all();
        }
    }
}

struct BatchDoneSignal {
    remaining: CachePadded<AtomicUsize>,
    done_mutex: Mutex<bool>,
    done_cv: Condvar,
}

impl BatchDoneSignal {
    fn new(count: usize) -> Self {
        Self {
            remaining: CachePadded(AtomicUsize::new(count)),
            done_mutex: Mutex::new(count == 0),
            done_cv: Condvar::new(),
        }
    }

    #[inline]
    fn complete_one(&self) {
        // Lock the mutex and notify ONLY on the final completion transition (`1 -> 0`).
        if self.remaining.0.fetch_sub(1, Ordering::AcqRel) == 1 {
            let mut done = match self.done_mutex.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            *done = true;
            self.done_cv.notify_one();
        }
    }

    fn wait(&self) {
        for _ in 0..ADAPTIVE_SPIN_ITERS {
            if self.remaining.0.load(Ordering::Acquire) == 0 {
                return;
            }
            std::hint::spin_loop();
        }
        if self.remaining.0.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut done = match self.done_mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        while !*done {
            done = match self.done_cv.wait(done) {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
    }
}

struct SignalDropGuard<'a>(&'a BatchDoneSignal);

impl Drop for SignalDropGuard<'_> {
    fn drop(&mut self) {
        self.0.complete_one();
    }
}

enum BatchChunkSlot<T, R> {
    Pending { base_idx: usize, items: Vec<T> },
    InProgress,
    Done { results: Vec<Option<R>> },
}

/// Persistent OS worker-thread pool spawned once at engine startup (`0` OS thread-creation syscalls
/// per dispatch) with separate high-priority frame and low-priority background queues, cache-line-
/// padded atomic completion, adaptive spin-before-park, and deterministic index-ordered batch
/// completion (`JOB-001`, `DET-004`).
pub struct PersistentJobPool {
    inner: Arc<PersistentPoolInner>,
    workers: Vec<JoinHandle<()>>,
}

impl fmt::Debug for PersistentJobPool {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PersistentJobPool")
            .field("worker_count", &self.workers.len())
            .finish_non_exhaustive()
    }
}

impl Default for PersistentJobPool {
    fn default() -> Self {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        Self::new(cores.saturating_sub(1).max(1))
    }
}

impl PersistentJobPool {
    /// Maximum queued background jobs before executing inline on the caller thread to prevent
    /// unbounded queue growth.
    const MAX_BACKGROUND_QUEUE_DEPTH: usize = 4096;

    #[must_use]
    pub fn new(worker_count: usize) -> Self {
        let count = worker_count.clamp(1, 64);
        let inner = Arc::new(PersistentPoolInner {
            pending_jobs: CachePadded(AtomicUsize::new(0)),
            shutdown_flag: AtomicBool::new(false),
            state: Mutex::new(PersistentQueueState {
                high_priority: VecDeque::with_capacity(count * 4),
                low_priority: VecDeque::with_capacity(count * 4),
                shutdown: false,
            }),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(count);
        for wi in 0..count {
            let shared = Arc::clone(&inner);
            if let Ok(handle) = thread::Builder::new()
                .name(format!("monorok-worker-{wi}"))
                .spawn(move || loop {
                    // Brief adaptive spin to catch back-to-back micro-waves without kernel sleep.
                    for _ in 0..ADAPTIVE_SPIN_ITERS {
                        if shared.pending_jobs.0.load(Ordering::Acquire) > 0
                            || shared.shutdown_flag.load(Ordering::Acquire)
                        {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                    let next_job = {
                        let Ok(mut guard) = shared.state.lock() else {
                            return;
                        };
                        while guard.high_priority.is_empty()
                            && guard.low_priority.is_empty()
                            && !guard.shutdown
                        {
                            let Ok(waited) = shared.cv.wait(guard) else {
                                return;
                            };
                            guard = waited;
                        }
                        let popped = guard
                            .high_priority
                            .pop_front()
                            .or_else(|| guard.low_priority.pop_front());
                        if let Some(job) = popped {
                            shared.pending_jobs.0.fetch_sub(1, Ordering::Relaxed);
                            Some(job)
                        } else if guard.shutdown {
                            return;
                        } else {
                            None
                        }
                    };
                    if let Some(job) = next_job {
                        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    }
                })
            {
                workers.push(handle);
            }
        }
        Self { inner, workers }
    }

    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.workers.len().max(1)
    }

    /// Submits a high-priority frame job preempting queued background I/O work (`0` thread spawns).
    pub fn spawn_frame<F>(&self, job: F)
    where
        F: FnOnce() + Send + 'static,
    {
        if self.workers.is_empty() {
            job();
            return;
        }
        let fallback_job = match self.inner.state.lock() {
            Ok(mut guard) => {
                if guard.shutdown {
                    Some(job)
                } else {
                    guard.high_priority.push_back(Box::new(job));
                    self.inner.pending_jobs.0.fetch_add(1, Ordering::Release);
                    None
                }
            }
            Err(_) => Some(job),
        };
        if let Some(job) = fallback_job {
            job();
        } else {
            self.inner.cv.notify_one();
        }
    }

    /// Fire-and-forget low-priority background task submission on a pre-parked worker thread
    /// (`0` thread spawns). Never head-of-line blocks high-priority frame waves.
    ///
    /// Executes inline on the caller thread if no worker threads exist, the pool lock is poisoned,
    /// or the background queue has reached `MAX_BACKGROUND_QUEUE_DEPTH`.
    pub fn spawn_background<F>(&self, job: F)
    where
        F: FnOnce() + Send + 'static,
    {
        if self.workers.is_empty() {
            job();
            return;
        }
        let fallback_job = match self.inner.state.lock() {
            Ok(mut guard) => {
                if !guard.shutdown && guard.low_priority.len() < Self::MAX_BACKGROUND_QUEUE_DEPTH {
                    guard.low_priority.push_back(Box::new(job));
                    self.inner.pending_jobs.0.fetch_add(1, Ordering::Release);
                    None
                } else {
                    Some(job)
                }
            }
            Err(_) => Some(job),
        };
        if let Some(job) = fallback_job {
            job();
        } else {
            self.inner.cv.notify_one();
        }
    }

    /// Executes disjoint index ranges `[start, end)` in parallel across pre-parked high-priority
    /// worker threads plus caller stealing (`0` OS thread spawns, `0` per-item mutexes).
    pub fn execute_index_ranges_deterministic<F>(
        &self,
        total: usize,
        chunk_size: usize,
        max_workers: usize,
        f: F,
    ) where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        if total == 0 {
            return;
        }
        let step = chunk_size.max(1);
        let num_chunks = total.div_ceil(step);
        let effective_workers = max_workers.min(self.workers.len());
        if effective_workers == 0 || num_chunks <= 1 {
            let mut start = 0usize;
            while start < total {
                let end = (start + step).min(total);
                f(start, end);
                start = end;
            }
            return;
        }

        let func = Arc::new(f);
        let cursor = Arc::new(CachePadded(AtomicUsize::new(0)));
        let signal = Arc::new(BatchDoneSignal::new(num_chunks));
        let wake_n = effective_workers.min(num_chunks.saturating_sub(1));

        if wake_n > 0 {
            let mut pushed = 0usize;
            if let Ok(mut guard) = self.inner.state.lock() {
                if !guard.shutdown {
                    for _ in 0..wake_n {
                        let f_cl = Arc::clone(&func);
                        let c_cl = Arc::clone(&cursor);
                        let s_cl = Arc::clone(&signal);
                        guard.high_priority.push_back(Box::new(move || loop {
                            let ci = c_cl.0.fetch_add(1, Ordering::Relaxed);
                            if ci >= num_chunks {
                                break;
                            }
                            let _drop_guard = SignalDropGuard(&s_cl);
                            let start = ci * step;
                            let end = (start + step).min(total);
                            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                f_cl(start, end);
                            }));
                        }));
                        pushed += 1;
                    }
                    self.inner
                        .pending_jobs
                        .0
                        .fetch_add(pushed, Ordering::Release);
                }
            }
            self.inner.notify_workers(pushed, self.workers.len());
        }

        // Caller participates directly in cache-line-padded atomic chunk stealing.
        loop {
            let ci = cursor.0.fetch_add(1, Ordering::Relaxed);
            if ci >= num_chunks {
                break;
            }
            let _drop_guard = SignalDropGuard(&signal);
            let start = ci * step;
            let end = (start + step).min(total);
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                func(start, end);
            }));
        }

        signal.wait();
    }

    /// Executes `tasks` in parallel across pre-parked high-priority persistent worker threads
    /// (plus caller stealing) using cache-line-padded chunked batch slots and atomic completion,
    /// returning outputs in exact canonical input order (`DET-004`, `0` OS thread spawns).
    ///
    /// # Errors
    /// Returns [`IncompleteJobBatch`] when a worker task panics or a slot cannot be completed.
    /// Completed outputs stay index-aligned; failed indices are `None`.
    pub fn execute_batch_deterministic<T, R, F>(
        &self,
        tasks: Vec<T>,
        f: F,
    ) -> Result<Vec<R>, IncompleteJobBatch<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(usize, T) -> R + Send + Sync + 'static,
    {
        self.execute_batch_deterministic_with_limit(tasks, self.workers.len(), f)
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) fn execute_batch_deterministic_with_limit<T, R, F>(
        &self,
        tasks: Vec<T>,
        max_workers: usize,
        f: F,
    ) -> Result<Vec<R>, IncompleteJobBatch<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(usize, T) -> R + Send + Sync + 'static,
    {
        let total = tasks.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        let effective_workers = max_workers.min(self.workers.len());
        if total == 1 || effective_workers == 0 {
            let mut slots_out = Vec::with_capacity(total);
            let mut missing = false;
            for (i, t) in tasks.into_iter().enumerate() {
                if let Ok(val) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(i, t)))
                {
                    slots_out.push(Some(val));
                } else {
                    missing = true;
                    slots_out.push(None);
                }
            }
            return if missing {
                Err(IncompleteJobBatch { slots: slots_out })
            } else {
                Ok(slots_out.into_iter().flatten().collect())
            };
        }

        // Partition into cache-line-padded chunks (target ~4 chunks per active thread) so adjacent
        // items never contend on mutexes or suffer 64B false sharing.
        let target_chunks = ((effective_workers + 1) * 4).min(total);
        let chunk_size = total.div_ceil(target_chunks).max(1);
        let mut chunk_slots: Vec<CachePadded<Mutex<BatchChunkSlot<T, R>>>> =
            Vec::with_capacity(total.div_ceil(chunk_size));
        let mut chunk_lens: Vec<usize> = Vec::with_capacity(total.div_ceil(chunk_size));
        let mut iter = tasks.into_iter();
        let mut base_idx = 0usize;
        while base_idx < total {
            let take = chunk_size.min(total - base_idx);
            let mut batch = Vec::with_capacity(take);
            for _ in 0..take {
                if let Some(item) = iter.next() {
                    batch.push(item);
                }
            }
            let len = batch.len();
            if len == 0 {
                break;
            }
            chunk_lens.push(len);
            chunk_slots.push(CachePadded(Mutex::new(BatchChunkSlot::Pending {
                base_idx,
                items: batch,
            })));
            base_idx += len;
        }
        let num_chunks = chunk_slots.len();

        let func = Arc::new(f);
        let chunks = Arc::new(chunk_slots);
        let cursor = Arc::new(CachePadded(AtomicUsize::new(0)));
        let signal = Arc::new(BatchDoneSignal::new(num_chunks));

        let wake_n = effective_workers.min(num_chunks.saturating_sub(1));
        if wake_n > 0 {
            let mut pushed = 0usize;
            if let Ok(mut guard) = self.inner.state.lock() {
                if !guard.shutdown {
                    for _ in 0..wake_n {
                        let f_cl = Arc::clone(&func);
                        let ch_cl = Arc::clone(&chunks);
                        let c_cl = Arc::clone(&cursor);
                        let s_cl = Arc::clone(&signal);
                        guard.high_priority.push_back(Box::new(move || loop {
                            let ci = c_cl.0.fetch_add(1, Ordering::Relaxed);
                            if ci >= num_chunks {
                                break;
                            }
                            run_batch_chunk(&ch_cl[ci].0, &s_cl, f_cl.as_ref());
                        }));
                        pushed += 1;
                    }
                    self.inner
                        .pending_jobs
                        .0
                        .fetch_add(pushed, Ordering::Release);
                }
            }
            self.inner.notify_workers(pushed, self.workers.len());
        }

        // Caller participates directly in lock-free chunk stealing so small batches finish immediately.
        loop {
            let ci = cursor.0.fetch_add(1, Ordering::Relaxed);
            if ci >= num_chunks {
                break;
            }
            run_batch_chunk(&chunks[ci].0, &signal, func.as_ref());
        }

        signal.wait();

        let mut slots_out = Vec::with_capacity(total);
        let mut missing = false;
        for (ci, slot) in chunks.iter().enumerate() {
            let state = match slot.0.lock() {
                Ok(mut guard) => std::mem::replace(&mut *guard, BatchChunkSlot::InProgress),
                Err(poisoned) => {
                    std::mem::replace(&mut *poisoned.into_inner(), BatchChunkSlot::InProgress)
                }
            };
            match state {
                BatchChunkSlot::Done { results } => {
                    for val in results {
                        if val.is_none() {
                            missing = true;
                        }
                        slots_out.push(val);
                    }
                }
                BatchChunkSlot::Pending { .. } | BatchChunkSlot::InProgress => {
                    missing = true;
                    for _ in 0..chunk_lens[ci] {
                        slots_out.push(None);
                    }
                }
            }
        }
        if missing {
            Err(IncompleteJobBatch { slots: slots_out })
        } else {
            Ok(slots_out.into_iter().flatten().collect())
        }
    }
}

/// A parallel batch that finished without a result in every slot.
#[derive(Debug)]
pub struct IncompleteJobBatch<R> {
    pub slots: Vec<Option<R>>,
}

fn run_batch_chunk<T, R, F>(slot: &Mutex<BatchChunkSlot<T, R>>, signal: &BatchDoneSignal, f: &F)
where
    F: Fn(usize, T) -> R,
{
    let _guard = SignalDropGuard(signal);
    let taken = match slot.lock() {
        Ok(mut guard) => std::mem::replace(&mut *guard, BatchChunkSlot::InProgress),
        Err(poisoned) => std::mem::replace(&mut *poisoned.into_inner(), BatchChunkSlot::InProgress),
    };
    if let BatchChunkSlot::Pending { base_idx, items } = taken {
        let mut results = Vec::with_capacity(items.len());
        for (off, item) in items.into_iter().enumerate() {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(base_idx + off, item)))
            {
                Ok(val) => results.push(Some(val)),
                Err(_) => results.push(None),
            }
        }
        match slot.lock() {
            Ok(mut guard) => *guard = BatchChunkSlot::Done { results },
            Err(poisoned) => *poisoned.into_inner() = BatchChunkSlot::Done { results },
        }
    }
}

impl Drop for PersistentJobPool {
    fn drop(&mut self) {
        self.inner.shutdown_flag.store(true, Ordering::Release);
        if let Ok(mut guard) = self.inner.state.lock() {
            guard.shutdown = true;
        }
        self.inner.cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Process-wide lazily initialized persistent worker pool (`0` per-frame thread spawns).
#[must_use]
pub fn global_job_pool() -> &'static PersistentJobPool {
    static GLOBAL_POOL: OnceLock<PersistentJobPool> = OnceLock::new();
    GLOBAL_POOL.get_or_init(PersistentJobPool::default)
}

/// Configurable parallel worker pool (`JOB-001`) using cache-line-padded atomic work-stealing
/// indices, persistent global pool dispatch for `'static` batches/ranges, and deterministic
/// index-ordered output collection (`DET-004`).
#[derive(Clone, Copy, Debug)]
pub struct JobPool {
    worker_count: usize,
}

impl Default for JobPool {
    fn default() -> Self {
        let cores = thread::available_parallelism().map_or(1, usize::from);
        Self::new(cores.saturating_sub(1).max(1))
    }
}

type WorkChunkSlice<'a, T, R> = (usize, &'a [T], &'a mut [Option<R>]);
type DirectChunkSlice<'a, T, R> = (usize, &'a [T], &'a mut [R]);
type MutChunkSlice<'a, T> = (usize, &'a mut [T]);
type PaddedSlot<T> = CachePadded<Mutex<Option<T>>>;

impl JobPool {
    #[must_use]
    pub const fn new(worker_count: usize) -> Self {
        Self {
            worker_count: if worker_count == 0 { 1 } else { worker_count },
        }
    }

    #[must_use]
    pub const fn worker_count(&self) -> usize {
        self.worker_count
    }

    /// Executes owned `'static` tasks on the persistent global worker pool (`0` OS thread spawns)
    /// and returns outputs in exact canonical input order (`DET-004`).
    ///
    /// # Errors
    /// Returns [`IncompleteJobBatch`] if any task panics.
    pub fn parallel_map_persistent<T, R, F>(
        &self,
        items: Vec<T>,
        f: F,
    ) -> Result<Vec<R>, IncompleteJobBatch<R>>
    where
        T: Send + 'static,
        R: Send + 'static,
        F: Fn(usize, T) -> R + Send + Sync + 'static,
    {
        let extra_workers = self.worker_count.saturating_sub(1);
        global_job_pool().execute_batch_deterministic_with_limit(items, extra_workers, f)
    }

    /// Dispatches disjoint index ranges `[start, end)` on the persistent global worker pool
    /// (`0` OS thread spawns, `0` per-item mutexes).
    pub fn parallel_for_ranges_persistent<F>(&self, len: usize, chunk_size: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync + 'static,
    {
        let extra_workers = self.worker_count.saturating_sub(1);
        global_job_pool().execute_index_ranges_deterministic(len, chunk_size, extra_workers, f);
    }

    /// Maps `items` in parallel using cache-line-padded lock-free `AtomicUsize` chunk stealing +
    /// disjoint `split_at_mut` output slices (`0` false sharing, `0` post-sort!).
    pub fn parallel_map_deterministic<T, R, F>(
        &self,
        items: &[T],
        chunk_size: usize,
        f: F,
    ) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        if items.is_empty() {
            return Vec::new();
        }
        let step = chunk_size.max(1);
        let num_chunks = items.len().div_ceil(step);
        if self.worker_count <= 1 || num_chunks <= 2 {
            return items
                .iter()
                .enumerate()
                .map(|(idx, item)| f(idx, item))
                .collect();
        }

        let mut out_slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
        let worker_threads = self.worker_count.saturating_sub(1).min(num_chunks - 1);

        // When chunk count <= total active threads, hand each thread a direct disjoint slice with
        // ZERO mutexes at all!
        if num_chunks <= worker_threads + 1 {
            let mut rem_in = items;
            let mut rem_out = out_slots.as_mut_slice();
            let mut base = 0usize;
            let mut direct_slices: Vec<WorkChunkSlice<'_, T, R>> = Vec::with_capacity(num_chunks);
            while !rem_in.is_empty() {
                let take = step.min(rem_in.len());
                let (c_in, rest_in) = rem_in.split_at(take);
                let (c_out, rest_out) = rem_out.split_at_mut(take);
                direct_slices.push((base, c_in, c_out));
                rem_in = rest_in;
                rem_out = rest_out;
                base += take;
            }
            let main_chunk = direct_slices.pop();
            let f_ref = &f;
            thread::scope(|scope| {
                for (base_idx, in_s, out_s) in direct_slices {
                    scope.spawn(move || {
                        for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                            *dst = Some(f_ref(base_idx + off, item));
                        }
                    });
                }
                if let Some((base_idx, in_s, out_s)) = main_chunk {
                    for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                        *dst = Some(f_ref(base_idx + off, item));
                    }
                }
            });
            return out_slots.into_iter().flatten().collect();
        }

        let mut chunk_locks: Vec<PaddedSlot<WorkChunkSlice<'_, T, R>>> =
            Vec::with_capacity(num_chunks);
        let mut rem_in = items;
        let mut rem_out = out_slots.as_mut_slice();
        let mut base = 0usize;
        while !rem_in.is_empty() {
            let take = step.min(rem_in.len());
            let (c_in, rest_in) = rem_in.split_at(take);
            let (c_out, rest_out) = rem_out.split_at_mut(take);
            chunk_locks.push(CachePadded(Mutex::new(Some((base, c_in, c_out)))));
            rem_in = rest_in;
            rem_out = rest_out;
            base += take;
        }

        let cursor = CachePadded(AtomicUsize::new(0));
        let f_ref = &f;
        let chunks_ref = &chunk_locks;
        let cursor_ref = &cursor;

        thread::scope(|scope| {
            for _ in 0..worker_threads {
                scope.spawn(move || loop {
                    let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                        if let Some((base_idx, in_s, out_s)) = guard.take() {
                            for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate()
                            {
                                *dst = Some(f_ref(base_idx + off, item));
                            }
                        }
                    }
                });
            }
            // Main thread steals chunks directly instead of parking idle.
            loop {
                let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                    if let Some((base_idx, in_s, out_s)) = guard.take() {
                        for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                            *dst = Some(f_ref(base_idx + off, item));
                        }
                    }
                }
            }
        });

        out_slots.into_iter().flatten().collect()
    }

    /// Maps `items` in parallel directly into caller-owned `out`, reusing `out`'s existing heap
    /// capacity (`0` `Option<R>` wrapper, `0` steady-state output `Vec` allocations, `DET-004`).
    pub fn parallel_map_into_deterministic<T, R, F>(
        &self,
        items: &[T],
        chunk_size: usize,
        out: &mut Vec<R>,
        f: F,
    ) where
        T: Sync,
        R: Send + Default,
        F: Fn(usize, &T) -> R + Sync,
    {
        out.clear();
        if items.is_empty() {
            return;
        }
        let step = chunk_size.max(1);
        let num_chunks = items.len().div_ceil(step);
        if self.worker_count <= 1 || num_chunks <= 2 {
            out.reserve(items.len());
            for (idx, item) in items.iter().enumerate() {
                out.push(f(idx, item));
            }
            return;
        }

        out.resize_with(items.len(), R::default);
        let worker_threads = self.worker_count.saturating_sub(1).min(num_chunks - 1);

        if num_chunks <= worker_threads + 1 {
            let mut rem_in = items;
            let mut rem_out = out.as_mut_slice();
            let mut base = 0usize;
            let mut direct_slices: Vec<DirectChunkSlice<'_, T, R>> = Vec::with_capacity(num_chunks);
            while !rem_in.is_empty() {
                let take = step.min(rem_in.len());
                let (c_in, rest_in) = rem_in.split_at(take);
                let (c_out, rest_out) = rem_out.split_at_mut(take);
                direct_slices.push((base, c_in, c_out));
                rem_in = rest_in;
                rem_out = rest_out;
                base += take;
            }
            let main_chunk = direct_slices.pop();
            let f_ref = &f;
            thread::scope(|scope| {
                for (base_idx, in_s, out_s) in direct_slices {
                    scope.spawn(move || {
                        for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                            *dst = f_ref(base_idx + off, item);
                        }
                    });
                }
                if let Some((base_idx, in_s, out_s)) = main_chunk {
                    for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                        *dst = f_ref(base_idx + off, item);
                    }
                }
            });
            return;
        }

        let mut chunk_locks: Vec<PaddedSlot<DirectChunkSlice<'_, T, R>>> =
            Vec::with_capacity(num_chunks);
        let mut rem_in = items;
        let mut rem_out = out.as_mut_slice();
        let mut base = 0usize;
        while !rem_in.is_empty() {
            let take = step.min(rem_in.len());
            let (c_in, rest_in) = rem_in.split_at(take);
            let (c_out, rest_out) = rem_out.split_at_mut(take);
            chunk_locks.push(CachePadded(Mutex::new(Some((base, c_in, c_out)))));
            rem_in = rest_in;
            rem_out = rest_out;
            base += take;
        }

        let cursor = CachePadded(AtomicUsize::new(0));
        let f_ref = &f;
        let chunks_ref = &chunk_locks;
        let cursor_ref = &cursor;

        thread::scope(|scope| {
            for _ in 0..worker_threads {
                scope.spawn(move || loop {
                    let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                        if let Some((base_idx, in_s, out_s)) = guard.take() {
                            for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate()
                            {
                                *dst = f_ref(base_idx + off, item);
                            }
                        }
                    }
                });
            }
            loop {
                let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                    if let Some((base_idx, in_s, out_s)) = guard.take() {
                        for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                            *dst = f_ref(base_idx + off, item);
                        }
                    }
                }
            }
        });
    }

    /// Mutates disjoint chunks of `items` in parallel in-place with zero cloning (`DET-004`).
    pub fn for_each_chunk_deterministic<T, F>(&self, items: &mut [T], chunk_size: usize, f: F)
    where
        T: Send,
        F: Fn(usize, &mut [T]) + Sync,
    {
        if items.is_empty() {
            return;
        }
        let step = chunk_size.max(1);
        let num_chunks = items.len().div_ceil(step);
        if self.worker_count <= 1 || num_chunks <= 1 {
            let mut rem = items;
            let mut base = 0usize;
            while !rem.is_empty() {
                let take = step.min(rem.len());
                let (chunk, rest) = rem.split_at_mut(take);
                f(base, chunk);
                rem = rest;
                base += take;
            }
            return;
        }

        let worker_threads = self.worker_count.saturating_sub(1).min(num_chunks - 1);
        if num_chunks <= worker_threads + 1 {
            let mut direct: Vec<MutChunkSlice<'_, T>> = Vec::with_capacity(num_chunks);
            let mut rem = items;
            let mut base = 0usize;
            while !rem.is_empty() {
                let take = step.min(rem.len());
                let (chunk, rest) = rem.split_at_mut(take);
                direct.push((base, chunk));
                rem = rest;
                base += take;
            }
            let main_chunk = direct.pop();
            let f_ref = &f;
            thread::scope(|scope| {
                for (base_idx, chunk) in direct {
                    scope.spawn(move || f_ref(base_idx, chunk));
                }
                if let Some((base_idx, chunk)) = main_chunk {
                    f_ref(base_idx, chunk);
                }
            });
            return;
        }

        let mut chunk_locks: Vec<PaddedSlot<MutChunkSlice<'_, T>>> = Vec::with_capacity(num_chunks);
        let mut rem = items;
        let mut base = 0usize;
        while !rem.is_empty() {
            let take = step.min(rem.len());
            let (chunk, rest) = rem.split_at_mut(take);
            chunk_locks.push(CachePadded(Mutex::new(Some((base, chunk)))));
            rem = rest;
            base += take;
        }

        let cursor = CachePadded(AtomicUsize::new(0));
        let f_ref = &f;
        let chunks_ref = &chunk_locks;
        let cursor_ref = &cursor;

        thread::scope(|scope| {
            for _ in 0..worker_threads {
                scope.spawn(move || loop {
                    let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                        if let Some((base_idx, chunk)) = guard.take() {
                            f_ref(base_idx, chunk);
                        }
                    }
                });
            }
            loop {
                let ci = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                if let Ok(mut guard) = chunks_ref[ci].0.lock() {
                    if let Some((base_idx, chunk)) = guard.take() {
                        f_ref(base_idx, chunk);
                    }
                }
            }
        });
    }

    /// Processes a slice of heterogeneous mutable slice bundles (`&mut [S]`, such as per-island
    /// `split_at_mut` views) in parallel with zero element cloning and lock-free work stealing
    /// (`DET-004`).
    pub fn parallel_for_slices<S, F>(&self, slices: &mut [S], f: F)
    where
        S: Send,
        F: Fn(usize, &mut S) + Sync,
    {
        let total = slices.len();
        if total == 0 {
            return;
        }
        if self.worker_count <= 1 || total <= 1 {
            for (idx, item) in slices.iter_mut().enumerate() {
                f(idx, item);
            }
            return;
        }

        let worker_threads = self.worker_count.saturating_sub(1).min(total - 1);
        if total <= worker_threads + 1 {
            let mut entries: Vec<(usize, &mut S)> = slices.iter_mut().enumerate().collect();
            let main_entry = entries.pop();
            let f_ref = &f;
            thread::scope(|scope| {
                for (idx, item) in entries {
                    scope.spawn(move || f_ref(idx, item));
                }
                if let Some((idx, item)) = main_entry {
                    f_ref(idx, item);
                }
            });
            return;
        }

        // Dynamic load-balancing across heterogeneous slice sizes (e.g., uneven physics islands).
        let slot_locks: Vec<PaddedSlot<(usize, &mut S)>> = slices
            .iter_mut()
            .enumerate()
            .map(|(idx, s)| CachePadded(Mutex::new(Some((idx, s)))))
            .collect();
        let cursor = CachePadded(AtomicUsize::new(0));
        let f_ref = &f;
        let slots_ref = &slot_locks;
        let cursor_ref = &cursor;

        thread::scope(|scope| {
            for _ in 0..worker_threads {
                scope.spawn(move || loop {
                    let idx = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    if let Ok(mut guard) = slots_ref[idx].0.lock() {
                        if let Some((orig_idx, item)) = guard.take() {
                            f_ref(orig_idx, item);
                        }
                    }
                });
            }
            loop {
                let idx = cursor_ref.0.fetch_add(1, Ordering::Relaxed);
                if idx >= total {
                    break;
                }
                if let Ok(mut guard) = slots_ref[idx].0.lock() {
                    if let Some((orig_idx, item)) = guard.take() {
                        f_ref(orig_idx, item);
                    }
                }
            }
        });
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentAccess {
    pub component_id: u64,
    pub write: bool,
}

impl ComponentAccess {
    #[must_use]
    pub const fn read(component_id: u64) -> Self {
        Self {
            component_id,
            write: false,
        }
    }

    #[must_use]
    pub const fn write(component_id: u64) -> Self {
        Self {
            component_id,
            write: true,
        }
    }

    #[must_use]
    pub const fn conflicts_with(self, other: Self) -> bool {
        self.component_id == other.component_id && (self.write || other.write)
    }
}

#[derive(Debug)]
struct TaskNode {
    name: &'static str,
    dependencies: Vec<TaskId>,
}

#[derive(Debug, Default)]
struct ComponentHazardState {
    last_writer: Option<TaskId>,
    active_readers: Vec<TaskId>,
}

/// Directed acyclic per-frame task graph (`JOB-002`) computing parallel execution waves with
/// `O(1)` amortized minimal hazard edge tracking (eliminating `O(N^2)` transitive edge bloat).
#[derive(Debug, Default)]
pub struct TaskGraph {
    nodes: Vec<TaskNode>,
    component_hazards: BTreeMap<u64, ComponentHazardState>,
}

impl TaskGraph {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nodes: Vec::new(),
            component_hazards: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn add_task(&mut self, name: &'static str) -> TaskId {
        self.add_task_with_access(name, &[])
    }

    /// Registers a task declaring its read/write ECS component accesses (`JOB-002`).
    ///
    /// Tracks `last_writer` and `active_readers` per `component_id` to synthesize minimal
    /// non-transitive `RAW`, `WAR`, and `WAW` hazard edges (`O(A log C)` instead of `O(N^2)`).
    pub fn add_task_with_access(
        &mut self,
        name: &'static str,
        accesses: &[ComponentAccess],
    ) -> TaskId {
        let id = TaskId(self.nodes.len());
        let mut auto_deps = Vec::new();

        if !accesses.is_empty() {
            // Coalesce duplicate component accesses on the same task (`write` dominates `read`)
            // so a task never creates a self-dependency.
            let mut merged: Vec<(u64, bool)> = Vec::with_capacity(accesses.len());
            for &acc in accesses {
                if let Some(entry) = merged.iter_mut().find(|(cid, _)| *cid == acc.component_id) {
                    entry.1 |= acc.write;
                } else {
                    merged.push((acc.component_id, acc.write));
                }
            }

            for (comp_id, is_write) in merged {
                let state = self.component_hazards.entry(comp_id).or_default();
                if is_write {
                    if !state.active_readers.is_empty() {
                        // WAR: depend on all active readers (each already transitively depends on `last_writer`).
                        auto_deps.extend_from_slice(&state.active_readers);
                    } else if let Some(writer) = state.last_writer {
                        // WAW: depend directly on the immediately preceding writer.
                        auto_deps.push(writer);
                    }
                    state.last_writer = Some(id);
                    state.active_readers.clear();
                } else {
                    // RAW: depend on the most recent writer; concurrent readers share the wave.
                    if let Some(writer) = state.last_writer {
                        auto_deps.push(writer);
                    }
                    state.active_readers.push(id);
                }
            }

            auto_deps.sort_unstable();
            auto_deps.dedup();
        }

        self.nodes.push(TaskNode {
            name,
            dependencies: auto_deps,
        });
        id
    }

    /// Declares that `task` may only start after `prerequisite` completes (`JOB-002`).
    ///
    /// # Errors
    /// Returns [`TaskGraphError`] if either ID is out of range or `task == prerequisite`.
    pub fn add_dependency(
        &mut self,
        task: TaskId,
        prerequisite: TaskId,
    ) -> Result<(), TaskGraphError> {
        let count = self.nodes.len();
        if task.0 >= count {
            return Err(TaskGraphError::InvalidTaskId { id: task.0, count });
        }
        if prerequisite.0 >= count {
            return Err(TaskGraphError::InvalidTaskId {
                id: prerequisite.0,
                count,
            });
        }
        if task == prerequisite {
            return Err(TaskGraphError::SelfDependency { id: task.0 });
        }
        let deps = &mut self.nodes[task.0].dependencies;
        if !deps.contains(&prerequisite) {
            deps.push(prerequisite);
        }
        Ok(())
    }

    #[must_use]
    pub fn task_name(&self, id: TaskId) -> Option<&'static str> {
        self.nodes.get(id.0).map(|n| n.name)
    }

    /// Compiles the DAG into deterministic topological waves of mutually independent tasks (`JOB-002`).
    ///
    /// Every task within a single wave has all prerequisites satisfied and may execute concurrently.
    ///
    /// # Errors
    /// Returns [`TaskGraphError::CycleDetected`] if the graph contains a cycle.
    pub fn compile_waves(&self) -> Result<Vec<Vec<TaskId>>, TaskGraphError> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut in_degree: Vec<usize> = self
            .nodes
            .iter()
            .map(|node| node.dependencies.len())
            .collect();
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, node) in self.nodes.iter().enumerate() {
            for &dep in &node.dependencies {
                dependents[dep.0].push(idx);
            }
        }

        let mut current_wave: Vec<TaskId> = in_degree
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| (deg == 0).then_some(TaskId(i)))
            .collect();

        let mut waves = Vec::new();
        let mut scheduled_count = 0usize;

        while !current_wave.is_empty() {
            current_wave.sort_by_key(|t| t.0);
            scheduled_count += current_wave.len();
            let mut next_wave = Vec::new();
            for &task in &current_wave {
                for &child_idx in &dependents[task.0] {
                    in_degree[child_idx] -= 1;
                    if in_degree[child_idx] == 0 {
                        next_wave.push(TaskId(child_idx));
                    }
                }
            }
            waves.push(current_wave);
            current_wave = next_wave;
        }

        if scheduled_count != n {
            return Err(TaskGraphError::CycleDetected {
                completed: scheduled_count,
                total: n,
            });
        }
        Ok(waves)
    }

    #[cfg(test)]
    fn total_edge_count(&self) -> usize {
        self.nodes.iter().map(|n| n.dependencies.len()).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_job_pool_executes_batches_in_exact_canonical_order() {
        let pool = PersistentJobPool::new(4);
        let inputs: Vec<u64> = (0..128).collect();
        let out = pool
            .execute_batch_deterministic(inputs, |idx, val| {
                assert_eq!(idx as u64, val);
                val * val + 3
            })
            .expect("deterministic batch");
        assert_eq!(out.len(), 128);
        for (i, &v) in out.iter().enumerate() {
            let expected = (i as u64) * (i as u64) + 3;
            assert_eq!(v, expected);
        }
    }

    #[test]
    fn persistent_job_pool_recovers_from_panicking_task_without_deadlock() {
        let pool = PersistentJobPool::new(4);
        let inputs: Vec<usize> = (0..16).collect();
        let err = pool
            .execute_batch_deterministic(inputs, |idx, val| {
                assert_ne!(idx, 5, "intentional worker panic");
                val * 2
            })
            .expect_err("panicking task should yield IncompleteJobBatch");
        assert_eq!(err.slots.len(), 16);
        assert!(err.slots[5].is_none());
        for (i, slot) in err.slots.iter().enumerate() {
            if i != 5 {
                assert_eq!(*slot, Some(i * 2));
            }
        }

        // Subsequent batch must still succeed on the same pool (worker threads stay alive).
        let next: Vec<usize> = (0..16).collect();
        let out = pool
            .execute_batch_deterministic(next, |_idx, val| val + 10)
            .expect("pool should remain healthy after worker panic");
        assert_eq!(out, (10..26).collect::<Vec<_>>());
    }

    #[test]
    fn persistent_job_pool_high_priority_preempts_background_queue() {
        // Single-worker pool: occupy worker with 1 barrier job, enqueue 4 low-priority background
        // jobs, then submit a high-priority frame job -> frame job must run before queued low-priority jobs!
        let pool = PersistentJobPool::new(1);
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let started = Arc::new((Mutex::new(false), Condvar::new()));
        let order = Arc::new(Mutex::new(Vec::<u32>::new()));

        let gate_w = Arc::clone(&gate);
        let started_w = Arc::clone(&started);
        pool.spawn_background(move || {
            {
                let mut s = started_w.0.lock().unwrap();
                *s = true;
                started_w.1.notify_one();
            }
            let mut g = gate_w.0.lock().unwrap();
            while !*g {
                g = gate_w.1.wait(g).unwrap();
            }
        });

        // Wait until worker is actively holding the gate.
        {
            let mut s = started.0.lock().unwrap();
            while !*s {
                s = started.1.wait(s).unwrap();
            }
        }

        for bg_id in 1..=4u32 {
            let ord = Arc::clone(&order);
            pool.spawn_background(move || {
                ord.lock().unwrap().push(bg_id);
            });
        }

        let frame_done = Arc::new((Mutex::new(false), Condvar::new()));
        let ord_hi = Arc::clone(&order);
        let fd_w = Arc::clone(&frame_done);
        pool.spawn_frame(move || {
            ord_hi.lock().unwrap().push(999);
            let mut d = fd_w.0.lock().unwrap();
            *d = true;
            fd_w.1.notify_one();
        });

        // Release the gate.
        {
            let mut g = gate.0.lock().unwrap();
            *g = true;
            gate.1.notify_one();
        }

        // Wait for the high-priority frame job to execute.
        {
            let mut d = frame_done.0.lock().unwrap();
            while !*d {
                d = frame_done.1.wait(d).unwrap();
            }
        }
        let snapshot = order.lock().unwrap().clone();
        assert_eq!(
            snapshot.first().copied(),
            Some(999),
            "high-priority frame job must preempt queued background jobs, got {snapshot:?}"
        );
    }

    #[test]
    fn job_pool_helpers_are_deterministic_and_zero_clone_friendly() {
        let pool = JobPool::new(4);
        let input: Vec<u32> = (0..257).collect();

        let mapped = pool.parallel_map_deterministic(&input, 16, |idx, &v| idx as u32 + v * 3);
        let mut mapped_into = Vec::with_capacity(64);
        pool.parallel_map_into_deterministic(&input, 16, &mut mapped_into, |idx, &v| {
            idx as u32 + v * 3
        });
        assert_eq!(mapped, mapped_into);

        let mut chunks_data = input.clone();
        pool.for_each_chunk_deterministic(&mut chunks_data, 16, |base, chunk| {
            for (off, v) in chunk.iter_mut().enumerate() {
                *v = (base + off) as u32 + *v * 3;
            }
        });
        assert_eq!(mapped, chunks_data);

        let mut buckets: Vec<Vec<u32>> = (0..12).map(|i| vec![i, i + 1, i + 2]).collect();
        pool.parallel_for_slices(&mut buckets, |idx, bucket| {
            for v in bucket.iter_mut() {
                *v = *v * 2 + idx as u32;
            }
        });
        for (idx, bucket) in buckets.iter().enumerate() {
            assert_eq!(
                bucket,
                &vec![
                    idx as u32 * 3,
                    (idx as u32 + 1) * 2 + idx as u32,
                    (idx as u32 + 2) * 2 + idx as u32
                ]
            );
        }

        let persisted = pool
            .parallel_map_persistent(input.clone(), |idx, v| idx as u32 + v * 3)
            .expect("persistent map");
        assert_eq!(mapped, persisted);

        let sum = Arc::new(AtomicUsize::new(0));
        let sum_cl = Arc::clone(&sum);
        pool.parallel_for_ranges_persistent(100, 7, move |start, end| {
            let local: usize = (start..end).sum();
            sum_cl.fetch_add(local, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Acquire), (0..100).sum::<usize>());
    }

    #[test]
    fn task_graph_eliminates_quadratic_transitive_edge_bloat() {
        let mut graph = TaskGraph::new();
        for _ in 0..200 {
            graph.add_task_with_access("write_x", &[ComponentAccess::write(1)]);
        }
        // Linear chain of 200 writers must have exactly 199 edges (not 19,900 O(N^2) edges!).
        assert_eq!(graph.total_edge_count(), 199);
        let waves = graph.compile_waves().expect("acyclic");
        assert_eq!(waves.len(), 200);

        // Verify RAW / WAR / WAW waves with concurrent readers.
        let mut g2 = TaskGraph::new();
        let t0 = g2.add_task_with_access("w0", &[ComponentAccess::write(7)]);
        let t1 = g2.add_task_with_access("r1", &[ComponentAccess::read(7)]);
        let t2 = g2.add_task_with_access("r2", &[ComponentAccess::read(7)]);
        let t3 = g2.add_task_with_access("w3", &[ComponentAccess::write(7)]);
        let t4 = g2.add_task_with_access(
            "rw4",
            &[ComponentAccess::read(7), ComponentAccess::write(7)],
        );
        assert_eq!(g2.total_edge_count(), 5); // t1->t0, t2->t0, t3->{t1,t2}, t4->t3
        let w2 = g2.compile_waves().expect("acyclic");
        assert_eq!(w2, vec![vec![t0], vec![t1, t2], vec![t3], vec![t4]]);
    }
}
