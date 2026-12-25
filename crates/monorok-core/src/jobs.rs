//! Safe Rust parallel job executor, persistent parked worker pool (`PersistentJobPool`), and DAG
//! task-graph scheduler (`JOB-001`..`JOB-004`, `DET-004`).

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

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
    jobs: VecDeque<BoxedJob>,
    shutdown: bool,
}

struct PersistentPoolInner {
    state: Mutex<PersistentQueueState>,
    cv: Condvar,
}

/// Persistent OS worker-thread pool spawned once at engine startup (`0` OS thread-creation syscalls
/// per dispatch) with deterministic index-ordered batch completion (`JOB-001`, `DET-004`).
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
            state: Mutex::new(PersistentQueueState {
                jobs: VecDeque::with_capacity(count * 4),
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
                    let next_job = {
                        let Ok(mut guard) = shared.state.lock() else {
                            return;
                        };
                        while guard.jobs.is_empty() && !guard.shutdown {
                            let Ok(waited) = shared.cv.wait(guard) else {
                                return;
                            };
                            guard = waited;
                        }
                        if guard.shutdown && guard.jobs.is_empty() {
                            return;
                        }
                        guard.jobs.pop_front()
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

    /// Fire-and-forget background task submission on a pre-parked worker thread (`0` thread spawns).
    ///
    /// Executes inline on the caller thread if no worker threads exist, the pool lock is poisoned,
    /// or the queue has reached `MAX_BACKGROUND_QUEUE_DEPTH`.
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
                if !guard.shutdown && guard.jobs.len() < Self::MAX_BACKGROUND_QUEUE_DEPTH {
                    guard.jobs.push_back(Box::new(job));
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

    /// Executes `tasks` in parallel across pre-parked persistent worker threads (plus caller stealing)
    /// and returns outputs in exact canonical input order (`DET-004`, `0` OS thread spawns!).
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
        let total = tasks.len();
        if total == 0 {
            return Ok(Vec::new());
        }
        if total == 1 || self.workers.is_empty() {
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

        let func = Arc::new(f);
        let slots: Arc<Vec<Mutex<Option<T>>>> =
            Arc::new(tasks.into_iter().map(|t| Mutex::new(Some(t))).collect());
        let results: Arc<Vec<Mutex<Option<R>>>> =
            Arc::new((0..total).map(|_| Mutex::new(None)).collect());
        let cursor = Arc::new(AtomicUsize::new(0));
        let remaining = Arc::new((Mutex::new(total), Condvar::new()));

        let wake_n = self.workers.len().min(total.saturating_sub(1));
        if wake_n > 0 {
            if let Ok(mut guard) = self.inner.state.lock() {
                for _ in 0..wake_n {
                    let f_cl = Arc::clone(&func);
                    let s_cl = Arc::clone(&slots);
                    let r_cl = Arc::clone(&results);
                    let c_cl = Arc::clone(&cursor);
                    let rem_cl = Arc::clone(&remaining);
                    guard.jobs.push_back(Box::new(move || loop {
                        let idx = c_cl.fetch_add(1, Ordering::Relaxed);
                        if idx >= total {
                            break;
                        }
                        run_batch_item(idx, &s_cl, &r_cl, &rem_cl, f_cl.as_ref());
                    }));
                }
            }
            self.inner.cv.notify_all();
        }

        // Caller participates directly in lock-free index stealing so small batches finish with zero idle wait!
        loop {
            let idx = cursor.fetch_add(1, Ordering::Relaxed);
            if idx >= total {
                break;
            }
            run_batch_item(idx, &slots, &results, &remaining, func.as_ref());
        }

        let mut cnt = match remaining.0.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        while *cnt > 0 {
            cnt = match remaining.1.wait(cnt) {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
        }
        drop(cnt);

        let mut slots_out = Vec::with_capacity(total);
        let mut missing = false;
        for slot in results.iter() {
            let val = take_mutex_opt(slot);
            if val.is_none() {
                missing = true;
            }
            slots_out.push(val);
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

fn take_mutex_opt<T>(slot: &Mutex<Option<T>>) -> Option<T> {
    match slot.lock() {
        Ok(mut guard) => guard.take(),
        Err(poisoned) => poisoned.into_inner().take(),
    }
}

fn store_mutex_opt<T>(slot: &Mutex<Option<T>>, value: T) {
    match slot.lock() {
        Ok(mut guard) => *guard = Some(value),
        Err(poisoned) => *poisoned.into_inner() = Some(value),
    }
}

struct RemainingGuard<'a>(&'a (Mutex<usize>, Condvar));

impl Drop for RemainingGuard<'_> {
    fn drop(&mut self) {
        decrement_remaining(self.0);
    }
}

fn run_batch_item<T, R, F>(
    idx: usize,
    slots: &[Mutex<Option<T>>],
    results: &[Mutex<Option<R>>],
    remaining: &(Mutex<usize>, Condvar),
    f: &F,
) where
    F: Fn(usize, T) -> R,
{
    let _guard = RemainingGuard(remaining);
    if let Some(item) = take_mutex_opt(&slots[idx]) {
        if let Ok(val) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(idx, item))) {
            store_mutex_opt(&results[idx], val);
        }
    }
}

fn decrement_remaining(rem: &(Mutex<usize>, Condvar)) {
    let mut cnt = match rem.0.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    *cnt = cnt.saturating_sub(1);
    if *cnt == 0 {
        rem.1.notify_all();
    }
}

impl Drop for PersistentJobPool {
    fn drop(&mut self) {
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

/// Configurable parallel worker pool (`JOB-001`) using lock-free atomic work-stealing indices
/// and deterministic index-ordered output collection (`DET-004`).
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

    /// Maps `items` in parallel using lock-free `AtomicUsize` chunk stealing + disjoint `split_at_mut`
    /// output slices (`0` `Mutex<VecDeque>`, `0` per-chunk `Vec` allocs, `0` post-sort!).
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
        // Amortize scoped thread wakeup: run inline on L1 cache when total chunks <= 2!
        let num_chunks = items.len().div_ceil(step);
        if self.worker_count <= 1 || num_chunks <= 2 {
            return items
                .iter()
                .enumerate()
                .map(|(idx, item)| f(idx, item))
                .collect();
        }

        let mut out_slots: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
        let mut chunk_slices: Vec<WorkChunkSlice<'_, T, R>> = Vec::with_capacity(num_chunks);
        let mut rem_in = items;
        let mut rem_out = out_slots.as_mut_slice();
        let mut base = 0usize;
        while !rem_in.is_empty() {
            let take = step.min(rem_in.len());
            let (c_in, rest_in) = rem_in.split_at(take);
            let (c_out, rest_out) = rem_out.split_at_mut(take);
            chunk_slices.push((base, c_in, c_out));
            rem_in = rest_in;
            rem_out = rest_out;
            base += take;
        }

        let chunk_locks: Vec<Mutex<Option<WorkChunkSlice<'_, T, R>>>> = chunk_slices
            .into_iter()
            .map(|c| Mutex::new(Some(c)))
            .collect();
        let cursor = AtomicUsize::new(0);
        let worker_threads = self.worker_count.saturating_sub(1).min(num_chunks - 1);

        thread::scope(|scope| {
            for _ in 0..worker_threads {
                scope.spawn(|| loop {
                    let ci = cursor.fetch_add(1, Ordering::Relaxed);
                    if ci >= num_chunks {
                        break;
                    }
                    if let Ok(mut guard) = chunk_locks[ci].lock() {
                        if let Some((base_idx, in_s, out_s)) = guard.take() {
                            for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate()
                            {
                                *dst = Some(f(base_idx + off, item));
                            }
                        }
                    }
                });
            }
            // Main thread steals chunks directly instead of parking idle!
            loop {
                let ci = cursor.fetch_add(1, Ordering::Relaxed);
                if ci >= num_chunks {
                    break;
                }
                if let Ok(mut guard) = chunk_locks[ci].lock() {
                    if let Some((base_idx, in_s, out_s)) = guard.take() {
                        for (off, (item, dst)) in in_s.iter().zip(out_s.iter_mut()).enumerate() {
                            *dst = Some(f(base_idx + off, item));
                        }
                    }
                }
            }
        });

        out_slots.into_iter().flatten().collect()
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
    accesses: Vec<ComponentAccess>,
}

/// Directed acyclic per-frame task graph (`JOB-002`) computing parallel execution waves.
#[derive(Debug, Default)]
pub struct TaskGraph {
    nodes: Vec<TaskNode>,
}

impl TaskGraph {
    #[must_use]
    pub const fn new() -> Self {
        Self { nodes: Vec::new() }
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
    /// Automatically synthesizes hazard dependencies (`RAW`, `WAR`, `WAW`) against earlier tasks
    /// touching overlapping components so conflicting writes never land in the same parallel wave.
    pub fn add_task_with_access(
        &mut self,
        name: &'static str,
        accesses: &[ComponentAccess],
    ) -> TaskId {
        let id = TaskId(self.nodes.len());
        let mut auto_deps = Vec::new();
        for (prev_idx, prev_node) in self.nodes.iter().enumerate() {
            let has_hazard = accesses.iter().any(|&a| {
                prev_node
                    .accesses
                    .iter()
                    .any(|&prev_a| a.conflicts_with(prev_a))
            });
            if has_hazard {
                auto_deps.push(TaskId(prev_idx));
            }
        }
        self.nodes.push(TaskNode {
            name,
            dependencies: auto_deps,
            accesses: accesses.to_vec(),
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn persistent_job_pool_executes_batches_in_exact_canonical_order() {
        let pool = PersistentJobPool::new(4);
        let inputs: Vec<u64> = (0..64).collect();
        let out = pool
            .execute_batch_deterministic(inputs, |idx, val| {
                assert_eq!(idx as u64, val);
                val * val + 3
            })
            .expect("deterministic batch");
        assert_eq!(out.len(), 64);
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
}
