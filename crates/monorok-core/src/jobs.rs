//! Safe Rust parallel job executor and DAG task-graph scheduler (`JOB-001`..`JOB-004`, `DET-004`).

use std::collections::VecDeque;
use std::error::Error;
use std::fmt;
use std::sync::Mutex;
use std::thread;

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

/// Configurable parallel worker pool (`JOB-001`) using work-stealing atomic queue indices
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

    /// Maps `items` in parallel across up to `worker_count` scoped OS threads, dynamically pulling
    /// work chunks and assembling results in strict input index order (`DET-004`).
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
        if self.worker_count <= 1 || items.len() <= step {
            return items
                .iter()
                .enumerate()
                .map(|(idx, item)| f(idx, item))
                .collect();
        }

        let chunks: Vec<(usize, &[T])> = items
            .chunks(step)
            .enumerate()
            .map(|(chunk_idx, slice)| (chunk_idx * step, slice))
            .collect();
        let queue: Mutex<VecDeque<(usize, &[T])>> = Mutex::new(chunks.into_iter().collect());
        let completed_chunks: Mutex<Vec<(usize, Vec<R>)>> =
            Mutex::new(Vec::with_capacity(items.len().div_ceil(step)));

        let threads_to_spawn = self.worker_count.min(items.len().div_ceil(step));
        thread::scope(|scope| {
            for _ in 0..threads_to_spawn {
                scope.spawn(|| loop {
                    let next_work = {
                        let Ok(mut guard) = queue.lock() else {
                            break;
                        };
                        guard.pop_front()
                    };
                    let Some((base_idx, slice)) = next_work else {
                        break;
                    };
                    let mut batch_out = Vec::with_capacity(slice.len());
                    for (offset, item) in slice.iter().enumerate() {
                        batch_out.push(f(base_idx + offset, item));
                    }
                    if let Ok(mut out_guard) = completed_chunks.lock() {
                        out_guard.push((base_idx, batch_out));
                    }
                });
            }
        });

        let mut collected = completed_chunks.into_inner().unwrap_or_default();
        // Sort chunks by canonical base_idx regardless of thread completion order (`DET-004`).
        collected.sort_by_key(|&(base_idx, _)| base_idx);

        let mut flat = Vec::with_capacity(items.len());
        for (_, mut batch) in collected {
            flat.append(&mut batch);
        }
        flat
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
