use alloc::{boxed::Box, collections::btree_map::BTreeMap, sync::Arc, vec::Vec};
use core::{
    any::Any,
    sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering},
};

use ax_memory_addr::{MemoryAddr, VirtAddr, VirtAddrRange};
use ax_runtime::hal::{
    cpu::asm::user_copy,
    paging::{MappingFlags, PageSize},
};
use ax_sync::spin::SpinNoIrq;
use ax_task::{AxCpuMask, TaskInner, WaitQueue, current};
use axfs_ng_vfs::{DeviceId, NodeFlags, VfsError, VfsResult};
use k3_aiScheduler::{K3SchedulerOps, scheduler::run_graph};
use k3_aiUabi::{
    AI_ABI_VERSION, AiExecPath, AiGraphSubmitEntry, GraphSubmitKind, K3_AI_COMPLETE_BATCH_MAX,
    K3_AI_IOC_COMPLETE_NODE, K3_AI_IOC_COMPLETE_NODE_BATCH, K3_AI_IOC_NODE_STEP,
    K3_AI_IOC_START_EXECUTORS, K3_AI_IOC_STOP_EXECUTORS, K3_AI_IOC_TAKE_READY,
    K3_AI_IOC_WAKE_EXECUTORS, K3_AI_MAX_TAKE, K3_AI_TAKE_READY_WAIT_FOREVER,
    K3AiCompleteNodeBatchParam, K3AiCompleteNodeParam, K3AiNodeRef, K3AiNodeStepParam,
    K3AiTakeReadyParam,
};
use ov_channels::{ChannelId, SharedMemory};

use crate::{
    mm::{Backend, SharedPages, UserPtr, access_user_memory},
    pseudofs::DeviceOps,
    task::AsThread,
};

pub const K3_AI_IOC_BUILD_CHANNEL: u32 = 0x4B33_0001;
pub const K3_AI_IOC_SUBMIT_GRAPH: u32 = 0x4B33_0002;
pub const K3_AIRUNNER_DEVICE_ID: DeviceId = DeviceId::new(240, 10);
pub const K3_AIRUNNER_CHANNEL_COUNT: usize = 2;
// TODO(k3-hmp):
// K3 的 X100/A100 属于两类向量宽度不兼容的核心，后面需要在 Starry 补一层
// AI 线程分类和 cpumask 约束，而不是只做通用的 sched_setaffinity。
// 入口可以做成:
// 1. Linux 兼容的 /proc/set_ai_thread
// 2. 或者专用的 /dev/ai... / /dev/k3_airunner ioctl 控制面
// 但真正的约束点仍然要落在这里和任务调度路径里，避免线程在 X100/A100 之间错误迁移。
// TODO(k3-hmp-control):
// Linux K3 目前通过 /proc/set_ai_thread 把线程标记为 AI 类型，并把它限制到 A100 CPU 集合。
// Starry 后面也需要一个对应控制面，形式可以是:
// 1. 在这个设备上继续扩 ioctl
// 2. 或者单独拆一个 /dev/ai... 设备
// 这层控制不只是“设置亲和性”，还要把 X100/A100 的核心类型语义带进调度器，
// 防止已经使用某类向量/IME 状态的线程跨到另一类核心上运行。

// 必须和用户态 `k3_aiUabi::kd_uring::K3AiChannelBuildParam` 保持一致。
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct K3AiChannelBuildParam {
    pub user_va: u64,
    pub size_bytes: u64,
    pub channel_count: u32,
    pub flags: u32,
    pub owner_pid: u32,
    pub reserved0: u32,
    pub reserved1: u64,
}

// One owner per alias. A partial map owns just its successfully mapped prefix.
struct Alias {
    base: VirtAddr,
    len: usize,
    pages: Arc<SharedPages>,
}

struct Mapping {
    va: usize,
    alias: Option<Alias>,
}

// Last references can disappear in a scheduler critical section. Only move
// ownership here; unmapping, cross-CPU invalidation and page release may wait.
static RETIRED: SpinNoIrq<Vec<Alias>> = SpinNoIrq::new(Vec::new());
// Keep a failed unmap inspectable. Never retry a partially unmapped range
// blindly: some of its addresses may already have been reused.
static QUARANTINED: SpinNoIrq<Vec<Alias>> = SpinNoIrq::new(Vec::new());
static LIVE_ALIASES: AtomicUsize = AtomicUsize::new(0);

impl Drop for Mapping {
    fn drop(&mut self) {
        if let Some(alias) = self.alias.take() {
            RETIRED.lock().push(alias);
        }
    }
}

fn reclaim_aliases(outstanding: &mut Option<(Arc<AtomicUsize>, Vec<Alias>)>) {
    // A delayed IPI must not block timeout processing on the reaper thread.
    if let Some((pending, batch)) = outstanding {
        if pending.load(Ordering::Acquire) != 0 {
            return;
        }
        let count = batch.len();
        *outstanding = None;
        LIVE_ALIASES.fetch_sub(count, Ordering::Relaxed);
    }
    let mut batch = core::mem::take(&mut *RETIRED.lock());
    if batch.is_empty() {
        return;
    }
    for alias in batch.extract_if(.., |alias| {
        let result = ax_mm::kernel_aspace().lock().unmap(alias.base, alias.len);
        result.is_err()
    }) {
        warn!(
            "k3: unmap failed at {:#x}; retaining backing store ({} pages)",
            alias.base.as_usize(),
            alias.pages.len()
        );
        QUARANTINED.lock().push(alias);
    }
    if batch.is_empty() {
        return;
    }
    // Each callback owns its completion reference, even if delayed. Batch one
    // full invalidation per CPU, with no registry or address-space lock held.
    let pending = Arc::new(AtomicUsize::new(0));
    {
        let _guard = ax_kernel_guard::NoPreempt::new();
        core::sync::atomic::fence(Ordering::SeqCst);
        for cpu in 0..ax_hal::cpu_num() {
            if !ax_ipi::wait_until_cpu_ready(cpu) {
                continue;
            }
            pending.fetch_add(1, Ordering::Relaxed);
            let done = pending.clone();
            ax_ipi::run_on_cpu(cpu, move || {
                ax_hal::asm::flush_tlb(None);
                done.fetch_sub(1, Ordering::Release);
            });
        }
        ax_hal::asm::flush_tlb(None);
    }
    *outstanding = Some((pending, batch));
}

struct Channel {
    mapping: Mapping,
    completion_gate: k3_aiScheduler::scheduler::CompletionGate,
    size_bytes: usize,
    channel_count: u32,
}

static CHANNEL_MEMORY_TABLE: SpinNoIrq<BTreeMap<u32, Arc<Channel>>> =
    SpinNoIrq::new(BTreeMap::new());

// Last thread or successful exec, not individual fd close or executor exit.
pub(crate) fn retire_k3_process(pid: u32) {
    let channel = CHANNEL_MEMORY_TABLE.lock().remove(&pid);
    let state = EXEC_STATES.lock().remove(&pid);
    if channel.is_some() {
        k3_aiScheduler::scheduler::retire_process(pid);
    }
    drop((channel, state));
}

/// 调度 worker 空闲时阻塞等待新任务的队列。
///
/// 调度器在入队新节点后会 `notify_workers()` 唤醒；另外实现里带 1ms 超时兜底，
/// 即使极端时序下通知丢失，worker 也会在 1ms 内醒来重新检查队列。
static SCHEDULER_WAIT: WaitQueue = WaitQueue::new();

/// 等待 DirectInline 节点的用户执行线程（`TAKE_READY` 阻塞处）的等待队列。
static DIRECT_WAIT: WaitQueue = WaitQueue::new();

// Sample before probing either queue. Producers publish after enqueue and
// before notify. WaitQueue predicates run with IRQs off: never lock a queue
// there, as its owner may have been preempted on this very CPU.
static DISPATCH_GEN: AtomicUsize = AtomicUsize::new(0);

/// 回收线程（超时 / 进程退出）是否已经启动。
static REAPER_STARTED: AtomicBool = AtomicBool::new(false);

/// 每个进程的 DirectInline 执行线程状态。
struct PidExecState {
    #[cfg(feature = "hera-bench")]
    policy: AtomicU32,
    /// `STOP_EXECUTORS` 置位后，取节点调用立即返回；`START_EXECUTORS` 清除。
    stopped: AtomicBool,
    /// 当前阻塞等待该进程节点的线程数（公平分享 / 自适应批量用）。
    waiters: AtomicUsize,
    /// 一次性唤醒代次：`WAKE_EXECUTORS` 递增它，让等待中的线程返回。
    wake_gen: AtomicU32,
}

const DEFAULT_POLICY: u32 = 13;

// This is a performance hint, never a permission to execute vector instructions
// on behalf of the user. Unknown platforms and disabled VS keep P1 for
// S11/S12 or use generic graph FCFS for S13.
fn automatic_policy(selector: u32) -> u32 {
    if !matches!(selector, 11..=13) {
        return selector;
    }
    let fallback = if selector == 13 { 15 } else { 3 };
    #[cfg(all(target_arch = "riscv64", feature = "vector"))]
    {
        static K3: spin::LazyLock<bool> = spin::LazyLock::new(|| {
            ax_hal::platform_name().eq_ignore_ascii_case("SpacemiT K3 Com260 IFX")
        });
        if *K3 {
            let status: usize;
            // SAFETY: read-only supervisor status. Only read the unprivileged
            // VLENB CSR when the vector context is enabled on this K3 hart.
            unsafe { core::arch::asm!("csrr {}, sstatus", out(reg) status, options(nostack)) };
            if status & (3 << 9) != 0 {
                let bytes: usize;
                unsafe { core::arch::asm!("csrr {}, 0xc22", out(reg) bytes, options(nostack)) };
                // Public S13 selects graph FCFS, not the internal A100
                // frontier ID 13 used by S12.
                return match (selector, bytes) {
                    (11, 32) => 10,
                    (12, 32) => 12,
                    (12, 128) => 13,
                    (13, 32) => 14,
                    (13, 128) => 16,
                    _ => fallback,
                };
            }
        }
    }
    fallback
}

impl PidExecState {
    fn take(&self, pid: u32, max: usize, counted: bool) -> Vec<(u32, u32)> {
        let consumers = self.waiters.load(Ordering::Acquire) + usize::from(!counted);
        #[cfg(feature = "hera-bench")]
        let policy = self.policy.load(Ordering::Acquire);
        #[cfg(not(feature = "hera-bench"))]
        let policy = DEFAULT_POLICY;
        let policy = automatic_policy(policy);
        k3_aiScheduler::scheduler::take_direct_policy(pid, max, consumers, policy)
    }

    fn wait_for_dispatch(&self, generation: usize, epoch: u32, duration: core::time::Duration) {
        DIRECT_WAIT.wait_timeout_until(duration, || {
            DISPATCH_GEN.load(Ordering::Acquire) != generation
                || self.stopped.load(Ordering::Acquire)
                || self.wake_gen.load(Ordering::Acquire) != epoch
        });
    }

    fn new() -> Self {
        Self {
            #[cfg(feature = "hera-bench")]
            policy: AtomicU32::new(DEFAULT_POLICY),
            stopped: AtomicBool::new(false),
            waiters: AtomicUsize::new(0),
            wake_gen: AtomicU32::new(0),
        }
    }
}

/// 按 pid 查/建执行线程状态。
static EXEC_STATES: SpinNoIrq<BTreeMap<u32, Arc<PidExecState>>> = SpinNoIrq::new(BTreeMap::new());

/// 取（必要时创建）某个进程的执行线程状态。
fn exec_state(pid: u32) -> Arc<PidExecState> {
    EXEC_STATES
        .lock()
        .entry(pid)
        .or_insert_with(|| Arc::new(PidExecState::new()))
        .clone()
}

// The first submit runs in an ioctl. On RISC-V the default task context
// captures that caller's satp, but these threads outlive the caller. Install
// the kernel root before making the task runnable, not inside its entry.
fn spawn_service(name: &str, entry: impl FnOnce() + Send + 'static) {
    let mut task = TaskInner::new(entry, name.into(), ax_task::default_task_stack_size());
    let root = ax_mm::kernel_aspace().lock().page_table_root();
    task.ctx_mut().set_page_table_root(root);
    ax_task::spawn_task(task);
}

/// 启动 DirectInline 图的周期回收线程（只启动一次）。
///
/// 每 50ms 检查一次：图所属进程是否还在、DirectInline 节点是否超时未回报。
fn ensure_reaper_started() {
    if REAPER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    spawn_service("k3-reaper", || {
        let mut outstanding = None;
        loop {
            ax_task::sleep(core::time::Duration::from_millis(50));
            let now = ax_runtime::hal::time::monotonic_time_nanos() as u64;
            let alive = |pid| crate::task::try_process_exists(pid).unwrap_or(true);
            k3_aiScheduler::scheduler::reap(now, &alive);
            reclaim_aliases(&mut outstanding);
            // Don't nest process-table access under the IRQ-off registry lock.
            let snapshot: Vec<_> = EXEC_STATES
                .lock()
                .iter()
                .map(|(&pid, state)| (pid, state.clone()))
                .collect();
            for (pid, old) in snapshot {
                if !alive(pid) {
                    let mut states = EXEC_STATES.lock();
                    if states
                        .get(&pid)
                        .is_some_and(|state| Arc::ptr_eq(state, &old))
                    {
                        states.remove(&pid);
                    }
                }
            }
        }
    });
}

pub struct K3AiRunner;

/// 把 kernel alias 映射同步到当前线程的进程地址空间，保证后续调度器能直接访问。
fn sync_kernel_alias_to_current_aspace(pid: u32, kernel_va: usize, kernel_map_size: usize) -> bool {
    if kernel_va == 0 || kernel_map_size == 0 {
        info!(
            "k3_airunner: sync kernel alias rejected pid={}, kernel_va={:#x}, map_size={:#x}",
            pid, kernel_va, kernel_map_size
        );
        return false;
    }

    let start = VirtAddr::from_usize(kernel_va);
    info!(
        "k3_airunner: sync kernel alias begin pid={}, kernel_va={:#x}, map_size={:#x}",
        pid, kernel_va, kernel_map_size
    );
    {
        let curr = current();
        let aspace_arc = curr.as_thread().proc_data.aspace();
        let mut aspace = aspace_arc.lock();
        let kspace = ax_mm::kernel_aspace();
        let kspace = kspace.lock();
        aspace
            .page_table_mut()
            .cursor()
            .copy_from(kspace.page_table(), start, kernel_map_size);
    }
    crate::mm::flush_tlb_range_sync(start, kernel_map_size);
    info!(
        "k3_airunner: sync kernel alias done pid={}, kernel_va={:#x}, map_size={:#x}",
        pid, kernel_va, kernel_map_size
    );
    true
}

impl DeviceOps for K3AiRunner {
    fn read_at(&self, _buf: &mut [u8], _offset: u64) -> VfsResult<usize> {
        Err(VfsError::InvalidInput)
    }

    fn write_at(&self, _buf: &[u8], _offset: u64) -> VfsResult<usize> {
        Err(VfsError::InvalidInput)
    }

    fn ioctl(&self, cmd: u32, arg: usize) -> VfsResult<usize> {
        match cmd {
            // Private experiment switch. The runner drains the previous case
            // before changing policy; no global state or production ABI change.
            #[cfg(feature = "hera-bench")]
            0x4B33_00B0 => {
                let pid = current().as_thread().proc_data.proc.pid();
                if arg > 13 || !CHANNEL_MEMORY_TABLE.lock().contains_key(&pid) {
                    return Err(VfsError::InvalidInput);
                }
                exec_state(pid).policy.store(arg as u32, Ordering::Release);
                Ok(0)
            }
            K3_AI_IOC_BUILD_CHANNEL => {
                info!("k3_airunner: BUILD_CHANNEL ioctl reached, arg={arg:#x}");

                // 先从用户态读 build 参数。
                let build_param = UserPtr::<K3AiChannelBuildParam>::from(arg).get_as_mut()?;

                if build_param.user_va == 0 || build_param.size_bytes == 0 {
                    return Err(VfsError::InvalidInput);
                }

                // UAPI 使用固定宽度字段，这里先收窄成内核 usize。
                let user_va =
                    usize::try_from(build_param.user_va).map_err(|_| VfsError::InvalidInput)?;
                let size_bytes =
                    usize::try_from(build_param.size_bytes).map_err(|_| VfsError::InvalidInput)?;
                if size_bytes == 0 {
                    return Err(VfsError::InvalidInput);
                }

                let pid = current().as_thread().proc_data.proc.pid();
                type Shm = SharedMemory<K3_AIRUNNER_CHANNEL_COUNT>;
                if build_param.channel_count != K3_AIRUNNER_CHANNEL_COUNT as u32
                    || size_bytes < core::mem::size_of::<Shm>()
                    || !user_va.is_multiple_of(core::mem::align_of::<Shm>())
                {
                    return Err(VfsError::InvalidInput);
                }
                if CHANNEL_MEMORY_TABLE.lock().contains_key(&pid) {
                    return Err(VfsError::AlreadyExists);
                }
                ensure_reaper_started();
                let channel = Arc::new(Channel {
                    mapping: map_shared(user_va, size_bytes)?,
                    completion_gate: Default::default(),
                    size_bytes,
                    channel_count: build_param.channel_count,
                });
                // Concurrent builders may have raced while mapping pages.
                let mut table = CHANNEL_MEMORY_TABLE.lock();
                let alloc::collections::btree_map::Entry::Vacant(slot) = table.entry(pid) else {
                    return Err(VfsError::AlreadyExists);
                };
                slot.insert(channel);
                drop(table);
                // 回填 owner pid，用户态后面可以拿它做日志或调试匹配。
                build_param.owner_pid = pid;

                Ok(0)
            }
            K3_AI_IOC_TAKE_READY => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                let param = UserPtr::<K3AiTakeReadyParam>::from(arg).get_as_mut()?;
                let wait_forever = param.timeout_us == K3_AI_TAKE_READY_WAIT_FOREVER;
                let timeout_us = param.timeout_us as u64;
                let deadline = ax_runtime::hal::time::monotonic_time_nanos() as u64
                    + timeout_us.saturating_mul(1_000);
                let state = exec_state(pid);
                let epoch = state.wake_gen.load(Ordering::Acquire);
                let mut counted = false;

                let result: VfsResult<usize> = loop {
                    let generation = DISPATCH_GEN.load(Ordering::Acquire);
                    if let Some((user_token, node_id)) = state.take(pid, 1, counted).pop() {
                        param.user_token = user_token;
                        param.node_id = node_id;
                        break Ok(0);
                    }

                    if state.stopped.load(Ordering::Acquire)
                        || state.wake_gen.load(Ordering::Acquire) != epoch
                    {
                        break Err(VfsError::WouldBlock);
                    }

                    if !wait_forever {
                        let now = ax_runtime::hal::time::monotonic_time_nanos() as u64;
                        if now >= deadline {
                            break Err(VfsError::WouldBlock);
                        }
                    }

                    if !counted {
                        state.waiters.fetch_add(1, Ordering::AcqRel);
                        counted = true;
                    }

                    if wait_forever {
                        // 有界等待兜底：正常由 notify 立即唤醒；内核唤醒偶尔丢失/延迟时
                        // 最多 5ms 重新检查一次，避免永久睡死。
                        state.wait_for_dispatch(
                            generation,
                            epoch,
                            core::time::Duration::from_millis(5),
                        );
                    } else {
                        let now = ax_runtime::hal::time::monotonic_time_nanos() as u64;
                        if now >= deadline {
                            break Err(VfsError::WouldBlock);
                        }
                        let remain = core::time::Duration::from_nanos(deadline - now);
                        state.wait_for_dispatch(generation, epoch, remain);
                    }
                };

                if counted {
                    state.waiters.fetch_sub(1, Ordering::AcqRel);
                }
                result
            }

            K3_AI_IOC_NODE_STEP => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                let param = UserPtr::<K3AiNodeStepParam>::from(arg).get_as_mut()?;

                // 先处理上一批完成：即使进程正在停止，也要把已完成的结果回报掉。
                let complete_count = (param.complete_count as usize).min(K3_AI_COMPLETE_BATCH_MAX);
                for i in 0..complete_count {
                    let item = param.completes[i];
                    let _ = k3_aiScheduler::scheduler::complete_direct_node(
                        pid,
                        item.user_token,
                        item.node_id,
                        item.status == 0,
                    );
                }

                let max_take = (param.max_take as usize).min(K3_AI_MAX_TAKE);
                let wait_forever = param.timeout_us == K3_AI_TAKE_READY_WAIT_FOREVER;
                let timeout_us = param.timeout_us as u64;
                let deadline = ax_runtime::hal::time::monotonic_time_nanos() as u64
                    + timeout_us.saturating_mul(1_000);
                let state = exec_state(pid);
                let epoch = state.wake_gen.load(Ordering::Acquire);
                let mut counted = false;
                let mut taken: Vec<(u32, u32)> = Vec::new();

                if max_take > 0 {
                    loop {
                        let generation = DISPATCH_GEN.load(Ordering::Acquire);
                        if !state.stopped.load(Ordering::Acquire) {
                            taken = state.take(pid, max_take, counted);
                            if !taken.is_empty() {
                                break;
                            }
                        }

                        if state.stopped.load(Ordering::Acquire)
                            || state.wake_gen.load(Ordering::Acquire) != epoch
                            || param.timeout_us == 0
                        {
                            break;
                        }

                        if !wait_forever {
                            let now = ax_runtime::hal::time::monotonic_time_nanos() as u64;
                            if now >= deadline {
                                break;
                            }
                        }

                        if !counted {
                            state.waiters.fetch_add(1, Ordering::AcqRel);
                            counted = true;
                        }

                        if wait_forever {
                            // 有界等待兜底（见 TAKE_READY 处说明）。
                            state.wait_for_dispatch(
                                generation,
                                epoch,
                                core::time::Duration::from_millis(5),
                            );
                        } else {
                            let now = ax_runtime::hal::time::monotonic_time_nanos() as u64;
                            if now >= deadline {
                                break;
                            }
                            let remain = core::time::Duration::from_nanos(deadline - now);
                            state.wait_for_dispatch(generation, epoch, remain);
                        }
                    }
                }

                if counted {
                    state.waiters.fetch_sub(1, Ordering::AcqRel);
                }
                param.taken_count = taken.len() as u32;
                for (i, (user_token, node_id)) in taken.iter().enumerate() {
                    param.taken[i] = K3AiNodeRef {
                        user_token: *user_token,
                        node_id: *node_id,
                    };
                }
                param.ready_hint = k3_aiScheduler::scheduler::direct_ready_count(pid) as u32;
                param.waiters_hint = state.waiters.load(Ordering::Acquire) as u32;
                Ok(0)
            }

            K3_AI_IOC_COMPLETE_NODE => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                let param = UserPtr::<K3AiCompleteNodeParam>::from(arg).get_as_mut()?;
                k3_aiScheduler::scheduler::complete_direct_node(
                    pid,
                    param.user_token,
                    param.node_id,
                    param.status == 0,
                )
                .map_err(|_| VfsError::InvalidInput)?;
                Ok(0)
            }

            K3_AI_IOC_COMPLETE_NODE_BATCH => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                let param = UserPtr::<K3AiCompleteNodeBatchParam>::from(arg).get_as_mut()?;
                let count = (param.count as usize).min(K3_AI_COMPLETE_BATCH_MAX);
                for i in 0..count {
                    let item = param.items[i];
                    let _ = k3_aiScheduler::scheduler::complete_direct_node(
                        pid,
                        item.user_token,
                        item.node_id,
                        item.status == 0,
                    );
                }
                Ok(0)
            }

            K3_AI_IOC_WAKE_EXECUTORS => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                exec_state(pid).wake_gen.fetch_add(1, Ordering::AcqRel);
                DIRECT_WAIT.notify_snapshot(true);
                Ok(0)
            }

            K3_AI_IOC_STOP_EXECUTORS => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                exec_state(pid).stopped.store(true, Ordering::Release);
                DIRECT_WAIT.notify_snapshot(true);
                Ok(0)
            }

            K3_AI_IOC_START_EXECUTORS => {
                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                exec_state(pid).stopped.store(false, Ordering::Release);
                Ok(0)
            }

            K3_AI_IOC_SUBMIT_GRAPH => {
                info!("k3_airunner: SUBMIT_GRAPH ioctl reached, arg={arg:#x}");
                ensure_reaper_started();

                let curr = current();
                let pid = curr.as_thread().proc_data.proc.pid();
                let channel = CHANNEL_MEMORY_TABLE
                    .lock()
                    .get(&pid)
                    .cloned()
                    .ok_or(VfsError::InvalidInput)?;
                let kernel_va = channel.mapping.va;
                let size_bytes = channel.size_bytes;
                let channel_count = channel.channel_count;

                // 防御性检查，后面支持更多 channel 时这里再扩展。
                if channel_count != K3_AIRUNNER_CHANNEL_COUNT as u32
                    || size_bytes < core::mem::size_of::<SharedMemory<K3_AIRUNNER_CHANNEL_COUNT>>()
                {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH rejected channel layout pid={}, channels={}, \
                         size={:#x}",
                        pid, channel_count, size_bytes
                    );
                    return Err(VfsError::InvalidInput);
                }

                // 当前 submit 只验证 ovchannel 通路：用户态 channel 0 发 notification，
                // BUILD_CHANNEL 已经为这批 SharedPages 建立连续 kernel VA alias。
                let shm = unsafe { SharedMemory::<K3_AIRUNNER_CHANNEL_COUNT>::at(kernel_va) };

                // magic/version 不对说明共享区没有初始化或已经被破坏。
                for channel_index in 0..K3_AIRUNNER_CHANNEL_COUNT {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH channel {} is_valid begin pid={}",
                        channel_index, pid
                    );
                    let channel =
                        unsafe { shm.channel_unchecked(ChannelId::new(channel_index as u8)) };
                    info!(
                        "k3_airunner: SUBMIT_GRAPH channel {} ref acquired pid={}, ptr={:#x}",
                        channel_index, pid, channel as *const _ as usize
                    );
                    let channel_valid = channel.is_valid();
                    info!(
                        "k3_airunner: SUBMIT_GRAPH channel {} is_valid done pid={}, valid={}",
                        channel_index, pid, channel_valid
                    );
                    if !channel_valid {
                        info!(
                            "k3_airunner: SUBMIT_GRAPH rejected invalid shared memory pid={}, \
                             kernel_va={:#x}, channel={}",
                            pid, kernel_va, channel_index
                        );
                        return Err(VfsError::InvalidInput);
                    }
                }
                info!("k3_airunner: SUBMIT_GRAPH shared memory valid pid={pid}");

                // 最小闭环先固定读 channel 0。
                info!("k3_airunner: SUBMIT_GRAPH receiver channel 0 init begin pid={pid}");
                let receiver = shm.receiver(ChannelId::new(0)).map_err(|err| {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH receiver channel 0 init failed pid={}, err={:?}",
                        pid, err
                    );
                    VfsError::InvalidInput
                })?;
                info!("k3_airunner: SUBMIT_GRAPH receiver channel 0 init done pid={pid}");

                // complete环
                info!("k3_airunner: SUBMIT_GRAPH sender channel 1 init begin pid={pid}");
                let complete_sender = shm.sender(ChannelId::new(1)).map_err(|err| {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH sender channel 1 init failed pid={}, err={:?}",
                        pid, err
                    );
                    VfsError::InvalidInput
                })?;
                info!("k3_airunner: SUBMIT_GRAPH sender channel 1 init done pid={pid}");
                info!("k3_airunner: SUBMIT_GRAPH receiver channel 1 init begin pid={pid}");
                let _complete_reciver = shm.receiver(ChannelId::new(1)).map_err(|err| {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH receiver channel 1 init failed pid={}, err={:?}",
                        pid, err
                    );
                    VfsError::InvalidInput
                })?;
                info!("k3_airunner: SUBMIT_GRAPH receiver channel 1 init done pid={pid}");

                // try_recv 非阻塞；空队列先返回 WouldBlock，后面再接 poll/async。
                let message = receiver.try_recv().ok_or_else(|| {
                    info!("k3_airunner: SUBMIT_GRAPH channel empty pid={}", pid);
                    VfsError::WouldBlock
                })?;

                // 用户发送 AiGraphSubmitEntry 的序列化数据。
                if let Some(payload) = message.as_data() {
                    let entry_size = core::mem::size_of::<AiGraphSubmitEntry>();
                    if payload.len() < entry_size {
                        return Err(VfsError::InvalidInput);
                    }

                    // 用户态按 repr(C) 直接发送 entry 字节，这里按相同 ABI 读回来。
                    let graph_entry = unsafe {
                        core::ptr::read_unaligned(payload.as_ptr().cast::<AiGraphSubmitEntry>())
                    };

                    // 验证内核 abi_version 与用户 abi_version 是否匹配。
                    if graph_entry.abi_version != AI_ABI_VERSION {
                        info!(
                            "k3_airunner: SUBMIT_GRAPH rejected abi mismatch pid={}, user={}, \
                             kernel={}",
                            pid, graph_entry.abi_version, AI_ABI_VERSION
                        );
                        return Err(VfsError::InvalidInput);
                    }

                    // 当前只接收真正的 graph submit，cancel/query 后面单独走分支。
                    if graph_entry.submit_kind != GraphSubmitKind::GRAPH_SUBMIT {
                        info!(
                            "k3_airunner: SUBMIT_GRAPH rejected submit kind pid={}, kind={}",
                            pid, graph_entry.submit_kind.0
                        );
                        return Err(VfsError::OperationNotSupported);
                    }

                    // scheduler 需要 graph blob 的用户 VA 和大小。
                    if graph_entry.graph_user_va == 0 || graph_entry.graph_size == 0 {
                        info!(
                            "k3_airunner: SUBMIT_GRAPH rejected empty graph blob pid={}, \
                             graph_va={:#x}, size={:#x}",
                            pid, graph_entry.graph_user_va, graph_entry.graph_size
                        );
                        return Err(VfsError::InvalidInput);
                    }

                    use alloc::{vec, vec::Vec};
                    // 从graph_user_va 和 graph_size反序列化出parsed graph
                    // 必须从user空间copy过来,防止后续被篡改
                    info!(
                        "k3_airunner: SUBMIT_GRAPH graph_size usize conversion begin pid={}, \
                         graph_size={:#x}",
                        pid, graph_entry.graph_size
                    );
                    let graph_size = usize::try_from(graph_entry.graph_size)
                        .expect("can't read usize from graph");
                    info!(
                        "k3_airunner: SUBMIT_GRAPH graph_size usize conversion done pid={}, \
                         graph_size={:#x}",
                        pid, graph_size
                    );
                    info!(
                        "k3_airunner: SUBMIT_GRAPH graph blob alloc begin pid={}, len={:#x}",
                        pid, graph_size
                    );
                    let mut blob_slice: Vec<u8> = vec![0_u8; graph_size];
                    info!(
                        "k3_airunner: SUBMIT_GRAPH graph blob alloc done pid={}, len={:#x}",
                        pid,
                        blob_slice.len()
                    );
                    info!(
                        "k3_airunner: SUBMIT_GRAPH copy graph blob begin pid={}, user_va={:#x}, \
                         len={:#x}",
                        pid,
                        graph_entry.graph_user_va,
                        blob_slice.len()
                    );
                    let copy_result = unsafe {
                        K3AiRunner.copy_from_user(graph_entry.graph_user_va, &mut blob_slice)
                    };
                    info!(
                        "k3_airunner: SUBMIT_GRAPH copy graph blob done pid={}, ok={}",
                        pid,
                        copy_result.is_ok()
                    );
                    copy_result.map_err(|_| VfsError::BadAddress)?;
                    let parsed_graph = k3_aiUabi::AiGraphParser::parse(&blob_slice)
                        .map_err(|_| VfsError::InvalidInput)?;
                    let mut task_link =
                        k3_aiScheduler::kd_kring::resolve_parsed_graph(pid, &parsed_graph)
                            .map_err(|_| VfsError::InvalidInput)?;
                    // On any error the partially built vector retires all prior aliases.
                    let mut mappings = Vec::new();
                    for node in &mut task_link.ordered_nodes {
                        if node.desc.exec_path == AiExecPath::DIRECT_INLINE {
                            continue;
                        }
                        let count =
                            node.desc.input_count as usize + node.desc.output_count as usize;
                        let tensors = node
                            .desc
                            .tensors
                            .get_mut(..count)
                            .ok_or(VfsError::InvalidInput)?;
                        for tensor in tensors {
                            if tensor.kernel_va != 0 {
                                return Err(VfsError::InvalidInput);
                            }
                            let va = usize::try_from(tensor.user_va)
                                .map_err(|_| VfsError::InvalidInput)?;
                            let len = usize::try_from(tensor.size_bytes)
                                .map_err(|_| VfsError::InvalidInput)?;
                            let mapping = map_shared(va, len)?;
                            tensor.kernel_va = mapping.va as u64;
                            mappings.push(mapping);
                        }
                    }

                    // Only enqueue from normal task context. Enqueuing through an
                    // IPI callback can interrupt the scheduler worker while it
                    // holds the queue spinlock, then re-enter the same lock from
                    // interrupt context and leave that CPU spinning forever.
                    info!(
                        "k3_airunner: scheduler run_graph begin pid={}, token={}",
                        pid, graph_entry.user_token
                    );
                    if run_graph(
                        graph_entry.user_token,
                        Box::new(K3AiRunner),
                        complete_sender,
                        channel.completion_gate.clone(),
                        task_link,
                        Box::new((channel.clone(), mappings)),
                    )
                    .is_err()
                    {
                        info!("k3_airunner: scheduler run_graph failed");
                        return Err(VfsError::InvalidInput);
                    }
                    info!(
                        "k3_airunner: scheduler run_graph done pid={}, token={}",
                        pid, graph_entry.user_token
                    );

                    info!(
                        "k3_airunner: SUBMIT_GRAPH recv AiGraphSubmitEntry pid={}, token={}, \
                         graph_va={:#x}, graph_size={:#x}",
                        pid,
                        graph_entry.user_token,
                        graph_entry.graph_user_va,
                        graph_entry.graph_size
                    );
                    Ok(0)
                } else {
                    info!(
                        "k3_airunner: SUBMIT_GRAPH recv non-notification pid={}, msg={:?}",
                        pid, message
                    );
                    Err(VfsError::InvalidInput)
                }
            }
            _ => Err(VfsError::OperationNotSupported),
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn flags(&self) -> NodeFlags {
        NodeFlags::NON_CACHEABLE
    }
}

/// K3 上 A100 AI 核的 CPU id 范围（X100 是 0..8）。
const AI_CORE_START: usize = 8;
/// K3 上 A100 AI 核的 CPU id 上界（含）。
const AI_CORE_END: usize = 15;

/// 为第 `worker` 个调度 worker 选择要绑定的 CPU。
///
/// 规则：
/// 1. 平台有 A100 AI 核（`AI_CORE_START..=AI_CORE_END` 在在线 CPU 范围内）时优先用 AI 核，
///    并按 worker 序号错开，这样多个 worker 才能真正并行；
/// 2. 没有 AI 核（QEMU、或少核平台）时退回到在线 CPU 轮转；
/// 3. 在线 CPU 数为 0 时返回 0（调用方会退化为不限定亲和性）。
///
/// 原来的实现把 worker 硬编码到某一个固定核号，一旦可用核集合变化（QEMU 只有 1 个 hart、
/// 或者核被隔离给实时任务），线程被绑到不存在的核上就永远得不到调度，表现为 AI 任务
/// 静默卡死且没有任何错误返回。
fn pick_worker_cpu(worker: usize) -> usize {
    let ncpu = ax_hal::cpu_num();
    if ncpu == 0 {
        return 0;
    }

    let ai_cores: alloc::vec::Vec<usize> = (AI_CORE_START..=AI_CORE_END)
        .filter(|cpu| *cpu < ncpu)
        .collect();
    if !ai_cores.is_empty() {
        return ai_cores[worker % ai_cores.len()];
    }

    worker % ncpu
}

impl K3SchedulerOps for K3AiRunner {
    fn spawn_thread(&self, f: fn(usize), arg: usize) {
        let target_cpu = pick_worker_cpu(arg);
        spawn_service("k3-worker", move || {
            // 绑定到选出来的核，而不是写死核号；其他 AI 核留给别的 worker 或加进来的任务。
            let affinity_set = ax_task::set_current_affinity(AxCpuMask::one_shot(target_cpu));
            info!(
                "k3_airunner: scheduler worker #{} affinity target_cpu={}, set={}",
                arg, target_cpu, affinity_set
            );
            if !affinity_set {
                // 目标核不可用时不把线程留在「绑到不存在的核」的状态，退化成不限定亲和性。
                let mut mask = AxCpuMask::new();
                for cpu in 0..ax_hal::cpu_num() {
                    mask.set(cpu, true);
                }
                let fallback = ax_task::set_current_affinity(mask);
                warn!(
                    "k3_airunner: worker #{} 绑定 CPU {} 失败，已退回全核亲和性 set={}",
                    arg, target_cpu, fallback
                );
            }
            f(arg);
        });
    }

    fn wait_for_work(&self, has_work: &dyn Fn() -> bool) {
        let generation = DISPATCH_GEN.load(Ordering::Acquire);
        if has_work() {
            return;
        }
        // 带超时：通知丢失也不会让 worker 永久睡眠
        SCHEDULER_WAIT.wait_timeout_until(core::time::Duration::from_millis(1), || {
            DISPATCH_GEN.load(Ordering::Acquire) != generation
        });
    }

    fn notify_workers(&self) {
        self.notify_ready(true, true);
    }

    fn notify_ready(&self, kernel: bool, direct: bool) {
        DISPATCH_GEN.fetch_add(1, Ordering::Release);
        if kernel {
            SCHEDULER_WAIT.notify_snapshot(true);
        }
        if direct {
            DIRECT_WAIT.notify_snapshot(true);
        }
    }

    fn now_ns(&self) -> u64 {
        ax_runtime::hal::time::monotonic_time_nanos() as u64
    }

    unsafe fn copy_from_user(&self, user_va: u64, buf: &mut [u8]) -> Result<(), ()> {
        if buf.is_empty() {
            return Ok(());
        }

        let user_va = usize::try_from(user_va).map_err(|_| ())?;
        if user_va == 0 {
            return Err(());
        }

        // user_copy 允许在访问用户页时处理缺页；失败返回非 0。
        let failed_at = access_user_memory(|| unsafe {
            user_copy(buf.as_mut_ptr(), user_va as *const u8, buf.len())
        });
        if failed_at == 0 { Ok(()) } else { Err(()) }
    }

    unsafe fn copy_to_user(&self, user_va: u64, buf: &[u8]) -> Result<(), ()> {
        if buf.is_empty() {
            return Ok(());
        }

        let user_va = usize::try_from(user_va).map_err(|_| ())?;
        if user_va == 0 {
            return Err(());
        }

        // 当前只做最小封装，具体安全性由调用者按 trait contract 保证。
        let failed_at = access_user_memory(|| unsafe {
            user_copy(user_va as *mut u8, buf.as_ptr(), buf.len())
        });
        if failed_at == 0 { Ok(()) } else { Err(()) }
    }
}

fn map_shared(user_va: usize, len: usize) -> VfsResult<Mapping> {
    const PAGE: usize = PageSize::Size4K as usize;
    if user_va == 0 || len == 0 {
        return Err(VfsError::InvalidInput);
    }
    let start = VirtAddr::from(user_va).align_down_4k();
    let end = user_va
        .checked_add(len)
        .and_then(|n| n.checked_add(PAGE - 1))
        .map(|n| VirtAddr::from(n).align_down_4k())
        .ok_or(VfsError::InvalidInput)?;
    let size = end - start;
    let curr = current();
    let pid = curr.as_thread().proc_data.proc.pid();
    let space = curr.as_thread().proc_data.aspace();
    let (pages, first) = {
        let guard = space.lock();
        let area = guard.find_area(start).ok_or(VfsError::BadAddress)?;
        if area.end() < end {
            return Err(VfsError::BadAddress);
        }
        let Backend::Shared(shared) = area.backend() else {
            return Err(VfsError::InvalidInput);
        };
        if shared.pages().size != PageSize::Size4K {
            return Err(VfsError::InvalidInput);
        }
        (
            shared.pages().clone(),
            shared.backing_index(start).ok_or(VfsError::InvalidInput)?,
        )
    };
    let last = first
        .checked_add(size / PAGE)
        .ok_or(VfsError::InvalidInput)?;
    let frames = pages.get(first..last).ok_or(VfsError::BadAddress)?;
    let mut guard = ax_mm::kernel_aspace().lock();
    let base = guard
        .find_free_area(
            guard.base(),
            size,
            VirtAddrRange::new(guard.base(), guard.end()),
        )
        .ok_or(VfsError::NoMemory)?;
    let mut mapping = Mapping {
        va: base.as_usize() + (user_va - start.as_usize()),
        alias: None,
    };
    for (index, &frame) in frames.iter().enumerate() {
        guard
            .map_linear(
                base + index * PAGE,
                frame,
                PAGE,
                MappingFlags::READ | MappingFlags::WRITE,
            )
            .map_err(|_| VfsError::NoMemory)?;
        mapping
            .alias
            .get_or_insert_with(|| {
                LIVE_ALIASES.fetch_add(1, Ordering::Relaxed);
                Alias {
                    base,
                    len: 0,
                    pages: pages.clone(),
                }
            })
            .len += PAGE;
    }
    drop(guard);
    if !sync_kernel_alias_to_current_aspace(pid, base.as_usize(), size) {
        return Err(VfsError::BadAddress);
    }
    Ok(mapping)
}
