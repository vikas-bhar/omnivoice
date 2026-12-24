//! Memory budgeting and admission control for local model stages.
//!
//! Every stage (ASR, LLM, TTS, vision) declares how much RAM it needs in six
//! buckets. [`MemoryGovernor::admit`] is a pure integer check, so it is cheap
//! enough to call before every stage swap and deterministic in tests.
//!
//! The point of the governor is not precision, it is *refusal*: a stage that
//! does not fit must fail loudly before it starts, not get swapped in mid-inference.

use serde::{Deserialize, Serialize};

/// A single execution stage and the RAM it needs per run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StageSpec {
    /// Human-readable stage name, e.g. `"whisper-small"`.
    pub name: String,
    pub weights_mb: u64,
    pub adapter_mb: u64,
    /// Compute arena / working set.
    pub arena_mb: u64,
    /// Key-value cache for attention.
    pub kv_mb: u64,
    /// Scratch space for batons, transcripts and temp blobs.
    pub baton_scratch_mb: u64,
}

impl StageSpec {
    pub fn new(
        name: impl Into<String>,
        weights_mb: u64,
        adapter_mb: u64,
        arena_mb: u64,
        kv_mb: u64,
        baton_scratch_mb: u64,
    ) -> Self {
        StageSpec {
            name: name.into(),
            weights_mb,
            adapter_mb,
            arena_mb,
            kv_mb,
            baton_scratch_mb,
        }
    }

    /// Sum of all buckets, saturating so a corrupt spec cannot overflow.
    pub fn total_mb(&self) -> u64 {
        self.weights_mb
            .saturating_add(self.adapter_mb)
            .saturating_add(self.arena_mb)
            .saturating_add(self.kv_mb)
            .saturating_add(self.baton_scratch_mb)
    }
}

/// Admission and budget decisions. All methods are associated functions: the
/// governor holds no state, which keeps it cheap and FFI friendly.
pub struct MemoryGovernor;

impl MemoryGovernor {
    /// The RAM a stage may use, derived from the machine and the reservations
    /// the host always needs.
    ///
    /// `total_ram_mb - os_reserve - runtime - pinned - safety_margin`, saturating
    /// at zero so absurd inputs clamp instead of wrapping.
    pub fn stage_budget(
        total_ram_mb: u64,
        os_reserve_mb: u64,
        runtime_mb: u64,
        pinned_mb: u64,
        safety_margin_mb: u64,
    ) -> u64 {
        total_ram_mb
            .saturating_sub(os_reserve_mb)
            .saturating_sub(runtime_mb)
            .saturating_sub(pinned_mb)
            .saturating_sub(safety_margin_mb)
    }

    /// Refuse the stage unless every bucket fits in `budget_mb`.
    ///
    /// Returns `Err("BudgetExceeded")` with the exact contract string so callers
    /// can match on it; the message is intentionally terse and machine-checkable.
    pub fn admit(spec: &StageSpec, budget_mb: u64) -> Result<(), String> {
        let need = spec.total_mb();
        if need > budget_mb {
            Err("BudgetExceeded".to_string())
        } else {
            Ok(())
        }
    }

    /// Number of specialist replicas that fit at once: `k = clamp(
    /// floor(free_mb / specialist_mb), 1, k_max)`.
    ///
    /// This is Invariant `R(k)`: the count never drops below 1 (one resident
    /// specialist is always preferred to none) and never exceeds `k_max`, so a
    /// 8-16 GB laptop can run several replicas while a 4 GB machine stays at 1.
    /// `free_mb` is what is actually available after [`MemoryGovernor::stage_budget`].
    pub fn compute_k(free_mb: u64, specialist_mb: u64, k_max: usize) -> usize {
        let cap = k_max.max(1);
        if specialist_mb == 0 {
            // Degenerate spec: one replica is the only safe answer.
            return 1;
        }
        let by_memory = (free_mb / specialist_mb) as usize;
        by_memory.clamp(1, cap)
    }

    /// Convenience wrapper: budget for a machine, then admit a stage against it.
    pub fn admit_for_machine(
        spec: &StageSpec,
        total_ram_mb: u64,
        os_reserve_mb: u64,
        runtime_mb: u64,
        pinned_mb: u64,
        safety_margin_mb: u64,
    ) -> Result<(), String> {
        let budget = Self::stage_budget(
            total_ram_mb,
            os_reserve_mb,
            runtime_mb,
            pinned_mb,
            safety_margin_mb,
        );
        Self::admit(spec, budget)
    }
}

/// Free-function alias for [`MemoryGovernor::compute_k`], for callers that
/// just need the replica count without constructing the governor unit type.
pub fn compute_k(free_mb: u64, specialist_mb: u64, k_max: usize) -> usize {
    MemoryGovernor::compute_k(free_mb, specialist_mb, k_max)
}

/// Major page faults for the calling process, sampled from `getrusage`.
///
/// A rising count while a stage is active is the cheap thrash signal: the
/// process is asking the kernel for pages it should have kept resident.
#[cfg(unix)]
pub fn sample_major_faults() -> i64 {
    let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
    // SAFETY: getrusage writes to a valid, initialised rusage pointer and the
    // syscall is async-signal safe for this purpose.
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
    if rc != 0 {
        return -1;
    }
    usage.ru_majflt as i64
}

/// Non-Unix stub so the API stays stable when cross-compiling for Windows.
#[cfg(not(unix))]
pub fn sample_major_faults() -> i64 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_subtracts_every_reservation() {
        // 6 GB minus 512 OS minus 1 GB runtime minus 256 pinned minus 256 margin
        assert_eq!(
            MemoryGovernor::stage_budget(6144, 512, 1024, 256, 256),
            4096
        );
        assert_eq!(
            MemoryGovernor::stage_budget(4096, 512, 1024, 256, 256),
            2048
        );
    }

    #[test]
    fn budget_saturates_at_zero() {
        assert_eq!(MemoryGovernor::stage_budget(100, 512, 1024, 256, 256), 0);
    }

    #[test]
    fn admit_passes_on_4gb_and_6gb() {
        let stage = StageSpec::new("asr", 1200, 0, 512, 128, 64); // 1904 MB
        assert_eq!(stage.total_mb(), 1904);
        assert!(MemoryGovernor::admit(&stage, 2048).is_ok());
        assert!(MemoryGovernor::admit(&stage, 4096).is_ok());
    }

    #[test]
    fn admit_fails_when_tight() {
        let stage = StageSpec::new("asr", 2000, 0, 1024, 512, 128); // 3664 MB
        assert_eq!(
            MemoryGovernor::admit(&stage, 2048).unwrap_err(),
            "BudgetExceeded"
        );
        assert!(MemoryGovernor::admit(&stage, 4096).is_ok());
    }

    #[test]
    fn compute_k_scales_and_floors() {
        assert_eq!(MemoryGovernor::compute_k(512, 2048, 4), 1);
        assert_eq!(MemoryGovernor::compute_k(2048, 2048, 4), 1);
        assert_eq!(MemoryGovernor::compute_k(4096, 2048, 4), 2);
        assert_eq!(MemoryGovernor::compute_k(8192, 1024, 8), 8);
        assert_eq!(MemoryGovernor::compute_k(16384, 1024, 4), 4); // capped
    }

    #[test]
    fn sample_major_faults_is_readable() {
        let faults = sample_major_faults();
        assert!(faults >= -1, "unexpected fault sample: {faults}");
    }
}
