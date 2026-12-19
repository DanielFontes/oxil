//! Multi-domain calibration passages and held-out evaluation domains for Mistral 5.
#![allow(clippy::needless_raw_string_hashes)]

/// Diverse multi-domain calibration passages (Rust, Python, TypeScript/SQL, Math/InfoTheory,
/// Systems/GPU architecture, French engineering/finance, Agentic tool-calling & git diffs).
/// Completely disjoint from [`EVAL_DOMAINS`] below.
pub(crate) const CAL_PASSAGES: &[(&str, &str)] = &[
    (
        "rust_systems",
        r#"use std::sync::atomic::{AtomicUsize, Ordering};
use std::cell::UnsafeCell;

/// Lock-free single-producer single-consumer bounded ring buffer with power-of-two capacity.
pub struct SpscRing<T> {
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    slots: Box<[UnsafeCell<Option<T>>]>,
}

unsafe impl<T: Send> Sync for SpscRing<T> {}
unsafe impl<T: Send> Send for SpscRing<T> {}

impl<T> SpscRing<T> {
    pub fn with_capacity(pow2: usize) -> Self {
        assert!(pow2.is_power_of_two() && pow2 >= 2);
        let slots = (0..pow2).map(|_| UnsafeCell::new(None)).collect::<Vec<_>>().into_boxed_slice();
        Self { mask: pow2 - 1, head: AtomicUsize::new(0), tail: AtomicUsize::new(0), slots }
    }

    pub fn try_push(&self, value: T) -> Result<(), T> {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) > self.mask {
            return Err(value);
        }
        unsafe { *self.slots[tail & self.mask].get() = Some(value); }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    pub fn try_pop(&self) -> Option<T> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let item = unsafe { (*self.slots[head & self.mask].get()).take() };
        self.head.store(head.wrapping_add(1), Ordering::Release);
        item
    }
}

/// Computes an exact 64-bit FNV-1a digest over a slice of u32 token identifiers for prefix indexing.
pub fn prefix_hash_u32(tokens: &[u32], seed: u64) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64 ^ seed;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Applies an in-place radix-2 Walsh-Hadamard transform normalized by 1/sqrt(n).
pub fn fwht_normalized(buf: &mut [f64]) {
    let n = buf.len();
    debug_assert!(n.is_power_of_two());
    let mut step = 1usize;
    while step < n {
        for base in (0..n).step_by(step * 2) {
            for i in 0..step {
                let a = buf[base + i];
                let b = buf[base + step + i];
                buf[base + i] = a + b;
                buf[base + step + i] = a - b;
            }
        }
        step <<= 1;
    }
    let inv = (n as f64).sqrt().recip();
    for x in buf.iter_mut() {
        *x *= inv;
    }
}
"#,
    ),
    (
        "python_algo_ml",
        r#"from __future__ import annotations
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Interval:
    start: int
    end: int
    weight: float


def weighted_interval_scheduling(intervals: List[Interval]) -> Tuple[float, List[Interval]]:
    """Solves weighted interval scheduling in O(n log n) via binary search + DP reconstruction."""
    if not intervals:
        return 0.0, []
    ordered = sorted(intervals, key=lambda iv: (iv.end, iv.start))
    ends = [iv.end for iv in ordered]
    n = len(ordered)

    def predecessor(idx: int) -> int:
        lo, hi, target = 0, idx - 1, ordered[idx].start
        ans = -1
        while lo <= hi:
            mid = (lo + hi) // 2
            if ends[mid] <= target:
                ans = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return ans

    dp = [0.0] * (n + 1)
    take = [False] * n
    preds = [predecessor(i) for i in range(n)]
    for i in range(n):
        opt_take = ordered[i].weight + dp[preds[i] + 1]
        opt_skip = dp[i]
        if opt_take > opt_skip:
            dp[i + 1] = opt_take
            take[i] = True
        else:
            dp[i + 1] = opt_skip

    chosen: List[Interval] = []
    cur = n - 1
    while cur >= 0:
        if take[cur]:
            chosen.append(ordered[cur])
            cur = preds[cur]
        else:
            cur -= 1
    chosen.reverse()
    return dp[n], chosen


def online_softmax_attention(
    q: List[float],
    keys: List[List[float]],
    values: List[List[float]],
) -> List[float]:
    """Single-query FlashAttention recurrence with numerically stable online max rescaling."""
    d = len(q)
    inv_sqrt_d = 1.0 / math.sqrt(float(d))
    m = -math.inf
    denom = 0.0
    acc = [0.0] * len(values[0])
    for k, v in zip(keys, values):
        score = sum(qi * ki for qi, ki in zip(q, k)) * inv_sqrt_d
        m_new = max(m, score)
        alpha = math.exp(m - m_new) if m > -math.inf else 0.0
        beta = math.exp(score - m_new)
        denom = denom * alpha + beta
        for j in range(len(acc)):
            acc[j] = acc[j] * alpha + beta * v[j]
        m = m_new
    return [x / denom for x in acc] if denom > 0.0 else acc
"#,
    ),
    (
        "typescript_sql",
        r#"export type ConnState = "idle" | "connecting" | "open" | "backoff" | "closed";

export interface RetryPolicy {
  readonly baseDelayMs: number;
  readonly maxDelayMs: number;
  readonly jitterRatio: number;
  readonly maxAttempts: number;
}

export class ReconnectingClient {
  private state: ConnState = "idle";
  private attempts = 0;
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private readonly url: string,
    private readonly policy: RetryPolicy,
    private readonly onMessage: (payload: unknown) => void,
  ) {}

  public computeDelayMs(attempt: number, rng: () => number = Math.random): number {
    const exp = Math.min(this.policy.maxDelayMs, this.policy.baseDelayMs * Math.pow(2, attempt));
    const spread = exp * this.policy.jitterRatio;
    return Math.max(0, Math.round(exp - spread + rng() * spread * 2));
  }

  public transition(next: ConnState): void {
    if (this.state === "closed" && next !== "idle") {
      throw new Error(`Illegal transition from closed to ${next}`);
    }
    this.state = next;
  }
}

-- PostgreSQL analytical query: rolling 7-day p95 latency and error rate per service region.
WITH bucketed AS (
  SELECT
    service_name,
    region_code,
    date_trunc('day', observed_at) AS day_utc,
    latency_ms,
    CASE WHEN http_status >= 500 THEN 1 ELSE 0 END AS is_server_err
  FROM telemetry_requests
  WHERE observed_at >= now() - INTERVAL '30 days'
),
daily AS (
  SELECT
    service_name,
    region_code,
    day_utc,
    count(*) AS total_reqs,
    sum(is_server_err)::double precision / NULLIF(count(*), 0) AS err_rate,
    percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95_ms
  FROM bucketed
  GROUP BY 1, 2, 3
)
SELECT
  service_name,
  region_code,
  day_utc,
  total_reqs,
  round((err_rate * 100.0)::numeric, 3) AS err_pct,
  round(avg(p95_ms) OVER (
    PARTITION BY service_name, region_code
    ORDER BY day_utc
    ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
  )::numeric, 2) AS rolling_7d_p95_ms
FROM daily
ORDER BY day_utc DESC, rolling_7d_p95_ms DESC;
"#,
    ),
    (
        "math_optimization",
        r#"Theorem (Hessian-Weighted Quantization Error and Block LDLT Factorization).
Let W in R^{m x n} be a linear projection matrix acting on input activations x in R^n drawn from
a stationary calibration distribution with second-moment matrix H = E[x x^T] in S^n_{++}.
For any quantized approximation W_hat = W - E, the expected squared output perturbation satisfies
    E[||W x - W_hat x||_2^2] = E[||E x||_2^2] = tr(E H E^T).
When quantizing columns sequentially in blocks of size b (for example, b = 16 aligned to trellis tiles),
factor the damped Hessian H_lambda = H + lambda I as a block unit-lower-triangular decomposition
    H_lambda = L_B D_B L_B^T,
where each diagonal block D_B[j] in S^b_{++} is symmetric positive definite and each strict lower block
L_B[j, k] in R^{b x b} (for j > k) couples earlier blocks k to later block j.
Iterating backward from j = n/b - 1 down to 0, quantizing block j yields the original-weight error
E_orig[:, j] = W[:, j] - W_hat[:, j]. Updating all remaining unquantized blocks k < j by
    W_work[:, k] <- W_work[:, k] + E_orig[:, j] L_B[j, k]
cancels the cross-block quadratic term E[:, j] H[j, k] E[:, k]^T in closed form, reducing total distortion
to sum_j tr((W_work[:, j] - W_hat[:, j]) D_B[j] (W_work[:, j] - W_hat[:, j])^T).
Furthermore, applying an orthogonal randomized Hadamard transform Q = S_in H_d before factorization
equalizes diagonal variance across channels and suppresses heavy-tailed activation outliers, while
preserving the exact Euclidean inner product (W Q)(Q^T x) = W x.
In Mixture-of-Experts models with gated activations y = W_2 sigma(W_1 x), first-order sensitivity
analysis shows that down-projection perturbations Delta W_2 propagate linearly into the residual stream,
whereas up-projection perturbations Delta W_1 are attenuated by sparse activation gates sigma'(z) = 0
on inactive units; hence allocating higher bit-width to W_2 than W_1 strictly improves rate-distortion.
"#,
    ),
    (
        "systems_gpu_prose",
        r#"Modern unified-memory GPUs such as Apple Silicon replace discrete host-to-device PCIe transfers
with a single coherent physical DRAM pool shared across CPU performance cores, GPU shader clusters,
and hardware media engines. Peak token generation throughput in large sparse Mixture-of-Experts models
is fundamentally memory-bandwidth bound during single-sequence decode: each autoregressive step reads
active expert parameters, dense attention projections, and the live key-value cache once per token.
Speculative decoding with a multi-token prediction (MTP) head breaks the single-token bandwidth wall
by verifying L = 4 candidate tokens in a single batched pass. When the top-k routing table selects
overlapping experts across the L draft positions, expert deduplication loads each active weight matrix
from DRAM only once and reuses it across multiple tokens, turning memory-bound GEMV into compute-friendly
small-batch GEMM.
On macOS Metal 4, explicit command-buffer residency sets eliminate per-draw tracking overhead in the
IOGPU kernel driver, provided the resident working set fits cleanly below the OS wired-memory watermark
(typically 75% to 82% of physical RAM on 48 GB and 64 GB machines). Exceeding that budget triggers
page-out storms, multi-stage command buffer splitting, and severe tail-latency regressions.
Keeping the trunk working set compact through trellis quantization of routed experts and 4-bit
TurboQuant KV compression preserves 0 MB swap even at 512K active context tokens.
"#,
    ),
    (
        "french_engineering",
        r#"L'architecture d'un moteur d'inférence local haute performance sur Apple Silicon impose de concilier
trois contraintes souvent contradictoires : la fidélité numérique exacte face au modèle de référence,
la tenue en mémoire vive unifiée sans aucun déclenchement du swap macOS, et le débit soutenu sur des
sessions longues de développement logiciel. Dans un modèle hybride mêlant des couches récurrentes à
état fixe (Gated DeltaProduct) et des couches d'attention éparse dynamique (DSA), la pression mémoire
ne provient plus uniquement du cache KV mais surtout des centaines d'experts MoE stockés en mémoire.
Une quantification uniforme agressive en 2 bits dégrade sensiblement la précision sur les calculs
financiers, la génération de code structuré et les appels d'outils JSON imbriqués. À l'inverse, une
allocation mixte guidée par la sensibilité empirique de chaque couche — réservant 2,5 à 3 bits aux
matrices de projection descendante (w2) les plus influentes sur le flux résiduel, tout en compressant
les projections montantes (w1) avec compensation hessienne LDLQ — permet de diviser l'empreinte par
près de deux sans dérive mesurable de la perplexité ni des logits sur les domaines techniques.
Sur le plan opérationnel, la validation rigoureuse passe toujours par des bancs reproductibles :
divergence de Kullback-Leibler multi-tokens sur l'ensemble du vocabulaire, exécution réelle de tests
unitaires Python et Rust, rappel intégral d'aiguilles enfouies jusqu'à 512K tokens, et vérification
bit-à-bit de l'équivalence entre le décodage séquentiel et le décodage spéculatif MTP.
"#,
    ),
    (
        "agentic_tool_calling",
        r#"User: Inspect `crates/oxil-server/src/anthropic.rs` and fix why streaming `tool_use` blocks omit the final `input_json_delta` chunk when `max_tokens` is reached mid-argument.

Assistant: I will read the SSE emitter in `crates/oxil-server/src/anthropic.rs` around the stream termination path and check how partial tool arguments are flushed.
[TOOL_CALLS]read_file[ARGS]{"path": "crates/oxil-server/src/anthropic.rs", "start_line": 210, "end_line": 310}
Tool result:
```rust
242: if let Some(pending) = parser.finish_turn() {
243:     for call in pending.tool_calls {
244:         emit_tool_start(&tx, block_idx, &call.id, &call.name);
245:         if !call.arguments.is_empty() {
246:             emit_input_json_delta(&tx, block_idx, &call.arguments);
247:         }
248:         emit_content_block_stop(&tx, block_idx);
249:         block_idx += 1;
250:     }
251: }
```
Assistant: Found the bug: when generation terminates with `FinishReason::Length`, the loop returned early at line 235 before calling `parser.finish_turn()`, leaving buffered JSON fragments unsent and emitting `stop_reason: "end_turn"` instead of `"max_tokens"`.
Let's apply a targeted patch and add a regression test covering truncated tool JSON streams.
[TOOL_CALLS]edit_file[ARGS]{"path": "crates/oxil-server/src/anthropic.rs", "target": "if finish_reason == FinishReason::Length { break; }", "replacement": "if finish_reason == FinishReason::Length { truncated = true; break; }"}
Tool result: Applied 1 edit cleanly.
[TOOL_CALLS]run_command[ARGS]{"command": "cargo test -p oxil-server anthropic::tests::truncated_tool_stream"}
Tool result: test anthropic::tests::truncated_tool_stream ... ok (0.04s).
Assistant: The regression is fixed and verified: truncated tool streams now flush any valid partial JSON delta, close the open content block cleanly, and report `stop_reason: "max_tokens"`.
"#,
    ),
    (
        "debugging_and_diffs",
        r#"diff --git a/src/scheduler/eviction.rs b/src/scheduler/eviction.rs
index 8a91c42..f31e209 100644
--- a/src/scheduler/eviction.rs
+++ b/src/scheduler/eviction.rs
@@ -114,9 +114,13 @@ impl CachePool {
     pub fn evict_lru_except(&mut self, pinned: u32) -> Option<u32> {
         let victim = self.slots
             .iter()
-            .filter(|(id, _)| **id != pinned)
-            .min_by_key(|(_, s)| s.last_used_ms)
+            .filter(|(id, s)| **id != pinned && !s.in_flight)
+            .min_by_key(|(_, s)| (s.priority_tier, s.last_used_ms))
             .map(|(id, _)| *id)?;
+        if let Some(slot) = self.slots.get(&victim) {
+            self.total_kv_bytes = self.total_kv_bytes.saturating_sub(slot.kv_bytes);
+        }
         self.slots.remove(&victim);
         Some(victim)
     }
 }

Root-cause analysis of production incident INC-4821:
1. Under concurrent B=8 batching, `evict_lru_except` only excluded the single `pinned` slot ID,
   ignoring the other 7 active `in_flight` batch members whose `last_used_ms` had not yet been updated.
2. Evicting an in-flight slot freed its Metal KV buffer while the GPU command buffer was still reading
   positions `[0..kv_pos]`, resulting in `kIOGPUCommandBufferCallbackErrorPageFault` (status 0x0000000b).
3. Fix adds `!s.in_flight` guard, accounts for `total_kv_bytes` underflow via `saturating_sub`, and
   orders victims by `(priority_tier, last_used_ms)` so interactive coding sessions outlive background probes.
"#,
    ),
];

/// Held-out multi-domain evaluation passages for `--mode ppl-kl` (100% disjoint from `CAL_PASSAGES`).
/// Each entry has `(domain_name, prompt_prefix, continuation_text)` where we evaluate exact
/// teacher-forced FP32 logits & NLL on `64` target tokens per domain (`256` tokens total!).
pub(crate) const EVAL_DOMAINS: &[(&str, &str, &str)] = &[
    (
        "code_python_rust",
        "Here is a clean, bug-free implementation of Tarjan's strongly connected components algorithm in Python:\n```python\ndef tarjan_scc(graph: dict[int, list[int]]) -> list[list[int]]:\n",
        r#"    index_counter = 0
    indices: dict[int, int] = {}
    lowlink: dict[int, int] = {}
    stack: list[int] = []
    on_stack: set[int] = set()
    components: list[list[int]] = []

    def strongconnect(node: int) -> None:
        nonlocal index_counter
        indices[node] = lowlink[node] = index_counter
        index_counter += 1
        stack.append(node)
        on_stack.add(node)
        for neighbor in graph.get(node, []):
            if neighbor not in indices:
                strongconnect(neighbor)
                lowlink[node] = min(lowlink[node], lowlink[neighbor])
            elif neighbor in on_stack:
                lowlink[node] = min(lowlink[node], indices[neighbor])
        if lowlink[node] == indices[node]:
            comp: list[int] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            components.append(comp)
"#,
    ),
    (
        "math_reasoning",
        "Problem: Prove that for every integer n >= 1, the sum of the first n odd positive integers equals n^2, and generalize to the discrete derivative.\nSolution:\n",
        "We proceed by mathematical induction on n. For the base case n = 1, the sum consists solely of the first odd integer 1, which equals 1^2 = 1. Now assume that for some integer k >= 1, the identity 1 + 3 + 5 + ... + (2k - 1) = k^2 holds. Adding the next odd integer (2k + 1) to both sides yields k^2 + 2k + 1 = (k + 1)^2, completing the inductive step. Equivalently, viewing f(k) = k^2 on the integers, its backward finite difference is f(k) - f(k - 1) = 2k - 1, so summing from k = 1 to n telescopes immediately to f(n) - f(0) = n^2. The same telescoping principle shows that summing k(k+1) yields n(n+1)(n+2)/3.",
    ),
    (
        "prose_systems",
        "Technical Architecture Note — Consensus Safety under Asymmetric Network Partitions:\n",
        "In a replicated state machine using leader-based consensus, split-brain writes are prevented by requiring every committed log entry to be replicated to a strict majority quorum before acknowledging the client. When a minority partition isolates an outdated leader, it may continue receiving client requests, yet none of its append entries can gather a majority of acknowledgments. Meanwhile, the majority side elects a higher-term leader whose term number invalidates stale messages upon partition healing. Read linearization nevertheless requires either a quorum heartbeat round or bounded lease clocks to guarantee that the isolated leader does not serve stale local snapshots while unaware of its own deposition.",
    ),
    (
        "french_json",
        "Résumé technique du plan de migration de base de données et payload JSON d'audit :\n",
        "La bascule vers le cluster partitionné s'effectue en trois étapes sans interruption de service : réplication logique asynchrone initiale, vérification de parité ligne par ligne via empreintes SHA-256 par tranche de dix mille identifiants, puis promotion atomique en lecture-écriture sous verrou de deux secondes maximum.\n```json\n{\"migration_id\": \"mig-2026-12-19\", \"mode\": \"zero_downtime\", \"shards\": 16, \"checksum_verified\": true, \"max_cutover_ms\": 1850, \"rollback_ready\": true, \"checks\": [\"row_count\", \"fk_integrity\", \"p99_latency\"]}\n```\nToutes les alertes de réplication doivent rester à zéro pendant quinze minutes avant la désactivation définitive de l'ancien nœud primaire.",
    ),
];
