# Hardware Split: Dedicated Training + Scalable Inference — Design Record

**Date:** 2026-03-02
**Status:** Proposed
**Depends on:** `population_evolution.md`, `seed_model_finetuning.md`
**Supersedes:** All prior "2× RTX 5090" hardware assumptions across design records.

## Problem Statement

The original hardware plan (2× RTX 5090, 32GB each) treats training and inference as the same workload. They are not. Inference of 1.7B models needs ~3.4GB VRAM. Training needs 14-32GB depending on the method. Using 32GB cards for inference wastes 85% of the VRAM. Worse, the population design record explicitly acknowledges the tradeoff: "Training projects consume GPU time from the inference budget." Training and inference compete for the same hardware, reducing throughput during training runs.

## Decision

Split training and inference onto separate hardware. One large GPU for all training workloads. Multiple small GPUs for inference, added incrementally.

- **Training:** 1× RTX 5090 (32GB)
- **Inference:** N× RTX 5060 (8GB) or RTX 5060 Ti (16GB), scaled incrementally

## Rationale

### Training workload (one large card)

All training scenarios fit comfortably on a single 32GB card:

| Training type | VRAM requirement | Fits on 5090? |
|---|---|---|
| LoRA training, 1.7B | ~5-6GB (model + adapter + optimizer) | Easily |
| LoRA training, 0.6B | ~2-3GB | Easily |
| Full fine-tune, 1.7B | ~14GB (model + gradients + Adam states) | Yes |
| From-scratch pre-training, ≤2B | ~16-20GB | Yes |
| From-scratch pre-training, ≤4B | ~28-32GB | Tight but feasible |

The model size trajectory is *downward* (smaller custom models over time), so the 5090 becomes more comfortable, not less. The 5090 can also run inference when not training — it is the most powerful card in the system.

### Inference workload (many small cards)

1.7B at FP16 = ~3.4GB VRAM. At Q4 = ~1GB. The 0.6B classifier is even smaller. An 8GB card has more than enough headroom for inference with KV cache.

Multiple small cards provide:
- **True parallelism.** Each instance gets its own GPU. No time-slicing, no LoRA swapping overhead.
- **Training/inference decoupling.** Jane keeps working at full capacity during training runs. No throughput reduction.
- **Incremental scaling.** Add cards as Jane proves she works. No large upfront commitment on the inference side.
- **Hardware-level organism mapping.** Each specialized LoRA instance (coding, planning, review) runs on its own physical hardware. The organism architecture becomes literal.

### Inference card choice: 8GB vs 16GB

**RTX 5060 (8GB):** Sufficient for inference. Cannot do LoRA training of 1.7B (too tight with optimizer states). Cheapest option.

**RTX 5060 Ti (16GB):** Sufficient for inference AND LoRA training of 1.7B. Provides redundancy — if the 5090 is occupied with a long pre-training run, LoRA training can happen on a 16GB inference card. More expensive per card but more flexible.

Recommendation: start with 8GB cards (cheapest path to validation). Upgrade to 16GB if training contention becomes a bottleneck in practice.

## Staging Path

```
Phase 0 — Validation (dev PC):
  1× RTX 5090 only.
  Training + inference on same card.
  Run proto-Jane through Layer 0 tasks.
  Cost: ~$2,000.

Phase 1 — Deployment (air-gapped):
  1× RTX 5090 (training) + 2× RTX 5060 (inference).
  Two concurrent inference instances + dedicated training.
  Sufficient for solo tasks, paired tasks, handoff tasks.
  Cost: ~$2,800 total.

Phase 2 — Population (scaling):
  1× RTX 5090 (training) + 4-6× RTX 5060 (inference).
  Full concurrent evaluation cycles, cross-improvement tournaments.
  Add cards based on observed concurrency needs.
  Cost: ~$3,600-4,400 total.
```

Compare to original plan: 2× RTX 5090 = ~$4,000 upfront, with training/inference contention built in.

## Physical Requirements

**Phase 1 (3 cards):** Standard workstation motherboard and case. ~1,175W GPU power (575W + 2×150W). 1,600W PSU.

**Phase 2 (5-7 cards):** Workstation motherboard with sufficient PCIe slots. ~1,475-1,775W GPU power. 2,000W PSU or dual PSU. Adequate case airflow for 5-7 cards. The inference cards do not need full x16 PCIe bandwidth — x4 or x8 is sufficient for small model inference, so electrically reduced slots are acceptable.

## What Changes in Other Documents

This decision affects hardware assumptions in the following design records (to be updated):

1. **`population_evolution.md`** — "Two RTX 5090 (32GB each)" in Hardware Requirements and Compute Allocation sections. Training/inference contention language throughout.
2. **`seed_model_finetuning.md`** — Training compute assumptions.
3. **`infrastructure_self_improvement.md`** — Hardware references if any.
4. **`per_task_adapter_map.md`** — Training compute estimates.
5. **`infrastructure/workstation_specs.md`** — Full hardware BOM (if it exists).
6. **`CLAUDE.md`** — "2x RTX 5090" reference in Key Architecture Decisions.
7. **Memory files** — Training compute entry.

## Relationship to Population Architecture

The hardware split reinforces the organism reframe from `population_evolution.md` (revised 2026-03-02). The population design described time-sliced LoRA instances sharing GPUs. The split makes each instance physically independent:

| Before (2× 5090) | After (1× 5090 + N× 5060) |
|---|---|
| 8-12 instances time-sliced on 2 GPUs | Each instance on its own GPU |
| Training competes with inference | Training physically separated |
| All capacity committed upfront | Inference capacity scales incrementally |
| LoRA swapping overhead | Zero swapping — each card runs one config |

The population's operational cycle (BURST-SOLO → BURST-PAIRED → TRAINING-PROJECT → ...) maps cleanly: solo/paired/cross-improvement tasks run on inference cards while training projects run on the 5090 without contention.

## Open Questions

- **Exact inference card SKU.** Depends on RTX 5060/5060 Ti pricing and availability at deployment time. The architecture is indifferent to the specific card — any GPU with ≥8GB VRAM and adequate FP16 throughput works.
- **PCIe topology.** Whether inference cards need dedicated x16 lanes or can share bandwidth via bifurcation/risers. For 1.7B inference, PCIe bandwidth is unlikely to be a bottleneck, but should be validated.
- **Inference card count ceiling.** Motherboard slot count and PSU capacity set the physical limit. A workstation board typically provides 4-7 PCIe slots. Beyond that requires server hardware or external GPU enclosures.
- **16GB upgrade trigger.** Under what conditions does training contention justify upgrading inference cards from 8GB to 16GB? Likely: when from-scratch pre-training runs exceed 48 hours and LoRA training can't wait.
