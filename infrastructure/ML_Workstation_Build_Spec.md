# ML Workstation — Endgame Build Spec

**Purpose:** Self-contained ML workstation for the clean-room agent's self-improvement loop. Split architecture: 1× RTX 5090 (dedicated training) + N× RTX 5060 (scalable inference). Training GPU handles: LoRA/QLoRA/DPO training, full fine-tuning of sub-4B base models (reasoning: Qwen3-1.7B, classifier: Qwen3-0.6B with per-task LoRAs), training smaller purpose-built models from scratch on curated data. Inference GPUs handle: all agent inference (each GPU runs one concurrent reasoning instance). Training and inference are physically decoupled — no contention. Target: fully air-gapped post-migration. See `protocols/design_records/hardware_split_inference_training.md` for rationale.

**OS:** Ubuntu Server 24.04 LTS + i3 window manager (X11)

**Shop:** Plonter (plonter.co.il), KSP (ksp.co.il)

---

## Components — Phase 1 (Deployment)

| Component | Model | Price (₪) | Notes |
|---|---|---|---|
| **CPU** | AMD Ryzen 9 9900X 12C/24T (Box, no fan) | 1,768 | Harness runs tests (CPU-bound) |
| **Motherboard** | ASUS ProArt X870E-Creator WiFi (AM5, ATX) | 2,603 | Multiple PCIe slots for multi-GPU |
| **RAM** | 2× Kingston Fury Beast 32GB DDR5-6400 CL32 | 4,772 | 64GB total |
| **Training GPU** | RTX 5090 32GB (cheapest compact AIB) | ~13,000 | Dedicated training — all LoRA/fine-tune/pre-training |
| **Inference GPU 1** | RTX 5060 8GB | ~1,200 | Instance 1 — one reasoning LoRA |
| **Inference GPU 2** | RTX 5060 8GB | ~1,200 | Instance 2 — one reasoning LoRA |
| **Storage (NVMe)** | Samsung 990 Pro 2TB NVMe (MZ-V9P2T0BW) | 1,822 | OS + models + active repos |
| **Storage (NVMe 2)** | Samsung 990 Pro 2TB NVMe | ~1,000 | Active training data, checkpoints in progress |
| **Storage (HDD)** | Seagate Exos X20 16TB 7200RPM SATA | ~1,200 | Cold storage: raw DB archives, completed checkpoints, training project artifacts |
| **Case** | Antec Performance 1 FT White (Full Tower, E-ATX, Mesh) | 704 | 400mm GPU clearance, room for expansion |
| **PSU** | be quiet! Dark Power Pro 13 1600W Titanium | ~2,500 | ATX 3.1, headroom for additional inference GPUs |
| **CPU Cooler** | Thermalright Peerless Assassin 120 Digital ARGB White | 390 | |
| **Peripherals** | Logitech MK120 Wired USB Keyboard + Mouse | 63 | |
| | | | |
| **Phase 1 Total** | | **~32,222** | 1× training + 2× inference |

**Phase 2 expansion (add as needed):**

| Component | Price (₪) | Running Total |
|---|---|---|
| Inference GPU 3 (RTX 5060 8GB) | ~1,200 | ~33,422 |
| Inference GPU 4 (RTX 5060 8GB) | ~1,200 | ~34,622 |
| Inference GPU 5 (RTX 5060 8GB) | ~1,200 | ~35,822 |
| Inference GPU 6 (RTX 5060 8GB) | ~1,200 | ~37,022 |

**Pricing note (Feb 2026):** RTX 5090 supply is severely constrained globally. Israeli market prices for cheapest AIB models (MSI Ventus 3X OC, Gigabyte Windforce OC) are ₪12,800–13,000 per card. RTX 5060 pricing is estimated from expected US MSRP (~$299) with Israeli markup. Prices will likely decrease as supply stabilizes. PSU price is estimated from US pricing ($460) with typical Israeli markup.

---

## Power Budget

**Phase 1 (1× training + 2× inference):**

| Component | TDP (W) | ML Steady-State (W) |
|---|---|---|
| Training GPU (RTX 5090) | 575 | ~490 (undervolted) |
| Inference GPU 1 (RTX 5060) | ~150 | ~120 |
| Inference GPU 2 (RTX 5060) | ~150 | ~120 |
| CPU (9900X PBO) | 170 | ~120 |
| System (RAM, NVMe, fans) | ~80 | ~80 |
| **Total** | **~1,125** | **~930** |

**Phase 2 (1× training + 6× inference):**

| Component | TDP (W) | ML Steady-State (W) |
|---|---|---|
| Training GPU (RTX 5090) | 575 | ~490 (undervolted) |
| Inference GPUs (6× RTX 5060) | ~900 | ~720 |
| CPU (9900X PBO) | 170 | ~120 |
| System (RAM, NVMe, fans) | ~80 | ~80 |
| **Total** | **~1,725** | **~1,410** |

1600W PSU at 80+ Titanium (~94% efficiency at full load) delivers 1600W output. Phase 1 peak draw of ~1,125W is 70% — very comfortable. Phase 2 peak of ~1,725W exceeds the 1600W PSU; a 2000W PSU or dual PSU setup may be needed at full expansion. Phase 1+3 inference GPUs (~1,275W peak) is safe. Undervolting the training GPU by 10-15% (99% performance retention) provides additional headroom.

---

## GPU Selection

**Training GPU (RTX 5090):** Only one needed. Physical size is less constrained than the dual-5090 plan — no inter-card thermal concerns. Cheapest available AIB model is fine.

**Israeli market availability (Feb 2026):**
- Gigabyte Windforce OC 32G: ~₪12,800 (KSP, TMS)
- MSI Ventus 3X OC: ~₪13,000 (Plonter)
- MSI Gaming Trio OC: ~₪13,000–14,000
- ASUS TUF Gaming: ~₪15,850 (Ivory)
- ASUS ROG Astral: ~₪16,790 (Ivory)

**Inference GPUs (RTX 5060 8GB):** Small, low-power, single-slot or dual-slot cards. Each runs one 1.7B reasoning instance (~3.4GB VRAM at FP16). PCIe bandwidth requirements are minimal for small model inference — x4 or x8 lanes are sufficient. Prioritize compact form factor for multi-card density.

**Alternative: RTX 5060 Ti 16GB.** More expensive per card but provides redundancy — can run LoRA training if the 5090 is occupied with a long pre-training run. Consider if training contention becomes a bottleneck.

---

## ML Training Capabilities (Training GPU — RTX 5090 32GB)

*Model architecture revision (Feb 2026): primary model shifted from Qwen2.5-Coder-3B + Qwen3-4B to Qwen3-1.7B (reasoning) + Qwen3-0.6B (classifier, per-task LoRAs). The 4B model is eliminated — planning decomposition reduced per-call cognitive complexity to the point where 1.7B handles all reasoning tasks. Models trend smaller over time as from-scratch training on curated data replaces the generalist base. Update (Mar 2026): Qwen3.5 small models (0.8B, 2B, 4B) released with hybrid Gated DeltaNet architecture and 262K native context. Under A/B evaluation as replacements — see `protocols/design_records/qwen35_model_evaluation.md`.*

*Hardware revision (Mar 2026): split from 2× RTX 5090 to 1× RTX 5090 (training) + N× RTX 5060 (inference). All training figures below are for the single RTX 5090. ZeRO-3 multi-GPU entries removed — training is single-GPU only. See `protocols/design_records/hardware_split_inference_training.md`.*

| Operation | VRAM Used | Duration (10K examples) |
|---|---|---|
| QLoRA on 1.7B model | ~4–6 GB | 0.5–1.5 hours |
| LoRA (fp16) on 1.7B model | ~6–10 GB | 1–3 hours |
| DPO on 1.7B model (QLoRA) | ~5–8 GB | 1–2 hours |
| Full fine-tune 1.7B (single GPU, fp16) | ~12–16 GB | 2–6 hours |
| Mini-model 100M from scratch | ~2–4 GB | Minutes–hours |
| Mini-model 0.6B from scratch | ~8–12 GB | Hours–days |
| Mini-model 1B from scratch | ~15–20 GB | Hours–days |
| Mini-model 2B from scratch | ~20–28 GB | Days |

**Max model size trainable from scratch:** ~2B parameters (single GPU, fp16). ~4B with aggressive gradient checkpointing + mixed precision.

**Max model size for QLoRA adaptation:** ~30B+ parameters (single GPU, 4-bit).

## Inference Capabilities (Inference GPUs — RTX 5060 8GB each)

| Operation | VRAM Used | Notes |
|---|---|---|
| 1.7B inference (fp16) + LoRA | ~3.5–4.5 GB | Comfortable on 8GB |
| 0.6B inference (fp16) + LoRA | ~1.5–2 GB | Trivial |
| 1.7B inference (Q4) + LoRA | ~1.5–2 GB | Very comfortable |

Each inference GPU runs one reasoning instance with its own LoRA adapter. No time-slicing, no adapter swapping. The 0.6B classifier can share any inference GPU with headroom to spare.

---

## BIOS Configuration (First Boot)

- Enable AMD EXPO for DDR5-6400 (or manually set 6000MHz if FCLK 2133MHz is unstable)
- Disable CSM, enable Above 4G Decoding, enable Resizable BAR
- Enable IOMMU
- Enable PBO with Curve Optimizer -10 to -15 all cores
- Set primary PCIe slot to Gen5 for training GPU

## Software Setup

1. Install Ubuntu Server 24.04 LTS + HWE kernel
2. Install i3 + Xorg + lightdm
3. Install NVIDIA driver 590-open (required for Blackwell RTX 5090)
4. CUDA 12.8+ (bundled with PyTorch, no system-wide install needed)
5. Install uv for Python package management
6. PyTorch 2.9+ with CUDA 12.8 index
7. Key ML packages: transformers, peft, trl, bitsandbytes, accelerate, datasets, unsloth

## System Tuning

- Kernel params: `amd_pstate=active pcie_aspm=off iommu=pt`
- `vm.swappiness=10`, `vm.max_map_count=1048576`
- NVMe scheduler: `none`
- Mount with `noatime,nodiratime`
- `nvidia-smi -pm 1` (persistence mode) for all GPUs
- Undervolt training GPU: `nvidia-smi -i 0 -pl 490` (85% TDP, ~99% performance)
- Lock training GPU clocks for consistent training throughput
- `CUDA_VISIBLE_DEVICES=0` for training jobs (training GPU only)
- Inference GPUs: no special tuning needed — light workload at small model sizes

## Verification Script

```python
import torch
assert torch.cuda.is_available()
n_gpus = torch.cuda.device_count()
print(f"Found {n_gpus} GPUs:")
for i in range(n_gpus):
    props = torch.cuda.get_device_properties(i)
    vram_gb = props.total_mem / 1e9
    print(f"  GPU {i}: {torch.cuda.get_device_name(i)}, {vram_gb:.1f} GB")
# GPU 0 should be RTX 5090 (training), rest are inference cards
assert n_gpus >= 3, f"Expected at least 3 GPUs (1 training + 2 inference), found {n_gpus}"
print(f"PyTorch {torch.__version__}, CUDA {torch.version.cuda}")
print(f"Total VRAM: {sum(torch.cuda.get_device_properties(i).total_mem for i in range(n_gpus)) / 1e9:.1f} GB")
```

---

## Upgrade Path

| Phase | Action | Est. Cost | Trigger |
|---|---|---|---|
| **Phase 2** | Add inference GPUs 3-6 (RTX 5060 8GB each) | ~₪1,200 each | Population evaluation needs more concurrency |
| **Optional** | CPU upgrade → Ryzen 9 9950X 16C/32T (drop-in AM5) | ~₪2,500–3,000 | CPU becomes bottleneck for test harness |
| **Optional** | RAM → 128GB (swap to 2× 64GB DDR5-6400 sticks) | ~₪5,000–6,000 | Dataset preprocessing needs more RAM |
| **Optional** | Upgrade inference GPUs to RTX 5060 Ti 16GB | ~₪1,500 each | Training contention — need LoRA training on inference cards |
| **Optional** | PSU upgrade to 2000W | ~₪3,000 | More than 4 inference GPUs at full expansion |

GPU scaling is incremental. Add inference cards as needed — each card adds one truly concurrent instance.

## Key Design Decisions

**Motherboard (ProArt X870E-Creator):** Multiple PCIe slots for multi-GPU. The primary PCIe 5.0 x16 slot provides full bandwidth for the training GPU. Inference GPUs need minimal bandwidth (x4 or x8 is sufficient for 1.7B inference) — chipset-routed slots are fine for this workload. This is a significant relaxation from the dual-5090 plan, which required x8/x8 bifurcation and matching bandwidth.

**Training GPU (1× RTX 5090 32GB):** 32GB VRAM handles all training scenarios: LoRA, full fine-tune of 1.7B, from-scratch pre-training up to ~2B parameters. The 1.8 TB/s memory bandwidth accelerates training throughput. Blackwell tensor cores with FP4/FP8 support for future quantized training. Also runs inference when not training.

**Inference GPUs (N× RTX 5060 8GB):** Each runs one 1.7B reasoning instance. 8GB is more than sufficient — 1.7B at FP16 uses ~3.4GB. Low power (~150W each), compact form factor. Added incrementally as concurrency needs grow.

**PSU (1600W Titanium):** Sized for Phase 1 (1× 5090 + 2× 5060 = ~1,125W peak) with headroom for Phase 2 expansion up to 4 inference GPUs. At full expansion (6+ inference GPUs), PSU upgrade to 2000W may be needed. ATX 3.1 compliant.

**RAM (DDR5-6400 CL32, 64GB):** Sufficient for dataset loading, multi-process harness operations, and model training. 128GB upgrade path exists if needed for larger dataset preprocessing.

**Dual NVMe + HDD:** Separate NVMe drives for OS+models (#1) and active training data+checkpoints (#2). Prevents I/O contention during training when checkpoints are written to disk while data loading continues. 16TB HDD for cold storage — raw DB archives (append-only, grows continuously), completed training checkpoints, archived session DBs, training project artifacts. The air-gapped machine runs 24/7; cold data accumulates indefinitely.

**Case (Antec Performance 1 FT):** Full tower with 400mm GPU clearance and high-airflow mesh front. Room for multiple GPUs. Thermal management is significantly easier than the dual-5090 plan — one 575W card plus several 150W cards produces less concentrated heat than two 575W cards side by side.

**Hardware split rationale:** See `protocols/design_records/hardware_split_inference_training.md`. Training and inference are different workloads with different VRAM requirements. Using 32GB cards for inference of 3.4GB models wastes 85% of VRAM. The split eliminates training/inference contention, enables incremental scaling, and reduces upfront cost from ~₪42,822 to ~₪32,222.

---

## Cost Comparison: Current Spec vs Phases

| Component | Current Spec | Phase 1 (deploy) | Phase 2 (full) |
|---|---|---|---|
| GPU | 1× RTX 5060 Ti 16GB (₪2,225) | 1× RTX 5090 + 2× RTX 5060 (~₪15,400) | + 4× RTX 5060 (~₪20,200) |
| PSU | Antec HCG1200 1200W (₪1,072) | be quiet! DPP13 1600W (~₪2,500) | Same (or 2000W at ~₪3,000) |
| Storage | 1× 2TB NVMe (₪1,822) | 2× 2TB NVMe + 16TB HDD (~₪4,022) | Same |
| Everything else | ₪10,300 | ₪10,300 | Same |
| **Total** | **₪15,419** | **~₪32,222** | **~₪37,022** |

**vs original dual-5090 plan:** ₪42,822. Phase 1 saves ₪10,600 upfront. Phase 2 at full expansion is still ₪5,800 cheaper. And inference scales incrementally instead of requiring the full investment before validation.
