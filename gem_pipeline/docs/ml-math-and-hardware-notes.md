# ML Math, Hardware, and Deployment Notes

## Bottom Line

The implemented “new math” should be treated as a benchmarkable experiment
suite, not a guaranteed upgrade. Some methods have strong evidence, some are
promising, and some claims are early or hype-prone.

## What Carries Into the Produced Model

These are training-time objectives that update model weights or adapters:

- **SFT-GO**: emphasizes difficult token groups during supervised training.
- **DPO**: aligns chosen responses over rejected responses using a frozen
  reference model.
- **ORPO**: combines SFT likelihood with a reference-free preference penalty.
- **GRPO**: normalizes rollout rewards within prompt groups, avoiding a critic.
- **Dual-Clip PPO**: stabilizes RL updates when advantages are strongly
  negative.

After training, there is no “DPO mode” or “ORPO mode.” The deployed model just
uses the resulting weights/adapters. Business value exists only if the updated
weights improve task behavior: accuracy, style compliance, safety, tool use,
reasoning quality, or domain-specific outcomes.

## What Mostly Does Not Carry Into Inference

- **SOAP** and **Muon** are optimizer methods. They can reduce training steps or
  improve training stability, but they are not present in the deployed model.
- Optimizer gains matter economically because they reduce time-to-checkpoint and
  cloud cost, but they do not create runtime features by themselves.

## What Can Affect Inference

- **Attention kernels** such as FlashAttention can speed up forward passes during
  training and inference, but only on compatible GPU hardware.
- **FlashAttention-3** is mainly relevant to modern NVIDIA data-center GPUs,
  especially H100-class hardware. This is roughly the `$20k+ GPU` tier, not the
  current local Intel Iris Xe environment.
- **MLA / memory-compressed attention / HOPE-inspired memory** can affect
  inference only if the deployed architecture actually contains those modules.

## Evidence Assessment

### Stronger Evidence

- **FlashAttention / FlashAttention-3**: strong speed and memory evidence on
  compatible NVIDIA GPUs. Locally irrelevant without CUDA/H100-like hardware.
- **DPO**: credible simplification over PPO-style RLHF with published benchmark
  support.
- **SOAP**: credible optimizer evidence for faster large-batch pretraining.

### Promising but Not Isolated

- **GRPO**: promising, but reported results are entangled with data pipeline,
  verifiers, and model recipe decisions.
- **ORPO**: promising memory simplification and benchmark claims, but less
  broadly settled than DPO.
- **Muon**: interesting and practical, but not yet as established as AdamW.

### Early / Hype-Prone

- **SFT-GO**: plausible, but needs independent replication before treating as a
  default.
- **HOPE / Nested Learning**: conceptually interesting, but still best treated
  as a research direction rather than production certainty.

## Local vs Cloud Strategy

### Local CPU

Use local CPU for:

- syntax checks
- small self-tests
- tiny toy-data runs
- objective debugging
- adapter wiring checks

### Cheap Cloud GPU

Use commodity cloud GPUs for:

- LoRA/adapters
- method ablations
- small validation runs
- measuring whether DPO/ORPO/SFT-GO improve task outcomes

Good first tiers are T4, L4, A10, A100 spot, or similar depending on provider
pricing and model size.

### High-End Cloud GPU

Use A100/H100-class rental only after cheaper runs show the method/data is
worth scaling. This tier is justified by:

- serious long-context training
- large batch throughput
- FlashAttention-3/H100 kernel relevance
- multi-billion parameter fine-tunes

## Recommended Experiment Order

1. Establish `AdamW + standard CE` baseline.
2. Add SFT-GO only.
3. Add ORPO only.
4. Add DPO with a frozen reference model.
5. Add GRPO/verifier rewards.
6. Compare Muon/SOAP against AdamW at equal wall-clock and equal step count.
7. Only then consider cloud scaling.

Track:

- validation loss
- task accuracy
- preference accuracy
- reward margin
- time per step
- memory footprint
- total wall-clock to target score

