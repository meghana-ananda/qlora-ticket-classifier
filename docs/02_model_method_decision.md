# Model & Method Decision

Base model and fine-tuning method chosen for the [ticket classification task](01_use_case.md), against a single A100 (40/80GB) or 2x A10 (24GB each) training budget.

## 1. Base Model: Llama 3 8B Instruct vs. Mistral 7B v0.3

| | **Llama 3 8B Instruct** | **Mistral 7B v0.3** |
|---|---|---|
| License | Llama 3 Community License — free, but has a "monthly active users >700M" clause requiring a separate license from Meta, and requires attribution ("Built with Llama") | Apache 2.0 — fully permissive, no usage-based restriction, no attribution requirement |
| Context window | 8,192 tokens | 32,768 tokens |
| Tokenizer | 128k-vocab BPE tokenizer (tiktoken-based) — larger vocab, more efficient encoding of common English/code | 32k-vocab SentencePiece (BPE) — smaller vocab, historically weaker on non-English/code, adequate for plain English tickets |
| Chat template | `<|start_header_id|>role<|end_header_id|>` format, native system/user/assistant roles, function-calling-friendly | `[INST]...[/INST]` format — no native system role in v0.3 (system content gets folded into the first user turn) |
| Params | 8.03B | 7.25B |

**For this task:** ticket text is short (a few hundred tokens) and output is a small JSON object, so the 8k vs 32k context gap is irrelevant here — either window comfortably fits ticket + schema + few-shot exemplars during training. What does matter is licensing simplicity for a portfolio project meant to be freely shareable/deployable without a "which license bucket am I in" conversation, and the cleaner native system-role chat template for enforcing a strict output schema. Both favor **Llama 3 8B Instruct** slightly, but Mistral's Apache 2.0 license is the more defensible "no asterisks" choice to showcase in a portfolio.

## 2. Fine-Tuning Method: LoRA vs. QLoRA

| | LoRA | QLoRA |
|---|---|---|
| Base weights | Loaded in fp16/bf16 | Loaded in 4-bit (NF4) via bitsandbytes, compute in bf16 |
| Memory footprint (7-8B model) | ~16GB just for frozen weights + optimizer states on adapter params + activations → typically needs 24GB+ and gets tight with batch size on a single card | ~5-6GB for frozen 4-bit weights + adapter/optimizer overhead → comfortably fits in 16-24GB |
| Quality | Marginally higher (no quantization error) | Near-identical to LoRA/full fine-tuning in the original paper and most replications — <1% task-metric gap typically |
| Training speed | Slightly faster per step (no dequant overhead) | Slightly slower per step (on-the-fly dequantization), but the memory headroom allows larger effective batch size, often netting out similar wall-clock |

**Memory footprint at 4-bit (7-8B model, QLoRA):**
- Frozen base weights (NF4, 4-bit): ~4-4.5GB
- LoRA adapters (r=8-16, q/k/v/o_proj only) + optimizer states (fp32 Adam on adapter params only): well under 1GB
- Activations + gradient checkpointing overhead: ~2-4GB depending on sequence length/batch size
- **Total: ~6-10GB**, leaving generous headroom on a 24GB A10 and massive headroom on an A100.

## 3. Why QLoRA (r=8/16, targeting q/k/v/o_proj) Fits This Budget

- **Single A100 or 2x A10 is a fixed, modest budget** — QLoRA's ~6-10GB footprint means training fits with room to spare for larger batch sizes and longer sequences, whereas full fp16 LoRA on a single A10 (24GB) leaves little margin once optimizer states and activations are counted.
- **q/k/v/o_proj-only targeting keeps the adapter small** (not touching MLP layers), which is sufficient for a classification/structured-extraction task — the model isn't learning new world knowledge, just adapting attention patterns to recognize domain vocabulary and output format. This keeps adapter size in the low tens-of-MB range, fast to train and trivial to version/deploy.
- **r=8 as the starting point, r=16 if underfitting** — ticket classification is a narrow, low-complexity task relative to general instruction-following, so a low rank should already capture the needed adaptation; r=16 is the fallback if validation metrics plateau below target.
- **Near-zero quality cost** — QLoRA's NF4 quantization is designed to be information-preserving enough that published benchmarks show negligible degradation vs. full LoRA, so the memory savings are close to free here.
- **2x A10 gives an easy path to data-parallel training** (each GPU holds a full QLoRA copy — memory footprint per GPU is what matters, not aggregate) if ticket volume in the training set grows, without needing model-parallelism complexity.

## Recommendation

**Mistral 7B v0.3 + QLoRA (r=8, targeting q/k/v/o_proj, NF4 4-bit base).**

Technical fit between the two base models is close to a wash; license permissiveness is the deciding factor for a public portfolio artifact. Apache 2.0 licensing removes any ambiguity for a public portfolio artifact, and the task's short input/output lengths mean Llama 3's larger context window and vocab buy nothing here. QLoRA is the clear fit for a single A100 / 2x A10 budget — it fits comfortably with headroom for reasonable batch sizes, costs negligible quality versus full LoRA, and keeps adapters small enough for fast iteration. Start at r=8; escalate to r=16 only if validation F1/accuracy targets (from [01_use_case.md](01_use_case.md)) aren't met after tuning learning rate and epochs first.
