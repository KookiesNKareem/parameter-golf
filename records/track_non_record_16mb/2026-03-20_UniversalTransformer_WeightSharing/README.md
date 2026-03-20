# Universal Transformer with Weight-Shared Recurrence

**Status**: Local smoke test on Apple M4. Awaiting H100 compute for proper evaluation.

## Key Idea

Instead of 10 unique transformer blocks (the baseline), use **3 unique SharedBlock modules reused 4 times each = 12 virtual layers**. This cuts stored matrix parameters by ~70%, freeing budget to increase `model_dim` from 512 to 768.

Each virtual layer gets its own lightweight control parameters (attention scale, MLP scale, residual mixing weights) so shared blocks can behave differently at each depth position.

## Architecture

| Component | Value |
|---|---|
| Unique blocks | 3 |
| Virtual layers | 12 (6 encoder + 6 decoder, U-Net skip connections) |
| model_dim | 768 (up from 512) |
| Heads | 12 (head_dim=64), 4 KV heads |
| MLP mult | 2 |
| Vocab | 1024, tied embeddings |
| Total params | 12.6M |
| Unique block params | 11.8M |
| Compressed artifact | **4.4 MB** (massive headroom under 16MB) |

## Additional Techniques

1. **Entropy regularization** (L1 on matrix weights): encourages sparsity for better zlib compression
2. **Sliding window evaluation** (stride=64): near-full context per token
3. **TTT LoRA evaluation**: per-document adaptation with per-virtual-layer LoRA adapters
4. **All SOTA wins**: Muon weight decay, overtone spectral embedding init, fp16 tied embedding export, phase-transition residual mixing

## Local Smoke Test (Apple M4, MPS)

- 100 iterations, 1 training shard, 16k tokens/step
- Train loss: 6.13 -> 4.72
- Val BPB: 3.17 (64-sequence subset only, not comparable to leaderboard)
- Compressed model: 4.4 MB

## Next Steps

- Run on 8xH100s with full 80 shards for 10 minutes
- Tune hyperparameters (LR, entropy_reg weight, num_unique_blocks vs dim tradeoff)
- Experiment with dim=1024+ given massive compression headroom
- Compare eval modes: sliding window vs TTT LoRA vs combined
