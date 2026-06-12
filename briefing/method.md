# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper proposes Adaptive Token Merging (ATM), a training-free inference procedure for ViTs that dynamically reduces visual tokens while preserving classification accuracy.

## Approach

ATM performs bipartite token matching inside ViT layers using cosine similarity between attention keys. Instead of merging a fixed number of token pairs, it computes a layer-dependent similarity threshold, counts how many source tokens exceed that threshold on average across the batch, and merges that many best-matched pairs so the batch keeps a uniform token count. The threshold starts high in early layers and decays toward a lower bound in later layers. In late layers, ATM sorts tokens by accumulated merge size and matches small-size tokens with large-size tokens to avoid merging two high-mass tokens together. Merged token embeddings are weighted averages according to merge size, and DeiT-style attention uses proportional attention by adding `log(size)` to attention logits.

## Main Claims

The primary claim is that pretrained ViTs can reduce inference FLOPs substantially without fine-tuning and with little or no accuracy drop. The headline DeiT results report roughly 30% FLOPs reduction for DeiT-T and DeiT-S while maintaining baseline accuracy. Secondary claims are that layer-dependent thresholds outperform fixed schedules, size-distinctive matching improves late-layer merging, and the method generalizes across several ViT backbones.
