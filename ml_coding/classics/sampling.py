import numpy as np


def softmax(logits):
    # Max-shifted softmax to avoid exp overflow on large logits.
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / exp.sum()


def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None, rng=None):
    # logits: (V,) raw next-token scores. Returns sampled token index (int).
    logits = np.asarray(logits, dtype=float)
    rng = rng or np.random.default_rng()

    # 1. Greedy decoding at temperature == 0.
    if temperature == 0.0:
        return int(np.argmax(logits))

    # 2. Scale logits by temperature and sort descending so top-k / top-p are slices.
    order = np.argsort(-logits, kind="stable")
    sorted_logits = logits[order] / temperature

    # 3. Top-k truncation (keep at most k highest-scoring tokens).
    if top_k is not None and top_k < len(sorted_logits):
        order = order[:top_k]
        sorted_logits = sorted_logits[:top_k]

    probs = softmax(sorted_logits)

    # 4. Top-p (nucleus) filtering: keep smallest prefix reaching cumulative mass >= top_p.
    if top_p is not None and top_p < 1.0:
        cum_probs = np.cumsum(probs)
        # Keep the first token that crosses top_p (and always keep at least 1 token).
        cutoff = int(np.searchsorted(cum_probs, top_p, side="left")) + 1
        order = order[:cutoff]
        probs = probs[:cutoff]
        probs = probs / probs.sum()

    # 5. Inverse-CDF sampling over the renormalized probabilities.
    cdf = np.cumsum(probs)
    idx = int(np.searchsorted(cdf, rng.random(), side="right"))
    return int(order[min(idx, len(order) - 1)])


if __name__ == "__main__":
    logits = np.array([2.5, 2.0, 0.5, -1.0])
    rng = np.random.default_rng(0)
    draws = [sample_next_token(logits, temperature=0.8, top_p=0.9, rng=rng) for _ in range(1000)]
    counts = np.bincount(draws, minlength=len(logits))
    print("greedy:", sample_next_token(logits, temperature=0.0), "sampled counts:", counts.tolist())
