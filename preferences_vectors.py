import numpy as np

LIKE_LR = 0.05
DISLIKE_LR = 0.02
MAX_NORM = 2.0
ALPHA = 0.7


def update_preference(
    pref_vector: np.ndarray,
    candidate_embedding: np.ndarray,
    liked: bool,
) -> np.ndarray:
    lr = LIKE_LR if liked else -DISLIKE_LR
    pref_vector = pref_vector + lr * candidate_embedding

    norm = np.linalg.norm(pref_vector)
    if norm > MAX_NORM:
        pref_vector = pref_vector * (MAX_NORM / norm)

    return pref_vector


def build_query_vector(
    base_embedding: np.ndarray,   
    pref_vector: np.ndarray, 

    like_count: int,
) -> np.ndarray:
    trust = min(like_count / 20.0, 1.0)
    alpha = ALPHA + (1 - ALPHA) * (1 - trust)

    pref_norm = np.linalg.norm(pref_vector)
    if pref_norm < 1e-6:
        return base_embedding

    query = alpha * base_embedding + (1 - alpha) * (pref_vector / pref_norm)

    return query / np.linalg.norm(query)
