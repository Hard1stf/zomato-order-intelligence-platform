"""Optional free, CPU-only Hugging Face retrieval models with pinned revisions."""

from functools import lru_cache
import os

EMBEDDING_ID = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REV = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
RERANK_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
RERANK_REV = "233902d25c440f23af6f7d6e94d2946bac0bee0a"


@lru_cache(maxsize=2)
def encoder(local_only=True):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "40")
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(2)
    return SentenceTransformer(EMBEDDING_ID, revision=EMBEDDING_REV, device="cpu",
                               local_files_only=local_only)


@lru_cache(maxsize=2)
def cross_encoder(local_only=True):
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "10")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "40")
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(2)
    return CrossEncoder(RERANK_ID, revision=RERANK_REV, device="cpu", local_files_only=local_only)
