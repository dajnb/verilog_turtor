"""Optional offline BGE-M3 encoding and tutor-owned Qdrant Local collections."""

import hashlib
import json
import os
from contextlib import closing, contextmanager
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

DIM = 1024
FILES = ("model.onnx", "model.onnx_data", "Constant_7_attr__value", "tokenizer.json")


class IndexUnavailable(RuntimeError):
    pass


def database():
    # Never open the engineering project's Qdrant directory.
    return Path("data/tutor-qdrant").resolve()


def model():
    location = os.getenv("TUTOR_BGE_DIR")
    if not location:
        raise IndexUnavailable("未配置 TUTOR_BGE_DIR")
    folder = Path(location).expanduser().resolve()
    try:
        stamp = tuple((folder / name).stat().st_mtime_ns for name in FILES)
    except OSError as exc:
        raise IndexUnavailable("BGE-M3 本地文件不完整") from exc
    return folder, stamp


@lru_cache(maxsize=1)
def model_digest(folder, stamp):
    digest = hashlib.sha256()
    for name in FILES:
        with (folder / name).open("rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def collection(corpus, key):
    signature = [model_digest(*key), corpus.documents, [asdict(r) for r in corpus.refs]]
    fingerprint = hashlib.sha256(
        json.dumps(signature, sort_keys=True).encode()
    ).hexdigest()
    return f"verilog_{corpus.kind}_v1_{fingerprint[:20]}"


@lru_cache(maxsize=1)
def encoder(folder, stamp):
    import onnxruntime as ort
    from tokenizers import Tokenizer

    ort.disable_telemetry_events()
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=512)
    tokenizer.enable_padding(pad_token="<pad>", pad_id=tokenizer.token_to_id("<pad>"))
    options = ort.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = ort.InferenceSession(
        str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return tokenizer, session


def encode(key, texts):
    import numpy as np

    tokenizer, session = encoder(*key)
    batch = tokenizer.encode_batch(texts)
    inputs = {
        "input_ids": np.array([b.ids for b in batch], dtype=np.int64),
        "attention_mask": np.array([b.attention_mask for b in batch], dtype=np.int64),
    }
    result = session.run(["sentence_embedding"], inputs)[0]
    if result.shape != (len(texts), DIM) or not np.isfinite(result).all():
        raise IndexUnavailable("BGE-M3 输出维度或数值异常")
    return result.tolist()


@contextmanager
def local_index(corpus, create=False):
    key = model()
    db = database()
    if not create and not (db / "meta.json").is_file():
        raise IndexUnavailable("尚未初始化向量库，请运行 verilog-tutor-rag init")
    try:
        from qdrant_client import QdrantClient, models

        name = collection(corpus, key)
        with closing(QdrantClient(path=str(db))) as client:
            yield client, models, name, key
    except IndexUnavailable:
        raise
    except ImportError as exc:
        raise IndexUnavailable("请安装可选依赖 pip install -e '.[rag]'") from exc
    except Exception as exc:
        # Third-party exceptions can contain input text. Do not return it to the LLM.
        raise IndexUnavailable(
            f"本地向量库或编码器不可用（{type(exc).__name__}）"
        ) from exc


def complete(client, name, corpus):
    return client.collection_exists(name) and client.count(
        name, exact=True
    ).count == len(corpus.refs)


def initialize(corpus):
    with local_index(corpus, create=True) as (client, models, name, key):
        reused = complete(client, name, corpus)
        if not reused:
            if not client.collection_exists(name):
                client.create_collection(
                    name,
                    vectors_config=models.VectorParams(
                        size=DIM, distance=models.Distance.COSINE
                    ),
                )
            for start in range(0, len(corpus.groups), 8):
                vectors = encode(key, corpus.documents[start : start + 8])
                points = [
                    models.PointStruct(
                        id=i, vector=vector, payload={"id": corpus.refs[i].id}
                    )
                    for doc, vector in enumerate(vectors, start)
                    for i in corpus.groups[doc]
                ]
                client.upsert(name, points=points, wait=True)
            if not complete(client, name, corpus):
                raise IndexUnavailable("索引记录数与数据源不一致")
        return {
            "collection": name,
            "points": len(corpus.refs),
            "documents": len(corpus.groups),
            "dimension": DIM,
            "reused": reused,
        }


def query(corpus, text, candidates):
    with local_index(corpus) as (client, models, name, key):
        if not complete(client, name, corpus):
            raise IndexUnavailable("索引缺失或已过期，请运行 verilog-tutor-rag init")
        vector = encode(key, [text])[0]
        matches = client.query_points(
            name,
            query=vector,
            limit=10,
            with_payload=False,
            query_filter=models.Filter(must=[models.HasIdCondition(has_id=candidates)]),
        ).points
        return {hit.id: float(hit.score) for hit in matches}
