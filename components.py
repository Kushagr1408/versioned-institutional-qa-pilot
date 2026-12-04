"""components.py - retrievers, generators and the v0 proxy answerer."""

import math
import os
import re
import time
from collections import Counter

import numpy as np

from build_diff_log import tokenize

VERSIONS = ("v0", "v1")

_STOP = frozenset(
    "a an the of to in is are was were be been for on and or by with "
    "as at from that this it its".split()
)

SYSTEM_PROMPT = (
    "You answer questions about university policy using ONLY the numbered passages. "
    "Answer in one concise sentence and keep all numbers exactly as written. "
    "If the passages do not contain the answer, reply exactly: Not found"
)


def _terms(text):
    return [t for t in tokenize(text) if t not in _STOP]


def build_messages(query_text, passages):
    ctx = "\n".join(
        f"[{i + 1}] {p}" for i, p in enumerate(passages)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Passages:\n{ctx}\n\nQuestion: {query_text}",
        },
    ]


class BM25Index:
    """Standard BM25 (idf + length normalisation)."""

    def __init__(self, docs, k1=1.5, b=0.75):
        if not docs:
            raise ValueError("cannot index an empty corpus")

        self.docs, self.k1, self.b = docs, k1, b
        self.tf = [Counter(_terms(d["text"])) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = (sum(self.len) / len(self.len)) or 1.0

        df = Counter()
        for c in self.tf:
            df.update(c.keys())

        n = len(docs)
        self.idf = {
            t: math.log(1 + (n - f + 0.5) / (f + 0.5))
            for t, f in df.items()
        }

    def scores(self, query):
        q = set(_terms(query))
        out = np.zeros(len(self.docs))

        for i, (c, l) in enumerate(zip(self.tf, self.len)):
            s = 0.0

            for t in q:
                f = c.get(t, 0)
                if f:
                    s += (
                        self.idf[t]
                        * f
                        * (self.k1 + 1)
                        / (
                            f
                            + self.k1
                            * (1 - self.b + self.b * l / self.avg)
                        )
                    )

            out[i] = s

        return out

    def search(self, query, k):
        sc = self.scores(query)
        order = sorted(
            range(len(sc)),
            key=lambda i: (-sc[i], i)
        )[:k]

        return [(float(sc[i]), self.docs[i]) for i in order]


class _VersionedRetriever:
    def __init__(self, corpora, top_k=3):
        for v in VERSIONS:
            if not corpora.get(v):
                raise ValueError(
                    f"corpora needs a non-empty '{v}' corpus"
                )

        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        self.corpora = corpora
        self.top_k = top_k
        self.last_ids = []

    def retrieve(self, query_text, version):
        if version not in VERSIONS:
            raise ValueError(f"version must be one of {VERSIONS}")

        hits = self._search(query_text, version)
        self.last_ids = [d["id"] for _, d in hits]

        return [d["text"] for _, d in hits]


class BM25Retriever(_VersionedRetriever):
    name = "bm25"

    def __init__(self, corpora, top_k=3, k1=1.5, b=0.75):
        super().__init__(corpora, top_k)
        self.index = {
            v: BM25Index(corpora[v], k1, b)
            for v in VERSIONS
        }

    def _search(self, query_text, version):
        return self.index[version].search(
            query_text, self.top_k
        )


def _default_encoder(model_name):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    class _Enc:
        def encode(self, texts):
            return np.asarray(
                model.encode(
                    list(texts),
                    normalize_embeddings=True
                )
            )

    return _Enc()


class DenseRetriever(_VersionedRetriever):
    name = "dense"

    def __init__(
        self,
        corpora,
        top_k=3,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        encoder=None,
    ):
        super().__init__(corpora, top_k)
        self.encoder = encoder or _default_encoder(model_name)

        # Separate index per version: v0 and v1 are NEVER mixed.
        self.emb = {
            v: self._norm(
                self.encoder.encode(
                    [d["text"] for d in corpora[v]]
                )
            )
            for v in VERSIONS
        }

    @staticmethod
    def _norm(x):
        x = np.asarray(x, dtype=float)
        return x / np.clip(
            np.linalg.norm(x, axis=1, keepdims=True),
            1e-12,
            None,
        )

    def _search(self, query_text, version):
        q = self._norm(
            self.encoder.encode([query_text])
        )[0]

        sims = self.emb[version] @ q
        order = sorted(
            range(len(sims)),
            key=lambda i: (-sims[i], i)
        )[:self.top_k]

        return [
            (float(sims[i]), self.corpora[version][i])
            for i in order
        ]


class ExtractiveGenerator:
    name = "extractive"

    def generate(self, query_text, passages):
        q = set(_terms(query_text))
        best, best_key = "Not found", None

        for rank, p in enumerate(passages):
            # Split on sentence endings without splitting decimals.
            sentences = (
                x.strip()
                for x in re.split(r"(?<=[.!?])\s+", p)
            )

            for pos, sentence in enumerate(sentences):
                if not sentence:
                    continue

                terms = set(_terms(sentence))
                key = (
                    -(len(q & terms) / math.sqrt(len(terms) + 1)),
                    rank,
                    pos,
                )

                if best_key is None or key < best_key:
                    best = sentence
                    best_key = key

        return best


class OpenAICompatibleGenerator:
    """OpenAI-compatible API generator with explicit empty-output handling."""

    def __init__(
        self,
        model,
        base_url=None,
        api_key=None,
        temperature=0.0,
        max_tokens=1024,
        client=None,
    ):
        if client is None:
            key = api_key or os.environ.get("OPENAI_API_KEY")

            if not key:
                raise RuntimeError(
                    "set OPENAI_API_KEY or pass api_key"
                )

            from openai import OpenAI

            client = OpenAI(
                api_key=key,
                base_url=base_url,
            )

        self.client = client
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.name = f"api:{model}"

    def generate(self, query_text, passages):
        last_error = None

        for attempt in range(6):
            try:
                kwargs = {}

                # Use low reasoning effort for GPT-OSS models.
                if "gpt-oss" in self.model.lower():
                    kwargs["extra_body"] = {
                        "reasoning_effort": "low"
                    }

                response = self.client.chat.completions.create(
                    model=self.model,
                    temperature=self.temperature,
                    max_completion_tokens=self.max_tokens,
                    messages=build_messages(
                        query_text,
                        passages
                    ),
                    **kwargs,
                )

                choice = response.choices[0]
                answer = (
                    choice.message.content or ""
                ).strip()

                # Never silently score an empty completion.
                if not answer:
                    raise ValueError(
                        "Empty completion "
                        f"(finish_reason={choice.finish_reason})"
                    )

                return answer

            except Exception as error:
                last_error = error

                # Exponential backoff; re-raise clearly after final attempt.
                if attempt < 5:
                    time.sleep(2 ** (attempt + 1))

        raise RuntimeError(
            f"API call failed after retries: {last_error}"
        )


class HFGenerator:
    def __init__(
        self,
        model_name,
        max_new_tokens=128,
        device_map="auto",
        generate_fn=None,
    ):
        if generate_fn is None:
            from transformers import pipeline

            pipe = pipeline(
                "text-generation",
                model=model_name,
                device_map=device_map,
            )

            def generate_fn(messages):
                output = pipe(
                    messages,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                )
                return output[0]["generated_text"][-1]["content"]

        self.generate_fn = generate_fn
        self.name = f"hf:{model_name}"

    def generate(self, query_text, passages):
        return self.generate_fn(
            build_messages(query_text, passages)
        ).strip()


class V0ProxyAnswerer:
    """
    v0 retrieval-backed proxy using the retriever's configured context budget.

    This is not a true parametric/static model: it retrieves from v0 on every
    query. It must be reported as retrieved=True. No retrieval or latency
    savings should be claimed for this proxy.
    """

    name = "v0_proxy_rag"

    def __init__(self, retriever, generator):
        self.retriever = retriever
        self.generator = generator

    def answer_with_status(self, query_text):
        # Preserve configured top_k; do not silently truncate to top-1.
        passages = self.retriever.retrieve(
            query_text, "v0"
        )

        return {
            "prediction": self.generator.generate(
                query_text, passages
            ),
            "retrieved": True,
        }