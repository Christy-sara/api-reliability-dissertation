"""
retrieval.py - the RAG search part: finds the API documentation that fits a user request.

How it works (plain language):
  1. Every API's documentation is turned into one short text.
  2. Each text is turned into a list of numbers (an "embedding") that captures its meaning.
  3. The numbers are stored in a FAISS index (a fast search structure).
  4. For a user request, the same conversion is done and FAISS returns the k closest documents.

Run it on its own to measure retrieval quality (Recall@k):

    python data/retrieval.py                  (uses sentence-transformers, the real setup)
    python data/retrieval.py --embedder tfidf (simple word-matching fallback, no download)

Recall@k = share of requests where the correct API is among the k documents found.
Install once (inside the .venv):  pip install sentence-transformers faiss-cpu
"""

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOCS_FILE = PROJECT_DIR / "api_docs" / "all_apis.json"
DATASETS = {
    "A": PROJECT_DIR / "data" / "test_set_draft.json",
    "B": PROJECT_DIR / "data" / "test_set_synthetic.json",
}
EXCLUDED_FILE = PROJECT_DIR / "data" / "excluded_tasks.json"
RESULTS_DIR = PROJECT_DIR / "results"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NOT_AN_API = {"ToolSearcher"}   # API-Bank's own search tool, not a real API to call


# ------------------------------------------------------------------ documents
def load_docs():
    """All API documents except the meta-tool, as {name: doc}."""
    docs = json.loads(DOCS_FILE.read_text(encoding="utf-8"))
    return {d["api_name"]: d for d in docs if d["api_name"] not in NOT_AN_API}


def doc_text_for_search(doc):
    """The text that is embedded for each API (name, description, parameters)."""
    params = "; ".join(f"{n}: {i.get('description', '')}" for n, i in doc["input_parameters"].items())
    return f"{doc['api_name']}. {doc['description']} Parameters: {params}"


def doc_text_for_prompt(doc):
    """The documentation block that is shown to the model."""
    lines = [f"API: {doc['api_name']}", f"Description: {doc['description']}", "Parameters (all required):"]
    for n, i in doc["input_parameters"].items():
        lines.append(f"- {n} ({i.get('type', 'str')}): {i.get('description', '')}")
    return "\n".join(lines)


def alias_groups(docs):
    """APIs with identical documentation (e.g. ModifyReminder / DeleteReminder) count as one
    when judging whether the right API was found."""
    groups = defaultdict(set)
    for name, d in docs.items():
        groups[(d["description"], tuple(d["input_parameters"]))].add(name)
    alias = {}
    for members in groups.values():
        for m in members:
            alias[m] = members
    return alias


# ------------------------------------------------------------------ embedders
class TfidfEmbedder:
    """Simple word-matching embedder (no download). Used for testing and as a baseline."""

    def __init__(self, texts):
        self.vocab = {}
        tokenised = [self._tok(t) for t in texts]
        for toks in tokenised:
            for w in set(toks):
                self.vocab.setdefault(w, len(self.vocab))
        df = np.zeros(len(self.vocab))
        for toks in tokenised:
            for w in set(toks):
                df[self.vocab[w]] += 1
        self.idf = np.log((1 + len(texts)) / (1 + df)) + 1

    @staticmethod
    def _tok(text):
        return re.findall(r"[a-z0-9]+", text.lower())

    def encode(self, texts):
        out = np.zeros((len(texts), len(self.vocab)), dtype="float32")
        for i, t in enumerate(texts):
            for w in self._tok(t):
                if w in self.vocab:
                    out[i, self.vocab[w]] += 1
        out *= self.idf.astype("float32")
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1
        return out / norms


class SentenceTransformerEmbedder:
    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def encode(self, texts):
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                          dtype="float32")


# ------------------------------------------------------------------ retriever
class Retriever:
    def __init__(self, docs, embedder="st"):
        import faiss
        self.docs = docs
        self.names = list(docs)
        texts = [doc_text_for_search(docs[n]) for n in self.names]
        self.embedder_name = embedder
        self.embedder = SentenceTransformerEmbedder() if embedder == "st" else TfidfEmbedder(texts)
        vectors = self.embedder.encode(texts)
        self.index = faiss.IndexFlatIP(vectors.shape[1])   # inner product = cosine (vectors are normalised)
        self.index.add(vectors)

    def search(self, query, k=3):
        """Return the names of the k closest API documents (best first)."""
        q = self.embedder.encode([query])
        _, ids = self.index.search(q, min(k, len(self.names)))
        return [self.names[i] for i in ids[0] if i >= 0]


# ------------------------------------------------------------------ datasets
def load_excluded():
    if EXCLUDED_FILE.exists():
        return set(json.loads(EXCLUDED_FILE.read_text(encoding="utf-8")))
    return set()


def load_dataset(key, split="all"):
    """Test instructions of dataset 'A' or 'B', without the removed rows."""
    path = DATASETS[key]
    if not path.exists():
        sys.exit(f"ERROR: {path} not found. Build the dataset first.")
    excluded = load_excluded()
    rows = [r for r in json.loads(path.read_text(encoding="utf-8")) if r["task_id"] not in excluded]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    for r in rows:
        r["dataset"] = key
    return rows


# ------------------------------------------------------------------ evaluation
def evaluate(embedder="st", ks=(1, 3, 5), split="all"):
    docs = load_docs()
    alias = alias_groups(docs)
    retriever = Retriever(docs, embedder)
    kmax = max(ks)
    k_mid = ks[1] if len(ks) > 1 else ks[0]
    RESULTS_DIR.mkdir(exist_ok=True)
    out_rows, summary = [], []
    for key in DATASETS:
        if not DATASETS[key].exists():
            continue
        tasks = load_dataset(key, split)
        hits = {k: 0 for k in ks}
        per_type = defaultdict(lambda: {k: 0 for k in ks})
        count_type = defaultdict(int)
        misses = defaultdict(int)
        for t in tasks:
            found = retriever.search(t["instruction"], kmax)
            target = alias.get(t["expected_api"], {t["expected_api"]})
            count_type[t["instruction_type"]] += 1
            for k in ks:
                hit = any(n in target for n in found[:k])
                hits[k] += hit
                per_type[t["instruction_type"]][k] += hit
            if not any(n in target for n in found[:k_mid]):
                misses[t["expected_api"]] += 1
            out_rows.append([key, t["task_id"], t["instruction_type"], t["expected_api"], "|".join(found)])
        n = len(tasks)
        line = {"dataset": key, "n": n}
        for k in ks:
            line[f"Recall@{k}"] = round(hits[k] / n, 3) if n else None
        for typ in ("complete", "missing", "ambiguous"):
            if count_type[typ]:
                line[f"{typ} R@{k_mid}"] = round(per_type[typ][k_mid] / count_type[typ], 3)
        summary.append((line, dict(misses)))
    with open(RESULTS_DIR / "retrieval_details.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "task_id", "instruction_type", "expected_api", "retrieved_top5"])
        w.writerows(out_rows)
    return summary


if __name__ == "__main__":
    embedder = "tfidf" if "--embedder" in sys.argv and sys.argv[sys.argv.index("--embedder") + 1] == "tfidf" else "st"
    print(f"Embedder: {embedder}   (documents: {len(load_docs())} APIs)\n")
    summary = evaluate(embedder)
    for line, misses in summary:
        print(line)
        if misses:
            worst = sorted(misses.items(), key=lambda x: -x[1])[:8]
            print("   APIs most often missed at k=3:", worst)
    print("\nPer-request details saved to results/retrieval_details.csv")