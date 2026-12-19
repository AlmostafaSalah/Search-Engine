
from fastapi import FastAPI, Query
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pathlib import Path
from collections import Counter, defaultdict
import json, math, re, html

ROOT = Path(__file__).resolve().parent
DOCS = json.loads((ROOT / "data" / "documents.json").read_text(encoding="utf-8"))
QRELS = json.loads((ROOT / "data" / "qrels.json").read_text(encoding="utf-8"))
STOP_WORDS = set("""a an and are as at be by for from in is it of on or that the this to with using into""".split())

def tokenize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return [w for w in text.split() if w and w not in STOP_WORDS]

DOC_TOKENS = {d["id"]: tokenize(d["title"] + " " + d["body"]) for d in DOCS}
POSTINGS = defaultdict(dict)
DF = Counter()
DOC_LENGTHS = {}
for doc_id, tokens in DOC_TOKENS.items():
    counts = Counter(tokens)
    DOC_LENGTHS[doc_id] = len(tokens)
    for term, freq in counts.items():
        POSTINGS[term][doc_id] = freq
        DF[term] += 1
N = len(DOCS)
AVGDL = sum(DOC_LENGTHS.values()) / max(N, 1)
DOC_BY_ID = {d["id"]: d for d in DOCS}

def boolean_search(query, operator="AND"):
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms:
        return []
    sets = [set(POSTINGS.get(t, {}).keys()) for t in terms]
    found = set.intersection(*sets) if operator.upper() == "AND" else set.union(*sets)
    return [DOC_BY_ID[i] for i in sorted(found)]

def tfidf_search(query, limit=10):
    qterms = tokenize(query)
    qtf = Counter(qterms)
    qweights = {t: (1 + math.log(tf)) * (math.log((N + 1) / (DF[t] + 1)) + 1) for t, tf in qtf.items() if DF[t]}
    qnorm = math.sqrt(sum(v*v for v in qweights.values())) or 1
    scores = defaultdict(float)
    norms = {}
    for term in qweights:
        for doc_id, tf in POSTINGS[term].items():
            w = (1 + math.log(tf)) * (math.log((N + 1) / (DF[term] + 1)) + 1)
            scores[doc_id] += w * qweights[term]
    for doc_id, tokens in DOC_TOKENS.items():
        c = Counter(tokens)
        norms[doc_id] = math.sqrt(sum(((1 + math.log(tf)) * (math.log((N + 1)/(DF[t]+1)) + 1))**2 for t,tf in c.items())) or 1
    results = []
    for doc_id, dot in scores.items():
        results.append((doc_id, dot / (norms[doc_id] * qnorm)))
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"document": DOC_BY_ID[i], "score": round(s, 6)} for i,s in results[:limit]]

def bm25_search(query, limit=10, k1=1.5, b=0.75):
    scores = defaultdict(float)
    for term in tokenize(query):
        if term not in POSTINGS: 
            continue
        df = DF[term]
        idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
        for doc_id, tf in POSTINGS[term].items():
            dl = DOC_LENGTHS[doc_id]
            denom = tf + k1 * (1 - b + b * dl / (AVGDL or 1))
            scores[doc_id] += idf * (tf * (k1 + 1)) / denom
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [{"document": DOC_BY_ID[i], "score": round(s, 6)} for i,s in ranked[:limit]]

def evaluate(method="bm25", k=5):
    per_query = []
    aps = []
    for item in QRELS:
        relevant = set(item["relevant"])
        ranked = tfidf_search(item["query"], 100) if method == "tfidf" else bm25_search(item["query"], 100)
        ranked_ids = [r["document"]["id"] for r in ranked]
        top = ranked_ids[:k]
        hits = sum(1 for x in top if x in relevant)
        precision = hits / k if k else 0
        recall = hits / len(relevant) if relevant else 0
        hit_count, sum_prec = 0, 0
        for rank, doc_id in enumerate(ranked_ids, start=1):
            if doc_id in relevant:
                hit_count += 1
                sum_prec += hit_count / rank
        ap = sum_prec / len(relevant) if relevant else 0
        aps.append(ap)
        per_query.append({"query": item["query"], "precision_at_k": round(precision,4),
                          "recall_at_k": round(recall,4), "average_precision": round(ap,4)})
    return {"method": method, "k": k, "map": round(sum(aps)/len(aps),4) if aps else 0, "queries": per_query}

app = FastAPI(title="Mini Search Engine", description="Educational search engine using Boolean retrieval, TF-IDF and BM25.")
app.mount("/static", StaticFiles(directory=ROOT/"static"), name="static")

@app.get("/")
def home():
    return FileResponse(ROOT/"static"/"index.html")

@app.get("/api/search")
def search(q: str = Query(..., min_length=1), method: str = "bm25", operator: str = "AND",
           limit: int = 10, k1: float = 1.5, b: float = 0.75):
    method = method.lower()
    if method == "boolean":
        docs = boolean_search(q, operator)
        return {"query": q, "method": method, "operator": operator.upper(),
                "results": [{"document": d, "score": None} for d in docs[:limit]], "count": len(docs)}
    results = tfidf_search(q, limit) if method == "tfidf" else bm25_search(q, limit, k1, b)
    return {"query": q, "method": method if method in ("tfidf","bm25") else "bm25",
            "results": results, "count": len(results)}

@app.get("/api/evaluate")
def api_evaluate(method: str = "bm25", k: int = 5):
    return evaluate(method.lower(), k)

@app.get("/api/stats")
def stats():
    return {"documents": N, "unique_terms": len(POSTINGS), "queries": len(QRELS),
            "average_document_length": round(AVGDL,2)}

@app.get("/api/docs")
def list_docs():
    return DOCS
