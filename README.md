# Findly — Mini Search Engine

A complete educational Information Retrieval project with a FastAPI backend and a responsive web interface.

## Features
- 60+ English documents with a title and body.
- Text preprocessing and tokenization.
- Inverted index with term frequencies.
- Boolean retrieval (AND / OR).
- TF-IDF cosine ranking.
- BM25 ranking with adjustable `k1` and `b` parameters.
- Evaluation using Precision@K, Recall@K, Average Precision (AP), and Mean Average Precision (MAP).
- FastAPI endpoints and interactive web UI.
- Query-term highlighting and evaluation dashboard.

## Requirements
- Python 3.10 or newer
- Internet is only needed to install the Python packages. The app itself runs locally.

## Run on Windows (PowerShell)
1. Extract the ZIP file.
2. Open PowerShell inside the extracted `Search_Engine_Project` folder.
3. Create a virtual environment:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   If PowerShell blocks activation, run this once in the same terminal:

   ```powershell
   Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

5. Start the server:

   ```powershell
   python -m uvicorn main:app --reload
   ```

6. Open the web interface at **http://127.0.0.1:8000**
7. API documentation is available at **http://127.0.0.1:8000/docs**

## Main API endpoints
- `GET /api/search?q=DBSCAN&method=bm25`
- `GET /api/search?q=python+functions&method=tfidf`
- `GET /api/search?q=python+AND+functions&method=boolean&operator=AND`
- `GET /api/evaluate?method=bm25&k=5`
- `GET /api/stats`
- `GET /api/docs`

Supported ranking methods: `bm25`, `tfidf`, `boolean`.

## Project structure
```
Search_Engine_Project/
├── main.py
├── requirements.txt
├── README.md
├── data/
│   ├── documents.json
│   └── qrels.json
└── static/
    ├── index.html
    ├── style.css
    └── app.js
```

## How evaluation works
The test set contains 10 queries. Each query lists the relevant document IDs in `data/qrels.json`.
For each query, the engine computes:
- Precision@K = relevant results in the first K / K
- Recall@K = relevant results in the first K / all relevant documents
- AP = average of precision values at ranks where relevant documents occur
- MAP = mean AP over all test queries

## Important academic note
The document collection and relevance judgments are a small sample created for this course project. Review the qrels and adjust relevance labels if your instructor expects manually justified judgments. The implementation is a learning baseline; explain the preprocessing, inverted index, scoring formulas, and evaluation during your presentation.
