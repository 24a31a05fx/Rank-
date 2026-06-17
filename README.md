# RedRob Candidate Ranking Engine (Offline Sandbox & CLI)

An offline, high-speed machine learning applicant-ranking engine designed to sort **100,000 resumes** against a fixed Job Description in **under 45 seconds** utilizing low-RAM (under 16GB) CPU-only pipelines.

This repository contains the offline production script (`rank.py`), a separate pre-compute utility (`precompute_embeddings.py`), the pinned package declarations (`requirements.txt`), a comprehensive mock candidate benchmark suite (`sample_candidates.json`), and an interactive validation sandbox dashboard (`src/App.tsx`) built in React 19/Tailwind to visually trace how candidate scores are calculated in real-time.

---

## 🚀 Quick Reproduce (CLI Tool)

### 1. Installation
Install python dependencies. Note that all core components fall back to vectorized term-frequencies if `sentence-transformers` is unavailable:
```bash
pip install -r requirements.txt
```

### 2. Run Precomputing (Optional, Offline Caching Step)
To make downstream runs lightning-fast, you can precompute dense vector embeddings for any body of applicants using `all-MiniLM-L6-v2`:
```bash
python precompute_embeddings.py --candidates ./sample_candidates.json --out ./embeddings_cache.json
```

### 3. Execute Candidate Ranking
Run the primary CLI sorting ranker. Output is formatted precisely into the specified 4-column CSV:
```bash
python rank.py --candidates ./sample_candidates.json --out ./submission.csv --embeddings-cache ./embeddings_cache.json
```

---

## 📐 Architecture & Scoring Formula

The engine employs a **Two-Stage Cascade Architecture** (Search Indexing pattern) to optimize latency:
* **Stage 1 (Accelerated Sparse Retrieval):** Scans all 100,000 files in under 5 seconds using vectorized phrase-match counters, sorting by a generic relevance score and selecting the top **1,500 candidates** for deep ranking.
* **Stage 2 (Deep Multi-Component Ranking):** Processes the selected candidate pool under a granular composite scoring model.

### 🧮 Mathematical Formula

The final candidate composite score is defined as:

$$\text{Composite Score} = \left( (S \times 0.40) + (R_{\text{adjusted}} \times 0.45) + (C_{\text{raw}} \times 0.15) \right) \times B_{\text{modifier}}$$

Where:
* **$S$ (Semantic Similarity):** 0.0 to 1.0. Cosine similarity between candidate profile description and JD query embeddings.
* **$R_{\text{adjusted}}$ (Adjusted Logical Rules Score):** Stated skills and experience fit evaluated against JD constraints ($R_{\text{raw}} \times P_{\text{multiplier}}$ details below).
* **$C_{\text{raw}}$ (Raw Technical Capacity):** Stated overall relevance point accumulation index (0.0 to 1.0).
* **$B_{\text{modifier}}$ (Behavioral Modifier factor):** 0.50 to 1.00. Multiplier reducing rank for inactive/uncontactable candidates.

---

## ⚙️ Logical Rules, Disqualifiers & Penalties

To prevent "keyword stuffing" or deceptive platform gaming, the core logic implements strict multipliers and verification rules:

### 1. Hard Requirements ($R_{\text{raw}}$ Weights)
* **Soft Experience Bracket:** Soft target of 5-9 years. Ideal range (6-8 yrs) awards `+2.0` points. Adjusted junior (3-5 yrs) awards `+0.8`.
* **Vector Retrieval Specialist:** Deployed production experience with `Milvus`, `Pinecone`, `Qdrant`, or vector db hybrid search awards `+2.0` points. Stated skills without historical context award only `+1.0`.
* **Search Evaluation Metrics:** Hands-on pipeline designs calculating relevance metrics (`NDCG`, `MRR`, `MAP`, `A/B testing`) award `+2.0` points.
* **Product vs. Service alignment:** Stated tenure inside product firms awards `+2.0` points.

### 2. Disqualifiers & Negatives ($P_{\text{multiplier}}$ Multipliers)
* **Academic-Only Background:** Strong publications but zero industry software engineer or ML builder roles: **Multiplier = 0.3**.
* **LLM Wrapper Only:** Junior developers with under 12 months experience centered purely on basic LangChain/GPT wrappers without ML fundamentals: **Multiplier = 0.4**.
* **Dormant Engineer:** Directors or architects who have spent over 18 months in non-coding governance or systems flowchart planning: **Multiplier = 0.5**.
* **IT Services Only:** Candidates whose entire career was spent strictly at IT service consulting giants (e.g. TCS, Infosys, Wipro, Accenture) with no product-led tenure: **Multiplier = 0.6**.
* **Title Chasers:** High job-hopping frequency where average tenure is under 19 months: **Multiplier = 0.8**.
* **CV/Speech Only:** Computer vision or robotics background with 0 natural language/IR exposure: **Multiplier = 0.7**.

### 3. Active Availability Modifier ($B_{\text{modifier}}$ Multiplier)
Calculates a factor between **0.50 and 1.00** using RedRob signals:
* **Recency of Platform Login:** Login within 15 days = max weight.
* **Notice Period Days:** Notice $\leq 30$ days = max weight. Longer notice periods (e.g., 90 days) significantly degrade the multiplier.
* **Platform response rate & engagement indicators:** (recruiter_response_rate & interview_completion_rate).

### 4. Honeypot & Fraud Checks (Hard Penalty)
Our validator identifies structural inconsistencies:
* **Skill Duration Anomaly:** Total claimed duration in months for skill tags exceeds total years of actual professional experience.
* **Expert level without duration:** Claimed "expert" status with under 6 months of logged experience.
* **Chronological overlap conflicts:** Mathematically impossible concurrent job histories across multiple companies.
* *Anomalous profiles are caught instantly, applied a harsh multiplier of **0.05** and flagged as flagged warning in the csv reasoning.*

---

## 📁 Repository Structure

* `rank.py` — High-efficiency offline command-line ranking tool.
* `precompute_embeddings.py` — Pre-embeds resumes to cache offline dense representation.
* `requirements.txt` — Pinned python library requirements.
* `candidate_schema.json` — Strictest JSON database layout schema.
* `sample_candidates.json` — Realistic candidate profiles modeling multiple target classes (ideal, services, academic-only, wrapper developers, etc.)
* `submission_metadata.yaml` — Analytical methodology metadata.
* `src/utils/rankingEngine.ts` — High fidelity TypeScript port of the ranking engine for immediate browser validation.
* `src/App.tsx` — Stunning, interactive evaluation sandbox dashboard.

---

## 📝 Known Limitations
1. **Embedding Cache Alignment:** If the database contains completely new candidates, embeddings should be rebuilt. Otherwise, the tool falls back to an extremely high-fidelity weighted TF-IDF similarity model.
2. **Title Blacklist Nuances:** The "Dormant Engineer" flag can sometimes flag high-coding lead developers; recruitment teams are advised to review reasoning warning flags before dismissal.
