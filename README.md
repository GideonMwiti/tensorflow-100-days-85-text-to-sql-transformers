# Project 85: Text-to-SQL with Transformers

This repository implements a **Retrieval-Augmented Text-to-SQL Pipeline** using a pre-trained DistilBERT encoder. The system converts natural language questions into SQL queries by semantically retrieving the closest matching SQL from a structured knowledge base — a modern, efficient approach to NL-to-SQL translation without requiring fine-tuning or large downloads.

---

## Technical and Mathematical Overview

### 1. Retrieval-Augmented Text-to-SQL

Rather than fine-tuning a generative model (T5, BART), this pipeline encodes both the incoming NL query and a curated NL→SQL knowledge base into a shared vector space using DistilBERT contextual embeddings, then retrieves the best-matching SQL via cosine similarity:

$$\text{SQL}^* = \arg\max_{s_j \in \mathcal{KB}} \cos(\mathbf{q}, \mathbf{k}_j) = \arg\max_{j} \frac{\mathbf{q} \cdot \mathbf{k}_j}{\|\mathbf{q}\|\|\mathbf{k}_j\|}$$

where $\mathbf{q}$ is the query embedding and $\mathbf{k}_j$ are the knowledge-base entry embeddings.

### 2. Mean Token Pooling

Sentence embeddings are obtained by averaging all non-padding token representations:

$$\mathbf{s} = \frac{\sum_{t=1}^{L} m_t \cdot \mathbf{h}_t}{\sum_{t=1}^{L} m_t}$$

where $m_t \in \{0,1\}$ is the attention mask and $\mathbf{h}_t$ is the DistilBERT hidden state at position $t$.

### 3. Token Overlap F1 Evaluation

Since SQL generation quality is hard to measure with exact match alone, token-level F1 is computed between predicted and reference SQL strings:

$$\text{F1} = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$

where Precision and Recall are computed over the set of unique lowercased tokens.

---

## Architecture

```
NL Question → DistilBERT Tokenizer → DistilBERT Encoder → Mean Pool → Query Vector
                                                                             ↓
KB Questions → DistilBERT Encoder (pre-indexed) → KB Vectors        Cosine Similarity
                                                                             ↓
                                                                    Top-1 SQL Retrieval
```

---

## Getting Started

### Prerequisites

```bash
pip install torch transformers matplotlib numpy
```

> **Note**: Uses `distilbert-base-uncased` which is already cached from previous projects.

### Running the Pipeline

```bash
python main.py
```

---

## Results & Visual Dashboard

Upon execution, the script generates a performance dashboard saved as `text_to_sql_results.png`.

![Text-to-SQL Dashboard](text_to_sql_results.png)

### Key Metrics (15 test queries)
| Metric | Score |
|---|---|
| **Exact Match** | 10/15 (66.7%) |
| **Avg Token F1** | **0.8944** |
| **Avg Retrieval Similarity** | 0.9414 |
| **Inference Time** | 0.43s |

The dashboard presents four panels:
1. **Per-Query Token F1 & Retrieval Similarity**: Bar chart with similarity line overlay and average F1 marker.
2. **SQL Clause Distribution**: Pie chart of clause types in the test query set (SELECT, WHERE, AVG, etc.).
3. **Top-3 Retrieval Similarity Heatmap**: Similarity scores for the top-3 retrieved knowledge base entries per query.
4. **Sample Predictions Report**: Showing predicted SQL vs. reference SQL with exact match status.
