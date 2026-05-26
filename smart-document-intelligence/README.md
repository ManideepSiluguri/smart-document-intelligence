# Smart Document Intelligence System

An end-to-end NLP pipeline for intelligent document processing — classification, summarization, and RAG.

![Model Performance](model_performance.png)

---

## What It Does

| Module | Technique | Result |
|---|---|---|
| Document Classification | TF-IDF + Logistic Regression + SVM | **90% accuracy** |
| Extractive Summarization | TF-IDF Sentence Scoring + Cosine Similarity | **59–65% compression** |
| RAG Pipeline | Document Indexing + Similarity Retrieval | **LLM-ready** |

Classifies documents into 5 real-world categories: **Invoice · Resume · Complaint · Contract · Report**

---

## Project Structure

```
smart-document-intelligence/
│
├── document_intelligence.ipynb   ← Main notebook (renders on GitHub)
├── document_intelligence.py      ← Plain Python script version
├── model_performance.png         ← Performance visualization
└── README.md                     ← This file
```

---

## How to Run

```bash
pip install scikit-learn pandas numpy matplotlib seaborn
python document_intelligence.py
# or
jupyter notebook document_intelligence.ipynb
```

---

## Tech Stack
Python · scikit-learn · pandas · NumPy · matplotlib · seaborn · TF-IDF · Cosine Similarity

---

## Sample Results

### Live Predictions — 5/5 Correct (100%)
| Document | Actual | Predicted |
|---|---|---|
| Invoice for services rendered in April 2026... | invoice | ✅ invoice |
| Seeking a backend developer role... | resume | ✅ resume |
| Extremely unhappy with your service... | complaint | ✅ complaint |
| Agreement binding for 24 months... | contract | ✅ contract |
| Monthly performance report for April 2026... | report | ✅ report |

### Summarization Compression
| Document | Original | Summary | Compression |
|---|---|---|---|
| Financial Report | 86 words | 32 words | 63% |
| Security Report | 72 words | 25 words | 65% |
| Complaint Letter | 71 words | 29 words | 59% |

---

## LLM Integration
Replace the mock in `SimpleRAGPipeline.answer()` with OpenAI or Gemini:
```python
import openai
response = openai.ChatCompletion.create(model="gpt-4", messages=[{"role":"user","content":prompt}])
answer = response.choices[0].message.content
```

---

**Manideep Siluguri** · [LinkedIn](https://linkedin.com/in/ManideepSiluguri) · [GitHub](https://github.com/ManideepSiluguri)
