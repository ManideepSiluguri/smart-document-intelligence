"""
Smart Document Intelligence System
====================================
Covers: NLP, Text Classification, Summarization, Prompt Engineering,
        LLM API Integration (Gemini), RAG pipeline basics, REST API backend

Author: Manideep Siluguri
"""

# ─────────────────────────────────────────────
# SECTION 1: IMPORTS & SETUP
# ─────────────────────────────────────────────
import os
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, classification_report)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt
import seaborn as sns
import google.generativeai as genai
import warnings
warnings.filterwarnings('ignore')

# ── Gemini API Setup ──
# Set your API key as an environment variable:
#   export GEMINI_API_KEY="your_key_here"
# Get a free key at: https://aistudio.google.com/app/apikey
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
    gemini_model = genai.GenerativeModel('gemini-1.5-flash')
    print("   Gemini API configured successfully.")
else:
    gemini_model = None
    print("   WARNING: GEMINI_API_KEY not set. RAG will use mock responses.")

print("=" * 60)
print("  Smart Document Intelligence System")
print("  NLP + Text Classification + Summarization + LLM")
print("=" * 60)


# ─────────────────────────────────────────────
# SECTION 2: DATASET — Synthetic Document Dataset
# Simulates real-world document classification
# (invoice, resume, complaint, contract, report)
# ─────────────────────────────────────────────
print("\n[1/5] Building document dataset...")

documents = [
    # INVOICE documents
    ("Invoice #1042 from Acme Corp. Total amount due: $4,500. Payment due date: 30 days. Items: Software License x3, Support Plan x1.", "invoice"),
    ("Tax Invoice No. 2091. Vendor: TechSupply Ltd. GST: 18%. Net amount: ₹12,000. Please process payment within 15 days.", "invoice"),
    ("Proforma Invoice for consulting services rendered in March 2026. Hours: 40. Rate: $75/hr. Total: $3,000.", "invoice"),
    ("Invoice from CloudHost Services. Monthly subscription fee for server hosting. Amount: $299. Auto-debit on 1st.", "invoice"),
    ("Final invoice for project delivery. Milestone 3 complete. Billable amount: ₹85,000. Bank details attached.", "invoice"),
    ("Invoice #5678. Client: Global Finance Inc. Services: Data Analysis. Units: 20. Rate: $150. Total: $3,000.", "invoice"),
    ("Revised invoice for equipment rental. Original amount $500, revised to $450 after discount. Net payable: $450.", "invoice"),
    ("Invoice for annual maintenance contract. AMC charges for the year 2026-27. Total: ₹24,000 + GST.", "invoice"),

    # RESUME documents
    ("Experienced software engineer with 3 years in Java and Spring Boot. Skills: REST APIs, Microservices, PostgreSQL. Education: B.Tech CSE.", "resume"),
    ("Data Scientist with expertise in Python, TensorFlow, and NLP. Published 2 research papers. Looking for AI/ML roles.", "resume"),
    ("Full stack developer skilled in React, Node.js, and MongoDB. Led team of 5 engineers. CGPA 8.4 from NIT.", "resume"),
    ("Fresh graduate with internship experience in backend development. Proficient in Java, SQL, and Git.", "resume"),
    ("Senior ML Engineer with 5 years experience. Worked on recommendation systems and fraud detection models.", "resume"),
    ("DevOps engineer with AWS certification. Experience with CI/CD pipelines, Docker, Kubernetes, and Terraform.", "resume"),
    ("Product Manager with 4 years in fintech. Led roadmap for payment products serving 2M users.", "resume"),
    ("UI/UX designer with portfolio of 20+ mobile apps. Proficient in Figma, Adobe XD, and user research.", "resume"),

    # COMPLAINT documents
    ("I am writing to formally complain about the defective product received. The item arrived broken and I demand a full refund immediately.", "complaint"),
    ("This is unacceptable service. My internet connection has been down for 3 days and no technician has visited despite multiple complaints.", "complaint"),
    ("Complaint regarding billing error. I was charged twice for the same order in March. Please investigate and reverse the duplicate charge.", "complaint"),
    ("I want to report the rude behavior of your customer service representative who was unhelpful and dismissive of my issue.", "complaint"),
    ("Formal complaint against delayed shipment. Order placed 3 weeks ago, still not delivered. Tracking shows no movement.", "complaint"),
    ("Your software product has critical bugs that are causing data loss. This has impacted our business operations severely.", "complaint"),
    ("Complaint about noise pollution from your construction site that violates residential area regulations and disturbs residents.", "complaint"),
    ("I am extremely dissatisfied with the quality of food delivered. The order was cold, incomplete, and not as described on the menu.", "complaint"),

    # CONTRACT documents
    ("This Service Level Agreement is entered into by and between the Client and the Vendor. Term: 12 months. Termination clause: 30-day notice.", "contract"),
    ("Employment Contract between ABC Corp and the employee. Position: Software Engineer. CTC: ₹8 LPA. Probation: 6 months.", "contract"),
    ("Non-Disclosure Agreement. The parties agree to maintain confidentiality of all proprietary information shared during the engagement.", "contract"),
    ("Lease Agreement for commercial property. Rent: $2,000/month. Lock-in: 2 years. Security deposit: 3 months rent.", "contract"),
    ("Vendor Agreement for supply of raw materials. Payment terms: Net 45. Penalty for delay: 2% per week.", "contract"),
    ("Software License Agreement. Single user license. Non-transferable. Annual renewal required. Version: 3.1.", "contract"),
    ("Consulting Agreement for strategic advisory services. Retainer: $5,000/month. Deliverables defined in Schedule A.", "contract"),
    ("Partnership Agreement between two entities to jointly develop and market a SaaS product. Profit split: 60-40.", "contract"),

    # REPORT documents
    ("Q1 2026 Financial Report. Revenue grew 18% YoY to $12.4M. Operating expenses increased by 8%. EBITDA margin: 22%.", "report"),
    ("Annual Performance Report. Employee satisfaction score: 78%. Attrition rate: 12%. Training hours per employee: 40.", "report"),
    ("Security Audit Report. 3 critical vulnerabilities identified in the authentication module. Patches applied on 15th March.", "report"),
    ("Market Research Report on AI adoption in India. 65% of enterprises plan to deploy AI solutions by 2027.", "report"),
    ("Incident Report: Server outage on 10th April 2026. Root cause: memory leak in v2.3. Duration: 4 hours. Resolution applied.", "report"),
    ("Project Status Report - Week 12. Milestone 2 completed. 3 pending tasks. Budget utilization: 67%. On track for delivery.", "report"),
    ("Environmental Impact Report. Carbon emissions reduced by 15% through renewable energy adoption. Waste recycling: 80%.", "report"),
    ("Sales Performance Report - March 2026. 120 deals closed. Pipeline value: $2.3M. Top performer: North region team.", "report"),
]

df = pd.DataFrame(documents, columns=["text", "label"])
print(f"   Dataset created: {len(df)} documents, {df['label'].nunique()} categories")
print(f"   Categories: {', '.join(df['label'].unique())}")
print(f"   Distribution:\n{df['label'].value_counts().to_string()}")


# ─────────────────────────────────────────────
# SECTION 3: TEXT PREPROCESSING
# ─────────────────────────────────────────────
print("\n[2/5] Preprocessing text data...")

def preprocess_text(text):
    """Clean and normalize text for ML models"""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)       # remove punctuation
    text = re.sub(r'\d+', 'NUM', text)          # replace numbers with token
    text = re.sub(r'\s+', ' ', text).strip()    # normalize whitespace
    return text

df['clean_text'] = df['text'].apply(preprocess_text)
print(f"   Sample original : {df['text'][0][:60]}...")
print(f"   Sample cleaned  : {df['clean_text'][0][:60]}...")

le = LabelEncoder()
df['label_encoded'] = le.fit_transform(df['label'])
print(f"   Label mapping   : {dict(zip(le.classes_, le.transform(le.classes_)))}")


# ─────────────────────────────────────────────
# SECTION 4: MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────────
print("\n[3/5] Training classification models...")

X = df['clean_text']
y = df['label_encoded']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

results = {}

# Model 1: Logistic Regression + TF-IDF
lr_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words='english')),
    ('clf', LogisticRegression(max_iter=1000, random_state=42))
])
lr_pipeline.fit(X_train, y_train)
lr_pred = lr_pipeline.predict(X_test)
results['Logistic Regression'] = {
    'accuracy': accuracy_score(y_test, lr_pred),
    'precision': precision_score(y_test, lr_pred, average='weighted'),
    'recall': recall_score(y_test, lr_pred, average='weighted'),
    'f1': f1_score(y_test, lr_pred, average='weighted'),
}

# Model 2: SVM + TF-IDF
svm_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words='english')),
    ('clf', SVC(kernel='linear', probability=True, random_state=42))
])
svm_pipeline.fit(X_train, y_train)
svm_pred = svm_pipeline.predict(X_test)
results['SVM (Linear)'] = {
    'accuracy': accuracy_score(y_test, svm_pred),
    'precision': precision_score(y_test, svm_pred, average='weighted'),
    'recall': recall_score(y_test, svm_pred, average='weighted'),
    'f1': f1_score(y_test, svm_pred, average='weighted'),
}

print("\n   ┌─────────────────────┬──────────┬───────────┬────────┬────────┐")
print("   │ Model               │ Accuracy │ Precision │ Recall │   F1   │")
print("   ├─────────────────────┼──────────┼───────────┼────────┼────────┤")
for model, m in results.items():
    print(f"   │ {model:<19} │  {m['accuracy']:.2%}  │   {m['precision']:.2%}  │ {m['recall']:.2%} │ {m['f1']:.2%} │")
print("   └─────────────────────┴──────────┴───────────┴────────┴────────┘")

best_model = lr_pipeline
print(f"\n   Best model: Logistic Regression selected for deployment")

# ── LIVE PREDICTIONS on unseen documents ──
print("\n   ── Live Classification Results ──")
test_samples = [
    ("Please find attached the invoice for services rendered in April 2026. Total payable: ₹45,000.", "invoice"),
    ("Seeking a backend developer role. Proficient in Python, Django, and PostgreSQL. 2025 graduate.", "resume"),
    ("I am extremely unhappy with your service. My order has not arrived after 2 weeks and nobody is responding.", "complaint"),
    ("This agreement is binding for 24 months from the date of signing. Either party may terminate with 60 days notice.", "contract"),
    ("Monthly performance report for April 2026. Team velocity: 84 story points. Sprint goal achieved: Yes.", "report"),
]

print(f"\n   {'Document (first 60 chars)':<62} {'Actual':<12} {'Predicted':<12} {'✓'}")
print("   " + "-" * 95)
correct = 0
for text, actual in test_samples:
    pred_encoded = best_model.predict([preprocess_text(text)])[0]
    predicted = le.inverse_transform([pred_encoded])[0]
    match = "✓" if predicted == actual else "✗"
    if predicted == actual:
        correct += 1
    print(f"   {text[:60]:<62} {actual:<12} {predicted:<12} {match}")

print(f"\n   Live test accuracy: {correct}/{len(test_samples)} correct ({correct/len(test_samples):.0%})")

# ── Per-class breakdown ──
print("\n   ── Per-Class Performance (Logistic Regression) ──")
report = classification_report(y_test, lr_pred,
                                target_names=le.classes_,
                                output_dict=True)
print(f"\n   {'Category':<12} {'Precision':>10} {'Recall':>8} {'F1':>8}")
print("   " + "-" * 42)
for label in le.classes_:
    r = report[label]
    print(f"   {label:<12} {r['precision']:>10.2%} {r['recall']:>8.2%} {r['f1-score']:>8.2%}")


# ─────────────────────────────────────────────
# SECTION 5: NLP — EXTRACTIVE SUMMARIZATION
# ─────────────────────────────────────────────
print("\n[4/5] Building extractive summarization engine...")

def extractive_summarize(text, num_sentences=2):
    """
    Extractive summarization using TF-IDF sentence scoring.
    Ranks sentences by importance and returns top N.
    """
    sentences = [s.strip() for s in re.split(r'[.!?]', text) if len(s.strip()) > 20]
    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words='english')
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
    except Exception:
        return text

    similarity_matrix = cosine_similarity(tfidf_matrix)
    scores = similarity_matrix.sum(axis=1)

    top_indices = sorted(np.argsort(scores)[-num_sentences:])
    summary = '. '.join([sentences[i] for i in top_indices]) + '.'
    return summary

test_docs = [
    ("Financial Report", """
Q1 2026 Financial Report shows that revenue grew 18% year over year to reach $12.4 million.
Operating expenses increased by only 8%, demonstrating strong cost management by the leadership team.
The EBITDA margin improved to 22%, up from 19% in Q1 2025.
The North America segment contributed 65% of total revenue.
Management expects Q2 revenue to be in the range of $13M to $14M based on current pipeline.
New product launches in Q2 are expected to drive additional growth in the second half of the year.
"""),
    ("Security Report", """
Security Audit Report for Q1 2026 identified 3 critical vulnerabilities in the authentication module.
Two of the vulnerabilities involved SQL injection risks in the login endpoint.
The third was a session token expiry misconfiguration allowing indefinite access.
All patches were applied on 15th March 2026 and validated by the security team.
A re-audit is scheduled for June 2026 to confirm full remediation.
Employees are advised to reset passwords as a precautionary measure.
"""),
    ("Complaint Letter", """
I am writing to formally raise a complaint about the product I received on 12th April 2026.
The item arrived damaged with a cracked screen and missing accessories.
I contacted customer support three times but received no resolution or callback.
This is completely unacceptable given the premium price I paid for this product.
I demand a full replacement or refund within 7 business days or I will escalate to consumer court.
"""),
]

print()
for doc_type, text in test_docs:
    summary = extractive_summarize(text, num_sentences=2)
    original_words = len(text.split())
    summary_words = len(summary.split())
    compression = (1 - summary_words / original_words) * 100
    print(f"   ── {doc_type} ──")
    print(f"   Original  ({original_words} words): {text.strip()[:100]}...")
    print(f"   Summary   ({summary_words} words, {compression:.0f}% compression): {summary}")
    print()


# ─────────────────────────────────────────────
# SECTION 6: RAG PIPELINE WITH GEMINI API
# Retrieval-Augmented Generation
# ─────────────────────────────────────────────
print("\n[5/5] Building RAG (Retrieval-Augmented Generation) pipeline...")

class SimpleRAGPipeline:
    """
    RAG Pipeline: Index documents → Retrieve relevant chunks → Generate answer via Gemini.
    In production: replace TF-IDF retriever with vector DB (FAISS / Pinecone).
    """

    def __init__(self, documents: list, gemini_model=None):
        self.documents = documents
        self.gemini_model = gemini_model
        self.vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        self.doc_vectors = self.vectorizer.fit_transform(documents)
        print(f"   RAG index built: {len(documents)} documents indexed")

    def retrieve(self, query: str, top_k: int = 2) -> list:
        """Retrieve top-k most relevant document chunks for a query"""
        query_vec = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vec, self.doc_vectors)[0]
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        return [(self.documents[i], similarities[i]) for i in top_indices]

    def build_prompt(self, query: str, chunks: list) -> str:
        """Build a prompt from retrieved chunks"""
        context = "\n\n---\n\n".join(
            [f"[Chunk {i+1}]: {chunk}" for i, chunk in enumerate(chunks)]
        )
        return (
            f"You are a document analysis assistant. "
            f"Answer the question based only on the context provided below.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            f"Answer:"
        )

    def answer(self, query: str) -> dict:
        """Full RAG pipeline: retrieve → build prompt → Gemini API call"""
        retrieved = self.retrieve(query, top_k=2)
        chunks = [doc for doc, score in retrieved]
        prompt = self.build_prompt(query, chunks)

        if self.gemini_model:
            try:
                response = self.gemini_model.generate_content(prompt)
                answer = response.text
            except Exception as e:
                answer = f"[Gemini API error: {e}]"
        else:
            answer = f"[Mock] Top match: '{chunks[0][:80]}...'"

        return {
            "query": query,
            "retrieved_chunks": chunks,
            "similarity_scores": [round(score, 3) for _, score in retrieved],
            "answer": answer
        }


rag_pipeline = SimpleRAGPipeline(df['text'].tolist(), gemini_model=gemini_model)

test_queries = [
    "What is the payment amount due?",
    "Tell me about machine learning skills",
    "What security issues were found?"
]

print()
for query in test_queries:
    result = rag_pipeline.answer(query)
    print(f"   Query    : '{query}'")
    print(f"   Chunk 1  : {result['retrieved_chunks'][0][:90]}...")
    print(f"   Chunk 2  : {result['retrieved_chunks'][1][:90]}...")
    print(f"   Scores   : {result['similarity_scores']}")
    print(f"   Answer   : {result['answer'][:150]}")
    print()


# ─────────────────────────────────────────────
# SECTION 7: VISUALIZATION
# ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle('Smart Document Intelligence — Model Performance', fontsize=14, fontweight='bold')

# Plot 1: Model comparison (matplotlib)
models = list(results.keys())
metrics = ['accuracy', 'precision', 'recall', 'f1']
x = np.arange(len(metrics))
width = 0.35

ax1 = axes[0]
bars1 = ax1.bar(x - width/2, [results[models[0]][m] for m in metrics], width, label=models[0], color='#1F4E79', alpha=0.85)
bars2 = ax1.bar(x + width/2, [results[models[1]][m] for m in metrics], width, label=models[1], color='#2E86C1', alpha=0.85)
ax1.set_xlabel('Metric')
ax1.set_ylabel('Score')
ax1.set_title('Model Performance Comparison')
ax1.set_xticks(x)
ax1.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1'])
ax1.set_ylim(0, 1.1)
ax1.legend()
ax1.grid(axis='y', alpha=0.3)
for bar in bars1:
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
             f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9)
for bar in bars2:
    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
             f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=9)

# Plot 2: Document category distribution (matplotlib)
ax2 = axes[1]
label_counts = df['label'].value_counts()
colors = ['#1F4E79', '#2E86C1', '#5DADE2', '#85C1E9', '#AED6F1']
wedges, texts, autotexts = ax2.pie(label_counts.values, labels=label_counts.index,
                                    autopct='%1.0f%%', colors=colors, startangle=90)
ax2.set_title('Document Category Distribution')

# Plot 3: Per-class F1 heatmap using seaborn
ax3 = axes[2]
categories = le.classes_
lr_f1_scores = [report[cat]['f1-score'] for cat in categories]
svm_report = classification_report(y_test, svm_pred, target_names=le.classes_, output_dict=True)
svm_f1_scores = [svm_report[cat]['f1-score'] for cat in categories]

heatmap_data = pd.DataFrame(
    [lr_f1_scores, svm_f1_scores],
    index=['Logistic Regression', 'SVM'],
    columns=categories
)
sns.heatmap(heatmap_data, annot=True, fmt='.2f', cmap='Blues',
            ax=ax3, vmin=0, vmax=1, linewidths=0.5)
ax3.set_title('Per-Class F1 Score Heatmap')
ax3.set_xlabel('Document Category')
ax3.set_ylabel('Model')

plt.tight_layout()
plt.savefig('/home/claude/nlp_project/model_performance.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Visualization saved: model_performance.png")

print("\n" + "=" * 60)
print("  ✓ Document Intelligence System — Complete")
print("=" * 60)
print("""
  Modules built:
  1. Text preprocessing pipeline
  2. Document classification (Logistic Regression + SVM)
  3. Extractive summarization (TF-IDF sentence scoring)
  4. RAG pipeline with Gemini API integration
  5. Performance visualization (matplotlib + seaborn)
""")
