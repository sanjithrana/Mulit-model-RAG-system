# 🌍 Multi-Modal RAG QA System 

A **Multi-Modal Retrieval-Augmented Generation (RAG)** system designed to answer questions from **IMF Article IV reports**, which contain a mix of **text, tables, and figures**.
Unlike traditional text-only RAG pipelines, this system ingests and retrieves **all document modalities** and produces **grounded answers with page-level citations**.

-<img width="1815" height="1016" alt="Screenshot 2025-12-16 215818" src="https://github.com/user-attachments/assets/1e323123-960f-4958-a933-938927cf985e" />


--<img width="1197" height="889" alt="Screenshot 2025-12-16 205628" src="https://github.com/user-attachments/assets/f179851b-6b84-47b1-9a20-3d0591ea45f0" />


##This model is hallucination free model

<img width="1313" height="824" alt="Screenshot 2025-12-16 205611" src="https://github.com/user-attachments/assets/c60636a2-2127-4eed-9054-2e8a512a2abb" />


## 🚀 Key Features

* ✅ **Multi-Modal Ingestion**: Text, tables, and figures handled explicitly
* ✅ **Smart Chunking**: Semantic text chunks + atomic tables/figures
* ✅ **Hybrid Retrieval**: FAISS + BM25 with Reciprocal Rank Fusion (RRF)
* ✅ **Unified Embeddings**: All content embedded into a single vector space
* ✅ **Grounded QA**: Page-level citations to reduce hallucinations
* ✅ **Fast Inference**: Powered by Groq-hosted LLaMA 3.1

---

## 🧠 System Architecture

```
PDF (IMF Article IV)
   ↓
Multi-Modal Ingestion
(Text | Tables | Figures)
   ↓
Smart Chunking + Metadata
   ↓
Unified Embeddings
   ↓
Hybrid Retrieval (FAISS + BM25)
   ↓
Reranking (RRF)
   ↓
LLM Generation + Citations
```

---

## 📄 Data Ingestion

The system extracts information using lightweight, user-space libraries:

| Modality         | Tool Used  | Purpose                            |
| ---------------- | ---------- | ---------------------------------- |
| Text & Layout    | PyMuPDF    | Paragraphs, sections, page numbers |
| Tables           | pdfplumber | Accurate table extraction          |
| Figures / Images | EasyOCR    | OCR for scanned charts & images    |

* Tables and figures are stored as **atomic chunks**
* Text is split **semantically**
* Every chunk is tagged with:

  * Page number
  * Content type (`text`, `table`, `figure`)

---

## 🔍 Retrieval Strategy

### Unified Embeddings

* Model: **all-MiniLM-L6-v2**
* All modalities embedded into the **same vector space**

### Hybrid Retrieval

* **FAISS** → semantic similarity
* **BM25** → keyword matching
* **Reciprocal Rank Fusion (RRF)** → combines both rankings

This ensures robustness for:

* Conceptual queries (*“fiscal risks”*)
* Structural queries (*“GDP in Table 3”*)

---

## 🤖 Answer Generation

* **LLM**: Groq-hosted **LLaMA 3.1 (8B / Instant)**
* Uses retrieved chunks as context
* Generates:

  * Concise answers
  * Explicit **page-level citations**

### Example

**Query**:

> What is Qatar’s GDP growth for 2024?

**Answer**:

> 3.2%, as reported in Table 1 on page 12.

---

## 🗂️ Project Structure

```
multimodal_rag/
│
├── ingestion/
│   └── pdf_loader.py
│
├── embeddings/
│   └── embedder.py
│
├── vectorstore/
│   └── faiss_store.py
│
├── retrieval/
│   └── reranker.py
│
├── generation/
│   └── rag_generator.py
│
├── evaluation/
│   └── evaluation.py
│
├── main.py         # Pipeline entry point
├── config.py
└── README.md
```

---

## ▶️ How to Run

### 1️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 2️⃣ Add PDF

Place your IMF Article IV report in the project directory.

### 3️⃣ Run the App

```bash
streamlit run app.py
```

---

## 🧪 Evaluation

* Retrieval quality evaluated using:

  * Top-k relevance
  * Coverage across modalities
* Emphasis on:

  * Accuracy
  * Citation correctness
  * Reduced hallucination

---

## 🔮 Future Enhancements

* 🔹 Cross-modal reranking using CLIP
* 🔹 Visual grounding for chart-based answers
* 🔹 Multi-document support
* 🔹 Confidence scoring per answer
* 🔹 Support for scanned PDFs at scale

---

## 🎯 Use Cases

* Policy & economic analysis
* Financial research
* Government & institutional reports
* Enterprise document QA systems

---

## 👤 Author

**SANJITH CHILUPURI**
Multi-Modal RAG | LLM Systems | Applied AI

---

## 📜 License

This project is for **educational and research purposes**.
