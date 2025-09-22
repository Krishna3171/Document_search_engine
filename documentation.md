# 📖 Documentation: Document Search Engine

This document explains the design, implementation, and usage of the **Document Search Engine** built with **Python, NLTK, and Tkinter**.

---

## 🔹 Overview

The system is an **Information Retrieval (IR)** engine that:

1. **Indexes** a collection of text files.
2. **Processes user queries** with preprocessing (tokenization, stemming, spell-checking, etc.).
3. **Ranks documents** using the **Vector Space Model (VSM)** and cosine similarity.
4. Provides a **GUI interface** for searching and viewing documents, with **highlighted query terms**.

---

## 🔹 Key Concepts

### 1. Information Retrieval (IR)

- IR deals with **finding relevant documents** for a given query.
- This project uses the **Vector Space Model (VSM)**:
  - Documents and queries are represented as vectors.
  - Similarity is measured using **cosine similarity**.

### 2. Weighting Scheme

- **lnc.ltc scheme**:
  - **lnc (documents)**: logarithmic term frequency + cosine normalization.
  - **ltc (queries)**: logarithmic term frequency + inverse document frequency (idf) + cosine normalization.

### 3. Preprocessing Steps

- **Tokenization**: Split text into words.
- **Lowercasing**: Standardize text.
- **Stopword Removal**: Remove common words like _the, and, is_.
- **Stemming**: Reduce words to their root form (e.g., _running → run_).
- **Spell Correction**: Fix misspelled words (`pyspellchecker`).
- **Soundex Encoding**: Handles phonetically similar words (e.g., _colour → color_).
- **ASCII Normalization**: Removes diacritics/accents.

---

## 🔹 System Workflow

### 1. Indexing

- Each document in `Corpus/` is preprocessed.
- A dictionary (inverted index) is built:
  - **Term → Document frequency + Postings list**.
- Document lengths are computed for cosine similarity.
- The index is saved in `index.pkl` for faster future runs.

### 2. Query Processing

- User query is preprocessed with the same pipeline.
- If a term is missing from the dictionary:
  - It is expanded using **Soundex matches**.
- A query vector is built using **ltc weighting**.

### 3. Ranking

- For each query term:
  - Retrieve its postings (list of documents containing it).
  - Compute similarity score with each document:
    ```
    cosine_similarity = dot_product(query_vector, doc_vector) / (|q| * |d|)
    ```
- Return top-10 results sorted by score.

### 4. GUI Interaction

- User enters a query.
- Results appear in a **Listbox** with:
  - Document ID
  - Filename
  - Relevance Score
- Clicking on a result opens the document in a new window:
  - Query terms are highlighted in yellow.
