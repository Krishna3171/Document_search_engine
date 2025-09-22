# Document Search Engine

This project implements a **Vector Space Model (VSM)–based search engine** with a graphical user interface (GUI) built using **Tkinter**.
It allows users to search across a text corpus, ranks results using cosine similarity, and highlights query terms in the retrieved documents.

---

## Features

- **Text Preprocessing**:

  - Lowercasing and tokenization (`nltk`).
  - Stopword removal.
  - Spell correction (`pyspellchecker`).
  - Stemming (`PorterStemmer`).
  - Soundex encoding (`fuzzy`).
  - ASCII normalization for diacritics removal.

- **Indexing**:

  - Builds an inverted index with term frequencies.
  - Uses **lnc.ltc weighting scheme** for document-query similarity.
  - Stores index in a `pickle` file (`index.pkl`) for faster subsequent runs.

- **Query Processing**:

  - Applies the same preprocessing pipeline as documents.
  - Expands terms using **Soundex matches** if they don’t appear in the dictionary.
  - Computes query weights with **cosine normalization**.

- **Ranking**:

  - Computes cosine similarity between query vector and document vectors.
  - Returns **Top-10 ranked results** by default.

- **GUI**:

  - Tkinter-based interface.
  - Search bar with Enter key support.
  - Listbox to display ranked results and similarity scores.
  - Opens selected documents in a new window.
  - Highlights **query terms** in yellow within the document text.

---

## Requirements

Install the following Python packages:

```bash
pip install nltk fuzzy pyspellchecker
```

```
additional resources
import nltk
nltk.download('punkt')
nltk.download('stopwords')

```

```
.the file structure
├── Corpus/          # Directory containing text documents
├── index.pkl        # Pickled index file (auto-created on first run)
├── search_engine.py # Main script
└── README.md        # This file

```

1 Place all your `.txt` documents inside the `Corpus/` directory.

2 Run the script:

```
python Search_Engine.py

```

3 The GUI window will open:

- Type a query into the search bar.
- Press **Enter** or click **Search** .
- Select a document from the results list to open it with highlighted query terms.

## Notes

- On the **first run** , the program builds an index from the `Corpus/` directory and saves it as `index.pkl`.

  On later runs, it loads the index directly for faster startup.

- If the `Corpus/` folder is missing or empty, an error message will appear.
- Only plain text (`.txt`) files are supported.
