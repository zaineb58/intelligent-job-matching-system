# Architecture

```mermaid
flowchart TD
    U[User PDF upload] --> P[PyMuPDF text extraction]
    P --> V[Text preview and user verification]
    V --> S[spaCy tokenizer + transparent skills dictionary]
    S --> E[User-reviewed editable skill list]
    E --> J[Normalized illustrative job CSV]
    V --> M[TF-IDF or Sentence Transformer]
    E --> M
    J --> M
    M --> R[Similarity and required-skill coverage]
    R --> X[Ranked jobs, score explanation, skill gaps]
    L[Manual relevance labels] --> Q[Precision@K, Recall@K, MRR]
    J --> Q
    M --> Q
    Q --> C[Model comparison report]
```

The app is local-first: the CV is parsed in-process and is not written to a
database. The semantic model is downloaded and cached by Sentence Transformers
on first use. The matching layer returns the similarity and required-skill
coverage components separately so users can inspect why scores differ.
