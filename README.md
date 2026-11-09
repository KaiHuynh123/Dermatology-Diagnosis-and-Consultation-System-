# Dermatology Diagnosis and Consultation System

Skin-lesion classification from photos, plus a consultation chatbot that answers questions about the predicted condition.

- **Classifier:** EfficientNet-B4 (TensorFlow/Keras) fine-tuned on the HAM10000 dataset (7 lesion classes), with class weighting, cosine learning-rate decay and test-time augmentation.
- **Consultation:** retrieval-augmented generation (RAG) over a skin-disease knowledge base, using Gemini embeddings, a Pinecone vector index and a Gemini chat model (LangChain).
- **Interface:** Streamlit.

## Files

| File | Purpose |
|---|---|
| `main.py` | Training and evaluation of the classifier (saves `best_model.h5`) |
| `ingestion.py` | Chunks the knowledge base (`skincancer.xlsx`) and loads it into the Pinecone index |
| `predict.py` | Streamlit app: classify an uploaded image, then explain the result with RAG |
| `chatbot_rag.py` | Streamlit chatbot (RAG only) |
| `test.py` | Extended Streamlit interface |
| `retrieval.py` | Quick retrieval check against the index |
| `Result/` | Training curves and confusion matrices |

## Setup

API keys are read from environment variables, never from the code. Copy `.env.example` and set your own keys:

```bash
# Linux / macOS
export PINECONE_API_KEY=...
export GOOGLE_API_KEY=...

# Windows PowerShell
$env:PINECONE_API_KEY="..."
$env:GOOGLE_API_KEY="..."
```

Install the dependencies (TensorFlow, Streamlit, pinecone, langchain-google-genai, pandas, scikit-learn), put the trained weights `best_model.h5` next to `predict.py`, then run:

```bash
streamlit run predict.py
```

The model weights and the HAM10000 images are not included in this repository.

> Educational project. It does not replace a diagnosis by a dermatologist.
