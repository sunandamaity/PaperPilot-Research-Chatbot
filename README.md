# PaperPilot — Research Paper RAG Chatbot (Streamlit)

A Streamlit deployment of the supplied Research Paper RAG Chatbot.

## Architecture retained
- PDF extraction: PyPDF
- Chunking: RecursiveCharacterTextSplitter
- Embeddings: `BAAI/bge-small-en-v1.5`
- Vector database: FAISS
- LLM: Azure OpenAI
- Evaluation: Retrieval Hit Rate@K + LLM-as-a-Judge (correctness, faithfulness, relevance)

## 1. Setup
Use Python 3.10 or 3.11 (recommended).

```bash
python -m venv .venv
```

Activate it:

**Windows**
```bash
.venv\\Scripts\\activate
```

**macOS / Linux**
```bash
source .venv/bin/activate
```

Install:
```bash
pip install -r requirements.txt
```

## 2. Configure Azure OpenAI
Create `.streamlit/secrets.toml`:

```toml
AZURE_OPENAI_API_KEY = "your-azure-openai-api-key"
AZURE_OPENAI_ENDPOINT = "https://your-resource-name.openai.azure.com/"
AZURE_OPENAI_API_VERSION = "your-supported-api-version"
AZURE_OPENAI_DEPLOYMENT = "gpt-5.3-chat"
```

Use your actual Azure deployment name; it is not necessarily the base model name. Alternatively, set the same values as environment variables. Do not commit secrets.toml or expose API keys.

## 3. Run locally
```bash
streamlit run app.py
```
Open the local URL printed in the terminal, usually `http://localhost:8501`.

## 4. Deploy to Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `README.md` to GitHub.
2. Create an app in Streamlit Community Cloud and select `app.py`.
3. Add the four Azure settings under **App settings → Secrets**.
4. Deploy.

For confidential papers, use an appropriately secured hosting environment and review organizational data-handling rules.

## 5. Workflow
1. Open **Document Library** and upload one or more PDFs.
2. Click **Process & Build FAISS Index**.
3. Open **Research Assistant** and ask questions.
4. Expand citations or Retrieval Explorer to inspect evidence chunks.
5. Open **Evaluation Lab** to generate test questions and run evaluation.

## Notes
- This uses Streamlit instead of Gradio and Streamlit secrets/environment variables instead of Colab `userdata`.
- Original chunk size (1000), overlap (150), Top-K default (5), embedding model, grounded prompt, metadata citations and evaluation approach are retained.
- PyPDF text extraction does not perform OCR. Scanned/image-only PDFs may return no text.
- The active FAISS index is held in Streamlit session state and a local copy is saved to `./research_paper_faiss`. Cloud disk may be ephemeral; re-index after restart unless persistent storage is configured.
- LLM-as-a-Judge scores are estimates, not ground-truth labels.
- Depending on your Azure deployment/API version, generation parameters may need to match the deployment's supported settings.
