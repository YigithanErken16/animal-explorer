# Animal Explorer: Vision Classification, RAG and LangGraph Agents

CSE 3123 Mathematical Methods in Artificial Intelligence, homework project.

Animal Explorer is an AI agent that takes an animal image, classifies it with a fine-tuned ResNet18, retrieves relevant passages from a ChromaDB knowledge base, and generates a grounded report. The workflow is orchestrated with a LangGraph `StateGraph` and traced with LangSmith. No paid model APIs are used.

```
classify_image -> check_prediction --confident------------------------> retrieve_information -> check_evidence --sufficient--> generate_report -> finish
                                   --uncertain--> handle_uncertain --/                                          --retry (max 1)--> retrieve_information
                                   --error------------------------------------------------------> generate_report  --give_up------> generate_report
```

The exported diagram is in [`results/langgraph_workflow.png`](results/langgraph_workflow.png) (Mermaid source: [`results/langgraph_workflow.mmd`](results/langgraph_workflow.mmd)).

## Results at a glance

| Component | Result |
|---|---|
| Classifier (ResNet18, test set, 3,534 images) | Accuracy 0.967, macro precision 0.969, macro recall 0.959, macro F1 0.964 |
| Retrieval (k=6, animal filter) | Precision 1.00, topic coverage 6/6 for all 10 animals |
| End-to-end agent (30 random test images, 10 classes) | Accuracy 0.90, report completeness 1.00, correct transitions 37/37 runs |
| Latency | ~3.9 s first run (model loading), ~0.03 s per image afterwards |

Details are in [`report.pdf`](report.pdf).

## Project structure

```
animal-explorer/
├── README.md
├── report.pdf / report.md         # technical report (PDF + editable source)
├── requirements.txt
├── .env.example                   # LangSmith settings template (copy to .env)
├── src/
│   ├── utils.py                   # seed (42), paths
│   ├── prepare_data.py            # download Animals-10, 70/15/15 stratified split
│   ├── data.py                    # transforms (augmentation on train only), Dataset, DataLoaders
│   ├── model.py                   # ResNet18 with 10-class head, checkpoint loading
│   ├── train.py                   # fine-tuning, best checkpoint by validation accuracy
│   ├── evaluate.py                # test metrics, confusion matrix, per-image predictions
│   ├── classify.py                # inference: image -> (label, confidence, top-3)
│   ├── build_vector_db.py         # JSONL knowledge base -> persistent ChromaDB
│   ├── retrieve.py                # semantic search + top-k experiment
│   ├── agent.py                   # LangGraph StateGraph, nodes, routing, compile, diagram export
│   ├── main.py                    # entry point: run the agent on an image
│   ├── evaluate_agent.py          # end-to-end evaluation on test images
│   └── app.py                     # bonus: Gradio web interface
├── knowledge_base/
│   └── animal_explorer_knowledge_base.jsonl
├── data/                          # split indices (generated, kept for reproducibility)
├── models/
│   └── best_model.pth             # selected checkpoint (~45 MB)
└── results/
    ├── training_curves.png, confusion_matrix.png, metrics.json, ...
    ├── langgraph_workflow.png / .mmd
    ├── retrieval_experiment.csv
    ├── langsmith_traces/          # LangSmith trace screenshots
    ├── agent_evaluation/          # end-to-end evaluation results and all reports
    ├── sample_reports/            # selected generated animal reports
    └── experiments/               # first training run (kept for comparison)
```

## Installation

Tested on Windows 11, Python 3.12.10, PyTorch 2.11.0 (CUDA 12.8), NVIDIA RTX 4060 Laptop GPU (8 GB). A GPU is recommended for training. Inference and the agent also run on CPU.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate

# 1) PyTorch with CUDA (pick the index URL matching your CUDA version, or omit it for CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) Everything else
pip install -r requirements.txt
```

Python 3.10 to 3.12 is recommended. Some dependencies may not yet support newer versions.

### LangSmith (optional for running, required for tracing)

```bash
cp .env.example .env      # Windows: copy .env.example .env
```

Set `LANGSMITH_API_KEY` in `.env` (free account at smith.langchain.com). With `LANGSMITH_TRACING=true`, every agent run is traced to the `animal-explorer` project automatically. `.env` is git-ignored, so no API key is stored in the source code.

## Running the pipeline

All commands are run from the `animal-explorer/` folder.

| Step | Command | Output |
|---|---|---|
| 1. Data split | `python src/prepare_data.py` | `data/split_indices.json`, `split_info.csv`, `split_summary.csv` |
| 2. Train | `python src/train.py` | `models/best_model.pth`, `results/training_*.json`, `training_curves.png` |
| 2. Evaluate classifier | `python src/evaluate.py` | `results/metrics.json`, `confusion_matrix.png`, `test_predictions.csv` |
| 3. Build vector DB | `python src/build_vector_db.py` | `chroma_db/` (persistent) |
| 3. Retrieval experiment | `python src/retrieve.py` | `results/retrieval_experiment.csv`, `retrieval_examples.json` |
| 4-5. Agent + diagram | `python src/main.py --export-graph` | `results/langgraph_workflow.png/.mmd` |
| 4. Run agent on an image | `python src/main.py --image path/to/image.jpg` | report printed and saved to `results/sample_reports/` |
| 8. End-to-end evaluation | `python src/evaluate_agent.py` | `results/agent_evaluation/`, `results/sample_reports/` |
| Bonus: web UI | `python src/app.py` | Gradio app at http://127.0.0.1:7860 |

Useful options:

```bash
python src/classify.py path/to/image.jpg                 # classifier only
python src/retrieve.py --animal Elephant -k 6            # single retrieval query
python src/retrieve.py --query "What do spiders eat?" -k 3 --no-filter
python src/main.py --test-index 12413 --tag success      # a test-set image by dataset index
python src/main.py --random-test 5                       # 5 random test images (seed 42)
python src/main.py --test-index 4051 --confidence-threshold 0.7 --evidence-threshold 0.45 --top-k 6
```

### Gradio interface (bonus)

`python src/app.py` opens a browser UI. Upload an image (or pick a test-set example) and press **Analyze**. The same compiled LangGraph agent runs and the page shows the top-3 predictions, the executed workflow path, warnings, and the full report. Sliders for the confidence threshold, evidence threshold and top-k let you trigger the uncertain and missing-evidence paths live. The models are loaded once at startup, so each analysis takes a fraction of a second. Runs are traced to LangSmith with the tag `gradio`.

On Windows, DataLoader workers can fail with `WinError 1455` (paging file too small). The scripts therefore default to `--num-workers 0`.

### Reproducing the LangSmith traces

```bash
python src/main.py --test-index 12413 --tag success                                   # successful run
python src/main.py --test-index 4051  --tag uncertain                                 # low confidence
python src/main.py --test-index 1435  --tag incorrect                                 # confident but wrong
python src/main.py --test-index 12413 --evidence-threshold 0.68 --tag fallback_recovered
python src/main.py --test-index 12413 --evidence-threshold 0.80 --tag missing_evidence
```

Screenshots are in [`results/langsmith_traces/`](results/langsmith_traces/).

## Reproducibility

- **Seed 42** for Python, NumPy, PyTorch, CUDA, DataLoader workers and the split (`src/utils.py`). `cudnn.deterministic=True`, `cudnn.benchmark=False`.
- **Split:** stratified 70/15/15 with `random_state=42`. 70% train first, then the remaining 30% split equally into validation and test. Train 16,487, validation 3,533, test 3,534. Indices are saved in `data/`.
- **Augmentation** (RandomResizedCrop, horizontal flip, ±15° rotation, color jitter) is applied only to the training subset.
- **Model selection** uses validation accuracy only. The test set was used only for final evaluation.
- **Training configuration:** ResNet18 (ImageNet1K_V1 weights), all layers fine-tuned, Adam, lr 1e-4, weight decay 1e-4, batch size 32, CrossEntropyLoss, 224×224 input, 10 epochs, mixed precision. Best epoch: 3 (val acc 0.970). Full record: `results/training_config.json`.
- **Generated, not committed:** the Hugging Face dataset cache and `chroma_db/`. Both are rebuilt by the scripts above.
- Results may differ slightly across hardware and library versions even with a fixed seed.

## Acknowledgements

- **Dataset:** Rapidata / Animals-10, https://huggingface.co/datasets/Rapidata/Animals-10
- **Vision model:** ResNet18 pretrained on ImageNet (He et al., 2016), weights from torchvision.
- **Embedding model:** sentence-transformers/all-MiniLM-L6-v2.
- **Knowledge base:** Animal Explorer Knowledge Base v1.0, provided with the assignment (sources listed per passage).
- **Libraries:** PyTorch, torchvision, Hugging Face Datasets, scikit-learn, ChromaDB, Sentence-Transformers, LangGraph, LangSmith.
