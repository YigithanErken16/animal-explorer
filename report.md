---
title: "Animal Explorer: Vision Classification, RAG and LangGraph Agents"
subtitle: "CSE 3123 Mathematical Methods in Artificial Intelligence: Technical Report"
author: "Yiğithan Erken – 230316060"
date: "December 2026"
---

# 1. Overview

Animal Explorer is an agent that receives an animal image, classifies it into one of 10 categories, retrieves supporting passages from a vector database, and writes a report grounded only in the retrieved passages. It has three components:

1. **Computer vision:** an ImageNet-pretrained ResNet18 fine-tuned on Animals-10 (PyTorch).
2. **Retrieval:** the provided knowledge base (60 passages, 10 animals × 6 topics) embedded with `all-MiniLM-L6-v2` and stored in a persistent ChromaDB collection.
3. **Agent:** a LangGraph `StateGraph` with two conditional decisions (classification confidence and evidence quality), a bounded retry loop and template-based report generation, traced with LangSmith.

Everything runs locally. No paid model API is used.

**Environment:** Windows 11, Python 3.12.10, PyTorch 2.11.0 + CUDA 12.8, NVIDIA RTX 4060 Laptop GPU (8 GB).

# 2. Dataset preparation

Animals-10 (Rapidata, Hugging Face) contains 23,554 images in 10 classes. All randomness uses seed 42 (Python, NumPy, PyTorch, CUDA, DataLoader workers). `cudnn.deterministic` is enabled.

The data was split with stratified random splitting (`random_state=42`). First 70% was taken as training data, then the remaining 30% was split equally into validation and test sets. The subsets are verified to be mutually exclusive and their indices are saved in `data/`.

| | Train | Validation | Test | Total |
|---|---|---|---|---|
| Images | 16,487 | 3,533 | 3,534 | 23,554 |

The dataset is imbalanced: Dog (4,811) and Spider (4,340) are the largest classes, Elephant (1,037) and Cat (1,199) the smallest. For this reason we report macro-averaged metrics, which weight every class equally.

# 3. Image classification

## 3.1 Method

We use transfer learning. The torchvision ResNet18 with ImageNet1K_V1 weights is loaded, its final fully connected layer is replaced by a 10-way linear layer, and all layers are fine-tuned.

**Augmentation** is applied only to the training set: RandomResizedCrop (scale 0.7–1.0, 224 px), horizontal flip, ±15° rotation and color jitter (0.2). Validation and test images are resized to 256 and center-cropped to 224. All images are normalized with ImageNet statistics.

| Parameter | Value |
|---|---|
| Architecture | ResNet18, all layers trained |
| Loss / optimizer | CrossEntropyLoss / Adam (weight decay 1e-4) |
| Batch size / resolution | 32 / 224×224 |
| Learning rate / epochs | 1e-4 / 10 (run 2, selected) |
| Mixed precision | yes (CUDA autocast) |
| Model selection | checkpoint with the best validation accuracy |

## 3.2 Experiments and model selection

Two runs were compared using **validation accuracy only**:

| Run | Learning rate | Epochs | Best epoch | Val acc | Test acc | Test macro F1 |
|---|---|---|---|---|---|---|
| 1 | 1e-3 | 5 | 4 | 0.891 | 0.892 | 0.882 |
| 2 | 1e-4 | 10 | 3 | **0.970** | 0.967 | 0.964 |

In run 1 the validation accuracy dropped at epoch 3 (0.836 → 0.809) before recovering. We interpreted this as a learning rate that was too large for a pretrained network: the large updates distort the pretrained features. Reducing the learning rate tenfold improved validation accuracy by about 8 points, so run 2 was selected. (Test numbers are shown for completeness. They were not used for the choice.)

![Run 2 training and validation curves](results/training_curves.png){width=95%}

In run 2, training loss keeps decreasing for all 10 epochs (0.276 → 0.040) while validation loss is lowest at epoch 3 (0.100) and then rises to 0.160. This is the classic sign of overfitting after epoch 3. Because the checkpoint is saved only when validation accuracy improves, the selected model is the epoch-3 model, and later overfitting does not affect it.

## 3.3 Results

| Split | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Train (no augmentation) | 0.990 | 0.989 | 0.988 | 0.989 |
| Validation | 0.970 | 0.968 | 0.961 | 0.965 |
| Test | 0.967 | 0.969 | 0.959 | 0.964 |

**Train vs. validation vs. test.** Training performance is the highest because the model has fitted these images. The ~2-point gap to validation shows mild overfitting. Validation performance was used to choose the learning rate and the epoch, so it is slightly optimistic. The test set was never used for any decision. The test score (0.967) is very close to validation (0.970), which shows that our selection generalizes and did not overfit to the validation set.

![Confusion matrix on the test set](results/confusion_matrix.png){width=62%}

Per class, Spider is best (F1 0.985) and Cow (0.935) and Sheep (0.942) are weakest. Cat has the lowest recall (0.922). The most frequent confusions are Cow→Horse (8), Sheep→Cow (7), Squirrel→Dog (7), Dog→Cow, Butterfly→Spider, Dog→Horse and Cat→Dog (6 each): visually similar mammals in farm or domestic scenes, and the two small arthropod classes.

# 4. Knowledge base and vector database

The JSONL version of the knowledge base is used as the only ingestion source, so the PDF and TXT versions are not indexed as duplicates. Each of the 60 records becomes one ChromaDB document. The document text is embedded with `sentence-transformers/all-MiniLM-L6-v2`. The metadata keeps `record_id`, `animal_label`, `topic`, classification, scope note, sources and source document. The collection uses cosine distance and is persisted in `chroma_db/`, so it is loaded without rebuilding.

`retrieve(animal_label, k, filter_by_animal)` builds a query from the predicted label that names every report section (e.g. *"Elephant: general description and physical characteristics, habitat, diet, behavior, life cycle, and interesting facts"*). Optionally it restricts the search to that animal with a metadata filter. It returns record IDs, topics, texts, sources, distances and similarities (1 − cosine distance).

**Top-k experiment** (averages over the 10 animals):

| k | Animal filter | Returned | Precision (correct animal) | Topic coverage | Mean similarity |
|---|---|---|---|---|---|
| 3 | no / yes | 3 | 1.00 | 0.50 | 0.651 |
| 6 | no / yes | 6 | 1.00 | 1.00 | 0.612 |
| 10 | no | 10 | 0.60 | 1.00 | 0.518 |
| 10 | yes | 6 | 1.00 | 1.00 | 0.612 |

- **k=3** is always precise but covers only half of the topics, typically habitat, identification and diet. A report would miss behavior and facts.
- **k=6** retrieves exactly the six topics of the correct animal for every class. It is the best setting.
- **k=10 without a filter** adds passages from semantically similar animals once the six relevant ones are exhausted: Cat→Dog, Cow→Horse/Sheep/Elephant, Spider→Butterfly, Squirrel→Chicken. The animal filter prevents this regardless of k.
- For an animal that is not in the knowledge base (Zebra), the filtered search returns nothing. The unfiltered best match (Horse) has similarity ≈ 0.37, compared with 0.57–0.74 for real matches. This gap guided the evidence threshold of the agent (0.45).

The agent uses **k=6 with the animal filter**.

# 5. LangGraph agent

## 5.1 State

The shared `AgentState` (a `TypedDict`) holds:

- the input image path and the thresholds;
- the predicted class, its confidence, the top-3 predictions and the prediction status;
- the retrieval attempts, mode and queries;
- the retrieved and the relevant documents, and the evidence status;
- the final report and the run status;
- accumulating lists (`warnings`, `errors`, `node_history`, `timings`) that use an `operator.add` reducer, so each node appends instead of overwriting.

## 5.2 Workflow

![Compiled LangGraph workflow](results/langgraph_workflow.png){width=30%}

| Node | Responsibility |
|---|---|
| `classify_image` | ResNet18 inference: label, confidence, top-3. Errors (missing or corrupt file) are written to state, not raised. |
| `check_prediction` | confidence ≥ 0.70 → *confident*, otherwise *uncertain*. Failed classification → *error*. |
| `handle_uncertain` | (extra node) adds an explicit low-confidence warning with the top-3 candidates. |
| `retrieve_information` | Attempt 1: filtered general query (k=6). Attempt 2 (fallback): six narrower topic queries, results restricted to the predicted animal. |
| `check_evidence` | Counts passages of the predicted animal with similarity ≥ 0.45. At least 3 → *sufficient*. |
| `generate_report` | Python template. Uses only retrieved passages and cites their record IDs. |
| `finish` | Sets the final status (*completed*, *completed_with_warnings*, *failed*) and total time. |

**Conditional decisions.**

1. `check_prediction` routes to `retrieve_information` (*confident*), `handle_uncertain` (*uncertain*) or directly to `generate_report` (*error*). An uncertain result is never presented as reliable: the report opens with a warning and lists the alternatives.
2. `check_evidence` routes to `generate_report` (*sufficient*), back to `retrieve_information` (*retry*) or to `generate_report` with an "insufficient evidence" notice (*give up*).

**Boundedness.** The only cycle (`check_evidence → retrieve_information`) is limited by `MAX_RETRIEVAL_ATTEMPTS = 2`. After the second attempt the agent always proceeds to the report.

The graph is built in `build_graph()`, compiled with `graph.compile()` in `compile_app()` and run through `main.py`. The diagram is exported with `draw_mermaid()` / `draw_mermaid_png()`. No checkpointer is used, so runtime state is not persisted between runs.

## 5.3 Report

Each report contains:

- **Animal Identification:** predicted animal, confidence and top-3 predictions.
- **Retrieved Animal Information:** general description, habitat, diet, behavior, life cycle and interesting facts. Each paragraph comes from one passage and ends with its record ID.
- **Evidence:** a table of record ID, topic, similarity and sources.
- **System Information:** classification status, retrieval status and attempts, the executed path and all warnings.

Because the text is taken verbatim from retrieved passages, the report cannot introduce unsupported claims. Seven reports covering different situations are in `results/sample_reports/`, and all 37 evaluation reports are in `results/agent_evaluation/reports/`.

## 5.4 Bonus: Gradio interface

`src/app.py` wraps the same compiled graph in a Gradio web interface. The user uploads an image or picks a test-set example. The page shows the top-3 predictions, the executed workflow path, the warnings and the full report. Sliders for the confidence threshold, evidence threshold and top-k make it possible to trigger the uncertain and missing-evidence paths interactively. The models are loaded once at startup, so the per-image latency matches the batch evaluation.

# 6. LangSmith tracing and debugging

Tracing is enabled through environment variables loaded from `.env` (`LANGSMITH_TRACING`, `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`). The key is never in the source code. Every run gets a descriptive name (`animal_explorer:<image>`), tags (e.g. `success`, `uncertain`, `eval`) and its thresholds as metadata. Five traces are provided in `results/langsmith_traces/`:

| Trace | Image | Observed path | Time |
|---|---|---|---|
| Success | 12413 Elephant (100%) | standard path, 6/6 passages | 17.2 s* |
| Uncertain | 4051 Chicken → Horse (25.5%) | via `handle_uncertain` | 4.0 s |
| Incorrect | 1435 Butterfly → Spider (99%) | standard path, no warning | 4.1 s |
| Fallback recovered | 12413, evidence threshold 0.68 | retrieve ×2, sufficient on attempt 2 | 3.9 s |
| Missing evidence | 12413, evidence threshold 0.80 | retrieve ×2, insufficient → notice | 4.1 s |

\* first run, includes downloading and caching the embedding model.

**What the traces showed.**

- **Bottleneck.** `retrieve_information` dominated latency (16.6 s on the first run, ~3.5 s afterwards), while classification took ~0.4 s. The second retrieval within the same run took only 0.04 s. So the cost is loading the embedding model in each new process, not the search itself. In the batch evaluation (one process), the per-image time drops to 0.03 s.
- **Routing.** Both routing functions appear as separate child runs, so each decision can be inspected.
- **A bug found through the trace state.** The state of the *missing evidence* trace showed the habitat passage with similarity 0.60 after the topic fallback. However, a direct "Elephant habitat" query gives ≈ 0.75. The cause: the fallback kept the first occurrence of a passage returned by several topic queries, not the best one. As a result, the original "fallback" trace had in fact not recovered. After the fix (keep the maximum similarity per passage), the fallback finds 3 passages ≥ 0.68 (0.75, 0.74, 0.70) and recovers as intended. The trace was re-recorded.
- **Limitation made visible.** The *incorrect* trace is indistinguishable from a successful one. The system cannot detect a confident misclassification by itself (Section 8).

Two smaller issues were found by comparing the agent's outputs with `evaluate.py`. Test images were first saved as JPEG, which slightly changed pixels and flipped predictions on borderline images, so they are now saved as lossless PNG. `evaluate.py` uses fp16 autocast while single-image inference uses fp32, which can still cause tiny confidence differences.

# 7. End-to-end evaluation

`evaluate_agent.py` runs the compiled graph on three groups of held-out test images (seed 42):

- **random:** 3 images per class (30 images, all 10 classes);
- **hard:** the 3 lowest-confidence and the 2 most confident misclassified test images;
- **evidence:** one Elephant image with evidence thresholds 0.68 and 0.80.

Transition correctness is checked automatically. The executed path must equal the path implied by the state: `handle_uncertain` is present if and only if confidence < 0.70, retrieval runs at most twice, and the number of "insufficient" warnings must match the final evidence decision.

| Metric | Value |
|---|---|
| Classification accuracy (random, n=30) | 0.90 (27/30) |
| Classification accuracy (random + hard, n=35) | 0.77 |
| Retrieved passages belonging to the *true* animal (random) | 0.90 |
| Report completeness (sections filled, random) | 1.00 |
| Correct workflow transitions | 37/37 |
| Misclassifications flagged as uncertain | 4/8 |
| Correct predictions wrongly flagged as uncertain | 0/27 |
| Evidence test, threshold 0.68 | 2 attempts → sufficient (3 passages) |
| Evidence test, threshold 0.80 | 2 attempts → insufficient (0 passages) |
| Time: first run / mean of the rest / median | 3.87 s / 0.032 s / 0.030 s |

The 0.90 accuracy on 30 images is lower than the 0.967 on the full test set. With n=30 each error moves accuracy by 3.3 points, so 3 errors are consistent with the full-test accuracy. The 37 runs also produced 37 traces in LangSmith (tag `eval`).

**Successful behavior.**

1. *Confident and correct* (e.g. 5338 Chicken, 100%): standard path, 6/6 passages of the correct animal, complete report without warnings. This is the behavior on the large majority of images.
2. *Uncertain prediction handled explicitly* (2006 Cat → Dog, 67%): the model is wrong but not confident. The report opens with a reliability warning and lists the top-3 candidates, including the true class. The user is not misled.
3. *Controlled fallback* (12804 Elephant, threshold 0.68): the general query yields only 1 relevant passage. The topic-wise fallback yields 3, and a report is produced. The cycle is bounded and useful.

**Limitations and failures.**

1. *Confident misclassification* (1435 Butterfly → Spider, 99%; 2695 Cat → Dog, 99%): no warning is raised. The report is internally consistent but describes the wrong animal. The evidence check cannot detect this, because the passages agree with the predicted label.
2. *Just above the threshold* (14109 Horse → Dog, 70.4%; 13306 Elephant → Horse, 89.5%): a fixed threshold misses errors with moderately high confidence. On the full test set the 0.70 threshold flags 65 of the 116 errors, but also 77 of the 3,418 correct predictions. A threshold of 0.90 would flag 99 errors but 214 correct predictions.
3. *Missing evidence and open-set inputs* (threshold 0.80): the agent behaves honestly ("sufficient evidence was not available") but gives the user no information. More importantly, real missing evidence can only occur if the knowledge base is incomplete. An image of an animal outside the 10 classes (e.g. a zebra) would be mapped to a known class, probably Horse, and would pass the evidence check. The system does not know what it does not know.

**How classification errors affect retrieval and reports.** The retrieval relevance with respect to the true animal (0.90) equals the classification accuracy (0.90). Retrieval itself made no error: when the label is right all six passages are right, and when it is wrong all six are about the wrong animal, because of the animal filter. Errors therefore propagate unchanged from the classifier to the final report. The confidence check is the only safeguard, and it works only when the model is uncertain about its own mistake.

# 8. Limitations and possible improvements

- **Calibration and thresholds:** temperature scaling or per-class thresholds instead of one fixed 0.70. These must be tuned on the validation set.
- **Detecting confident errors:** an ensemble of two vision models, or an image–text consistency check (e.g. CLIP similarity between the image and the retrieved passages), or human-in-the-loop confirmation for low-margin cases.
- **Open-set recognition:** an "unknown animal" option based on confidence, energy scores or embedding distance.
- **Evidence check:** it currently measures query–passage similarity, which is high for any passage of the predicted animal. It cannot judge whether the evidence fits the *image*.
- **Small evaluation sample:** 30 random images give a wide confidence interval. The full-test classifier metrics are more reliable for accuracy.
- **Reports:** template reports are faithful but rigid. A local LLM could produce more fluent text but would need a grounding check.

# 9. Lessons learned

- With pretrained models, a small learning rate matters more than many epochs. 1e-4 vs. 1e-3 gave +8 points, and the best epoch was 3 of 10.
- Saving the checkpoint by validation accuracy is a cheap and effective guard against overfitting.
- A metadata filter makes retrieval robust to the choice of k. Without it, larger k mixes in semantically similar animals.
- Tracing is most useful for reading the **state**, not only the node order. The fallback bug was visible only in the similarities stored in the trace.
- Small preprocessing differences (JPEG re-encoding, fp16 vs. fp32) can change predictions on borderline images. Evaluation and inference should use identical inputs.
- In a pipeline, the weakest component bounds the whole system. Here every end-to-end error originated in the classifier.

# References

- Rapidata, *Animals-10* dataset. https://huggingface.co/datasets/Rapidata/Animals-10
- K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. (torchvision ResNet18 ImageNet weights)
- N. Reimers, I. Gurevych. *Sentence-BERT.* EMNLP 2019. Model: `sentence-transformers/all-MiniLM-L6-v2`.
- Animal Explorer Knowledge Base v1.0, provided with the assignment (per-passage sources in the metadata).
- PyTorch, torchvision, Hugging Face Datasets, scikit-learn, ChromaDB, LangGraph, LangSmith documentation.
