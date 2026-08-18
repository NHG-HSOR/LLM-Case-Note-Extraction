# Agentic AI for Code Status Extraction from Clinical Notes: A Cross-Model Evaluation

[![License: MIT](https://img.shields.org/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.org/badge/python-3.10+-green.svg)](https://www.python.org/)
[![Local LLM Inference](https://img.shields.org/badge/Inference-Local%20%2F%20Ollama%20%2F%20vLLM%20%2F%20LMStudio-orange)](https://vllm.ai/)

Official repository for **"Agentic AI for Code Status Extraction from Clinical Notes: A Cross-Model Comparison of Single Agent, Reflective Agent, and Multi-Agent Extractor-Reviewer System"**.

This project provides end-to-end Python pipelines to extract structured code status—**Do Not Resuscitate (DNR)**, **Do Not Intubate (DNI)**, and **Comfort Measures Only (CMO)**—from de-identified clinical discharge summaries using locally deployed Open-Source Large Language Models (LLMs), evaluating single-agent versus complex multi-agent architectures.

---

## 📌 Key Findings & Architecture Overview

Our benchmark evaluates **3 agentic architectural configurations** across **4 open-source LLMs** (DeepSeek-R1-Distill-LLaMA-8B, GPT-OSS-20B, MedGemma-27B-IT, and Qwen3.5-27B):

1. **Single Extractor Agent:** Extracts target code status directly using structured zero-shot / few-shot clinical guidelines.
2. **Reflective Agent:** A single agent performing initial extraction followed by a self-verification and self-correction reasoning step.
3. **Multi-Agent Extractor-Reviewer System:** A two-stage pipeline where an Extractor Agent generates candidate claims and a secondary Reviewer Agent verifies evidence existence, authority, and temporal recency against clinical notes.

> **Key Conclusion:** For capable open-weights models (>20B parameters), **Single Extractor architectures achieve equivalent or superior clinical accuracy** compared to multi-agent reviewer systems while reducing computational token costs by **~50%** and processing latency by half. Multi-agent review mechanisms primarily benefit smaller, distilled models (e.g., 8B parameters) exhibiting a *capability threshold effect*.

---

## 📂 Repository Structure

```text
.
├── study_code_status_LLMs.py   # Main inference pipeline running local LLMs across agentic configurations
├── study_evaluation_cNote.py   # Statistical evaluation script (F1-score, Precision, Recall, Cohen's κ, McNemar's test)
├── prompts/                    # System prompts and clinical guideline templates (Appendices B.1-B.3)
│   ├── extractor_agent_prompt.txt
│   ├── reflective_agent_prompt.txt
│   └── reviewer_agent_prompt.txt
├── data/                       # Directory for input clinical notes (e.g., MIMIC-IV-Note discharge summaries)
└── results/                    # Output directory for raw model predictions and performance summary metrics

⚙️ Installation & Prerequisites1. RequirementsPython: ^3.10Local Inference Server: vLLM, Ollama, or LM Studio (providing an OpenAI-compatible API endpoint on local GPU nodes).Data Access: De-identified clinical discharge notes (e.g., MIMIC-IV-Note via PhysioNet credentialed access).2. Environment SetupBash# Clone the repository
git clone [https://github.com/your-username/code-status-agentic-ai.git](https://github.com/your-username/code-status-agentic-ai.git)
cd code-status-agentic-ai

# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required packages
pip install openai pandas numpy scikit-learn scipy tqdm pydantic

🚀 Execution Guide
Step 1: Run the Extraction Pipelinestudy_code_status_LLMs.py executes structured code status extraction across local models and saves outputs (including extraction claims, reasoning, and token latency) into results/.Make sure your local inference server (e.g., vLLM or LM Studio on http://localhost:1234/v1) is active before running:Bashpython study_code_status_LLMs.py \
  --input_data "data/discharge_summaries.csv" \
  --output_dir "results/" \
  --models "deepseek-r1-distill-llama-8b" "gpt-oss-20b" "medgemma-27b-it" "qwen3.5-27b" \
  --architectures "single" "reflective" "multi_agent"

Step 2: Statistical Performance Evaluationstudy_evaluation_cNote.py ingests the JSON/CSV predictions generated in Step 1, compares them against human-physician adjudicated ground truth labels, and outputs statistical evaluation matrices.Bashpython study_evaluation_cNote.py \
  --predictions_dir "results/" \
  --ground_truth "data/ground_truth_adjudicated.csv" \
  --export_tables

Metrics Calculated:
Extraction Performance: Precision, Recall, Sensitivity, Specificity, Positive Predictive Value (PPV), $F_1$-score, and Cohen's Kappa ($\kappa$).
Statistical Significance: Pairwise McNemar’s tests comparing Single Agent vs. Reflective / Multi-Agent setups.
Efficiency Analysis: Mean token consumption per document and average processing latency per architecture.

🛠 Model Deployment & Data GovernanceAll experiments in this repository were designed to run strictly on local hardware endpoints without making calls to third-party public APIs (e.g., OpenAI, Anthropic), satisfying institutional data governance policies and the PhysioNet Data Use Agreement for MIMIC-IV data.
