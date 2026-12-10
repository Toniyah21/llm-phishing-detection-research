# Improving LLM Explainability for Phishing Detection Using Prompt Engineering

## Project Overview
This senior research project explores how different prompt engineering strategies influence the classification performance and explanation quality of large language models (LLMs) in phishing detection.

Completed at Southern Illinois University Carbondale, Fall 2026.

## Research Objectives
- Evaluate LLM performance in phishing email detection.
- Compare three prompt engineering strategies.
- Assess the clarity, correctness, completeness, and usefulness of AI-generated explanations.
- Identify limitations of AI-assisted phishing detection.

## Technologies and Tools
- Python
- Linux (AlmaLinux)
- Qwen2.5-3B-Instruct
- Mistral-7B-Instruct-v0.3
- PyTorch
- Hugging Face Transformers
- SSH and VPN
- GPU Computing
- Microsoft Excel
- Pandas

## Research Methodology
- Selected 500 emails from a dataset containing 82,486 records.
- Tested 250 legitimate and 250 phishing/spam emails.
- Implemented three prompt engineering strategies:
  - Prompt A: Baseline
  - Prompt B: Role-Based
  - Prompt C: Structured Analysis
- Automated the generation of 1,500 LLM responses.
- Automated 1,500 evaluations using a second LLM.
- Manually reviewed 212 flagged classifications to validate label extraction.

## Research Results

| Prompt Strategy | Classification Accuracy | Explanation Score |
|---|---:|---:|
| A - Baseline | 63.0% | 3.704/5 |
| B - Role-Based | 54.6% | 3.577/5 |
| C - Structured Analysis | 66.4% | 3.810/5 |

Classification accuracy represents agreement with dataset labels. Explanation scores were generated using an automated LLM evaluator.

## Key Findings
Structured prompting achieved the highest classification accuracy and explanation quality in this experiment. However, false positives remained a significant limitation, demonstrating that prompt engineering alone cannot guarantee reliable phishing detection.

## Technical Skills Demonstrated
- Cybersecurity research
- Phishing detection and analysis
- Prompt engineering
- Python automation
- Linux server administration fundamentals
- LLM configuration and evaluation
- Data validation and analysis
- Technical documentation and troubleshooting

## Dataset and Models
- [Kaggle Phishing Email Dataset](https://www.kaggle.com/datasets/naserabdullahalam/phishing-email-dataset)
- [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
- [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3)

## Author
**Toniyah Holmes**

B.S. Cybersecurity and Information Technology

Southern Illinois University Carbondale

December 2026

Faculty Technical Supervisor: Professor Chuxiong Wu


## Environment and Setup

This research was conducted using Python 3.9.25 on an AlmaLinux GPU server.

The scripts require:
- Python dependencies listed in requirements.txt
- A CUDA-compatible GPU
- Qwen model stored in models/qwen2.5-3b
- Mistral model stored in models/mistral-7b
- A prepared dataset at email_dataset/test_sample_500.csv

The final analysis also requires manually verified classification results.

Raw email data, model weights, and detailed research outputs are intentionally excluded from this public repository for privacy and storage.

This repository showcases my academic research experiment rather than a production-ready phishing detection application.
