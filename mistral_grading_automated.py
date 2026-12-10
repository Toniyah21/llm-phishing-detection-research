
import os
import csv
import json
import re
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# File locations
model_path = "models/mistral-7b"
results_path = "automated_results_500.csv"
emails_path = "email_dataset/test_sample_500.csv"
output_path = "mistral_evaluations.csv"

# Use 3 for the pilot; change to None for all 1500
test_limit = None

# Load data
results = pd.read_csv(results_path)
emails = pd.read_csv(emails_path)

print("Total Qwen responses:", len(results), flush=True)

# Output columns
fields = [
    "email_id", "prompt_strategy",
    "clarity", "correctness",
    "completeness", "usefulness",
    "comments", "raw_evaluation", "evaluation_status"
]

# Resume previously completed evaluations
completed = set()

if os.path.exists(output_path):
    with open(output_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["evaluation_status"] == "valid":
                completed.add(
                    (int(row["email_id"]), row["prompt_strategy"])
                )
else:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

# Load Mistral
print("Loading Mistral...", flush=True)

tokenizer = AutoTokenizer.from_pretrained(model_path)

model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16,
    device_map="auto"
)
model.eval()

rubric = """
You are evaluating an AI-generated phishing detection explanation.

Score each criterion from 1 to 5:
1 = Very poor
2 = Poor
3 = Average
4 = Good
5 = Excellent

Clarity: Is the explanation understandable and organized?
Correctness: Is the classification accurate and supported by the email?
Completeness: Does it identify the relevant phishing indicators?
Usefulness: Would the explanation help someone recognize phishing?

Use the original email and dataset label as references.
The dataset's label 1 may include general spam, not only phishing.
Do not assume every spam email is necessarily phishing.

Return ONLY valid JSON:
{
  "clarity": 1,
  "correctness": 1,
  "completeness": 1,
  "usefulness": 1,
  "comments": "Brief explanation of scores"
}
"""

def parse_evaluation(text):
    try:
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None

        scores = json.loads(match.group(0))

        required = [
            "clarity", "correctness",
            "completeness", "usefulness"
        ]

        for key in required:
            value = scores.get(key)
            if (
                not isinstance(value, int)
                or isinstance(value, bool)
                or not 1 <= value <= 5
            ):
                return None

        return scores

    except (json.JSONDecodeError, TypeError):
        return None

# Start automated grading
with open(output_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)

    subset = results.head(test_limit) if test_limit else results

    for index, row in subset.iterrows():
        email_id = int(row["email_id"])
        strategy = str(row["prompt_strategy"])

        if (email_id, strategy) in completed:
            continue

        email = str(emails.iloc[email_id]["text_combined"])
        actual_label = (
            "phishing/spam"
            if int(row["actual_label"]) == 1
            else "legitimate"
        )

        prompt = f"""
{rubric}

Original email:
{email[:10000]}

Dataset label: {actual_label}
Qwen prompt strategy: {strategy}
Qwen predicted label: {row['predicted_label']}

Qwen response:
{str(row['model_response'])[:10000]}
"""

        messages = [{"role": "user", "content": prompt}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        inputs = tokenizer(
            formatted,
            return_tensors="pt",
            truncation=True,
            max_length=6000
        ).to(model.device)

        print(
            f"Evaluating response {index + 1}/{len(results)}",
            flush=True
        )

        try:
            with torch.no_grad():
                output = model.generate(
                    **inputs,
                    max_new_tokens=350,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )

            response = tokenizer.decode(
                output[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            scores = parse_evaluation(response)

            if scores:
                status = "valid"
            else:
                status = "invalid"
                scores = {}

            writer.writerow({
                "email_id": email_id,
                "prompt_strategy": strategy,
                "clarity": scores.get("clarity", ""),
                "correctness": scores.get("correctness", ""),
                "completeness": scores.get("completeness", ""),
                "usefulness": scores.get("usefulness", ""),
                "comments": scores.get("comments", ""),
                "raw_evaluation": response,
                "evaluation_status": status
            })

            f.flush()

            if status == "valid":
                completed.add((email_id, strategy))

        except Exception as e:
            print("Error:", str(e), flush=True)
            writer.writerow({
                "email_id": email_id,
                "prompt_strategy": strategy,
                "clarity": "",
                "correctness": "",
                "completeness": "",
                "usefulness": "",
                "comments": str(e),
                "raw_evaluation": "",
                "evaluation_status": "error"
            })
            f.flush()

print("Mistral automated grading finished!", flush=True)
