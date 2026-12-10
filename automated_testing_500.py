
import os
import csv
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# Files and model
model_path = "models/qwen2.5-3b"
dataset_path = "email_dataset/test_sample_500.csv"
output_path = "automated_results_500.csv"

# Our three original prompting strategies
prompts = {
    "A": "Analyze the following email. Classify it as either phishing or legitimate and explain why you made that classification.",
    "B": "Act as a cybersecurity analyst specializing in phishing detection. Analyze the following email and classify it as either phishing or legitimate. Explain the indicators that influenced your decision.",
    "C": "Analyze the following email for potential phishing. Examine the sender information, urgency or pressure, suspicious links or attachments, requests for credentials or sensitive information, impersonation, and suspicious language. Classify the email as either phishing or legitimate and explain which indicators support your decision."
}

print("Loading dataset...", flush=True)
df = pd.read_csv(dataset_path).reset_index(drop=True)

print("Loading model...", flush=True)
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    torch_dtype=torch.float16
).to("cuda")
model.eval()

# Prepare output file
fields = ["email_id", "actual_label", "prompt_strategy",
          "predicted_label", "model_response"]

completed = set()

if os.path.exists(output_path):
    with open(output_path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            completed.add((int(row["email_id"]), row["prompt_strategy"]))

else:
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

def extract_label(response):
    import re
    match = re.search(
        r"(?:classification\s*[:\-]\s*|classify it as\s*)(?:\*{0,2})\s*(phishing|legitimate)",
        response, re.IGNORECASE
    )
    if match:
        return match.group(1).lower()
    return "unclear"

# Process each email with all three prompts
with open(output_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fields)

    for email_id, row in df.iterrows():
        email = str(row["text_combined"])
        actual_label = int(row["label"])

        for strategy, instruction in prompts.items():
            if (email_id, strategy) in completed:
                continue

            prompt = instruction + "\n\nEmail: " + email
            messages = [{"role": "user", "content": prompt}]
            text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True
            )

            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=3000
            ).to("cuda")

            print(
                f"Testing email {email_id + 1}/100, Prompt {strategy}",
                flush=True
            )

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=750,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )

            response = tokenizer.decode(
                outputs[0][inputs["input_ids"].shape[1]:],
                skip_special_tokens=True
            )

            writer.writerow({
                "email_id": email_id,
                "actual_label": actual_label,
                "prompt_strategy": strategy,
                "predicted_label": extract_label(response),
                "model_response": response
            })

            f.flush()
            completed.add((email_id, strategy))

print("Automated testing complete!", flush=True)
