import re
import pandas as pd

input_path = "automated_results_500.csv"
output_path = "automated_results_corrected.csv"

df = pd.read_csv(input_path)

def extract_label(response):
    text = str(response)

    # Remove Markdown formatting
    text = re.sub(r"[*_`]", "", text)

    # Search the entire response
    patterns = [
        r"(?:final\s+)?classification\s*(?:is|:|-)\s*(?:a\s+|an\s+)?(phishing|legitimate)\b",

        r"(?:this|the)\s+(?:email|message)\s+is\s+(?:classified\s+as\s+)?(?:a\s+|an\s+)?(phishing|legitimate)\b",

        r"classif(?:y|ied)\s+(?:it|this\s+email|the\s+email|this\s+message|the\s+message)\s+as\s+(?:a\s+|an\s+)?(phishing|legitimate)\b",

        r"classified\s+as\s+(?:a\s+|an\s+)?(phishing|legitimate)\b",

        r"(?:verdict|assessment|conclusion)\s*(?:is|:|-)\s*(?:a\s+|an\s+)?(phishing|legitimate)\b",

        r"(?:this|the)\s+(?:email|message)\s+(?:appears|seems)\s+to\s+be\s+(?:a\s+|an\s+)?(phishing|legitimate)\b",
    ]

    matches = set()

    for pattern in patterns:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            matches.add(match.group(1).lower())

    if len(matches) == 1:
        return matches.pop()

    if len(matches) > 1:
        return "conflicting"

    return "unclear"

# Preserve original classifications
df["original_predicted_label"] = df["predicted_label"]

# Apply revised extraction
df["predicted_label"] = df["model_response"].apply(extract_label)

changed = (
    df["original_predicted_label"].fillna("unclear")
    != df["predicted_label"]
)

print("Total responses:", len(df))
print("Changed classifications:", changed.sum())

print("\nOriginal label counts:")
print(df["original_predicted_label"].value_counts(dropna=False))

print("\nCorrected label counts:")
print(df["predicted_label"].value_counts(dropna=False))

print("\nClassification counts by prompt:")
print(pd.crosstab(df["prompt_strategy"], df["predicted_label"]))

df.to_csv(output_path, index=False)

print("\nSaved corrected results to:", output_path)
