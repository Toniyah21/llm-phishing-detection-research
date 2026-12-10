import re
import pandas as pd

df = pd.read_csv("automated_results_500.csv")

def extract_label(response):
    text = re.sub(r"[*_`]", "", str(response))
    lines = [line.strip() for line in text.splitlines()
             if line.strip()]

    if not lines:
        return "unclear"

    candidates = [lines[0]]

    # Locate explicit classification sections
    for i, line in enumerate(lines):
        match = re.match(
            r"^[#\s-]*(?:final\s+)?(?:classification|verdict|conclusion)\s*:?\s*(.*)$",
            line, re.IGNORECASE
        )

        if match:
            content = match.group(1).strip()
            if content:
                candidates.append("Classification: " + content)
            elif i + 1 < len(lines):
                candidates.append(lines[i + 1])

    qualifier = (
        r"(?:(?:highly suspicious and likely|"
        r"highly likely to be|very likely to be|"
        r"likely to be|likely|probably)\s+)?"
    )

    label = (
        qualifier
        + r"(?:a\s+|an\s+)?"
        + r"(phishing|legitimate)\b"
    )

    patterns = [
        r"\bclassification\s*:\s*" + label,
        r"\bI\s+(?:would\s+)?classify\s+"
        r"(?:it|this email|the email)\s+as\s+" + label,
        r"\b(?:this|the)(?:\s+email|\s+message)?\s+"
        r"(?:is|appears to be|seems to be)\s+"
        r"(?:(?:clearly\s+)?classified\s+as\s+)?" + label,
    ]

    matches = set()

    for candidate in candidates:
        for pattern in patterns:
            for match in re.finditer(
                pattern, candidate, re.IGNORECASE
            ):
                matches.add(match.group(1).lower())

    if len(matches) == 1:
        return matches.pop()

    if len(matches) > 1:
        return "conflicting"

    return "unclear"

df["original_predicted_label"] = df["predicted_label"]
df["predicted_label"] = df["model_response"].apply(extract_label)

print("Total responses:", len(df))

print("\nRefined classification counts:")
print(df["predicted_label"].value_counts())

print("\nClassification counts by prompt:")
print(pd.crosstab(
    df["prompt_strategy"],
    df["predicted_label"]
))

df.to_csv("automated_results_refined.csv", index=False)

print("\nRefined results saved successfully.")
