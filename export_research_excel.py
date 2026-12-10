import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

# File locations
qwen_path = "automated_results_final.csv"
mistral_path = "mistral_evaluations.csv"
output_path = "phishing_research_results_final.xlsx"

# Load research results
qwen = pd.read_csv(qwen_path)
mistral = pd.read_csv(mistral_path)

# Verify expected records
assert len(qwen) == 1500
assert len(mistral) == 1500
assert mistral["evaluation_status"].eq("valid").all()

keys = ["email_id", "prompt_strategy"]

assert not qwen.duplicated(keys).any()
assert not mistral.duplicated(keys).any()

# Combine results
combined = qwen.merge(
    mistral,
    on=keys,
    how="left",
    validate="one_to_one"
)

assert combined["evaluation_status"].eq("valid").all()
assert combined.groupby("prompt_strategy").size().to_dict() == {
    "A": 500, "B": 500, "C": 500
}
assert combined["actual_label"].isin([0, 1]).all()

# Classification analysis
combined["actual_class"] = combined["actual_label"].map({
    0: "legitimate",
    1: "phishing/spam"
})

combined["predicted_class"] = (
    combined["predicted_label"]
    .fillna("unclear")
    .astype(str)
    .str.strip()
    .str.lower()
)

assert combined["predicted_class"].isin([
    "phishing", "legitimate", "unclear", "conflicting"
]).all()

combined["true_positive"] = (
    (combined["actual_label"] == 1) &
    (combined["predicted_class"] == "phishing")
)

combined["true_negative"] = (
    (combined["actual_label"] == 0) &
    (combined["predicted_class"] == "legitimate")
)

combined["false_positive"] = (
    (combined["actual_label"] == 0) &
    (combined["predicted_class"] == "phishing")
)

combined["false_negative"] = (
    (combined["actual_label"] == 1) &
    (combined["predicted_class"] == "legitimate")
)

combined["classification_correct"] = (
    combined["true_positive"] |
    combined["true_negative"]
)

combined["classification_unclear"] = (
    combined["predicted_class"] == "unclear"
)

combined["classification_conflicting"] = (
    combined["predicted_class"] == "conflicting"
)

# Explanation quality scores
score_columns = [
    "clarity", "correctness",
    "completeness", "usefulness"
]

for col in score_columns:
    combined[col] = pd.to_numeric(
        combined[col], errors="coerce"
    )
    assert combined[col].between(1, 5).all()

combined["average_score"] = combined[
    score_columns
].mean(axis=1)

# Final analysis by prompt
analysis = combined.groupby("prompt_strategy").agg(
    total_responses=("email_id", "count"),
    correct_classifications=("classification_correct", "sum"),
    true_positives=("true_positive", "sum"),
    true_negatives=("true_negative", "sum"),
    false_positives=("false_positive", "sum"),
    false_negatives=("false_negative", "sum"),
    unclear_classifications=("classification_unclear", "sum"),
    conflicting_classifications=("classification_conflicting", "sum"),
    classification_accuracy=("classification_correct", "mean"),
    average_clarity=("clarity", "mean"),
    average_correctness=("correctness", "mean"),
    average_completeness=("completeness", "mean"),
    average_usefulness=("usefulness", "mean"),
    overall_average_score=("average_score", "mean")
).reset_index()

analysis["classification_accuracy"] = (
    analysis["classification_accuracy"] * 100
).round(2)

analysis = analysis.round(3)

# Standard deviation analysis
consistency = combined.groupby(
    "prompt_strategy"
)[score_columns].std().round(3).reset_index()

# Classification breakdown
breakdown = pd.crosstab(
    [combined["prompt_strategy"], combined["actual_class"]],
    combined["predicted_class"]
).reset_index()

# Research methodology notes
notes = pd.DataFrame({
    "Topic": [
        "Sample size",
        "Prompt strategies",
        "Classification model",
        "Evaluation model",
        "Scoring scale",
        "Classification verification",
        "Accuracy measurement",
        "Unclear and conflicting responses",
        "Evaluation limitation",
        "Statistical limitation"
    ],
    "Description": [
        "500 emails: 250 legitimate and 250 phishing/spam.",
        "A: Basic; B: Role-based; C: Structured.",
        "Qwen2.5-3B-Instruct",
        "Mistral-7B-Instruct-v0.3",
        "1-5 for clarity, correctness, completeness and usefulness.",
        "212 flagged responses were manually reviewed to verify extracted classifications.",
        "Accuracy measures agreement with dataset labels, including phishing/spam.",
        "Retained as separate categories and counted as incorrect in overall accuracy.",
        "Explanation scores are AI-generated assessments, not independently validated human ratings.",
        "Descriptive statistics only; statistical significance has not been established."
    ]
})

# Export final workbook
with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    analysis.to_excel(
        writer, sheet_name="Final Analysis", index=False
    )
    consistency.to_excel(
        writer, sheet_name="Standard Deviations", index=False
    )
    breakdown.to_excel(
        writer, sheet_name="Classification Breakdown", index=False
    )
    qwen.to_excel(
        writer, sheet_name="Qwen Results", index=False
    )
    mistral.to_excel(
        writer, sheet_name="Mistral Evaluations", index=False
    )
    combined.to_excel(
        writer, sheet_name="Combined Results", index=False
    )
    notes.to_excel(
        writer, sheet_name="Research Notes", index=False
    )

# Format workbook
wb = load_workbook(output_path)

for ws in wb.worksheets:
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions

    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="17365D")
        cell.alignment = Alignment(horizontal="center")

    for column in ws.columns:
        letter = get_column_letter(column[0].column)
        header = str(column[0].value)

        if header in [
            "model_response", "raw_evaluation",
            "comments", "text_combined", "Description"
        ]:
            ws.column_dimensions[letter].width = 80
        else:
            ws.column_dimensions[letter].width = min(
                max(len(header) + 4, 15), 40
            )

wb.save(output_path)

print("Excel workbook created:", output_path)
print("\nFINAL ANALYSIS:")
print(analysis.to_string(index=False))

print("\nSTANDARD DEVIATIONS:")
print(consistency.to_string(index=False))

print("\nCLASSIFICATION BREAKDOWN:")
print(breakdown.to_string(index=False))
