import pandas as pd
import os
import Levenshtein  # A library for calculating string similarity

# --- Configuration ---
GROUND_TRUTH_CSV = 'data/test.csv'
PREDICTIONS_CSV = 'test_predictions.csv'
FILENAME_COLUMN = 'File Name'
SIMILARITY_THRESHOLD = 0.70

# --- Field Mapping ---
FIELD_MAPPING = {
    "Aggrement Value": "Agreement Value",
    "Aggrement Start Date": "Agreement Start Date",
    "Aggrement End Date": "Agreement End Date",
    "Renewal Notice (Days)": "Renewal Notice (Days)",
    "Party One": "Party One",
    "Party Two": "Party Two"
}

def calculate_similarity(s1, s2):
    return Levenshtein.ratio(str(s1), str(s2))

def calculate_recall_scores():
    try:
        test_df = pd.read_csv(GROUND_TRUTH_CSV, engine='python', skipinitialspace=True)
        predictions_df = pd.read_csv(PREDICTIONS_CSV)
    except FileNotFoundError as e:
        print(f"FATAL ERROR: Could not find a required CSV file. {e}")
        return

    if FILENAME_COLUMN not in predictions_df.columns:
        print(f"FATAL ERROR: The prediction file is missing the '{FILENAME_COLUMN}' column.")
        return

    print("\n Evaluation (Per-Field Recall with Close Matching) ")
    
    test_df.columns = test_df.columns.str.strip()
    eval_df = pd.merge(test_df, predictions_df, on=FILENAME_COLUMN, suffixes=('_true', '_pred'), how='left')
    
    for csv_field, model_field in FIELD_MAPPING.items():
                
        true_col_name = csv_field
        pred_col_name = model_field

        if csv_field == model_field and f"{csv_field}_true" in eval_df.columns:
            true_col_name = f"{csv_field}_true"
            pred_col_name = f"{model_field}_pred"

        if true_col_name not in eval_df.columns:
            print(f"  Warning: Ground truth column '{true_col_name}' (from '{csv_field}') not found. Skipping.")
            continue
        if pred_col_name not in eval_df.columns:
            print(f"  Warning: Prediction column '{pred_col_name}' (from '{model_field}') not found. Assuming 0 matches.")
            eval_df[pred_col_name] = 'not_found'
            
        true_values = eval_df[true_col_name].fillna('not_found').astype(str).str.strip()
        pred_values = eval_df[pred_col_name].fillna('not_found').astype(str).str.strip()
        
        matches = 0
        total_items = len(test_df)

        if "Party" in model_field: # Apply close matching for Party names
            for i in range(len(eval_df)):
                if i < len(true_values) and i < len(pred_values):
                    similarity = calculate_similarity(true_values.iloc[i].lower(), pred_values.iloc[i].lower())
                    if similarity >= SIMILARITY_THRESHOLD:
                        matches += 1
        elif "Renewal Notice" in model_field: # Apply numeric matching for Renewal Notice
            for i in range(len(eval_df)):
                try:
                    true_int = int(float(true_values.iloc[i]))
                    pred_int = int(float(pred_values.iloc[i]))
                    if true_int == pred_int:
                        matches += 1
                except (ValueError, IndexError):
                    if true_values.iloc[i].lower() == pred_values.iloc[i].lower():
                        matches += 1
        else: # Use exact matching for all other fields
            matches = (true_values.str.lower() == pred_values.str.lower()).sum()
        
        recall = matches / total_items if total_items > 0 else 0
        
        print(f" Recall for '{model_field}': {recall:.2%} ({matches}/{total_items} matches)")

if __name__ == "__main__":
    calculate_recall_scores()
