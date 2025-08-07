import os
import requests
import pandas as pd
from tqdm import tqdm 

# --- Configuration ---
API_URL = "http://127.0.0.1:8000/extract/" 
TEST_FOLDER = 'data/test/'
TEST_CSV_PATH = 'data/test.csv'
PREDICTIONS_OUTPUT_FILE = 'test_predictions.csv'
FILENAME_COLUMN = 'File Name' 

def find_file_with_extension(base_folder, filename_without_ext):
    """Intelligently finds a file by checking for common extensions."""
    filename_str = str(filename_without_ext)
    for ext in ['.png', '.docx', '.jpg', '.jpeg']:
        file_path = os.path.join(base_folder, filename_str + ext)
        if os.path.exists(file_path):
            return file_path
    return None

def run_all_tests():
    try:
        test_df = pd.read_csv(TEST_CSV_PATH)
    except FileNotFoundError:
        print(f"FATAL ERROR: Could not find the test ground truth file at '{TEST_CSV_PATH}'")
        return

    all_predictions = []
    
    print(f"Starting tests... Sending files from '{TEST_FOLDER}' to '{API_URL}'")

    
    for filename_no_ext in tqdm(test_df[FILENAME_COLUMN], desc="Processing test files"):
        file_path = find_file_with_extension(TEST_FOLDER, filename_no_ext)
        
        
        result_entry = {FILENAME_COLUMN: filename_no_ext}

        if not file_path:
            print(f"\nWarning: Could not find file for '{filename_no_ext}'. Skipping.")
            result_entry['error'] = 'File not found on disk'
            all_predictions.append(result_entry)
            continue

        try:
            with open(file_path, 'rb') as f:
                files = {'file': (os.path.basename(file_path), f)}
                response = requests.post(API_URL, files=files, timeout=120)

                if response.status_code == 200:
                    prediction = response.json()
                    result_entry.update(prediction)
                else:
                    print(f"\nError processing {filename_no_ext}: API returned status {response.status_code}")
                    print(f"Response: {response.text}")
                    result_entry['error'] = response.text

        except requests.exceptions.RequestException as e:
            print(f"\nNetwork error processing {filename_no_ext}: {e}")
            result_entry['error'] = str(e)
            
        all_predictions.append(result_entry)

    
    predictions_df = pd.DataFrame(all_predictions)
    predictions_df.to_csv(PREDICTIONS_OUTPUT_FILE, index=False)
    print(f"\n All tests complete. Predictions saved to '{PREDICTIONS_OUTPUT_FILE}'")

if __name__ == "__main__":
    run_all_tests()