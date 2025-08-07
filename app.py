import os
import shutil
import pandas as pd
import docx
from PIL import Image
import google.generativeai as genai
import json
import time
import re
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles


# genai.configure(api_key=YOUR-GEMINI-API-KEY)


FILENAME_COLUMN = 'File Name'
# MODEL_NAME = 'gemini-1.5-flash-latest'
MODEL_NAME = 'gemini-2.5-flash'
TRAIN_CSV_PATH = 'data/train.csv'
TRAIN_FOLDER = 'data/train/'

# FastAPI App Initialization
app = FastAPI()

# Mount directory to serve static files like index.html
app.mount("/static", StaticFiles(directory="static"), name="static")


def find_file_with_extension(base_folder, filename_without_ext):
    filename_str = str(filename_without_ext)
    for ext in ['.png', '.docx', '.jpg', '.jpeg']:
        file_path = os.path.join(base_folder, filename_str + ext)
        if os.path.exists(file_path):
            return file_path
    return None

def get_text_from_docx(file_path):
    try:
        doc = docx.Document(file_path)
        return '\n'.join([para.text for para in doc.paragraphs])
    except Exception:
        return None

def build_few_shot_prompt_parts(train_df, train_folder):
    prompt_parts = [
    "You are an expert AI assistant specializing in legal document analysis. Your task is to meticulously analyze the following document and extract key metadata.",
    
    "Follow these steps: \n1. First, perform a step-by-step analysis of the document. Write down your observations about the document's structure and where you think each piece of information is located. For images, describe the visual layout. \n2. After your analysis, provide the final output as a single, clean JSON object. Do not include any other text after the JSON object.",
    
    "The JSON object MUST contain all six of the following keys: 'Agreement Value', 'Agreement Start Date', 'Agreement End Date', 'Renewal Notice (Days)', 'Party One', and 'Party Two'. If a value cannot be found, you MUST use the JSON value `null` for that key.",
    
    "\nHere are some examples of the required output format:\n" ]

    
    for index, row in train_df.iterrows():
        filename_no_ext = row[FILENAME_COLUMN]
        file_path = find_file_with_extension(train_folder, filename_no_ext)
        if file_path is None:
            continue
            
        ground_truth = {
            "Agreement Value": row.get("Aggrement Value"),
            "Agreement Start Date": row.get("Aggrement Start Date"),
            "Agreement End Date": row.get("Aggrement End Date"),
            "Renewal Notice (Days)": row.get("Renewal Notice (Days)"),
            "Party One": row.get("Party One"),
            "Party Two": row.get("Party Two")
        }
        for k, v in ground_truth.items():
            if pd.isna(v):
                ground_truth[k] = None

        prompt_parts.extend(["--- EXAMPLE START ---", "DOCUMENT:"])
        if file_path.lower().endswith(".docx"):
            doc_text = get_text_from_docx(file_path)
            if doc_text: prompt_parts.append(doc_text)
        elif file_path.lower().endswith((".png", ".jpg", ".jpeg")):
            try:
                img = Image.open(file_path)
                prompt_parts.append(img)
            except Exception:
                continue
        prompt_parts.extend(["METADATA:", json.dumps(ground_truth), "--- EXAMPLE END ---\n"])
    prompt_parts.append("Now, based on the examples above, extract the metadata for the following document.")
    return prompt_parts

def get_prediction(model, prompt_base, test_file_path):
    if not test_file_path or not os.path.exists(test_file_path):
        return {"error": "Test file not found or path is invalid."}
    
    final_prompt = list(prompt_base)
    final_prompt.extend(["--- DOCUMENT TO ANALYZE START ---", "DOCUMENT:"])
    
    if test_file_path.lower().endswith(".docx"):
        test_text = get_text_from_docx(test_file_path)
        if not test_text: return {"error": "Could not read text from docx"}
        final_prompt.append(test_text)
    elif test_file_path.lower().endswith((".png", ".jpg", ".jpeg")):
        try:
            final_prompt.append(Image.open(test_file_path))
        except Exception as e:
            return {"error": f"Could not open image: {e}"}
    else:
        return {"error": "Unsupported file format"}
        
    final_prompt.append("METADATA:")
    try:
        response = model.generate_content(final_prompt, request_options={"timeout": 120})
        json_match = re.search(r'\{.*\}', response.text, re.DOTALL)
        if json_match:
            return json.loads(json_match.group(0))
        else:
            return {"error": "No valid JSON object found in AI response"}
    except Exception as e:
        return {"error": f"API call or JSON parsing failed: {str(e)}"}

try:
    MODEL = genai.GenerativeModel(MODEL_NAME)
    TRAIN_DF = pd.read_csv(TRAIN_CSV_PATH)
    PROMPT_BASE = build_few_shot_prompt_parts(TRAIN_DF, TRAIN_FOLDER)
    print(" Model and training prompts loaded successfully.")
except Exception as e:
    print(f"CRITICAL ERROR ON STARTUP: Could not load model or training data. {e}")
    MODEL, PROMPT_BASE = None, None

# --- API Endpoints ---
@app.get("/", response_class=HTMLResponse)
async def read_root():
    return """
    <html>
        <head>
            <title>Metadata Extractor</title>
            <meta http-equiv="refresh" content="0; url='/static/index.html'" />
        </head>
        <body>
            <p>Loading application...</p>
        </body>
    </html>
    """

@app.post("/extract/")
async def extract_metadata_endpoint(file: UploadFile = File(...)):
    if not MODEL or not PROMPT_BASE:
        raise HTTPException(status_code=500, detail="Server is not ready, model not loaded.")

    temp_dir = "temp_uploads"
    os.makedirs(temp_dir, exist_ok=True)
    file_path = os.path.join(temp_dir, file.filename)

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        prediction = get_prediction(MODEL, PROMPT_BASE, file_path)

        if "error" in prediction:
            raise HTTPException(status_code=400, detail=prediction["error"])

        return prediction

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {str(e)}")
    finally:
        # Clean up by removing the temporary file
        if os.path.exists(file_path):
            os.remove(file_path)