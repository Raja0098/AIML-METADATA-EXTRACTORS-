App# AI-Powered Metadata Extraction from Documents

This project is a complete AI/ML system designed to extract key metadata from legal and contractual documents. It supports both text-based `.docx` files and scanned image formats (`.png`) providing a flexible solution for document processing regardless of template variations.

The system is built as a **RESTful web service** using **FastAPI**, making it easily integrable into other applications.

---

## 🧠 1. Problem Statement

The goal of this project is to build an AI system capable of extracting six key metadata fields from rental or agreement-type documents **without using rule-based methods** :

- `Agreement Value`
- `Agreement Start Date`
- `Agreement End Date`
- `Renewal Notice (Days)`
- `Party One`
- `Party Two`

---

## 🚀 2. Solution Approach

The core of this solution is **In-Context Learning (Few-Shot Prompting)** using **Gemini 2.5 Flash**, Google’s powerful multimodal large language model.

Instead of fine-tuning a model (which would require a much larger labeled dataset), this approach uses the model’s pre-trained knowledge and demonstrates the task using a set of **labeled training examples** within the prompt itself.

### 🔧 Prompt Construction

For each test document, the system builds a custom prompt including:

1. **System Instruction** – Directs the model to act as a metadata extraction expert and return results in strict JSON format.
2. **Few-Shot Examples** – All available training samples from the `train/` folder and their corresponding metadata from `train.csv`.
3. **Target Document** – Either a `.docx` file (converted to text) or an image file (processed and enhanced), to be analyzed.

The Gemini model processes the full context and returns a structured JSON containing the extracted metadata.

This approach is:
- Ideal for **low-data scenarios**
- Highly **template-agnostic**
- Supports **multimodal inputs** (text and images)

---

## 🛠️ 3. How to Run the System

### Prerequisites

- Python 3.8+
- A valid **Google AI API Key**

---
Step to start Application --

-- pip install -r requirements.txt

Configure Your Gemini API KEY in app.py
 
-- genai.configure(api_key="YOUR_GOOGLE_API_KEY_HERE")

Run API SERVER 
-- uvicorn app:app --reload

Open The Browser and Navigate to 

-- http://127.0.0.1:8000

### Prediction 

| Metadata Field            | Recall Score |
| ------------------------- | ------- |
| **Agreement Value**       | \ 75 %  |
| **Agreement Start Date**  | \ 75 %  |
| **Agreement End Date**    | \ 75 %  |
| **Renewal Notice (Days)** | \ 75 %  |
| **Party One**             | \ 75 %  |
| **Party Two**             | \ 75%   |


### -- Attached Screenshot --->


![Screenshot of App](assets/dashboard.png)

![Screenshot of App](assets/result.png)