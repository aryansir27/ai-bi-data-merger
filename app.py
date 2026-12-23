import os
import json
import pandas as pd
import pdfplumber
from docx import Document
from PIL import Image
import pytesseract
from fpdf import FPDF
from flask import Flask, render_template, request, send_file
from google import genai
from google.genai import types

app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# Apni Gemini API Key yahan dalein
API_KEY = os.environ.get("GEMINI_API_KEY")

client = genai.Client(api_key=API_KEY)

LATEST_CSV_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.csv')
LATEST_XLSX_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.xlsx')
LATEST_PDF_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.pdf')

def extract_text_from_file(filepath):
    ext = filepath.rsplit('.', 1)[1].lower()
    content = ""

    try:
        if ext == 'csv':
            df = pd.read_csv(filepath, dtype=str).fillna('')
            content = df.to_csv(index=False)
        elif ext in ['xls', 'xlsx']:
            # Excel ke sabhi sheets padhein
            sheets = pd.read_excel(filepath, sheet_name=None, dtype=str)
            for sheet_name, df in sheets.items():
                df = df.fillna('')
                content += f"\n[Sheet: {sheet_name}]\n" + df.to_csv(index=False)
        elif ext == 'pdf':
            with pdfplumber.open(filepath) as pdf:
                for i, page in enumerate(pdf.pages):
                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            for row in table:
                                clean_row = [str(cell).replace('\n', ' ').strip() if cell else '' for cell in row]
                                content += " | ".join(clean_row) + "\n"
                    else:
                        text = page.extract_text()
                        if text:
                            content += text + "\n"
        elif ext == 'docx':
            doc = Document(filepath)
            for table in doc.tables:
                for row in table.rows:
                    content += " | ".join([cell.text.strip().replace('\n', ' ') for cell in row.cells]) + "\n"
            for p in doc.paragraphs:
                if p.text.strip():
                    content += p.text + "\n"
        elif ext in ['png', 'jpg', 'jpeg']:
            img = Image.open(filepath)
            content = pytesseract.image_to_string(img)
    except Exception as e:
        content = f"Error reading file: {str(e)}"

    return content

def process_with_gemini(combined_text, user_prompt):
    system_instruction = f"""
    Aap ek expert Data Engineer hain. Aapko alag-alag files ka raw data diya gaya hai.
    User ki requirement hai: "{user_prompt}"

    Strict Rules:
    1. Sabhi files ke data ko carefully padhein aur matching columns (jaise Student Name, Apaar ID, Roll No, Marks etc.) ke base par merge karein.
    2. Koi bhi valid row chhodein nahi. Agar kisi file mein koi value missing ho to 'N/A' likhein.
    3. Jawab sirf ek valid JSON array (list of objects) mein dein. Har object ek row hogi.
    4. Agar data khaali ho ya samajh na aaye to bhi kam se kam ek object return karein jo error bataye.
    """

    full_prompt = f"{system_instruction}\n\n--- UPLOADED FILES DATA ---\n{combined_text}"

    response = client.models.generate_content(
        model='gemini-3.5-flash-lite',
        contents=full_prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json"
        )
    )

    raw_output = response.text.strip()
    if raw_output.startswith("```json"):
        raw_output = raw_output[7:]
    if raw_output.startswith("```"):
        raw_output = raw_output[3:]
    if raw_output.endswith("```"):
        raw_output = raw_output[:-3]

    return json.loads(raw_output.strip())

def save_pdf_file(df, out_path):
    pdf = FPDF(orientation='L')
    pdf.add_page()
    cols = list(df.columns)
    col_width = 275 / max(len(cols), 1)

    pdf.set_font("Arial", 'B', 8)
    for col in cols:
        text = str(col).encode('latin-1', 'replace').decode('latin-1')[:22]
        pdf.cell(col_width, 8, text, border=1)
    pdf.ln()

    pdf.set_font("Arial", size=7)
    for _, row in df.iterrows():
        for col in cols:
            val = str(row[col]).encode('latin-1', 'replace').decode('latin-1')[:26]
            pdf.cell(col_width, 7, val, border=1)
        pdf.ln()

    pdf.output(out_path)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        files = request.files.getlist('files')
        user_prompt = request.form.get('prompt', '').strip()

        if not files or not user_prompt:
            return "<h3>Kripya files upload karein aur apni requirement likhein!</h3><a href='/'>Wapas Jayein</a>"

        combined_text = ""
        uploaded_names = []
        for file in files:
            if file.filename == '':
                continue
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            uploaded_names.append(file.filename)
            file_data = extract_text_from_file(path)
            combined_text += f"\n\n=== FILE: {file.filename} ===\n{file_data}\n"

        if not combined_text.strip():
            return "<h3>Uploaded files se koi text/data nahi nikla. Kripya file check karein.</h3><a href='/'>Wapas Jayein</a>"

        try:
            structured_data = process_with_gemini(combined_text, user_prompt)
            final_df = pd.DataFrame(structured_data)

            if final_df.empty:
                return "<h3>AI ne blank sheet banayi. Kripya apna prompt thoda aur clear likhein.</h3><a href='/'>Wapas Jayein</a>"

            # Files pehle se save karke rakhein taaki preview ke baad 1-click download ho sake
            final_df.to_csv(LATEST_CSV_PATH, index=False)
            final_df.to_excel(LATEST_XLSX_PATH, index=False)
            save_pdf_file(final_df, LATEST_PDF_PATH)

        except Exception as e:
            return f"<h3>AI Processing Error:</h3><p>{str(e)}</p><a href='/'>Wapas Jayein</a>"

        table_html = final_df.to_html(classes='data-table', index=False)
        files_summary = ", ".join(uploaded_names)

        return f"""
        <html>
        <head>
            <title>Preview - AI Merged Sheet</title>
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <style>
                body {{ font-family: Arial, sans-serif; padding: 15px; background: #f8f9fa; margin: 0; }}
                .toolbar {{ background: white; padding: 15px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin-bottom: 15px; display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
                .btn {{ padding: 10px 14px; border: none; border-radius: 6px; color: white; font-weight: bold; text-decoration: none; font-size: 13px; cursor: pointer; }}
                .btn-excel {{ background: #1d6f42; }}
                .btn-csv {{ background: #0d6efd; }}
                .btn-pdf {{ background: #dc3545; }}
                .btn-print {{ background: #1a73e8; }}
                .btn-back {{ background: #6c757d; }}
                .table-wrap {{ overflow-x: auto; background: white; padding: 10px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }}
                .data-table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
                .data-table th, .data-table td {{ border: 1px solid #333; padding: 8px; text-align: left; }}
                .data-table th {{ background-color: #e9ecef; }}
                .meta {{ font-size: 13px; color: #555; margin-bottom: 10px; }}
                @media print {{ .no-print {{ display: none !important; }} body {{ background: white; padding: 0; }} .table-wrap {{ box-shadow: none; padding: 0; }} }}
            </style>
        </head>
        <body>
            <div class="toolbar no-print">
                <a class="btn btn-excel" href="/download/excel">Excel Download</a>
                <a class="btn btn-csv" href="/download/csv">CSV Download</a>
                <a class="btn btn-pdf" href="/download/pdf">PDF Download</a>
                <button class="btn btn-print" onclick="window.print()">Print Karein</button>
                <a class="btn btn-back" href="/">Nayi Files Merge Karein</a>
            </div>
            <h2>AI Merged Report (Preview)</h2>
            <div class="meta">
                <strong>Files ({len(uploaded_names)}):</strong> {files_summary}<br>
                <strong>Total Rows:</strong> {len(final_df)}<br>
                <strong>Requirement:</strong> {user_prompt}
            </div>
            <div class="table-wrap">
                {table_html}
            </div>
        </body>
        </html>
        """

    return render_template('index.html')

@app.route('/download/<fmt>')
def download(fmt):
    if fmt == 'excel' and os.path.exists(LATEST_XLSX_PATH):
        return send_file(LATEST_XLSX_PATH, as_attachment=True, download_name='ai_merged_report.xlsx')
    elif fmt == 'csv' and os.path.exists(LATEST_CSV_PATH):
        return send_file(LATEST_CSV_PATH, as_attachment=True, download_name='ai_merged_report.csv')
    elif fmt == 'pdf' and os.path.exists(LATEST_PDF_PATH):
        return send_file(LATEST_PDF_PATH, as_attachment=True, download_name='ai_merged_report.pdf')
    return "File nahi mili. Kripya pehle data merge karein."

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
