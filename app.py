import os
import json
import time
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

API_KEY = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=API_KEY)

LATEST_CSV_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.csv')
LATEST_XLSX_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.xlsx')
LATEST_PDF_PATH = os.path.join(OUTPUT_FOLDER, 'latest_merged.pdf')


def call_gemini_with_retry(prompt_text):
    last_error = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model='gemini-3.5-flash-lite',
                contents=prompt_text,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    response_mime_type="application/json"
                )
            )
            raw = response.text.strip()
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.startswith("```"):
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            return json.loads(raw.strip())
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                time.sleep(3)
                continue
            raise e
    raise last_error


def load_file_as_dataframe(filepath):
    """Structured files (CSV, Excel, PDF tables, DOCX tables) ko Pandas DataFrame mein load karta hai."""
    ext = filepath.rsplit('.', 1)[1].lower()
    try:
        if ext == 'csv':
            return pd.read_csv(filepath, dtype=str).fillna('')
        elif ext in ['xls', 'xlsx']:
            df = pd.read_excel(filepath, dtype=str).fillna('')
            return df
        elif ext == 'pdf':
            all_rows = []
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    tables = page.extract_tables()
                    for table in tables:
                        for row in table:
                            clean_row = [str(cell).replace('\n', ' ').strip() if cell else '' for cell in row]
                            if any(clean_row):
                                all_rows.append(clean_row)
            if len(all_rows) >= 2:
                headers = all_rows[0]
                data = [r[:len(headers)] + [''] * (len(headers) - len(r)) for r in all_rows[1:]]
                return pd.DataFrame(data, columns=headers)
        elif ext == 'docx':
            doc = Document(filepath)
            if doc.tables:
                all_rows = []
                for row in doc.tables[0].rows:
                    all_rows.append([cell.text.strip().replace('\n', ' ') for cell in row.cells])
                if len(all_rows) >= 2:
                    return pd.DataFrame(all_rows[1:], columns=all_rows[0])
    except Exception:
        return None
    return None


def extract_text_from_file(filepath):
    """Fallback text extraction (images ya unstructured PDFs ke liye)."""
    ext = filepath.rsplit('.', 1)[1].lower()
    content = ""
    try:
        if ext in ['png', 'jpg', 'jpeg']:
            img = Image.open(filepath)
            content = pytesseract.image_to_string(img)
        elif ext == 'pdf':
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages[:15]:
                    text = page.extract_text()
                    if text:
                        content += text + "\n"
        elif ext == 'docx':
            doc = Document(filepath)
            for p in doc.paragraphs:
                if p.text.strip():
                    content += p.text + "\n"
    except Exception as e:
        content = f"Error reading file: {str(e)}"
    return content[:50000]


def hybrid_merge_with_ai(dataframes_dict, user_prompt):
    """
    AI sirf column headers aur 2 sample rows dekhkar merge plan banata hai.
    Asli data merge Pandas karta hai (bina row chhode, fast speed mein).
    """
    schema_info = {}
    for fname, df in dataframes_dict.items():
        schema_info[fname] = {
            "columns": list(df.columns),
            "sample_rows": df.head(2).to_dict(orient='records'),
            "total_rows": len(df)
        }

    plan_prompt = f"""
    Aap ek expert Data Engineer hain. User ne multiple files upload ki hain aur ye requirement di hai:
    "{user_prompt}"

    Ye har file ke column names aur sample rows hain:
    {json.dumps(schema_info, ensure_ascii=False)}

    Aapka kaam sirf ek JSON merge plan return karna hai is exact format mein:
    {{
        "merge_plan": [
            {{
                "file": "exact_filename",
                "join_column": "us file ka exact column name jisse match karna hai (jaise Student Name, Apaar ID, Roll No)"
            }}
        ],
        "output_columns": ["final sheet mein rakhne wale exact column names (ya empty list [] agar sab rakhne hon)"]
    }}

    Rules:
    1. Agar sirf 1 file hai, to uske liye join_column mein koi bhi primary column de dein.
    2. Join column case/space mein thoda alag ho sakta hai (jaise 'Student Name' aur 'Name'), isliye har file ka apna exact column name likhein.
    3. Sirf valid JSON object return karein.
    """

    plan = call_gemini_with_retry(plan_prompt)
    merge_items = plan.get("merge_plan", [])

    if not merge_items:
        # Fallback: pehli file return karein
        return list(dataframes_dict.values())[0]

    # Har file mein join column ko normalize karke '_merge_key' banayein
    merged_df = None
    for item in merge_items:
        fname = item.get("file")
        join_col = item.get("join_column")
        if fname not in dataframes_dict:
            continue

        df = dataframes_dict[fname].copy()
        df.columns = [str(c).strip() for c in df.columns]

        if join_col in df.columns:
            df['_merge_key'] = df[join_col].astype(str).str.strip().str.lower()
        else:
            # Agar AI ne exact column name miss kiya to pehle column ko key banayein
            df['_merge_key'] = df.iloc[:, 0].astype(str).str.strip().str.lower()

        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(
                merged_df,
                df,
                on='_merge_key',
                how='outer',
                suffixes=('', f'_{fname[:6]}')
            )

    if merged_df is None:
        return list(dataframes_dict.values())[0]

    # Internal key hatayein
    merged_df = merged_df.drop(columns=['_merge_key'], errors='ignore').fillna('N/A')

    # Agar user ne specific columns maange hain aur AI ne diye hain
    output_cols = plan.get("output_columns", [])
    if output_cols:
        valid_cols = [c for c in output_cols if c in merged_df.columns]
        if valid_cols:
            merged_df = merged_df[valid_cols]

    return merged_df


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
    for _, row in df.head(500).iterrows():  # PDF crash se bachane ke liye max 500 rows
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

        dataframes_dict = {}
        raw_text_fallback = ""
        uploaded_names = []

        for file in files:
            if file.filename == '':
                continue
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            uploaded_names.append(file.filename)

            df = load_file_as_dataframe(path)
            if df is not None and not df.empty:
                dataframes_dict[file.filename] = df
            else:
                text = extract_text_from_file(path)
                if text.strip():
                    raw_text_fallback += f"\n\n=== FILE: {file.filename} ===\n{text}\n"

        try:
            # Hybrid Mode: Agar sabhi ya zyada files table (CSV/Excel/PDF table) hain
            if dataframes_dict and not raw_text_fallback:
                final_df = hybrid_merge_with_ai(dataframes_dict, user_prompt)
                mode_used = "Fast Hybrid Mode (AI + Pandas)"
            else:
                # Fallback AI Mode (Images / Unstructured text)
                combined_text = raw_text_fallback
                for fname, df in dataframes_dict.items():
                    combined_text += f"\n\n=== FILE: {fname} ===\n{df.head(200).to_csv(index=False)}\n"

                fallback_prompt = f"""
                Aap ek expert Data Engineer hain. User requirement: "{user_prompt}"
                Sabhi files ke data ko merge karke sirf ek valid JSON array (list of objects) return karein.
                Missing value ke liye 'N/A' likhein.

                --- DATA ---
                {combined_text}
                """
                structured_data = call_gemini_with_retry(fallback_prompt)
                final_df = pd.DataFrame(structured_data)
                mode_used = "Standard AI Mode"

            if final_df.empty:
                return "<h3>Blank sheet bani. Kripya prompt aur files check karein.</h3><a href='/'>Wapas Jayein</a>"

            final_df.to_csv(LATEST_CSV_PATH, index=False)
            final_df.to_excel(LATEST_XLSX_PATH, index=False)
            save_pdf_file(final_df, LATEST_PDF_PATH)

        except Exception as e:
            return f"<h3>Processing Error:</h3><p>{str(e)}</p><a href='/'>Wapas Jayein</a>"

        # Screen par fast preview ke liye max 200 rows dikhayenge, par Excel/CSV mein POORI rows hongi
        preview_df = final_df.head(200)
        table_html = preview_df.to_html(classes='data-table', index=False)
        files_summary = ", ".join(uploaded_names)
        preview_note = f"(Preview mein pehli 200 rows dikh rahi hain — Excel/CSV download mein poori {len(final_df)} rows hongi)" if len(final_df) > 200 else ""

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
                <strong>Mode:</strong> {mode_used}<br>
                <strong>Files ({len(uploaded_names)}):</strong> {files_summary}<br>
                <strong>Total Rows:</strong> {len(final_df)} {preview_note}<br>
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
