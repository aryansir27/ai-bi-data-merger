import os
import json
import time
import fitz  # PyMuPDF - 20x faster than pdfplumber
import pandas as pd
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


def call_gemini_json(prompt_text):
    """Gemini 3.5 Flash-Lite call with auto-retry on 503 errors."""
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


def extract_fast_text(filepath):
    """Kisi bhi format (PDF, Excel, CSV, DOCX, Image) se super-fast text nikalta hai."""
    ext = filepath.rsplit('.', 1)[1].lower()
    text = ""
    try:
        if ext == 'pdf':
            doc = fitz.open(filepath)
            for page in doc:
                text += page.get_text("text") + "\n"
            doc.close()
        elif ext == 'csv':
            df = pd.read_csv(filepath, dtype=str).fillna('')
            text = df.to_csv(index=False)
        elif ext in ['xls', 'xlsx']:
            df = pd.read_excel(filepath, dtype=str).fillna('')
            text = df.to_csv(index=False)
        elif ext == 'docx':
            doc = Document(filepath)
            for table in doc.tables:
                for row in table.rows:
                    text += " | ".join([c.text.strip().replace('\n', ' ') for c in row.cells]) + "\n"
            for p in doc.paragraphs:
                if p.text.strip():
                    text += p.text + "\n"
        elif ext in ['png', 'jpg', 'jpeg']:
            img = Image.open(filepath)
            text = pytesseract.image_to_string(img)
    except Exception as e:
        text = f"Error reading {os.path.basename(filepath)}: {str(e)}"
    return text


def load_dataframe_if_tabular(filepath):
    """CSV/Excel ko direct Pandas DataFrame mein load karta hai (bina row limit)."""
    ext = filepath.rsplit('.', 1)[1].lower()
    try:
        if ext == 'csv':
            return pd.read_csv(filepath, dtype=str).fillna('')
        elif ext in ['xls', 'xlsx']:
            return pd.read_excel(filepath, dtype=str).fillna('')
        elif ext == 'docx':
            doc = Document(filepath)
            if doc.tables:
                rows = [[c.text.strip().replace('\n', ' ') for c in r.cells] for r in doc.tables[0].rows]
                if len(rows) >= 2:
                    return pd.DataFrame(rows[1:], columns=rows[0])
    except Exception:
        return None
    return None


def smart_filter_context(file_texts_dict, user_prompt):
    """
    Agar user kisi specific student/name/ID ki jankaari poochta hai,
    to poori 8 MB file bhejne ke bajaye sirf matching lines (context ke sath) nikalta hai.
    """
    stop_words = {
        'ki', 'ka', 'ke', 'ko', 'me', 'mein', 'se', 'or', 'aur', 'and', 'the', 'for',
        'date', 'of', 'birth', 'dob', 'btaye', 'batao', 'bata', 'nikale', 'nikalo',
        'data', 'sabhi', 'all', 'files', 'file', 'pdf', 'excel', 'merge', 'karein',
        'karo', 'sheet', 'table', 'banao', 'banaye', 'chahiye', 'sirf', 'only',
        'student', 'name', 'list', 'record', 'records', 'detail', 'details', 'info'
    }
    raw_words = [w.strip(',.?()[]"\'').lower() for w in user_prompt.split()]
    keywords = [w for w in raw_words if len(w) >= 3 and w not in stop_words]

    # Agar koi specific naam/keyword nahi mila, to sabhi files ka clean sample return karein
    if not keywords:
        combined = ""
        for fname, txt in file_texts_dict.items():
            combined += f"\n\n=== FILE: {fname} ===\n{txt[:18000]}\n"
        return combined[:65000], False

    filtered_combined = ""
    total_matches = 0
    for fname, txt in file_texts_dict.items():
        lines = txt.split('\n')
        matched_indices = set()
        for i, line in enumerate(lines):
            low = line.lower()
            if any(k in low for k in keywords):
                # Matching line ke 2 line upar aur 4 line neeche ka context lein
                for j in range(max(0, i - 2), min(len(lines), i + 5)):
                    matched_indices.add(j)

        if matched_indices:
            total_matches += len(matched_indices)
            sorted_idx = sorted(matched_indices)
            snippet = "\n".join(lines[idx] for idx in sorted_idx)
            filtered_combined += f"\n\n=== MATCHED FROM FILE: {fname} ===\n{snippet[:15000]}\n"

    if total_matches > 0:
        return filtered_combined[:60000], True

    # Agar keyword se kuch na mile to fallback normal sample
    combined = ""
    for fname, txt in file_texts_dict.items():
        combined += f"\n\n=== FILE: {fname} ===\n{txt[:18000]}\n"
    return combined[:65000], False


def process_tabular_with_pandas(dfs_dict, user_prompt):
    """Jab sabhi files CSV/Excel/DOCX table hon to AI plan se fast Pandas merge (concat ya join)."""
    schema = {
        fname: {"columns": list(df.columns), "sample": df.head(2).to_dict(orient='records'), "rows": len(df)}
        for fname, df in dfs_dict.items()
    }

    plan_prompt = f"""
    Aap expert Data Engineer hain. User requirement: "{user_prompt}"
    Uploaded files schema: {json.dumps(schema, ensure_ascii=False)}

    Decide karein:
    - "concat": Agar alag-alag classes/months ki lists ko ek ke neeche ek jodna ho (stack karna).
    - "join": Agar common column (jaise Name, Roll No, Apaar ID) se side-by-side merge karna ho.

    Sirf valid JSON return karein:
    {{
        "mode": "concat" ya "join",
        "join_map": [{{"file": "exact_filename", "column": "exact_column_name"}}],
        "output_columns": []
    }}
    """
    plan = call_gemini_json(plan_prompt)
    mode = plan.get("mode", "concat")

    if mode == "concat":
        frames = []
        for fname, df in dfs_dict.items():
            temp = df.copy()
            temp['Source File'] = fname
            frames.append(temp)
        final_df = pd.concat(frames, ignore_index=True).fillna('N/A')
    else:
        merged = None
        for item in plan.get("join_map", []):
            fname = item.get("file")
            col = item.get("column")
            if fname not in dfs_dict:
                continue
            df = dfs_dict[fname].copy()
            df.columns = [str(c).strip() for c in df.columns]
            key_col = col if col in df.columns else df.columns[0]
            df['_key'] = df[key_col].astype(str).str.strip().str.lower()
            if merged is None:
                merged = df
            else:
                merged = pd.merge(merged, df, on='_key', how='outer', suffixes=('', f'_{fname[:5]}'))
        final_df = merged.drop(columns=['_key'], errors='ignore').fillna('N/A') if merged is not None else pd.concat(dfs_dict.values(), ignore_index=True)

    out_cols = [c for c in plan.get("output_columns", []) if c in final_df.columns]
    if out_cols:
        final_df = final_df[out_cols]
    return final_df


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
    for _, row in df.head(500).iterrows():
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

        start_time = time.time()
        dfs_dict = {}
        file_texts_dict = {}
        uploaded_names = []

        for file in files:
            if not file.filename:
                continue
            path = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(path)
            uploaded_names.append(file.filename)

            df = load_dataframe_if_tabular(path)
            if df is not None and not df.empty:
                dfs_dict[file.filename] = df
            file_texts_dict[file.filename] = extract_fast_text(path)

        try:
            # Case 1: Agar sabhi files tabular (CSV/Excel/DOCX table) hain aur prompt search nahi merge hai
            all_tabular = len(dfs_dict) == len(uploaded_names) and len(dfs_dict) > 0
            if all_tabular and not any(k in user_prompt.lower() for k in ['batao', 'btaye', 'find', 'search', 'sirf', 'only']):
                final_df = process_tabular_with_pandas(dfs_dict, user_prompt)
                mode_used = "Fast Pandas Merge (AI Planned)"
            else:
                # Case 2: PDF / Mixed / Specific Search Query (PyMuPDF + Smart Keyword Filter + Gemini)
                context_text, was_filtered = smart_filter_context(file_texts_dict, user_prompt)
                ai_prompt = f"""
                Aap ek expert Data Engineer hain. User ki requirement hai:
                "{user_prompt}"

                Neeche alag-alag files se nikala gaya data diya hai.
                Strict Rules:
                1. Sabhi files ke relevant data ko sahi se merge/extract karein.
                2. Agar user ne kisi specific naam ya student ki jankaari maangi hai, to sirf unhi ke records nikalein aur 'Source File' column mein file ka naam bhi likhein.
                3. Agar user ne poori lists merge karne ko kaha hai, to common columns (jaise Name, Roll No, Class, DOB, Apaar ID, Marks) ke saath clean table banayein.
                4. Missing value ke liye 'N/A' likhein.
                5. Jawab sirf valid JSON array (list of objects) mein dein.

                --- FILES DATA ---
                {context_text}
                """
                structured_data = call_gemini_json(ai_prompt)
                if isinstance(structured_data, dict):
                    structured_data = [structured_data]
                final_df = pd.DataFrame(structured_data)
                mode_used = "Smart Filtered AI Mode (Fast)" if was_filtered else "Full AI Merge Mode (PyMuPDF)"

            if final_df.empty:
                return "<h3>Blank sheet bani. Kripya file data ya prompt check karein.</h3><a href='/'>Wapas Jayein</a>"

            final_df.to_csv(LATEST_CSV_PATH, index=False)
            final_df.to_excel(LATEST_XLSX_PATH, index=False)
            save_pdf_file(final_df, LATEST_PDF_PATH)
            elapsed = round(time.time() - start_time, 1)

        except Exception as e:
            return f"<h3>Processing Error:</h3><p>{str(e)}</p><a href='/'>Wapas Jayein</a>"

        preview_df = final_df.head(200)
        table_html = preview_df.to_html(classes='data-table', index=False)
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
                .meta {{ font-size: 13px; color: #555; margin-bottom: 10px; line-height: 1.5; }}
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
                <strong>Mode:</strong> {mode_used} | <strong>Time:</strong> {elapsed} sec<br>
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
