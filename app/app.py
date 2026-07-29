"""
app.py — NL2SQL demo server.

Loads the fine-tuned model directly (no external Inference API call —
that endpoint was deprecated by Hugging Face) and serves it via Flask.
Designed to run on Hugging Face Spaces (free CPU tier, ~16GB RAM) since
the merged 1.5B model needs more RAM than a typical laptop has free.

Set HF_MODEL_ID in .env (or Spaces secrets) to point at your fine-tuned model.
HF_TOKEN is optional — only needed if your HF repo is private.
"""

import os
import sqlite3
from pathlib import Path

import torch
from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

app = Flask(__name__)

ROOT = Path(__file__).parent.parent
DB_PATH = Path(__file__).parent / "demo.db"
SCHEMA_TEXT = (ROOT / "data" / "schema.sql").read_text()

HF_MODEL_ID = os.getenv("HF_MODEL_ID", "darshanwarke7/nl2sql-qwen-coder-1.5b")
HF_TOKEN = os.getenv("HF_TOKEN")  # only needed for private repos; never hardcode this

PROMPT_TEMPLATE = """You are a SQL expert. Given a database schema and a question, write the SQL query that answers it.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""

print(f"Loading model {HF_MODEL_ID} ... (this can take 30-60s on first start)")
tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_ID, token=HF_TOKEN)
model = AutoModelForCausalLM.from_pretrained(
    HF_MODEL_ID, dtype=torch.float32, device_map="cpu", token=HF_TOKEN
)
model.eval()
print("Model loaded.")


def generate_sql(question: str) -> str:
    prompt = PROMPT_TEMPLATE.format(schema=SCHEMA_TEXT, question=question)
    inputs = tokenizer(prompt, return_tensors="pt")
    out = model.generate(
        **inputs, max_new_tokens=200, do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    sql = text.strip().split("\n")[0].strip()
    if not sql.endswith(";"):
        sql += ";"
    return sql


def run_query(sql: str):
    """Executes SQL against demo.db, read-only safe (blocks write statements)."""
    lowered = sql.strip().lower()
    forbidden = ["insert", "update", "delete", "drop", "alter", "create", "attach"]
    if any(lowered.startswith(f) or f" {f} " in lowered for f in forbidden):
        return None, "Only read (SELECT) queries are allowed in this demo."

    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        cur = conn.cursor()
        cur.execute(sql)
        rows = [dict(r) for r in cur.fetchall()]
        columns = [desc[0] for desc in cur.description] if cur.description else []
        conn.close()
        return {"columns": columns, "rows": rows}, None
    except Exception as e:
        return None, str(e)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/query", methods=["POST"])
def api_query():
    body = request.get_json(force=True)
    question = (body or {}).get("question", "").strip()
    if not question:
        return jsonify({"error": "Please enter a question."}), 400

    try:
        sql = generate_sql(question)
    except Exception as e:
        return jsonify({"error": f"Model generation failed: {e}"}), 500

    result, err = run_query(sql)
    return jsonify({
        "question": question,
        "sql": sql,
        "result": result,
        "execution_error": err,
    })


@app.route("/api/schema")
def api_schema():
    return jsonify({"schema": SCHEMA_TEXT})


if __name__ == "__main__":
    if not DB_PATH.exists():
        print(f"WARNING: {DB_PATH} not found. Run scripts/setup_demo_db.py first.")
    app.run(debug=False, host="0.0.0.0", port=int(os.getenv("PORT", 5000)))