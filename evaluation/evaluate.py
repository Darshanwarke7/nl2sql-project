"""
evaluate.py

Evaluates a text-to-SQL model against held-out examples using:
  1. Execution accuracy — run generated SQL on the demo DB, compare result sets
  2. Exact-match accuracy — string-level match (secondary, weaker signal)
  3. Error breakdown by failure type

Usage:
    python evaluate.py --model_path <hf-username>/nl2sql-qwen-coder-1.5b --db ../app/demo.db
    python evaluate.py --model_path Qwen/Qwen2.5-Coder-1.5B-Instruct --db ../app/demo.db --label base
"""

import json
import sqlite3
import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).parent.parent
SCHEMA_TEXT = (ROOT / "data" / "schema.sql").read_text()
DATASET_PATH = ROOT / "data" / "generated_dataset.json"

PROMPT_TEMPLATE = """You are a SQL expert. Given a database schema and a question, write the SQL query that answers it.

### Schema:
{schema}

### Question:
{question}

### SQL:
"""


def load_eval_set(n=50):
    data = json.loads(DATASET_PATH.read_text())
    # last 10% was held out as val during training — reuse the same slice
    split_idx = int(len(data) * 0.9)
    return data[split_idx:][:n]


def run_sql(db_path, sql):
    try:
        conn = sqlite3.connect(db_path)
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        conn.close()
        return sorted(rows), None
    except Exception as e:
        return None, str(e)


def classify_error(pred_sql, gold_sql, error_msg):
    if error_msg:
        if "syntax" in error_msg.lower():
            return "syntax_error"
        if "no such column" in error_msg.lower():
            return "wrong_column"
        if "no such table" in error_msg.lower():
            return "wrong_table"
        return "execution_error"
    pred_lower = pred_sql.lower()
    gold_lower = gold_sql.lower()
    if "join" in gold_lower and "join" not in pred_lower:
        return "missing_join"
    if any(fn in gold_lower for fn in ["sum(", "avg(", "count("]) and \
       not any(fn in pred_lower for fn in ["sum(", "avg(", "count("]):
        return "wrong_aggregation"
    return "wrong_result"


def generate_sql(model, tokenizer, question):
    prompt = PROMPT_TEMPLATE.format(schema=SCHEMA_TEXT, question=question)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=200, do_sample=False,
                          pad_token_id=tokenizer.eos_token_id)
    decoded = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # take first line/statement, strip trailing chatter
    sql = decoded.strip().split("\n")[0].strip()
    if not sql.endswith(";"):
        sql += ";"
    return sql


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True,
                         help="HF model id or local path (base or fine-tuned)")
    parser.add_argument("--db", required=True, help="Path to demo SQLite DB")
    parser.add_argument("--label", default="fine-tuned", help="Label for this run in output")
    parser.add_argument("--n", type=int, default=50, help="Number of eval examples")
    args = parser.parse_args()

    print(f"Loading model: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    model = AutoModelForCausalLM.from_pretrained(
    args.model_path, dtype=torch.float32, device_map="cpu", low_cpu_mem_usage=True
)
    model.eval()

    eval_set = load_eval_set(args.n)
    print(f"Evaluating on {len(eval_set)} held-out examples...\n")

    exec_correct = 0
    exact_correct = 0
    error_types = {}
    results = []

    for i, ex in enumerate(eval_set):
        question, gold_sql = ex["question"], ex["sql"]
        pred_sql = generate_sql(model, tokenizer, question)

        gold_rows, gold_err = run_sql(args.db, gold_sql)
        pred_rows, pred_err = run_sql(args.db, pred_sql)

        exact_match = pred_sql.strip().rstrip(";").lower() == gold_sql.strip().rstrip(";").lower()
        exec_match = (pred_err is None and gold_err is None and pred_rows == gold_rows)

        if exact_match:
            exact_correct += 1
        if exec_match:
            exec_correct += 1
        else:
            err_type = classify_error(pred_sql, gold_sql, pred_err)
            error_types[err_type] = error_types.get(err_type, 0) + 1

        results.append({
            "question": question, "gold_sql": gold_sql, "pred_sql": pred_sql,
            "exec_match": exec_match, "exact_match": exact_match,
        })
        print(f"[{i+1}/{len(eval_set)}] exec={'OK' if exec_match else 'FAIL'}  {question[:60]}")

    n = len(eval_set)
    print(f"\n===== Results for '{args.label}' ({args.model_path}) =====")
    print(f"Execution accuracy: {exec_correct}/{n} = {exec_correct/n*100:.1f}%")
    print(f"Exact-match accuracy: {exact_correct}/{n} = {exact_correct/n*100:.1f}%")
    print("\nError breakdown (failed cases only):")
    for err_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
        print(f"  {err_type}: {count}")

    out_path = ROOT / "evaluation" / f"eval_results_{args.label}.json"
    out_path.write_text(json.dumps({
        "label": args.label, "model_path": args.model_path,
        "execution_accuracy": exec_correct / n,
        "exact_match_accuracy": exact_correct / n,
        "error_breakdown": error_types,
        "detailed_results": results,
    }, indent=2))
    print(f"\nSaved detailed results to {out_path}")


if __name__ == "__main__":
    main()
