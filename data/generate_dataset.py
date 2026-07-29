"""
generate_dataset.py

Uses the Groq API (Llama 3.3 70B) to synthetically generate NL question -> SQL
query pairs grounded in schema.sql. Produces a much larger training set on top
of the 40 hand-checked examples in seed_dataset.json.

Usage:
    python generate_dataset.py --num_examples 400 --batch_size 10

Output:
    generated_dataset.json  -- combined seed + newly generated examples
"""

import os
import json
import argparse
import time
from pathlib import Path

from dotenv import load_dotenv
from groq import Groq, RateLimitError

load_dotenv()

SCHEMA_PATH = Path(__file__).parent / "schema.sql"
SEED_PATH = Path(__file__).parent / "seed_dataset.json"
OUTPUT_PATH = Path(__file__).parent / "generated_dataset.json"

SYSTEM_PROMPT = """You are a data generation assistant creating training examples \
for a text-to-SQL model. You will be given a database schema. Generate diverse, \
realistic natural-language questions a business user might ask, paired with the \
correct SQLite SQL query that answers them.

Rules:
- Use ONLY tables and columns that exist in the schema below.
- Vary difficulty: some single-table filters, some joins across 2-3 tables, some \
aggregations (COUNT, SUM, AVG), some GROUP BY / HAVING, some subqueries, some date \
filtering with strftime.
- Vary phrasing style: some questions casual, some formal, some short, some detailed.
- SQL must be syntactically valid SQLite.
- Return ONLY a JSON array, no markdown fences, no preamble. Each item must be an \
object with exactly two keys: "question" and "sql".

SCHEMA:
{schema}
"""

USER_PROMPT_TEMPLATE = """Generate {n} new NL question -> SQL pairs for this schema. \
Do not repeat any of these existing questions (avoid duplicates or near-duplicates):

{existing_questions}

Return ONLY the JSON array of {n} new objects.
"""


def load_schema() -> str:
    return SCHEMA_PATH.read_text()


def load_seed() -> list:
    if SEED_PATH.exists():
        return json.loads(SEED_PATH.read_text())
    return []


def generate_batch(client: Groq, schema: str, existing_questions: list, n: int) -> list:
    system_msg = SYSTEM_PROMPT.format(schema=schema)
    existing_str = "\n".join(f"- {q}" for q in existing_questions[-60:])  # cap context
    user_msg = USER_PROMPT_TEMPLATE.format(n=n, existing_questions=existing_str)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        temperature=0.9,
        max_tokens=3000,
    )

    text = response.choices[0].message.content.strip()
    # strip accidental markdown fences
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        batch = json.loads(text)
    except json.JSONDecodeError:
        print("  [warn] failed to parse batch, skipping. Raw output:")
        print(text[:500])
        return []

    # basic validation
    valid = []
    for item in batch:
        if isinstance(item, dict) and "question" in item and "sql" in item:
            valid.append({"question": item["question"].strip(), "sql": item["sql"].strip()})
    return valid


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_examples", type=int, default=400,
                         help="Total number of NEW examples to generate (on top of seed set)")
    parser.add_argument("--batch_size", type=int, default=10,
                         help="Examples requested per API call")
    parser.add_argument("--resume", action="store_true",
                         help="Continue from an existing generated_dataset.json instead of starting over")
    args = parser.parse_args()

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise SystemExit(
            "GROQ_API_KEY not set. Copy .env.example to .env and add your key."
        )

    client = Groq(api_key=api_key)
    schema = load_schema()

    # Resume from a previous partial run if requested, otherwise start from seed data.
    if args.resume and OUTPUT_PATH.exists():
        all_data = json.loads(OUTPUT_PATH.read_text())
        seed_count = len(load_seed())
        print(f"Resuming from {OUTPUT_PATH}: {len(all_data)} examples already saved "
              f"({seed_count} seed + {len(all_data) - seed_count} previously generated).")
    else:
        all_data = list(load_seed())
        print(f"Starting fresh from {len(all_data)} seed examples.")

    existing_questions = [item["question"] for item in all_data]
    starting_total = len(all_data)
    generated_count = 0

    print(f"Generating {args.num_examples} new examples in batches of {args.batch_size}...")
    print("Progress is saved to disk after every batch, so it's always safe to Ctrl+C "
          "or let a rate limit stop the run — just re-run with --resume.\n")

    try:
        while generated_count < args.num_examples:
            n = min(args.batch_size, args.num_examples - generated_count)

            try:
                batch = generate_batch(client, schema, existing_questions, n)
            except RateLimitError as e:
                print(f"\nHit Groq's rate limit: {e}")
                print(f"Saved {len(all_data)} examples so far ({generated_count} new this run).")
                print("Free tier resets daily (or check the wait time in the error above). "
                      f"Re-run with --resume once it resets:\n"
                      f"  python generate_dataset.py --num_examples {args.num_examples - generated_count} --resume")
                break

            if batch:
                all_data.extend(batch)
                existing_questions.extend(item["question"] for item in batch)
                generated_count += len(batch)
                # Save after every batch — this is the fix: previously only saved at the very end,
                # so a rate limit or crash mid-run lost everything generated so far.
                OUTPUT_PATH.write_text(json.dumps(all_data, indent=2))
                print(f"  progress: {generated_count}/{args.num_examples}  (saved, {len(all_data)} total in file)")
            else:
                print("  empty/invalid batch, retrying after short pause...")
                time.sleep(2)

            time.sleep(1)  # be polite to the free-tier rate limit
    except KeyboardInterrupt:
        print(f"\nInterrupted. {len(all_data)} examples saved to {OUTPUT_PATH}. "
              f"Re-run with --resume to continue.")
        return

    print(f"\nDone this run. {len(all_data)} total examples in {OUTPUT_PATH} "
          f"({len(all_data) - starting_total} new).")
    print("IMPORTANT: manually review ~30 random generated examples before training.")
    print("Synthetic SQL can look plausible but be subtly wrong (bad joins, wrong aggregation).")


if __name__ == "__main__":
    main()