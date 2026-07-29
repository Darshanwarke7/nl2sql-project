# NL2SQL — Fine-Tuned Natural Language to SQL Engine

Fine-tunes **Qwen2.5-Coder-1.5B-Instruct** with **QLoRA** to translate plain-English
questions into SQL queries against a custom e-commerce schema, then serves the
result through a Flask demo that runs the generated SQL live and shows base
model vs fine-tuned model side by side.

Built to run entirely on **free Google Colab (T4 GPU)** + **free Groq API** for
synthetic data generation.

---

## Why this project

Most "AI Engineer" portfolios stop at calling an LLM API. This one demonstrates
the layer above that:

- Building a **task-specific training dataset** from scratch
- Actually **fine-tuning** an open-weight model (QLoRA, 4-bit) instead of just prompting one
- Running a **rigorous, objective evaluation** (execution accuracy — not just "looks right")
- **Serving** the fine-tuned model in a real app

---

## Project structure

```
nl2sql-project/
├── data/
│   ├── schema.sql              # Custom e-commerce DB schema (6 tables)
│   ├── generate_dataset.py     # Groq-powered synthetic NL→SQL pair generator
│   └── seed_dataset.json       # 40 hand-checked starter examples (runnable without Groq)
├── training/
│   └── train_qlora.ipynb       # Colab notebook: QLoRA fine-tuning end to end
├── evaluation/
│   └── evaluate.py             # Execution accuracy + exact-match scoring, base vs tuned
├── app/
│   ├── app.py                  # Flask serving app
│   ├── templates/index.html
│   └── static/style.css
├── scripts/
│   └── setup_demo_db.py        # Builds the demo SQLite DB with sample data
├── requirements.txt
└── .env.example
```

---

## Step-by-step: how to actually build and run this

### 1. Generate the training dataset

You already have a Groq API key from your other projects — reuse it here.

```bash
cd data
cp ../.env.example ../.env   # add your GROQ_API_KEY
pip install -r ../requirements.txt --break-system-packages
python generate_dataset.py --num_examples 400
```

This produces `data/generated_dataset.json` — NL question + matching SQL query
pairs, grounded in `schema.sql`. `seed_dataset.json` (40 examples) is included
so you can test the whole pipeline before generating the full set.

Manually skim ~30 generated examples and fix anything wrong before training —
this quality pass is worth mentioning in interviews.

### 2. Build the demo database

```bash
cd scripts
python setup_demo_db.py
```

Creates `app/demo.db`, a populated SQLite DB matching `schema.sql`, so
generated SQL has real data to run against.

### 3. Fine-tune on Colab

Upload `training/train_qlora.ipynb` to Google Colab, set runtime to **T4 GPU**
(free tier), upload your dataset JSON, and run all cells. Takes roughly 1.5–3
hours for 400 examples, 3 epochs. Logs loss curves to Weights & Biases (free
account — sign up at wandb.ai).

The notebook:
- Loads Qwen2.5-Coder-1.5B-Instruct in 4-bit (bitsandbytes)
- Applies LoRA adapters (`peft`) — includes a rank ablation (r=8 vs r=16)
- Trains with `transformers.Trainer`
- Merges LoRA weights into the base model at the end
- Pushes the merged model to your Hugging Face Hub account

### 4. Evaluate

```bash
cd evaluation
python evaluate.py --model_path <your-hf-username>/nl2sql-qwen-coder-1.5b --db ../app/demo.db
```

Reports, for base model vs fine-tuned model:
- **Execution accuracy** (generated SQL run against the demo DB, results compared to ground truth — the metric that actually matters)
- **Exact-match accuracy** (secondary, string-level)
- **Error breakdown** by failure type (wrong join, wrong aggregation, wrong column, syntax error)

Save this output — it's your portfolio proof.

### 5. Run the demo app

```bash
cd app
export HF_MODEL_ID=<your-hf-username>/nl2sql-qwen-coder-1.5b
python app.py
```

Open `http://localhost:5000`. Type a question, see the generated SQL, see it
execute against the demo DB, see the result table.

---

## Deploying

- **Flask app**: Hugging Face Spaces (free, supports Python + GPU-free CPU inference for a 1.5B model at reasonable latency) or Render free tier.
- **Model**: Hugging Face Hub (free, public repo).

Netlify/Vercel won't work here since this needs a Python backend running
actual model inference — HF Spaces or Render are the right free options.

---

## What to say about this project in interviews

- "I built the dataset myself, including a manual quality pass on synthetic data"
- "I ran a LoRA rank ablation (r=8 vs r=16) and can explain the tradeoff"
- "My evaluation metric is execution accuracy, not string match, because two
  different SQL queries can be equally correct"
- "I merged and deployed the fine-tuned weights to Hugging Face Hub myself"

---

## Notes

- Model choice: Qwen2.5-Coder-1.5B-Instruct was picked because it's already
  strong at code/SQL, small enough for a free T4 (16GB VRAM with 4-bit
  quantization), and fine-tuning pushes it further on your specific schema
  conventions and question phrasing style rather than teaching it SQL from zero.
- If Colab disconnects mid-training, the notebook checkpoints every 50 steps
  to Google Drive — remount and resume from the last checkpoint.
