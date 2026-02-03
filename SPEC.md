# LedgerLM - Project Specification (Personal POC)

## Overview

LedgerLM is a **personal** finance tool to upload bank/credit card CSVs, auto-categorize transactions with an LLM, and view monthly spending breakdowns.

**Target user:** Just you. No auth needed. Run locally or deploy as a single-user app.

---

## Core Features

1. **CSV Upload** - Drop in credit card & checking CSVs
2. **LLM Categorization** - Auto-categorize transactions via OpenAI
3. **Monthly View** - See income vs expenses, category breakdown
4. **Override Categories** - Fix any miscategorized transactions

---

## Simplified Tech Stack

### Option A: Pure Local (Simplest)
| Technology | Purpose |
|------------|---------|
| **Python + Streamlit** | UI + backend in one file |
| **SQLite** | Local database (single file) |
| **OpenAI API** | Transaction categorization |

### Option B: Web App (Deployable)
| Technology | Purpose |
|------------|---------|
| **Next.js** | React framework |
| **SQLite + Turso** | SQLite on the edge (or local file) |
| **OpenAI API** | Transaction categorization |

### Recommendation: **Option A (Streamlit + SQLite)**

Why?
- Single Python file can do everything
- SQLite is a single `.db` file - back it up anywhere
- Streamlit gives you a nice UI with almost no code
- No auth needed for personal use
- Run locally or deploy to Streamlit Cloud for free

---

## Database Schema (SQLite)

```sql
CREATE TABLE transactions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    date TEXT NOT NULL,              -- ISO format: 2026-01-31
    amount REAL NOT NULL,            -- Positive = income, negative = expense
    raw_description TEXT NOT NULL,
    merchant_name TEXT,              -- Cleaned name from LLM
    category TEXT DEFAULT 'uncategorized',
    account_type TEXT,               -- 'credit_card' or 'checking'
    account_name TEXT,               -- 'Chase Sapphire', etc
    is_transfer INTEGER DEFAULT 0,   -- 1 if it's a CC payment/transfer
    created_at TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE merchant_cache (
    raw_pattern TEXT PRIMARY KEY,    -- "WEGMANS ONLINE SHOPPING"
    category TEXT NOT NULL,
    merchant_name TEXT
);

CREATE INDEX idx_transactions_date ON transactions(date);
CREATE INDEX idx_transactions_category ON transactions(category);
```

---

## Categories

```python
CATEGORIES = [
    "groceries",
    "dining",
    "utilities",
    "insurance", 
    "healthcare",
    "entertainment",
    "subscriptions",
    "transportation",
    "fuel",
    "shopping",
    "home",
    "auto",
    "alcohol",
    "income",
    "transfer",
    "other"
]
```

---

## Project Structure

```
ledgerlm/
├── app.py                 # Streamlit app (everything in one file!)
├── ledgerlm.db           # SQLite database (auto-created)
├── requirements.txt
├── .env                  # OPENAI_API_KEY
└── README.md
```

Or if you want slightly more organization:

```
ledgerlm/
├── app.py                # Streamlit UI
├── db.py                 # SQLite helpers
├── categorizer.py        # OpenAI integration
├── parser.py             # CSV parsing
├── ledgerlm.db
├── requirements.txt
└── .env
```

---

## Implementation

### requirements.txt
```
streamlit
pandas
openai
python-dotenv
plotly
```

### Core Flow

```python
# app.py (simplified)
import streamlit as st
import pandas as pd
import sqlite3
from openai import OpenAI

# 1. Upload CSV
uploaded = st.file_uploader("Upload CSV", type="csv")

# 2. Parse & show preview
if uploaded:
    df = parse_csv(uploaded)
    st.dataframe(df)
    
    if st.button("Import & Categorize"):
        # 3. Categorize with LLM (batch)
        df = categorize_transactions(df)
        
        # 4. Save to SQLite
        save_to_db(df)

# 5. Show monthly breakdown
show_monthly_report()
```

---

## LLM Categorization (Simple)

```python
from openai import OpenAI

client = OpenAI()

def categorize_batch(descriptions: list[str]) -> list[dict]:
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{
            "role": "system",
            "content": """Categorize these transactions. Return JSON array.
Categories: groceries, dining, utilities, insurance, healthcare, 
entertainment, subscriptions, transportation, fuel, shopping, 
home, auto, alcohol, income, transfer, other

Example output:
[{"category": "groceries", "merchant": "Wegmans"}, ...]"""
        }, {
            "role": "user", 
            "content": "\n".join(descriptions)
        }],
        response_format={"type": "json_object"}
    )
    return json.loads(response.choices[0].message.content)
```

---

## CSV Parsing (Your Format)

```python
def parse_credit_card_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file, header=None, 
                     names=['date', 'amount', 'col2', 'col3', 'description'])
    df = df[['date', 'amount', 'description']]
    df['date'] = pd.to_datetime(df['date'], format='%m/%d/%Y')
    df['amount'] = df['amount'].astype(float)
    df['account_type'] = 'credit_card'
    return df
```

---

## Deployment Options

### Local Only (Simplest)
```bash
pip install -r requirements.txt
streamlit run app.py
# Opens at http://localhost:8501
```

### Streamlit Cloud (Free)
1. Push to GitHub
2. Go to share.streamlit.io
3. Connect repo, deploy
4. Add `OPENAI_API_KEY` to secrets

### Self-hosted
- Any VPS with Python
- Or run in Docker

---

## Cost

| Item | Cost |
|------|------|
| Streamlit Cloud | Free |
| SQLite | Free (it's a file) |
| OpenAI (~500 transactions) | ~$0.10 |
| **Total** | **~$0.10/month** |

---

## What We Removed

~~PostgreSQL~~ → SQLite (single file, zero setup)
~~NextAuth~~ → No auth (it's just for you)
~~Prisma~~ → Raw SQL or just pandas
~~Vercel~~ → Streamlit Cloud or local
~~Complex API routes~~ → Streamlit handles it all

---

## Getting Started

```bash
cd LedgerLM
python -m venv venv
source venv/bin/activate
pip install streamlit pandas openai python-dotenv plotly

# Create .env
echo "OPENAI_API_KEY=sk-..." > .env

# Run it
streamlit run app.py
```
