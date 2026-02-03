import streamlit as st
import pandas as pd
import sqlite3
import json
import os
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv
import plotly.express as px
import plotly.graph_objects as go

load_dotenv()

# --- Configuration ---
DB_PATH = "ledgerlm.db"
CATEGORIES = [
    "groceries", "dining", "utilities", "insurance", "healthcare",
    "entertainment", "subscriptions", "transportation", "fuel",
    "shopping", "home", "auto", "alcohol", "income", "transfer", "other"
]

# --- Database Setup ---
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL,
            amount REAL NOT NULL,
            raw_description TEXT NOT NULL,
            merchant_name TEXT,
            category TEXT DEFAULT 'other',
            account_type TEXT,
            account_name TEXT,
            is_transfer INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        );
        
        CREATE TABLE IF NOT EXISTS merchant_cache (
            raw_pattern TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            merchant_name TEXT
        );
        
        CREATE INDEX IF NOT EXISTS idx_transactions_date ON transactions(date);
        CREATE INDEX IF NOT EXISTS idx_transactions_category ON transactions(category);
    """)
    conn.commit()
    conn.close()

# --- CSV Parsing ---
def parse_csv(file, account_type: str, account_name: str) -> pd.DataFrame:
    """Parse CSV file - adjust based on your bank's format"""
    # Reset file pointer in case it was read before
    file.seek(0)
    
    df = pd.read_csv(file, header=None)
    
    # Debug: show what we got
    st.write(f"DEBUG: Loaded {len(df)} rows, {len(df.columns)} columns")
    
    # Your credit card format: date, amount, *, "", description
    if len(df.columns) >= 5:
        df = df.iloc[:, [0, 1, 4]]  # date, amount, description
        df.columns = ['date', 'amount', 'raw_description']
    elif len(df.columns) >= 3:
        # Fallback for simpler formats (date, amount, description)
        df = df.iloc[:, [0, 1, 2]]
        df.columns = ['date', 'amount', 'raw_description']
    else:
        raise ValueError(f"CSV must have at least 3 columns, got {len(df.columns)}")
    
    df['date'] = pd.to_datetime(df['date'], format='%m/%d/%Y').dt.strftime('%Y-%m-%d')
    df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
    df['account_type'] = account_type
    df['account_name'] = account_name
    
    # Detect transfers (credit card payments)
    df['is_transfer'] = df['raw_description'].str.contains(
        'PAYMENT THANK YOU|ONLINE PAYMENT|TRANSFER|PYMT', 
        case=False, na=False
    ).astype(int)
    
    return df.dropna(subset=['date', 'amount', 'raw_description'])

# --- LLM Categorization ---
def get_cached_categories(descriptions: list[str]) -> dict:
    """Check merchant cache for known descriptions"""
    conn = get_db()
    cache = {}
    for desc in descriptions:
        # Normalize description for matching
        pattern = desc.upper().strip()[:50]
        row = conn.execute(
            "SELECT category, merchant_name FROM merchant_cache WHERE raw_pattern = ?",
            (pattern,)
        ).fetchone()
        if row:
            cache[desc] = {"category": row["category"], "merchant": row["merchant_name"]}
    conn.close()
    return cache

def save_to_cache(desc: str, category: str, merchant: str):
    """Save categorization to cache"""
    conn = get_db()
    pattern = desc.upper().strip()[:50]
    conn.execute(
        "INSERT OR REPLACE INTO merchant_cache (raw_pattern, category, merchant_name) VALUES (?, ?, ?)",
        (pattern, category, merchant)
    )
    conn.commit()
    conn.close()

def categorize_with_llm(descriptions: list[str]) -> list[dict]:
    """Batch categorize transactions using OpenAI"""
    client = OpenAI()
    
    prompt = f"""Categorize these financial transactions. Return a JSON object with a "results" array.

Categories: {', '.join(CATEGORIES)}

For each transaction, determine:
- category: best matching category from the list
- merchant: cleaned up merchant name (e.g., "WEGMANS ONLINE SHOPPING" -> "Wegmans")

Transactions:
{chr(10).join(f'{i+1}. {d}' for i, d in enumerate(descriptions))}

Return JSON like: {{"results": [{{"category": "groceries", "merchant": "Wegmans"}}, ...]}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a financial transaction categorizer. Always respond with valid JSON."},
                {"role": "user", "content": prompt}
            ],
            response_format={"type": "json_object"},
            temperature=0
        )
        result = json.loads(response.choices[0].message.content)
        return result.get("results", [])
    except Exception as e:
        st.error(f"LLM Error: {e}")
        return [{"category": "other", "merchant": ""} for _ in descriptions]

def categorize_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Categorize all transactions, using cache when possible"""
    descriptions = df['raw_description'].tolist()
    
    # Check cache first
    cached = get_cached_categories(descriptions)
    
    # Find uncached descriptions
    uncached_indices = [i for i, d in enumerate(descriptions) if d not in cached]
    uncached_descriptions = [descriptions[i] for i in uncached_indices]
    
    # Categorize uncached in batches
    categories = ["other"] * len(descriptions)
    merchants = [""] * len(descriptions)
    
    # Apply cached results
    for i, desc in enumerate(descriptions):
        if desc in cached:
            categories[i] = cached[desc]["category"]
            merchants[i] = cached[desc]["merchant"]
    
    # LLM categorize uncached (in batches of 25)
    if uncached_descriptions:
        batch_size = 25
        progress = st.progress(0, text="Categorizing transactions...")
        
        for batch_start in range(0, len(uncached_descriptions), batch_size):
            batch_end = min(batch_start + batch_size, len(uncached_descriptions))
            batch = uncached_descriptions[batch_start:batch_end]
            
            results = categorize_with_llm(batch)
            
            for j, result in enumerate(results):
                original_idx = uncached_indices[batch_start + j]
                cat = result.get("category", "other")
                merch = result.get("merchant", "")
                
                # Validate category
                if cat not in CATEGORIES:
                    cat = "other"
                
                categories[original_idx] = cat
                merchants[original_idx] = merch
                
                # Save to cache
                save_to_cache(descriptions[original_idx], cat, merch)
            
            progress.progress((batch_end) / len(uncached_descriptions))
        
        progress.empty()
    
    df['category'] = categories
    df['merchant_name'] = merchants
    
    # Override: transfers should always be 'transfer'
    df.loc[df['is_transfer'] == 1, 'category'] = 'transfer'
    
    return df

# --- Database Operations ---
def save_transactions(df: pd.DataFrame):
    """Save transactions to database"""
    conn = get_db()
    for _, row in df.iterrows():
        conn.execute("""
            INSERT INTO transactions (date, amount, raw_description, merchant_name, 
                                      category, account_type, account_name, is_transfer)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            row['date'], row['amount'], row['raw_description'], row.get('merchant_name', ''),
            row['category'], row['account_type'], row['account_name'], row.get('is_transfer', 0)
        ))
    conn.commit()
    conn.close()

def get_transactions(start_date=None, end_date=None, category=None) -> pd.DataFrame:
    """Fetch transactions with optional filters"""
    conn = get_db()
    query = "SELECT * FROM transactions WHERE 1=1"
    params = []
    
    if start_date:
        query += " AND date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND date <= ?"
        params.append(end_date)
    if category and category != "All":
        query += " AND category = ?"
        params.append(category)
    
    query += " ORDER BY date DESC"
    
    df = pd.read_sql_query(query, conn, params=params)
    conn.close()
    return df

def update_transaction_category(tx_id: int, new_category: str):
    """Update a transaction's category"""
    conn = get_db()
    conn.execute("UPDATE transactions SET category = ? WHERE id = ?", (new_category, tx_id))
    conn.commit()
    conn.close()

def delete_all_transactions():
    """Clear all transactions"""
    conn = get_db()
    conn.execute("DELETE FROM transactions")
    conn.commit()
    conn.close()

# --- UI Components ---
def show_upload_page():
    st.header("📤 Upload CSV")
    
    col1, col2 = st.columns(2)
    with col1:
        account_type = st.selectbox("Account Type", ["credit_card", "checking", "savings"])
    with col2:
        account_name = st.text_input("Account Name (optional)", placeholder="e.g., Chase Sapphire")
    
    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    
    if uploaded_file:
        try:
            df = parse_csv(uploaded_file, account_type, account_name or account_type)
            
            st.subheader(f"Preview ({len(df)} transactions)")
            st.dataframe(df[['date', 'amount', 'raw_description']].head(20), width="stretch")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🤖 Import & Categorize", type="primary", use_container_width=True):
                    with st.spinner("Categorizing with AI..."):
                        df = categorize_transactions(df)
                        save_transactions(df)
                    st.success(f"✅ Imported {len(df)} transactions!")
                    st.rerun()
            with col2:
                if st.button("📥 Import Without Categorizing", use_container_width=True):
                    df['category'] = 'other'
                    df['merchant_name'] = ''
                    save_transactions(df)
                    st.success(f"✅ Imported {len(df)} transactions!")
                    st.rerun()
                    
        except Exception as e:
            st.error(f"Error parsing CSV: {e}")

def show_transactions_page():
    st.header("📋 Transactions")
    
    # Filters
    col1, col2, col3 = st.columns(3)
    with col1:
        start_date = st.date_input("Start Date", value=datetime(2025, 1, 1))
    with col2:
        end_date = st.date_input("End Date", value=datetime.now())
    with col3:
        category_filter = st.selectbox("Category", ["All"] + CATEGORIES)
    
    df = get_transactions(
        start_date.strftime('%Y-%m-%d'),
        end_date.strftime('%Y-%m-%d'),
        category_filter
    )
    
    if df.empty:
        st.info("No transactions found. Upload a CSV to get started!")
        return
    
    # Summary stats
    expenses = df[df['amount'] < 0]['amount'].sum()
    income = df[df['amount'] > 0]['amount'].sum()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Income", f"${income:,.2f}")
    col2.metric("Total Expenses", f"${abs(expenses):,.2f}")
    col3.metric("Net", f"${income + expenses:,.2f}")
    
    # Editable transactions table
    st.subheader(f"Transactions ({len(df)})")
    
    # Add category editor
    edited_df = st.data_editor(
        df[['id', 'date', 'amount', 'merchant_name', 'raw_description', 'category', 'account_name']],
        column_config={
            "id": st.column_config.NumberColumn("ID", disabled=True),
            "date": st.column_config.TextColumn("Date", disabled=True),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f", disabled=True),
            "merchant_name": st.column_config.TextColumn("Merchant", disabled=True),
            "raw_description": st.column_config.TextColumn("Description", disabled=True, width="large"),
            "category": st.column_config.SelectboxColumn("Category", options=CATEGORIES, required=True),
            "account_name": st.column_config.TextColumn("Account", disabled=True),
        },
        hide_index=True,
        width="stretch",
        num_rows="fixed"
    )
    
    # Save category changes
    if st.button("💾 Save Category Changes"):
        changes = 0
        for _, row in edited_df.iterrows():
            original = df[df['id'] == row['id']]['category'].iloc[0]
            if row['category'] != original:
                update_transaction_category(row['id'], row['category'])
                # Update cache too
                desc = df[df['id'] == row['id']]['raw_description'].iloc[0]
                save_to_cache(desc, row['category'], row['merchant_name'] or '')
                changes += 1
        if changes:
            st.success(f"Updated {changes} transaction(s)")
            st.rerun()
        else:
            st.info("No changes to save")

def show_reports_page():
    st.header("📊 Monthly Reports")
    
    df = get_transactions()
    
    if df.empty:
        st.info("No transactions to report. Upload some CSVs first!")
        return
    
    df['date'] = pd.to_datetime(df['date'])
    df['month'] = df['date'].dt.to_period('M').astype(str)
    
    # Month selector
    months = sorted(df['month'].unique(), reverse=True)
    selected_month = st.selectbox("Select Month", months)
    
    month_df = df[df['month'] == selected_month]
    
    # Exclude transfers from spending analysis
    spending_df = month_df[(month_df['amount'] < 0) & (month_df['category'] != 'transfer')]
    income_df = month_df[(month_df['amount'] > 0) & (month_df['category'] != 'transfer')]
    
    # Summary
    total_spent = abs(spending_df['amount'].sum())
    total_income = income_df['amount'].sum()
    
    col1, col2, col3 = st.columns(3)
    col1.metric("💰 Income", f"${total_income:,.2f}")
    col2.metric("💸 Spending", f"${total_spent:,.2f}")
    col3.metric("📈 Net", f"${total_income - total_spent:,.2f}")
    
    st.divider()
    
    # Category breakdown
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Spending by Category")
        category_totals = spending_df.groupby('category')['amount'].sum().abs().sort_values(ascending=True)
        
        if not category_totals.empty:
            fig = px.bar(
                x=category_totals.values,
                y=category_totals.index,
                orientation='h',
                labels={'x': 'Amount ($)', 'y': 'Category'},
                color=category_totals.values,
                color_continuous_scale='Blues'
            )
            fig.update_layout(showlegend=False, coloraxis_showscale=False)
            st.plotly_chart(fig)
    
    with col2:
        st.subheader("Spending Distribution")
        if not category_totals.empty:
            fig = px.pie(
                values=category_totals.values,
                names=category_totals.index,
                hole=0.4
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            st.plotly_chart(fig)
    
    # Category details table
    st.subheader("Category Details")
    category_summary = spending_df.groupby('category').agg(
        count=('amount', 'count'),
        total=('amount', lambda x: abs(x.sum()))
    ).sort_values('total', ascending=False)
    category_summary['avg'] = category_summary['total'] / category_summary['count']
    category_summary.columns = ['# Transactions', 'Total', 'Average']
    
    st.dataframe(
        category_summary.style.format({'Total': '${:,.2f}', 'Average': '${:,.2f}'}),
        width="stretch"
    )
    
    # Monthly trends
    st.divider()
    st.subheader("📈 Monthly Trends")
    
    monthly_totals = df[df['category'] != 'transfer'].groupby('month').agg(
        income=('amount', lambda x: x[x > 0].sum()),
        spending=('amount', lambda x: abs(x[x < 0].sum()))
    ).reset_index()
    
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Income', x=monthly_totals['month'], y=monthly_totals['income'], marker_color='green'))
    fig.add_trace(go.Bar(name='Spending', x=monthly_totals['month'], y=monthly_totals['spending'], marker_color='red'))
    fig.update_layout(barmode='group', xaxis_title='Month', yaxis_title='Amount ($)')
    st.plotly_chart(fig)

def show_settings_page():
    st.header("⚙️ Settings")
    
    st.subheader("Database")
    
    conn = get_db()
    tx_count = conn.execute("SELECT COUNT(*) FROM transactions").fetchone()[0]
    cache_count = conn.execute("SELECT COUNT(*) FROM merchant_cache").fetchone()[0]
    conn.close()
    
    col1, col2 = st.columns(2)
    col1.metric("Transactions", tx_count)
    col2.metric("Cached Merchants", cache_count)
    
    st.divider()
    
    st.subheader("⚠️ Danger Zone")
    
    # Use session state for confirmation flow
    if 'confirm_delete' not in st.session_state:
        st.session_state.confirm_delete = False
    
    if not st.session_state.confirm_delete:
        if st.button("🗑️ Delete All Transactions", type="secondary"):
            st.session_state.confirm_delete = True
            st.rerun()
    else:
        st.warning("Are you sure? This cannot be undone!")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("Yes, delete everything", type="primary"):
                delete_all_transactions()
                st.session_state.confirm_delete = False
                st.success("All transactions deleted!")
                st.rerun()
        with col2:
            if st.button("Cancel"):
                st.session_state.confirm_delete = False
                st.rerun()

# --- Main App ---
def main():
    st.set_page_config(
        page_title="LedgerLM",
        page_icon="💰",
        layout="wide"
    )
    
    init_db()
    
    st.sidebar.title("💰 LedgerLM")
    st.sidebar.caption("AI-powered personal finance")
    
    page = st.sidebar.radio(
        "Navigation",
        ["📊 Reports", "📋 Transactions", "📤 Upload", "⚙️ Settings"],
        label_visibility="collapsed"
    )
    
    if page == "📤 Upload":
        show_upload_page()
    elif page == "📋 Transactions":
        show_transactions_page()
    elif page == "📊 Reports":
        show_reports_page()
    elif page == "⚙️ Settings":
        show_settings_page()

if __name__ == "__main__":
    main()
