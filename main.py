import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'

import re
import time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch

# â”€â”€â”€ Model (already cached from Projects 81/84) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
MODEL_NAME = "distilbert-base-uncased"

# â”€â”€â”€ Schema Definitions â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
SCHEMAS = {
    "employees": ["id", "name", "age", "department", "salary", "hire_date"],
    "products":  ["id", "name", "category", "price", "stock", "supplier"],
    "orders":    ["id", "customer_id", "product_id", "quantity", "total", "order_date"],
    "students":  ["id", "name", "grade", "score", "course", "enrollment_date"],
}

# â”€â”€â”€ SQL Template Knowledge Base (NL â†’ SQL pairs for retrieval) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
KB = [
    # SELECT ALL
    ("Show all employees",                     "SELECT * FROM employees"),
    ("List all products",                      "SELECT * FROM products"),
    ("Show all orders",                        "SELECT * FROM orders"),
    ("Display all students",                   "SELECT * FROM students"),
    # SELECT name
    ("What are the names of all employees?",   "SELECT name FROM employees"),
    ("List the names of all products",         "SELECT name FROM products"),
    ("What are student names?",                "SELECT name FROM students"),
    # COUNT
    ("How many employees are there?",          "SELECT COUNT(*) FROM employees"),
    ("Count the number of products",           "SELECT COUNT(*) FROM products"),
    ("How many orders exist?",                 "SELECT COUNT(*) FROM orders"),
    ("How many students are enrolled?",        "SELECT COUNT(*) FROM students"),
    # AVG
    ("What is the average salary?",            "SELECT AVG(salary) FROM employees"),
    ("What is the average price of products?", "SELECT AVG(price) FROM products"),
    ("What is the average score of students?", "SELECT AVG(score) FROM students"),
    ("What is the average order total?",       "SELECT AVG(total) FROM orders"),
    # MAX / MIN
    ("Who is the highest paid employee?",      "SELECT name FROM employees ORDER BY salary DESC LIMIT 1"),
    ("What is the most expensive product?",    "SELECT name FROM products ORDER BY price DESC LIMIT 1"),
    ("What is the maximum price?",             "SELECT MAX(price) FROM products"),
    ("What is the minimum salary?",            "SELECT MIN(salary) FROM employees"),
    ("What is the highest student score?",     "SELECT MAX(score) FROM students"),
    # SUM
    ("What is the total revenue from all orders?", "SELECT SUM(total) FROM orders"),
    ("What is the total salary of all employees?", "SELECT SUM(salary) FROM employees"),
    # WHERE conditions
    ("Show employees in the engineering department",     "SELECT * FROM employees WHERE department = 'engineering'"),
    ("List products in the electronics category",         "SELECT * FROM products WHERE category = 'electronics'"),
    ("List employees older than 30",                      "SELECT * FROM employees WHERE age > 30"),
    ("Show products with stock less than 10",             "SELECT * FROM products WHERE stock < 10"),
    ("List students with score above 90",                 "SELECT * FROM students WHERE score > 90"),
    ("Show orders with total greater than 500",           "SELECT * FROM orders WHERE total > 500"),
    ("Find students enrolled in the math course",         "SELECT * FROM students WHERE course = 'math'"),
    ("Show employees hired after 2020",                   "SELECT * FROM employees WHERE hire_date > '2020-01-01'"),
    # GROUP BY
    ("Count employees per department",        "SELECT department, COUNT(*) FROM employees GROUP BY department"),
    ("Count products per category",           "SELECT category, COUNT(*) FROM products GROUP BY category"),
    ("Average score per course",              "SELECT course, AVG(score) FROM students GROUP BY course"),
    # ORDER BY
    ("Show employees ordered by salary",      "SELECT * FROM employees ORDER BY salary DESC"),
    ("List products ordered by price",        "SELECT * FROM products ORDER BY price ASC"),
    ("Show top 5 students by score",          "SELECT * FROM students ORDER BY score DESC LIMIT 5"),
]

# â”€â”€â”€ Test Queries â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
TEST_QUERIES = [
    ("What are the names of all employees?",             "SELECT name FROM employees"),
    ("How many products are there?",                     "SELECT COUNT(*) FROM products"),
    ("What is the average salary of employees?",         "SELECT AVG(salary) FROM employees"),
    ("List employees who work in the engineering department", "SELECT * FROM employees WHERE department = 'engineering'"),
    ("Who earns the most money?",                        "SELECT name FROM employees ORDER BY salary DESC LIMIT 1"),
    ("What is the total revenue from all orders?",       "SELECT SUM(total) FROM orders"),
    ("Show all students with a score above 90",          "SELECT * FROM students WHERE score > 90"),
    ("What is the most expensive product?",              "SELECT name FROM products ORDER BY price DESC LIMIT 1"),
    ("How many students study math?",                    "SELECT * FROM students WHERE course = 'math'"),
    ("Count number of orders",                           "SELECT COUNT(*) FROM orders"),
    ("What is the average score of students?",           "SELECT AVG(score) FROM students"),
    ("List products with low stock",                     "SELECT * FROM products WHERE stock < 10"),
    ("Show all employees sorted by salary",              "SELECT * FROM employees ORDER BY salary DESC"),
    ("What is the maximum product price?",               "SELECT MAX(price) FROM products"),
    ("How many employees per department?",               "SELECT department, COUNT(*) FROM employees GROUP BY department"),
]

# â”€â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def mean_pool(model_output, attention_mask):
    token_emb = model_output[0]
    mask_exp  = attention_mask.unsqueeze(-1).expand(token_emb.size()).float()
    return torch.sum(token_emb * mask_exp, 1) / torch.clamp(mask_exp.sum(1), min=1e-9)

def encode(texts, tokenizer, model):
    enc = tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
    with torch.no_grad():
        out = model(**enc)
    emb = mean_pool(out, enc["attention_mask"])
    return F.normalize(emb, p=2, dim=1)

def normalize_sql(sql):
    return re.sub(r'\s+', ' ', sql.lower().strip())

def token_f1(pred, ref):
    p = set(normalize_sql(pred).split())
    r = set(normalize_sql(ref).split())
    if not p or not r:
        return 0.0
    common = p & r
    prec = len(common) / len(p)
    rec  = len(common) / len(r)
    return 2*prec*rec/(prec+rec) if (prec+rec) > 0 else 0.0

def sql_clause(sql):
    s = sql.upper()
    if 'GROUP BY' in s: return 'GROUP BY'
    if 'ORDER BY' in s: return 'ORDER BY'
    if 'AVG('    in s: return 'AVG'
    if 'SUM('    in s: return 'SUM'
    if 'MAX('    in s or 'MIN(' in s: return 'MAX/MIN'
    if 'COUNT('  in s: return 'COUNT'
    if 'WHERE'   in s: return 'WHERE'
    return 'SELECT'

def main():
    print("=" * 70)
    print("Project 85: Text-to-SQL with Transformers")
    print("  Approach: Retrieval-Augmented SQL Generation via DistilBERT")
    print("=" * 70)

    # â”€â”€ 1. Load Model â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print(f"\n[*] Loading DistilBERT encoder ({MODEL_NAME})...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model     = AutoModel.from_pretrained(MODEL_NAME, use_safetensors=False)
    model.eval()
    print(f"[+] Model ready ({sum(p.numel() for p in model.parameters())/1e6:.1f}M params)\n")

    # â”€â”€ 2. Encode Knowledge Base â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("[*] Encoding SQL knowledge base...")
    kb_questions = [q for q, _ in KB]
    kb_sqls      = [s for _, s in KB]
    kb_embs      = encode(kb_questions, tokenizer, model)
    print(f"[+] Encoded {len(KB)} NL->SQL pairs into retrieval index.\n")

    # â”€â”€ 3. Retrieval-Based Inference on Test Queries â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("[*] Running Text-to-SQL retrieval on test queries...\n")
    results = []
    start = time.time()

    for nl_query, ref_sql in TEST_QUERIES:
        q_emb = encode([nl_query], tokenizer, model)
        sims  = torch.matmul(q_emb, kb_embs.T)[0]
        top_k_idx = sims.argsort(descending=True)[:3]

        best_idx  = top_k_idx[0].item()
        pred_sql  = kb_sqls[best_idx]
        top_sim   = sims[best_idx].item()
        top3_sims = [sims[i].item() for i in top_k_idx]
        top3_sqls = [kb_sqls[i.item()] for i in top_k_idx]

        f1    = token_f1(pred_sql, ref_sql)
        exact = int(normalize_sql(pred_sql) == normalize_sql(ref_sql))
        results.append({
            "query":    nl_query,
            "pred_sql": pred_sql,
            "ref_sql":  ref_sql,
            "sim":      top_sim,
            "f1":       f1,
            "exact":    exact,
            "clause":   sql_clause(ref_sql),
            "top3_sims": top3_sims,
        })
        status = "âœ“ EXACT" if exact else f"F1={f1:.2f}"
        print(f"  Q: {nl_query}")
        print(f"  â–º {pred_sql}")
        print(f"  âœŽ {ref_sql}  [{status}  sim={top_sim:.3f}]")
        print()

    elapsed = time.time() - start
    exact_n = sum(r["exact"] for r in results)
    avg_f1  = np.mean([r["f1"] for r in results])
    avg_sim = np.mean([r["sim"] for r in results])

    print(f"[+] Inference completed in {elapsed:.2f}s")
    print(f"    Exact Match  : {exact_n}/{len(results)} ({exact_n/len(results)*100:.1f}%)")
    print(f"    Avg Token F1 : {avg_f1:.4f}")
    print(f"    Avg Retrieval Sim: {avg_sim:.4f}\n")

    # â”€â”€ 4. 2x2 Dashboard â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    print("[*] Generating dashboard...")
    plt.style.use('dark_background')
    fig = plt.figure(figsize=(20, 14), facecolor='#0F172A')
    gs  = gridspec.GridSpec(2, 2, hspace=0.38, wspace=0.28)

    # Panel 1: Per-query Token F1 + Retrieval Similarity
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.set_facecolor('#1E293B')
    x   = np.arange(len(results))
    f1s = [r["f1"] for r in results]
    ss  = [r["sim"] for r in results]
    bar_c = ['#10B981' if r["exact"] else '#38BDF8' for r in results]
    ax1.bar(x, f1s, color=bar_c, alpha=0.85, label='Token F1', zorder=2)
    ax1.plot(x, ss, color='#F59E0B', linewidth=2, marker='D', markersize=5,
             label='Retrieval Sim', zorder=3)
    ax1.axhline(avg_f1, color='#EC4899', linestyle='--', linewidth=1.5,
                label=f'Avg F1={avg_f1:.2f}')
    ax1.set_ylim(0, 1.15)
    ax1.set_xlabel('Query Index', color='#94A3B8', fontsize=11)
    ax1.set_ylabel('Score', color='#94A3B8', fontsize=11)
    ax1.tick_params(colors='#94A3B8')
    ax1.grid(True, axis='y', linestyle=':', color='#334155', alpha=0.5)
    legend_el = [Patch(facecolor='#10B981', label='Exact Match'),
                 Patch(facecolor='#38BDF8', label='Partial Match')]
    ax1.legend(handles=legend_el + [
        plt.Line2D([0],[0], color='#F59E0B', marker='D', linewidth=2, label='Retrieval Sim'),
        plt.Line2D([0],[0], color='#EC4899', linestyle='--', linewidth=1.5, label=f'Avg F1={avg_f1:.2f}')
    ], facecolor='#0F172A', edgecolor='#334155', fontsize=8.5)
    ax1.set_title("Per-Query Token F1 & Retrieval Similarity", color='#38BDF8',
                  fontsize=14, fontweight='bold', pad=12)

    # Panel 2: SQL Clause Distribution Pie
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor('#1E293B')
    clause_counts = {}
    for r in results:
        c = r["clause"]
        clause_counts[c] = clause_counts.get(c, 0) + 1
    pie_colors = ['#38BDF8','#10B981','#F59E0B','#EC4899','#A78BFA','#FB923C','#34D399']
    wedges, texts, autotexts = ax2.pie(
        clause_counts.values(), labels=clause_counts.keys(),
        autopct='%1.0f%%', colors=pie_colors[:len(clause_counts)],
        startangle=140, wedgeprops=dict(edgecolor='#0F172A', linewidth=2)
    )
    for t in texts:     t.set_color('#CBD5E1')
    for t in autotexts: t.set_color('#0F172A'); t.set_fontweight('bold')
    ax2.set_title("SQL Clause Type Distribution", color='#F59E0B',
                  fontsize=14, fontweight='bold', pad=12)

    # Panel 3: Top-3 Retrieval Similarity Heatmap
    ax3 = fig.add_subplot(gs[1, 0])
    ax3.set_facecolor('#1E293B')
    heat_data = np.array([r["top3_sims"] for r in results])
    im = ax3.imshow(heat_data, cmap='viridis', aspect='auto', vmin=0.5, vmax=1.0)
    fig.colorbar(im, ax=ax3, pad=0.02, shrink=0.85).ax.tick_params(colors='#94A3B8')
    ax3.set_xticks([0,1,2])
    ax3.set_xticklabels(['Top-1 Match','Top-2 Match','Top-3 Match'],
                         color='#94A3B8', fontsize=10)
    ax3.set_yticks(range(len(results)))
    ax3.set_yticklabels([f"Q{i+1}" for i in range(len(results))],
                         color='#94A3B8', fontsize=9)
    ax3.tick_params(colors='#94A3B8')
    ax3.set_title("Top-3 Retrieval Similarity Scores", color='#10B981',
                  fontsize=14, fontweight='bold', pad=12)

    # Panel 4: Sample Predictions Report Card
    ax4 = fig.add_subplot(gs[1, 1])
    ax4.set_facecolor('#1E293B')
    ax4.axis('off')
    ax4.text(0.05, 0.95, "NATURAL LANGUAGE â†’ SQL PREDICTIONS", color='#EC4899',
             fontsize=11, fontweight='bold', transform=ax4.transAxes)

    y = 0.83
    for r in results[:6]:
        short_q = r["query"][:60] + "â€¦" if len(r["query"]) > 60 else r["query"]
        short_p = r["pred_sql"][:62] + "â€¦" if len(r["pred_sql"]) > 62 else r["pred_sql"]
        sc = '#10B981' if r["exact"] else '#F59E0B'
        st = "EXACT âœ“" if r["exact"] else f"F1={r['f1']:.2f}"
        ax4.text(0.05, y,      f"Q: {short_q}", color='#CBD5E1', fontsize=8.5,
                 transform=ax4.transAxes, fontfamily='monospace')
        ax4.text(0.05, y-0.05, f"â–º {short_p}", color='#38BDF8', fontsize=8.5,
                 transform=ax4.transAxes, fontfamily='monospace', fontstyle='italic')
        ax4.text(0.82, y-0.025, st, color=sc, fontsize=9, fontweight='bold',
                 transform=ax4.transAxes)
        ax4.plot([0.05, 0.95], [y-0.075, y-0.075], color='#334155',
                 linewidth=0.8, transform=ax4.transAxes)
        y -= 0.13

    ax4.text(0.05, 0.04,
             f"Exact: {exact_n}/{len(results)} ({exact_n/len(results)*100:.0f}%)  "
             f"Avg F1: {avg_f1:.3f}  Avg Sim: {avg_sim:.3f}  Time: {elapsed:.1f}s",
             color='#64748B', fontsize=9, transform=ax4.transAxes)
    ax4.set_title("Sample Predictions Report", color='#EC4899',
                  fontsize=14, fontweight='bold', pad=12)

    fig.suptitle("Project 85: Text-to-SQL with Transformers (DistilBERT Semantic Retrieval)",
                 fontsize=21, fontweight='bold', color='#E2E8F0', y=0.97)
    plt.tight_layout(rect=[0, 0.02, 1, 0.95])

    save_path = "text_to_sql_results.png"
    plt.savefig(save_path, dpi=120, bbox_inches='tight', facecolor='#0F172A')
    plt.close()

    print(f"[+] Dashboard saved to '{save_path}'")
    print("=" * 70)

if __name__ == "__main__":
    main()

