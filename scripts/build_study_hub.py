"""Build the self-contained GitHub Pages site in docs/ using standard-library Python."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

FRAMEWORKS = {'ml': {'theme': '',
        'steps': [{'title': 'Clarify the Product Goal & Constraints',
                   'items': ['<strong>Business → ML objective:</strong> translate what the product wants (e.g., long-term retention, verified answers, prevented fraud) into a concrete prediction target without creating clickbait or gaming loops.',
                             '<strong>Scope &amp; modality:</strong> clarify what inputs exist (tabular logs, text, images, session events) and whether predictions run live per request or offline in batch.',
                             '<strong>Scale &amp; latency budget:</strong> pin down rough catalog size, QPS and p95/p99 latency (e.g., 150 ms for a feed vs. 2–5 s streaming for RAG).'],
                   'tags': ['Scope', 'Live vs Batch', 'Latency']},
                  {'title': 'Lock Online & Offline Metrics First',
                   'items': ['<strong>Online north-star + guardrails:</strong> pair the primary win metric (conversions, completed tasks, retention) with hard guardrails (p99 latency, hide/bounce rate, cost, safety/ACL leaks).',
                             '<strong>Stage-matched offline metrics:</strong> grade candidate retrieval on coverage (<code>Recall@K</code>), rankers on ordering (<code>NDCG@K</code>, <code>PR-AUC</code>), and probability heads on calibration (<code>LogLoss</code>, <code>ECE</code>).'],
                   'tags': ['Online', 'Offline', 'Guardrails']},
                  {'title': 'Sketch the End-to-End Architecture (V0 → V1)',
                   'items': ['<strong>Start with a simple baseline:</strong> state a non-ML or lightweight baseline you could ship in week 1, then explain which bottleneck justifies a multi-stage pipeline.',
                             '<strong>Funnel decomposition:</strong> for large catalogs or corpora, separate fast candidate retrieval → feature hydration / reranking → final business policy &amp; filtering.'],
                   'tags': ['Two-Stage Funnel']},
                  {'title': 'Data, Labels & Leak-Free Splits',
                   'items': ['<strong>Honest labels &amp; negatives:</strong> separate observed dislikes (hides, bounces) from unexposed items, respect delayed conversion windows, and sample negatives carefully.',
                             '<strong>Features &amp; point-in-time joins:</strong> combine slow historical profiles with fresh in-session signals, computing every training feature strictly as of request time.',
                             '<strong>Evaluation split:</strong> split chronologically (or by user/query group) so future facts never leak into training.'],
                   'tags': ['Labels', 'Features', 'Temporal Split']},
                  {'title': 'Modeling Progression & Loss Choice',
                   'items': ['<strong>Earn complexity:</strong> progress from heuristic / GBDT baseline → two-tower / fine-tuned encoder → sequence or multi-task architecture only where offline + latency math justify it.',
                             '<strong>Match loss to serving:</strong> use pointwise cross-entropy when downstream formulas need calibrated probabilities; use pairwise/listwise or contrastive losses when relative order is enough.'],
                   'tags': ['Baseline First', 'Loss', 'Calibration']},
                  {'title': 'Serving, Monitoring & Failure Loops',
                   'items': ['<strong>Fast path &amp; fallbacks:</strong> precompute static item/doc representations offline, cache safely within permission boundaries, and define graceful fallbacks when a model times out.',
                             '<strong>Post-launch operations:</strong> shadow → canary → A/B ramp, monitor score/feature drift before delayed labels arrive, and debug train–serve skew before blindly retraining.'],
                   'tags': ['Serving', 'Policy Layer', 'Drift']}]},
              'agent': {'theme': '',
        'steps': [{'title': 'Decide What Needs an Agent & Split Actions by Risk',
                   'items': ['<strong>Plain code vs. agent loop:</strong> use fixed code steps when the workflow is predictable (status checks, simple lookups); use a bounded agent loop only when step 2 genuinely depends on what step 1 finds.',
                             '<strong>Three action risk levels:</strong> let <em>read-only lookups</em> and <em>reversible drafts</em> run automatically, but require human sign-off (with a clear preview) plus a unique retry key before any <em>irreversible write</em> (sending external emails, booking calendars, updating records).'],
                   'tags': ['Workflow vs Loop', 'Risk Tiers']},
                  {'title': 'Sketch the Core Boxes First (V0 → V1)',
                   'items': ['<strong>Minimum box list:</strong> client + API gateway (auth, quotas), an agent loop runner (the harness), a model gateway, tools behind a permission-checking proxy, a sandbox if the agent runs code, a run store + memory, and traces feeding offline evals. Naming these in the first two minutes gives the rest of the discussion a map.',
                             '<strong>Grow it only when needed:</strong> V0 is one loop with 3–5 read-only tools and full step logging; add a durable run store and approvals once there are writes or long runs, a sandbox once code execution is needed, and subagents only for parallel read-only fan-out.'],
                   'tags': ['Components', 'V0 → V1']},
                  {'title': 'Design the Orchestrator, Tools & Loop Limits',
                   'items': ['<strong>One lead orchestrator:</strong> keep a single lead agent in charge of writes; only spin up parallel read-only helpers for independent batch lookups (such as reading 10 resumes or 5 filings at once).',
                             '<strong>Clean tools &amp; hard limits:</strong> bundle tiny API calls into high-level tools, load instructions only when needed so prompts stay short, check user permissions on every read, and cap max steps, time, cost, and repeated identical calls.'],
                   'tags': ['Orchestrator', 'Tools', 'Limits']},
                  {'title': 'Manage Working Context & Three Memory Layers',
                   'items': ['<strong>Keep the top of the prompt fixed:</strong> leave system instructions and tool lists unchanged at the top so GPU prefix caching stays warm; store bulky tool outputs behind short file or table handles and summarize older turns while keeping IDs, rules, and error messages intact.',
                             '<strong>Three separate memory layers:</strong> separate (1) current working context, (2) a durable step-by-step run log for crash recovery and audits, and (3) editable long-term user preferences so unverified guesses do not pollute future runs.'],
                   'tags': ['Context', 'Prefix Cache', 'Memory']},
                  {'title': 'Protect Against Untrusted Text & Permission Leaks',
                   'items': ['<strong>Treat external text as untrusted:</strong> emails, web pages, and resumes can hide malicious instructions; separate reading from acting so a read-only parser pulls structured fields while a separate planner handles actions under hard code rules.',
                             '<strong>Lock down secrets &amp; outbound calls:</strong> keep API keys outside the sandbox in a host proxy, restrict outbound domains, and log every action with source citations.'],
                   'tags': ['Security', 'ACLs', 'Audit']},
                  {'title': 'Evals & Production Observability',
                   'items': ['<strong>Grade real outcomes across repeated runs:</strong> test in resettable sandboxes and check final database/file state (consistency across all tries, not just 1-in-5 luck); use code checks for rules and schemas, and human-checked binary LLM judges only for subjective quality.',
                             '<strong>Track live behavior:</strong> log every step, watch implicit user signals (accept rate, manual edits, copies, immediate re-asks), and turn confirmed production bugs into permanent offline tests.'],
                   'tags': ['Evals', 'Observability', 'Tracing']}]}}


LC_GROUPS = [
    {
        "category": "Arrays, Hashing & Prefix Sums",
        "problems": [
            {"n": 1, "title": "Two Sum", "slug": "two-sum", "diff": "E", "tier": "core"},
            {"n": 49, "title": "Group Anagrams", "slug": "group-anagrams", "diff": "M", "tier": "core"},
            {"n": 238, "title": "Product of Array Except Self", "slug": "product-of-array-except-self", "diff": "M", "tier": "core"},
            {"n": 128, "title": "Longest Consecutive Sequence", "slug": "longest-consecutive-sequence", "diff": "M", "tier": "core"},
            {"n": 347, "title": "Top K Frequent Elements", "slug": "top-k-frequent-elements", "diff": "M", "tier": "core"},
            {"n": 560, "title": "Subarray Sum Equals K", "slug": "subarray-sum-equals-k", "diff": "M", "tier": "core"},
            {"n": 36, "title": "Valid Sudoku", "slug": "valid-sudoku", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Two Pointers & Sliding Window",
        "problems": [
            {"n": 125, "title": "Valid Palindrome", "slug": "valid-palindrome", "diff": "E", "tier": "core"},
            {"n": 15, "title": "3Sum", "slug": "3sum", "diff": "M", "tier": "core"},
            {"n": 11, "title": "Container With Most Water", "slug": "container-with-most-water", "diff": "M", "tier": "core"},
            {"n": 3, "title": "Longest Substring Without Repeating Characters", "slug": "longest-substring-without-repeating-characters", "diff": "M", "tier": "core"},
            {"n": 424, "title": "Longest Repeating Character Replacement", "slug": "longest-repeating-character-replacement", "diff": "M", "tier": "core"},
            {"n": 567, "title": "Permutation in String", "slug": "permutation-in-string", "diff": "M", "tier": "core"},
            {"n": 76, "title": "Minimum Window Substring", "slug": "minimum-window-substring", "diff": "H", "tier": "core"},
        ],
    },
    {
        "category": "Binary Search",
        "problems": [
            {"n": 704, "title": "Binary Search", "slug": "binary-search", "diff": "E", "tier": "core"},
            {"n": 33, "title": "Search in Rotated Sorted Array", "slug": "search-in-rotated-sorted-array", "diff": "M", "tier": "core"},
            {"n": 153, "title": "Find Minimum in Rotated Sorted Array", "slug": "find-minimum-in-rotated-sorted-array", "diff": "M", "tier": "core"},
            {"n": 875, "title": "Koko Eating Bananas", "slug": "koko-eating-bananas", "diff": "M", "tier": "core"},
            {"n": 34, "title": "Find First and Last Position of Element", "slug": "find-first-and-last-position-of-element-in-sorted-array", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Stacks & Intervals",
        "problems": [
            {"n": 20, "title": "Valid Parentheses", "slug": "valid-parentheses", "diff": "E", "tier": "core"},
            {"n": 155, "title": "Min Stack", "slug": "min-stack", "diff": "M", "tier": "core"},
            {"n": 739, "title": "Daily Temperatures", "slug": "daily-temperatures", "diff": "M", "tier": "core"},
            {"n": 56, "title": "Merge Intervals", "slug": "merge-intervals", "diff": "M", "tier": "core"},
            {"n": 57, "title": "Insert Interval", "slug": "insert-interval", "diff": "M", "tier": "core"},
            {"n": 435, "title": "Non-overlapping Intervals", "slug": "non-overlapping-intervals", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Linked Lists & LRU",
        "problems": [
            {"n": 206, "title": "Reverse Linked List", "slug": "reverse-linked-list", "diff": "E", "tier": "core"},
            {"n": 21, "title": "Merge Two Sorted Lists", "slug": "merge-two-sorted-lists", "diff": "E", "tier": "core"},
            {"n": 141, "title": "Linked List Cycle", "slug": "linked-list-cycle", "diff": "E", "tier": "core"},
            {"n": 143, "title": "Reorder List", "slug": "reorder-list", "diff": "M", "tier": "core"},
            {"n": 146, "title": "LRU Cache", "slug": "lru-cache", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Trees",
        "problems": [
            {"n": 104, "title": "Maximum Depth of Binary Tree", "slug": "maximum-depth-of-binary-tree", "diff": "E", "tier": "core"},
            {"n": 102, "title": "Binary Tree Level Order Traversal", "slug": "binary-tree-level-order-traversal", "diff": "M", "tier": "core"},
            {"n": 98, "title": "Validate Binary Search Tree", "slug": "validate-binary-search-tree", "diff": "M", "tier": "core"},
            {"n": 236, "title": "Lowest Common Ancestor of a Binary Tree", "slug": "lowest-common-ancestor-of-a-binary-tree", "diff": "M", "tier": "core"},
            {"n": 543, "title": "Diameter of Binary Tree", "slug": "diameter-of-binary-tree", "diff": "E", "tier": "core"},
            {"n": 230, "title": "Kth Smallest Element in a BST", "slug": "kth-smallest-element-in-a-bst", "diff": "M", "tier": "core"},
            {"n": 105, "title": "Construct Binary Tree from Preorder and Inorder", "slug": "construct-binary-tree-from-preorder-and-inorder-traversal", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Graphs, BFS & DFS",
        "problems": [
            {"n": 200, "title": "Number of Islands", "slug": "number-of-islands", "diff": "M", "tier": "core"},
            {"n": 133, "title": "Clone Graph", "slug": "clone-graph", "diff": "M", "tier": "core"},
            {"n": 207, "title": "Course Schedule", "slug": "course-schedule", "diff": "M", "tier": "core"},
            {"n": 994, "title": "Rotting Oranges", "slug": "rotting-oranges", "diff": "M", "tier": "core"},
            {"n": 417, "title": "Pacific Atlantic Water Flow", "slug": "pacific-atlantic-water-flow", "diff": "M", "tier": "core"},
            {"n": 721, "title": "Accounts Merge", "slug": "accounts-merge", "diff": "M", "tier": "core"},
            {"n": 743, "title": "Network Delay Time", "slug": "network-delay-time", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Heaps & Backtracking",
        "problems": [
            {"n": 215, "title": "Kth Largest Element in an Array", "slug": "kth-largest-element-in-an-array", "diff": "M", "tier": "core"},
            {"n": 973, "title": "K Closest Points to Origin", "slug": "k-closest-points-to-origin", "diff": "M", "tier": "core"},
            {"n": 621, "title": "Task Scheduler", "slug": "task-scheduler", "diff": "M", "tier": "core"},
            {"n": 78, "title": "Subsets", "slug": "subsets", "diff": "M", "tier": "core"},
            {"n": 39, "title": "Combination Sum", "slug": "combination-sum", "diff": "M", "tier": "core"},
            {"n": 79, "title": "Word Search", "slug": "word-search", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Dynamic Programming",
        "problems": [
            {"n": 198, "title": "House Robber", "slug": "house-robber", "diff": "M", "tier": "core"},
            {"n": 322, "title": "Coin Change", "slug": "coin-change", "diff": "M", "tier": "core"},
            {"n": 139, "title": "Word Break", "slug": "word-break", "diff": "M", "tier": "core"},
            {"n": 300, "title": "Longest Increasing Subsequence", "slug": "longest-increasing-subsequence", "diff": "M", "tier": "core"},
            {"n": 1143, "title": "Longest Common Subsequence", "slug": "longest-common-subsequence", "diff": "M", "tier": "core"},
        ],
    },
    {
        "category": "Additional: Systems & ML Data Structures",
        "problems": [
            {"n": 981, "title": "Time Based Key-Value Store", "slug": "time-based-key-value-store", "diff": "M", "tier": "ext", "local": True},
            {"n": 380, "title": "Insert Delete GetRandom O(1)", "slug": "insert-delete-getrandom-o1", "diff": "M", "tier": "ext"},
            {"n": 208, "title": "Implement Trie (Prefix Tree)", "slug": "implement-trie-prefix-tree", "diff": "M", "tier": "ext"},
            {"n": 295, "title": "Find Median from Data Stream", "slug": "find-median-from-data-stream", "diff": "H", "tier": "ext"},
            {"n": 1570, "title": "Dot Product of Two Sparse Vectors", "slug": "dot-product-of-two-sparse-vectors", "diff": "M", "tier": "ext", "local": True},
            {"n": 311, "title": "Sparse Matrix Multiplication", "slug": "sparse-matrix-multiplication", "diff": "M", "tier": "ext", "local": True},
            {"n": 588, "title": "Design In-Memory File System", "slug": "design-in-memory-file-system", "diff": "H", "tier": "ext", "local": True},
        ],
    },
    {
        "category": "Additional: Advanced Graphs",
        "problems": [
            {"n": 210, "title": "Course Schedule II", "slug": "course-schedule-ii", "diff": "M", "tier": "ext"},
            {"n": 127, "title": "Word Ladder", "slug": "word-ladder", "diff": "H", "tier": "ext"},
            {"n": 332, "title": "Reconstruct Itinerary", "slug": "reconstruct-itinerary", "diff": "H", "tier": "ext"},
            {"n": 684, "title": "Redundant Connection", "slug": "redundant-connection", "diff": "M", "tier": "ext"},
            {"n": 1584, "title": "Min Cost to Connect All Points", "slug": "min-cost-to-connect-all-points", "diff": "M", "tier": "ext"},
        ],
    },
    {
        "category": "Additional: DP, Greedy & Selected Hards",
        "problems": [
            {"n": 416, "title": "Partition Equal Subset Sum", "slug": "partition-equal-subset-sum", "diff": "M", "tier": "ext"},
            {"n": 72, "title": "Edit Distance", "slug": "edit-distance", "diff": "M", "tier": "ext"},
            {"n": 45, "title": "Jump Game II", "slug": "jump-game-ii", "diff": "M", "tier": "ext"},
            {"n": 239, "title": "Sliding Window Maximum", "slug": "sliding-window-maximum", "diff": "H", "tier": "ext"},
            {"n": 23, "title": "Merge k Sorted Lists", "slug": "merge-k-sorted-lists", "diff": "H", "tier": "ext"},
            {"n": 297, "title": "Serialize and Deserialize Binary Tree", "slug": "serialize-and-deserialize-binary-tree", "diff": "H", "tier": "ext"},
            {"n": 42, "title": "Trapping Rain Water", "slug": "trapping-rain-water", "diff": "H", "tier": "ext"},
            {"n": 124, "title": "Binary Tree Maximum Path Sum", "slug": "binary-tree-maximum-path-sum", "diff": "H", "tier": "ext"},
        ],
    },
]



CLASSIC_SPECS = [
    ("Linear Regression", "ml_coding/classics/linear_regression.py"),
    ("Logistic Regression", "ml_coding/classics/logistic_regression.py"),
    ("K-Means Clustering", "ml_coding/classics/kmeans.py"),
    ("Categorical Naive Bayes", "ml_coding/classics/naive_bayes.py"),
    ("Masked Sequence Pooling", "ml_coding/classics/pooling.py"),
    ("Exact Top-K Cosine Retrieval", "ml_coding/classics/cosine_retrieval.py"),
    ("ROC-AUC & NDCG@K From Scratch", "ml_coding/classics/ranking_metrics.py"),
    ("Temperature, Top-K & Top-P Token Sampling", "ml_coding/classics/sampling.py"),
    ("Scaled Attention & Pre-Norm Block (NumPy)", "ml_coding/classics/self_attention_numpy.py"),
    ("Practical End-to-End LightGBM Classification Baseline", "ml_coding/classics/tabular_gbdt_baseline.py"),
]

ML_FILES = [
    ("Applied AI: Overlapping Token Chunking", "ml_coding/applied_ai_live/chunking.py"),
    ("Applied AI: Async RAG Review & Tests", "ml_coding/applied_ai_live/rag.py"),
    ("Applied AI: Permissioned Cosine Retrieval", "ml_coding/applied_ai_live/retrieval.py"),
    ("Applied AI: Bounded Tool-Calling Loop", "ml_coding/applied_ai_live/agent.py"),
    ("Applied AI: Macro Retrieval Eval Metrics", "ml_coding/applied_ai_live/evaluation.py"),
    ("Applied AI Reference Solutions", "ml_coding/foundational_labs/ex6_ai_live/solutions.py"),
    ("Optional: PyTorch Attention & Transformer Block", "ml_coding/classics/self_attention.py"),
    ("PyTorch Lab 1: Losses, K-Means & Naive Bayes", "ml_coding/pytorch_transformers/ex1_classical_and_losses.py"),
    ("PyTorch Lab 2: RoPE, Causal GQA & KV Cache", "ml_coding/pytorch_transformers/ex2_attention_and_kvcache.py"),
    ("PyTorch Lab 3: LoRA, DPO & GRPO", "ml_coding/pytorch_transformers/ex3_lora_dpo_grpo.py"),
    ("PyTorch Lab 4: Buggy Trainer Audit", "ml_coding/pytorch_transformers/ex4_buggy_pytorch_trainer.py"),
    ("PyTorch Reference Solutions", "ml_coding/pytorch_transformers/solutions_pytorch.py"),
]



def load_files(specs: list[tuple[str, str]]) -> list[dict[str, str]]:
    return [{"label": label, "path": rel, "code": (ROOT / rel).read_text()} for label, rel in specs]


DIAGRAMS = ["recommender", "rag", "agent", "coding", "research"]


def render_design_references() -> dict[str, str]:
    pages = {}
    for kind in ("ml", "agent"):
        html = (ROOT / f"study-hub/design-{kind}.html").read_text()
        for name in DIAGRAMS:
            html = html.replace("{{" + name + "}}", (ROOT / f"study-hub/diagrams/{name}.svg").read_text())
        pages[kind] = html
    return pages


def build() -> None:
    total_lc = sum(len(g["problems"]) for g in LC_GROUPS)
    assert total_lc == 75, f"Expected 75 LeetCode problems, found {total_lc}"

    payload = {
        "frameworks": {"ml": FRAMEWORKS["ml"], "agent": FRAMEWORKS["agent"]},
        "theory": json.loads((ROOT / "curriculum/ml_theory.json").read_text()),
        "diagrams": {name: (ROOT / f"study-hub/diagrams/{name}.svg").read_text() for name in DIAGRAMS},
        "classics": load_files(CLASSIC_SPECS),
        "designReferences": render_design_references(),
        "lcGroups": LC_GROUPS,
        "mlFiles": load_files(ML_FILES),
    }

    shell = (ROOT / "study-hub/shell.html").read_text()
    css = (ROOT / "study-hub/style.css").read_text()
    js = (ROOT / "study-hub/app.js").read_text()
    data_str = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    out_html = (
        shell.replace("/* COURSE_CSS */", css)
        .replace("/* COURSE_DATA */", f"const COURSE = {data_str};")
        .replace("/* COURSE_JS */", js)
    )
    output = ROOT / "docs"
    output.mkdir(exist_ok=True)
    shutil.copytree(ROOT / "study-hub/vendor", output / "vendor", dirs_exist_ok=True)
    (output / "index.html").write_text(out_html)
    (output / ".nojekyll").touch()
    for item in payload["classics"] + payload["mlFiles"]:
        target = output / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / item["path"], target)
    print(f"Built docs/index.html ({len(out_html):,} chars, {total_lc} LC problems).")



if __name__ == "__main__":
    build()
