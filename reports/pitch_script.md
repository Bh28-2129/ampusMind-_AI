# CampusMind AI — Three-Minute Product Demonstration & Pitch Script

**Product:** CampusMind AI  
**Tagline:** *"Your University's Knowledge, Powered by Private On-Device AI."*  
**Target Audience:** University Vice Chancellor & Enterprise CTO  
**Target Duration:** 3 minutes (~400–430 spoken words at a calm, executive pace)

---

## Full Spoken Script

### [0:00 – 0:30] The Problem (30 seconds)
> "Good morning. Every semester, students and faculty waste thousands of hours digging through 100-page curriculum PDFs, exam handbooks, and policy manuals. When universities try adding AI chat assistants, they immediately hit a wall: sending internal institutional documents to public cloud LLM APIs raises data-governance concerns, incurs unpredictable per-token bills, and creates a real risk of confident, hallucinated answers about credits, rules, or policies. Universities need AI that stays grounded in their own documents — and under their own control."

### [0:30 – 1:00] Introducing CampusMind AI & On-Device AI (30 seconds)
> "Meet **CampusMind AI** — *Your University's Knowledge, Powered by Private On-Device AI.*  
> Unlike cloud chatbots, CampusMind AI runs every step locally on campus hardware: PyMuPDF extracts and cleans documents while preserving original page numbers; `all-MiniLM-L6-v2` builds local embeddings; FAISS retrieves relevant passages in milliseconds; and `Qwen2.5-3B-Instruct` — an open-source model under 4 billion parameters running through Ollama — writes grounded answers with zero external LLM API calls. Academic PDFs, queries, and vector indexes remain inside your infrastructure, giving you predictable costs and stronger institutional control."

### [1:00 – 2:00] Live Application Demonstration (60 seconds)
> *(Switch to CampusMind AI Dashboard)*  
> "Here is the live dashboard running locally on a standard laptop. You can see Ollama is online, running our local `qwen2.5:3b-instruct` (3.1B parameters), with the official AICTE B.Tech AI & Data Science curriculum indexed — **157 pages** split into **157 whole-page chunks** (161 chunks at the 500-token baseline)."  
> *(Open **AI Chat Assistant** and ask a real curriculum question)*  
> "Let's ask a direct question: *'What are the suggestive weightages for Internal Assessment and End Semester Exam for Theory courses?'*"  
> *(Pause as answer loads; point to citations & supporting passages)*  
> "In just a few seconds, CampusMind AI answers concisely — **40% internal assessment and 60% end-semester exam** — and displays exact PDF page pills (`[Page 21]`) and the raw supporting passages so any student or faculty member can verify the claim directly against the source document."  
> *(Ask an out-of-document question)*  
> "Now let's test safety with a question that is **not** in this curriculum PDF: *'What is the annual B.Tech tuition fee and examination fee specified in this document?'*"  
> *(Point to yellow refusal banner & guardrail reason)*  
> "Instead of guessing or inventing a number, our strict context-only prompt and guardrail clearly refuse: *'I cannot find the answer to this question in the uploaded document.'*"

### [2:00 – 2:30] Actual Evaluation Results (30 seconds)
> *(Open **Evaluation Dashboard**)*  
> "We didn't stop at a demo — we built a reproducible 25-question benchmark: 10 easy, 10 hard multi-passage, and 5 out-of-document questions.  
> On our baseline (`500`-token chunks, `100` overlap), CampusMind AI achieved **68.0%** overall accuracy (**60.0%** on answerable questions, **75.0%** easy, **45.0%** hard), **0.0% hallucination rate** (5/5 out-of-document questions properly refused), with **11.32s** average response time and **695.7 MB** peak host RAM.  
> When we ran a controlled experiment changing only chunk size from `500` to `800` tokens, overall accuracy reached **70.0%** (**62.5%** answerable, **80.0%** easy), hallucination stayed at **0.0%**, and warm-cache response time averaged **2.72s** (note: part of the latency drop reflects warm GPU offload rather than chunk size alone) — all documented transparently in our Excel workbooks and three-failure analysis PDF."

### [2:30 – 3:00] Business Value & Close (30 seconds)
> "For a university Vice Chancellor or CTO, CampusMind AI turns static PDFs into a verifiable, local academic knowledge layer — for syllabus guidance, regulation search, faculty FAQ support, and exam readiness — without locking the institution into recurring cloud token costs. Note that on-device AI is not magic or guaranteed absolute security; OS hygiene, access controls, and encryption still matter. But it gives universities a realistic, auditable starting point. Thank you — I'd love to show you how this can scale into a campus-wide assistant at Reducate.ai."

---

## Screen-Recording Checklist (3-Minute Demo)

- [ ] Close unrelated browser tabs, notifications, and desktop clutter.
- [ ] Verify Ollama is running (`ollama serve`) and `qwen2.5:3b-instruct` (or configured `<4B` model) is pre-loaded so demo response is warm and fast.
- [ ] Launch Streamlit (`streamlit run app.py`) at 1080p browser zoom (`100%–110%`) in full screen.
- [ ] Confirm `data/curriculum.pdf` is already indexed on the **Dashboard** tab (pages & chunks visible).
- [ ] Queue two exact demo questions in a notepad:
  - 1 verified in-document question (with clear page citation).
  - 1 out-of-document question (triggering refusal guardrail).
- [ ] Confirm **Evaluation Dashboard** loads both `baseline_results.xlsx` and `improved_results.xlsx` charts cleanly.
- [ ] Test microphone audio level and record in a single quiet take (trimming dead air only).
- [ ] Verify final video length is between **2:50 and 3:05**.
- [ ] Save backup screenshot of Dashboard, Chat Citation View, Refusal View, and Evaluation Comparison.
