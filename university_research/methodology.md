# University Intelligence Dataset — Scoring Methodology

> **Important Disclaimer:** This ranking is an **internal, research-based campus-AI fit assessment** created specifically for evaluating potential university partners for **CampusMind AI / Reducate.ai**. It is **not** an official national university ranking (such as NIRF).

## 1. Legal Classification & Selection Criteria

Under India's University Grants Commission (UGC) framework, higher education institutions fall into distinct legal categories:

| Category | Legal Basis | Included Here? |
|---|---|---|
| **State Private University** | Established by an Act of a State Legislature and listed under UGC Section 2(f) State Private Universities | **Yes — All 25 institutions** |
| **Deemed-to-be University** | Declared by the Central Government under Section 3 of the UGC Act (e.g., VIT Vellore, SRMIST, BITS Pilani, MAHE Manipal, Amrita, Thapar) | **No — Excluded to preserve legal distinction** |
| **Private Affiliated College** | Autonomous or affiliated colleges granting degrees through an affiliating university | **No — Excluded** |

*Special Campus Note:* Multi-brand groups often operate both Deemed-to-be Universities and separate State Private Universities (for example, **SRM University-AP**, **VIT-AP University**, **VIT Bhopal University**, **Manipal University Jaipur**, and **Shiv Nadar University Chennai**). Each is evaluated strictly on its **own** legal status and independent disclosures — never borrowing a sibling Deemed campus's NAAC/NIRF standing.

## 2. Six Scoring Dimensions & Weights (Total = 100%)

| # | Dimension | Weight | Scoring Scale |
|---|---|---|---|
| 1 | Engineering / Total Student Strength | **20%** | 1 to 5 |
| 2 | AI / ML Academic Programs | **20%** | 1 to 5 |
| 3 | AI Laboratory & Computing Infrastructure | **20%** | 1 to 5 |
| 4 | NAAC / NIRF Performance | **15%** | 1 to 5 |
| 5 | Industry Partnerships | **15%** | 1 to 5 |
| 6 | Digital Learning Infrastructure | **10%** | 1 to 5 |

### Formula

$$\text{Weighted Score (out of 100)} = \sum_{i=1}^{6} \left( \frac{\text{Rating}_i}{5} \times \text{Weight}_i \right)$$

For **missing / unverified dimensions**, if a field is marked `"Not publicly verified"`, we apply **transparent neutral-baseline scoring policy**:
- Missing data is explicitly flagged as `"Not publicly verified"` in the Master Data and Evidence sheets — it is **never** fabricated and **never** treated as proof of poor quality.
- When a specific dimension lacks sufficient independent public verification to justify a 4 or 5, it is either excluded from that university's rated denominator (normalized out of 100) **only when noted**, OR assigned a conservative documented score only when verifiable baseline evidence exists. In our workbook, **Sheet 3 (`Weighted Score Calculation`)** displays both the **Raw Weighted Score** (sum of verified weighted points) and the **Verified Weight Coverage (%)** plus **Normalized Score (if <100% weight verified)** so reviewers can inspect missing-data impact directly with zero hidden assumptions.

## 3. Documented 1–5 Rubric

### D1. Student Strength (Weight: 20%) — Proxy for Campus Scale & Reach
*(Note: Because disaggregated engineering-only enrollment is not uniformly disclosed by all 25 universities, total campus enrollment is used transparently where engineering-only headcount is unavailable, and noted per institution.)*
- **5:** ≥ 20,000 students (or major engineering hub ≥ 12,000 verified engineering students)
- **4:** 12,000–19,999 students (large multi-school/engineering hub)
- **3:** 6,000–11,999 students (mid-sized university)
- **2:** 2,500–5,999 students (boutique/research-focused scale)
- **1:** < 2,500 students (small specialized campus)

### D2. AI/ML Academic Programs (Weight: 20%)
- **5:** Dedicated School/Dept of AI + multiple UG/PG/Ph.D. degrees (AI, ML, Data Science, GenAI, Robotics)
- **4:** Dedicated B.Tech AI/ML or AI&DS + M.Tech/MS specialization or honours tracks
- **3:** CSE specializations/tracks in AI/ML or Data Science (UG)
- **2:** Electives, minors, or cross-disciplinary computational/data science programs only
- **1:** Minimal or no publicly verified AI/ML academic program

### D3. AI Laboratory & Computing Infrastructure (Weight: 20%)
*(Offering an AI course alone does NOT earn a high infrastructure score — physical/GPU/HPC lab evidence is required.)*
- **5:** Enterprise-grade GPU/HPC data center explicitly verified (e.g., NVIDIA DGX A100/V100/H200 clusters or dedicated AI supercomputer/research studio)
- **4:** Dedicated AI/ML/Edge-AI/Robotics labs with verified GPU workstations or named industry-built AI labs
- **3:** Dedicated AI/ML/programming labs verified with modern computing hardware or cloud lab access
- **2:** General computer labs mentioned without specific AI/GPU lab disclosure
- **1:** No publicly verified AI lab infrastructure

### D4. NAAC / NIRF Performance (Weight: 15%)
*(Evaluated strictly on the institution's OWN independent accreditation/ranking — never parent/sibling Deemed campuses.)*
- **5:** NAAC A++ (or A+ with NIRF University/Engineering Top 50)
- **4:** NAAC A+ with NIRF Top 100 (or NIRF Engineering/University Top 50 independently)
- **3:** NAAC A/A+ with NIRF 101–200 band (or strong independent NIRF 101–150 band)
- **2:** NAAC A with NIRF 201–300 band, OR emerging university with active IQAC/international accreditation awaiting first NAAC cycle
- **1:** No independent NAAC/NIRF ranking disclosed

### D5. Industry Partnerships (Weight: 15%)
- **5:** Multiple global Big Tech CoEs/labs verified (e.g., NVIDIA, Microsoft, Google, IBM, AWS, Cisco, Intel)
- **4:** Named corporate/research AI partnerships or joint labs (2+ verifiable partners)
- **3:** Active industry-aligned certifications/academies (e.g., AWS Academy, Microsoft/Coursera/IBM tracks)
- **2:** General placement/MOU ecosystem without specific AI co-innovation labs disclosed
- **1:** Not publicly verified

### D6. Digital Learning Infrastructure (Weight: 10%)
- **5:** Verified university-wide LMS + online degree/MOOC platform + smart/AI-enabled digital ecosystem
- **4:** Dedicated online portals, hybrid digital pedagogy, LMS, and active cloud learning infrastructure
- **3:** Standard digital portal/LMS and modern campus connectivity verified
- **2:** Basic web/portal presence disclosed without detailed LMS documentation
- **1:** Not publicly verified

## 4. Data Sources & Verification Window

Public sources prioritized:
- University Grants Commission (UGC): https://www.ugc.gov.in/
- National Institutional Ranking Framework (NIRF): https://www.nirfindia.org/
- National Assessment and Accreditation Council (NAAC): https://www.naac.gov.in/
- Official university websites, IQAC/NIRF mandatory disclosure portals, and official press releases.
- Publicly indexed institutional profiles (QS, RoundRanking, ICRA/CARE credit reports) where official web pages lacked exact enrollment counts.

Data year: **2024–2025 / latest publicly verified disclosures as of research date.**
