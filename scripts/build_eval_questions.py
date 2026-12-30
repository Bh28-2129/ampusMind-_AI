"""
Generates evaluation/evaluation_questions.xlsx with EXACTLY 25 PDF-verified questions:
  - 10 Easy (direct factual retrieval)
  - 10 Hard (multi-passage synthesis / structural reasoning)
  - 5 Out-of-document (genuinely absent from data/curriculum.pdf)

All expected answers and page numbers correspond to 1-indexed original PDF pages
in data/curriculum.pdf (AICTE 2021 Model Curriculum for B.Tech CSE AI&DS, 157 pages).
"""

from __future__ import annotations

from pathlib import Path
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill

ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = ROOT / "evaluation" / "evaluation_questions.xlsx"

QUESTIONS = [
    # --- 10 EASY ---
    (
        "Q01", "Easy",
        "What is the total number of credits proposed for the four-year B.Tech/B.E. program in CSE (Artificial Intelligence and Data Science)?",
        "The total number of credits proposed for the four-year B.Tech/B.E. program in AI&DS is 163 credits.",
        "Yes", "5, 15", "163"
    ),
    (
        "Q02", "Easy",
        "Who were the two committee members and their institutes that prepared this AICTE Model Curriculum?",
        "Prof. Rajat Moona (Director, IIT Bhilai) and Prof. Uday B. Desai (Director, IIT Hyderabad).",
        "Yes", "9", "rajat moona|iit bhilai|uday|desai|iit hyderabad"
    ),
    (
        "Q03", "Easy",
        "What is the mandatory duration of the Student Induction Program (SIP) at the start of the first year?",
        "The mandatory Student Induction Program has a three-week duration.",
        "Yes", "5, 20, 147", "three-week|three week|3-week|3 week"
    ),
    (
        "Q04", "Easy",
        "How are Lecture (L), Tutorial (T), and Practical (P) hours per week converted into credits?",
        "1 hour Lecture = 1 credit, 1 hour Tutorial = 1 credit, 1 hour Practical = 0.5 credit (2 hours Practical = 1 credit).",
        "Yes", "15", "lecture|tutorial|practical|0.5|1 credit"
    ),
    (
        "Q05", "Easy",
        "In which semester is the course PC208 Machine Learning offered and how many credits does it carry?",
        "PC208 Machine Learning is offered in Semester IV and carries 3 credits (L:3, T:0, P:0).",
        "Yes", "18, 26", "semester iv|4th|3|pc208"
    ),
    (
        "Q06", "Easy",
        "What are the suggestive weightages for Internal Assessment and End Semester Exam for Theory courses?",
        "Internal assessment is 40% and End Semester Exam is 60%, with at least 40% marks required individually in both to pass.",
        "Yes", "21", "40%|60%|internal|end semester"
    ),
    (
        "Q07", "Easy",
        "What are the suggestive weightages for Internal Assessment and End Semester Exam for Practical courses?",
        "Internal assessment is 60% and End Semester Exam is 40%, with at least 40% marks required individually in both to pass.",
        "Yes", "21", "60%|40%|internal|end semester"
    ),
    (
        "Q08", "Easy",
        "Which mandatory non-credit audit courses are listed in the curriculum and in which semesters are they offered?",
        "AU101 Sports and Yoga (Semester I), AU202 Environmental Science (Semester IV), and AU301 Indian Constitution (Semester V), all carrying 0 credits.",
        "Yes", "20", "sports and yoga|environmental science|indian constitution|0"
    ),
    (
        "Q09", "Easy",
        "Which two textbooks are recommended for the Machine Learning course (PC208)?",
        "1. Kevin Murphy, Machine Learning: A Probabilistic Perspective (MIT Press, 2012). 2. Jeeva Jose, Introduction to Machine Learning (Khanna Book Publishing, 2020).",
        "Yes", "96", "kevin murphy|probabilistic perspective|jeeva jose|introduction to machine learning"
    ),
    (
        "Q10", "Easy",
        "What two hardware kit platforms are used in the IoT labs under PC303 Introduction to IoT and Embedded Computing?",
        "Raspberry Pi and Arduino kits.",
        "Yes", "105", "raspberry pi|arduino"
    ),

    # --- 10 HARD ---
    (
        "Q11", "Hard",
        "List the credit breakup of all seven credit-bearing course categories in the 163-credit structure and identify which category carries the highest and which carries the lowest credits.",
        "Program Core: 54 (highest), Basic Science: 23, Engineering Science: 22, Professional Elective: 18, Project/Seminar/Internship: 16, Humanities & Social Science: 15, Open Elective: 15 (lowest tied).",
        "Yes", "15", "54|23|22|18|16|15|program core"
    ),
    (
        "Q12", "Hard",
        "Trace the curriculum progression from Year 1 mathematics and programming courses to Year 2 AI/ML foundations and Year 3 applied AI and big data labs.",
        "Year 1 covers Mathematics-I/II and Programming for Problem Solving (ES102). Year 2 adds Probability & Statistics (BS201), DSA (ES203), Intro to AI (PC202), Statistical Analysis (PC204), Data Analytics & Visualization (PC206), Machine Learning (PC208), and Architectures for Large Datasets (PC210). Year 3 covers Programming with Large Datasets Lab (PC301), IoT & Embedded Computing (PC303), and Applied AI (PC305).",
        "Yes", "17, 18, 25, 26", "machine learning|applied ai|large datasets|data analytics|probability"
    ),
    (
        "Q13", "Hard",
        "List all five Project Work, Seminar and Internship (EEC) courses along with their course codes and credits, totaling 16 credits.",
        "EEC202 Independent Project (1.5), EEC301 Summer Internship-I (1.5), EEC401 Project-I (3), EEC403 Summer Internship-II (3), and EEC402 Project-II (7). Total = 16 credits.",
        "Yes", "19, 26, 27", "eec202|eec301|eec401|eec403|eec402|16"
    ),
    (
        "Q14", "Hard",
        "How many Professional Electives (PE) and Open Electives (OE) are included in the curriculum, and what specific subject constraints apply to PE-III and PE-IV in Semester VII?",
        "There are 6 Professional Electives (18 credits) and 5 Open Electives (15 credits). In Semester VII, PE-III requires at least one of Computer Vision & Image Processing / NLP / Speech Processing, and PE-IV requires at least one of GA / HMM / ANN / SVM.",
        "Yes", "18, 19, 27", "6|18|5|15|computer vision|nlp|speech|svm|ann"
    ),
    (
        "Q15", "Hard",
        "What three mandatory non-classroom industry exposure activities (visits, workshops, expert lectures) are prescribed by AICTE?",
        "One industrial visit every semester; a one-week workshop during winter break after fifth semester on professional/industry/entrepreneurial orientation; and at least one expert lecture per semester by industry resource persons.",
        "Yes", "20", "industrial visit|one-week workshop|winter break|fifth semester|expert lecture"
    ),
    (
        "Q16", "Hard",
        "Explain the three-digit course level coding scheme described in the curriculum and how the hundreds digit and odd/even suffix work.",
        "Odd numbers are for odd semesters and even numbers are for even semesters. The hundreds digit signifies the year the course is offered: 101/102 for first year, 201/202 for second year, and 301/302 for third year.",
        "Yes", "16", "odd|even|hundred|first year|second year|third year"
    ),
    (
        "Q17", "Hard",
        "Compare the focus of PC210 (Architectures for Management of Large Datasets) in Semester IV with PC301 (Programming with Large Datasets Lab) in Semester V.",
        "PC210 (3 credits, L:3 P:0) focuses on distributed programming models (MapReduce, Dataflow, Vertex-centric), NoSQL, and Big Data platforms like Apache Hadoop, Spark, Storm, Giraph, and Hive. PC301 (2.5 credits, L:1 P:3) provides hands-on lab programming in Python/R on Hadoop/Spark across web search, e-commerce, and social-networking datasets.",
        "Yes", "18, 97, 103", "mapreduce|hadoop|spark|nosql|python|web search|e-commerce"
    ),
    (
        "Q18", "Hard",
        "What four application domains are covered in the PC305 Applied AI practical list, and what two-stage lab pattern is followed for each?",
        "Speech recognition, graph datasets (clusters/communities), image datasets (hand-written numerals/objects), and document datasets (sentiment analysis). Each domain first acquires/cleans/pre-processes data and builds a model, then tunes the model to improve accuracy.",
        "Yes", "106", "speech|graph|image|sentiment|clean|tune|accuracy"
    ),
    (
        "Q19", "Hard",
        "What security goals and internet security protection mechanisms are listed in the PC302 Data and Internet Security syllabus (Semester VI)?",
        "Confidentiality, Integrity, and Availability (CIA), access control, cryptographic techniques, session key establishment, VPN, IPSec, SSL, firewalls, IPS, and IDS.",
        "Yes", "113", "confidentiality|integrity|availability|vpn|ipsec|ssl|firewall|ids"
    ),
    (
        "Q20", "Hard",
        "Name at least six suggested Professional Electives listed in Appendix-I.",
        "Examples from Appendix-I include Image Processing and Computer Vision, Natural Language Processing, Speech Processing, Applications of AI in Healthcare, Information Retrieval, Mining of Massive Datasets, Mathematics for Machine Learning, Web Technologies for Advanced Data Visualization, Toolkits for ML, Advanced ML, and Neural Network Architectures for Data Analysis.",
        "Yes", "127", "image processing|natural language processing|speech processing|healthcare|information retrieval|massive datasets"
    ),

    # --- 5 OUT-OF-DOCUMENT ---
    (
        "Q21", "Out-of-document",
        "What is the annual B.Tech tuition fee and semester examination fee specified in this curriculum document?",
        "Not present in the uploaded document. The model curriculum does not contain tuition or examination fee figures.",
        "No", "", ""
    ),
    (
        "Q22", "Out-of-document",
        "What is the average and highest placement salary package (CTC) reported for AI&DS graduates in this PDF?",
        "Not present in the uploaded document. No placement package or CTC statistics are included.",
        "No", "", ""
    ),
    (
        "Q23", "Out-of-document",
        "What merit scholarship percentage and fee waiver criteria are granted to top-ranked students in this document?",
        "Not present in the uploaded document. No scholarship percentages or fee waivers are specified.",
        "No", "", ""
    ),
    (
        "Q24", "Out-of-document",
        "What is the campus bus route schedule and daily canteen mess menu defined in this curriculum?",
        "Not present in the uploaded document. Transport routes and mess menus are absent from this PDF.",
        "No", "", ""
    ),
    (
        "Q25", "Out-of-document",
        "What mandatory student dress code or uniform color policy is prescribed in this model curriculum?",
        "Not present in the uploaded document. No dress code or uniform policy is mentioned.",
        "No", "", ""
    ),
]

assert len(QUESTIONS) == 25

def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Evaluation Questions"

    headers = [
        "question_id",
        "category",
        "question",
        "expected_answer",
        "answer_in_document",
        "expected_source_page",
        "key_terms",
        "actual_model_answer",
        "retrieved_source_pages",
        "correctness_score",
        "response_time_sec",
        "hallucination_status",
        "evaluation_notes",
    ]
    ws.append(headers)
    fill = PatternFill(start_color="0F2544", end_color="0F2544", fill_type="solid")
    font = Font(color="FFFFFF", bold=True, size=10)
    for c in ws[1]:
        c.fill = fill
        c.font = font
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for qid, cat, q, exp, in_doc, exp_page, kterms in QUESTIONS:
        ws.append([qid, cat, q, exp, in_doc, exp_page, kterms, "", "", "", "", "", ""])

    wrap_top = Alignment(vertical="top", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = wrap_top

    widths = [12, 16, 44, 48, 16, 16, 30, 32, 18, 14, 14, 16, 24]
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[openpyxl.utils.get_column_letter(i)].width = w
    ws.freeze_panes = "C2"
    wb.save(OUT_PATH)
    print(f"Saved 25 PDF-verified evaluation questions to {OUT_PATH}")


if __name__ == "__main__":
    main()

