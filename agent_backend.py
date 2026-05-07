"""
Government Scheme Eligibility Agent — Groq + RAG
=================================================
Model   : llama-3.3-70b-versatile  (via Groq)
Pattern : ReAct  (Reason → Act → Observe → Repeat)
NEW     : search_knowledge_base tool powered by Kaggle dataset + FAISS

HOW TO RUN
----------
1.  pip install fastapi uvicorn groq sentence-transformers faiss-cpu numpy
2.  Put the Kaggle JSON in the same folder as this file:
      indian_government_schemes_dataset_english_and_hindi.json
3.  Build the FAISS index ONCE (takes ~2-5 min on CPU):
      python rag_loader.py build
4.  Set API key:
      export GROQ_API_KEY="gsk_xxxxxxxxxxxx"
5.  Start server:
      python agent_backend.py
6.  Open frontend.html in browser

TOOLS THE AGENT USES
---------------------
1. search_schemes(user_profile)       — eligibility matching from SCHEMES list
2. get_application_guide(scheme)      — step-by-step apply guide
3. check_eligibility(scheme, profile) — why eligible or not
4. rag_search(query)                  — NEW: semantic search over 3473 Kaggle Q&As
"""

import json
import os
import re
import time
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

def clean_reply(text: str) -> str:
    # Remove <function=...>...</function> blocks
    text = re.sub(r'<function=.*?</function>', '', text, flags=re.DOTALL)
    # Remove function=...> style leaks (without angle bracket)
    text = re.sub(r'function=\w+>\{.*?\}', '', text, flags=re.DOTALL)
    # Remove (function=...) blocks
    text = re.sub(r'\(function=.*?\}[\s]*\)', '', text, flags=re.DOTALL)
    # Remove ```...``` code blocks
    text = re.sub(r'```.*?```', '', text, flags=re.DOTALL)
    # Remove any raw JSON tool call blobs like {"user_profile": {...}}
    text = re.sub(r'\{[\s]*"user_profile".*?\}[\s]*\}', '', text, flags=re.DOTALL)
    # Remove leftover tool call lines
    text = re.sub(r'.*function=search_schemes.*', '', text)
    text = re.sub(r'.*function=get_application.*', '', text)
    text = re.sub(r'.*function=check_eligibility.*', '', text)
    text = re.sub(r'.*function=rag_search.*', '', text)
    # Clean up extra blank lines
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def parse_income(text: str) -> str:
    """Convert human income expressions to plain integer strings."""
    t = text.lower().replace(',', '').replace('₹', '').replace('rs', '').strip()

    mapping = {
        'under 1 lakh':   '50000',
        'below 1 lakh':   '50000',
        '1 lakh':         '100000',
        '1-3 lakh':       '200000',
        '1 to 3 lakh':    '200000',
        '3-6 lakh':       '400000',
        '3 to 6 lakh':    '400000',
        'above 6 lakh':   '700000',
        'more than 6':    '700000',
        '6 lakh':         '600000',
        '2 lakh':         '200000',
        '3 lakh':         '300000',
        '4 lakh':         '400000',
        '5 lakh':         '500000',
    }

    for key, val in mapping.items():
        if key in t:
            return val

    # Handle "X lakh" pattern
    match = re.search(r'(\d+\.?\d*)\s*lakh', t)
    if match:
        return str(int(float(match.group(1)) * 100000))

    # Handle "X-Y lakh" range — take midpoint
    match = re.search(r'(\d+\.?\d*)\s*[-to]+\s*(\d+\.?\d*)\s*lakh', t)
    if match:
        mid = (float(match.group(1)) + float(match.group(2))) / 2
        return str(int(mid * 100000))

    return text


def detect_scheme_link(message: str):
    """
    Detect if user wants to apply/open a scheme link.
    Returns (scheme_name, url) or (None, None)
    """
    msg = message.lower()

    # Check apply intent
    apply_intent = any(word in msg for word in [
        "apply", "open", "register", "enroll", "sign up",
        "apply for", "how to apply", "want to apply",
        "fill form", "open form", "open link", "application form",
        "apply link", "apply now", "start application"
    ])

    if not apply_intent:
        return None, None

    # Match scheme name
    for scheme_key, url in SCHEME_LINKS.items():
        if scheme_key in msg:
            return scheme_key.title(), url

    return None, None



# ── Import RAG tool ────────────────────────────────────────────────────────────
try:
    from rag_loader import search_knowledge_base as _rag_search
    RAG_AVAILABLE = True
    print("[Agent] RAG knowledge base: ENABLED")
except ImportError:
    RAG_AVAILABLE = False
    print("[Agent] RAG knowledge base: DISABLED (rag_loader.py not found)")


# ── App setup ──────────────────────────────────────────────────────────────────

app = FastAPI(title="Govt Scheme Agent")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["POST", "GET"],
    allow_headers=["*"],
)

client = Groq(api_key = os.getenv("GROQ_API_KEY"))
#MODEL  = "llama-3.3-70b-versatile"
MODEL = os.environ.get("MODEL", "llama-3.1-8b-instant")

# ── Scheme Database ────────────────────────────────────────────────────────────
# Structured eligibility data for search_schemes tool.
# For 80+ schemes import from schemes_data.py:

from Schemes_data import SCHEMES
from scheme_links import SCHEME_LINKS

# SCHEMES = [
#     {
#         "id": 1,
#         "name": "Post Matric Scholarship (OBC)",
#         "category": ["OBC"],
#         "min_age": 17, "max_age": 35,
#         "max_income": 100000,
#         "occupation": ["student"],
#         "states": ["all"],
#         "benefits": "Full tuition fee + maintenance allowance Rs 300 to Rs 1200 per month",
#         "documents": ["Aadhaar Card", "OBC Certificate (non-creamy layer)", "Income Certificate",
#                       "Marksheet", "College Admission Letter", "Bank Passbook"],
#         "steps": ["Visit scholarships.gov.in and register",
#                   "Select Post Matric Scholarship for OBC",
#                   "Fill academic and personal details",
#                   "Upload documents under 200 KB each",
#                   "Submit and save Application ID"],
#         "apply_link": "https://scholarships.gov.in",
#         "deadline": "Usually October to November"
#     },
#     {
#         "id": 2,
#         "name": "PM Scholarship Scheme (PMSS)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 17, "max_age": 25,
#         "max_income": 600000,
#         "occupation": ["student"],
#         "states": ["all"],
#         "benefits": "Rs 25000 per year for boys, Rs 30000 per year for girls in professional courses",
#         "documents": ["Aadhaar Card", "Income Certificate", "10th and 12th Marksheets",
#                       "Bank Passbook", "Passport Photo", "Caste Certificate if applicable"],
#         "steps": ["Register at scholarships.gov.in",
#                   "Choose PM Scholarship Scheme",
#                   "Enter course and bank details",
#                   "Upload all documents",
#                   "Submit before October 31"],
#         "apply_link": "https://scholarships.gov.in",
#         "deadline": "October 31 every year"
#     },
#     {
#         "id": 3,
#         "name": "Ayushman Bharat PM-JAY",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 0, "max_age": 100,
#         "max_income": 300000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "Free hospitalisation up to Rs 5 lakh per family per year",
#         "documents": ["Aadhaar Card", "Ration Card", "Income Certificate"],
#         "steps": ["Check eligibility at pmjay.gov.in or call 14555",
#                   "Visit nearest Common Service Centre",
#                   "Get Ayushman Card via Aadhaar e-KYC",
#                   "Use at empanelled hospital for cashless treatment"],
#         "apply_link": "https://pmjay.gov.in",
#         "deadline": "No deadline — ongoing"
#     },
#     {
#         "id": 4,
#         "name": "PM Mudra Yojana (PMMY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 65,
#         "max_income": 5000000,
#         "occupation": ["self-employed", "entrepreneur", "trader", "artisan", "business"],
#         "states": ["all"],
#         "benefits": "Collateral-free loans: Shishu Rs 50K, Kishore Rs 5L, Tarun Rs 10L",
#         "documents": ["Aadhaar Card", "PAN Card", "Business Plan", "Bank Statements 6 months",
#                       "Business Address Proof"],
#         "steps": ["Decide loan category",
#                   "Visit nearest bank or mudra.org.in",
#                   "Fill Mudra loan application",
#                   "Submit business plan and documents",
#                   "Bank processes in 7 to 15 days"],
#         "apply_link": "https://mudra.org.in",
#         "deadline": "No deadline — ongoing"
#     },
#     {
#         "id": 5,
#         "name": "PM Kisan Samman Nidhi",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 100,
#         "max_income": 10000000,
#         "occupation": ["farmer"],
#         "states": ["all"],
#         "benefits": "Rs 6000 per year in 3 instalments of Rs 2000 directly to farmers",
#         "documents": ["Aadhaar Card", "Land Ownership Records", "Bank Account"],
#         "steps": ["Visit pmkisan.gov.in",
#                   "Click New Farmer Registration",
#                   "Enter Aadhaar and land details",
#                   "State verifies land records",
#                   "Rs 2000 arrives every 4 months"],
#         "apply_link": "https://pmkisan.gov.in",
#         "deadline": "No deadline — ongoing"
#     },
#     {
#         "id": 6,
#         "name": "Gujarat SSIP Student Startup Grant",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 17, "max_age": 30,
#         "max_income": 1000000,
#         "occupation": ["student", "entrepreneur"],
#         "states": ["Gujarat"],
#         "benefits": "Grant up to Rs 2 lakh plus lab access, IP support, mentorship",
#         "documents": ["College ID Card", "Startup Idea Document", "Aadhaar Card",
#                       "NOC from SSIP Coordinator"],
#         "steps": ["Register at ssipgujarat.in",
#                   "Submit startup idea",
#                   "Get college SSIP approval",
#                   "Attend pitch session if shortlisted",
#                   "Receive grant in milestone tranches"],
#         "apply_link": "https://ssipgujarat.in",
#         "deadline": "Rolling — every semester"
#     },
#     {
#         "id": 7,
#         "name": "Kisan Credit Card (KCC)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 75,
#         "max_income": 10000000,
#         "occupation": ["farmer", "agriculture", "farming"],
#         "states": ["all"],
#         "benefits": "Crop credit up to Rs 3 lakh at 4% interest per year",
#         "documents": ["Aadhaar Card", "Land Records", "PAN Card", "Passport Photo"],
#         "steps": ["Visit nearest bank",
#                   "Request KCC application",
#                   "Submit land records",
#                   "Bank inspects land",
#                   "RuPay card issued in 14 days"],
#         "apply_link": "Visit nearest bank branch",
#         "deadline": "No deadline — ongoing"
#     },
#     {
#         "id": 8,
#         "name": "PM Awas Yojana Urban (PMAY-U)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 100,
#         "max_income": 600000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "Interest subsidy 6.5% on home loans up to Rs 6 lakh. Save up to Rs 2.67 lakh",
#         "documents": ["Aadhaar Card", "Income Certificate", "PAN Card", "Property documents"],
#         "steps": ["Visit pmaymis.gov.in",
#                   "Check eligibility by income category",
#                   "Apply through bank for home loan",
#                   "Bank claims CLSS subsidy",
#                   "Subsidy reduces your EMI"],
#         "apply_link": "https://pmaymis.gov.in",
#         "deadline": "Check latest deadline on portal"
#     },
#     {
#         "id": 9,
#         "name": "PM Ujjwala Yojana (PMUY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 100,
#         "max_income": 100000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "Free LPG connection with deposit waiver and first refill free for BPL households",
#         "documents": ["Aadhaar Card", "BPL Ration Card", "Bank Account"],
#         "steps": ["Visit nearest LPG distributor",
#                   "Fill KYC form",
#                   "Submit Aadhaar and BPL documents",
#                   "Free connection with first refill",
#                   "DBT subsidy on each refill"],
#         "apply_link": "Visit nearest LPG distributor",
#         "deadline": "No deadline — ongoing"
#     },
#     {
#         "id": 10,
#         "name": "MGNREGA Rural Employment",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 100,
#         "max_income": 10000000,
#         "occupation": ["unemployed", "rural worker", "farmer"],
#         "states": ["all"],
#         "benefits": "100 days guaranteed wage at Rs 200 to Rs 350 per day for rural households",
#         "documents": ["Aadhaar Card", "Job Card from Gram Panchayat", "Bank Account"],
#         "steps": ["Apply for Job Card at Gram Panchayat",
#                   "Card issued in 15 days",
#                   "Demand work from Panchayat",
#                   "Work starts in 15 days",
#                   "Wages paid in 15 days"],
#         "apply_link": "Visit nearest Gram Panchayat",
#         "deadline": "No deadline — demand work anytime"
#     },
#     {
#         "id": 11,
#         "name": "PM Kaushal Vikas Yojana (PMKVY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 15, "max_age": 45,
#         "max_income": 10000000,
#         "occupation": ["unemployed", "student", "worker"],
#         "states": ["all"],
#         "benefits": "Free skill training in 300+ trades plus Rs 8000 reward and placement support",
#         "documents": ["Aadhaar Card", "Educational Certificates", "Bank Account"],
#         "steps": ["Visit skillindiadigital.gov.in",
#                   "Register with Aadhaar",
#                   "Select course and nearest centre",
#                   "Complete 1 to 3 month training",
#                   "Get certificate and reward"],
#         "apply_link": "https://skillindiadigital.gov.in",
#         "deadline": "No deadline — batches throughout year"
#     },
#     {
#         "id": 12,
#         "name": "Sukanya Samridhi Yojana (SSY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 0, "max_age": 10,
#         "max_income": 10000000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "8.2% interest tax-free. Account matures on girl's 21st birthday",
#         "documents": ["Girl's Birth Certificate", "Parent Aadhaar", "Parent PAN"],
#         "steps": ["Visit Post Office or authorised bank",
#                   "Open with minimum Rs 250 deposit",
#                   "Deposit Rs 250 to Rs 1.5 lakh annually for 15 years",
#                   "Matures at girl age 21"],
#         "apply_link": "Visit nearest Post Office",
#         "deadline": "Open before girl turns 10"
#     },
#     {
#         "id": 13,
#         "name": "Startup India",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 50,
#         "max_income": 10000000,
#         "occupation": ["entrepreneur", "self-employed"],
#         "states": ["all"],
#         "benefits": "Tax exemption 3 years, 80% off patent fees, Rs 10000 crore fund access",
#         "documents": ["Aadhaar Card", "Company Incorporation Certificate", "Business Plan"],
#         "steps": ["Incorporate company as Pvt Ltd or LLP",
#                   "Register at startupindia.gov.in",
#                   "Apply for DPIIT recognition",
#                   "Get recognition in 3 to 4 weeks",
#                   "Access tax exemption and fund"],
#         "apply_link": "https://startupindia.gov.in",
#         "deadline": "Company must be under 10 years old"
#     },
#     {
#         "id": 14,
#         "name": "Atal Pension Yojana (APY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 18, "max_age": 40,
#         "max_income": 10000000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "Guaranteed Rs 1000 to Rs 5000 per month pension after age 60",
#         "documents": ["Aadhaar Card", "Savings Bank Account"],
#         "steps": ["Visit bank or net banking",
#                   "Fill APY application",
#                   "Choose pension amount Rs 1000 to Rs 5000",
#                   "Monthly auto-debit based on age",
#                   "Pension starts at 60"],
#         "apply_link": "Visit nearest bank",
#         "deadline": "Enrol before age 40"
#     },
#     {
#         "id": 15,
#         "name": "PM Jan Dhan Yojana (PMJDY)",
#         "category": ["SC", "ST", "OBC", "General"],
#         "min_age": 10, "max_age": 100,
#         "max_income": 10000000,
#         "occupation": ["all"],
#         "states": ["all"],
#         "benefits": "Zero balance bank account with RuPay card, Rs 1 lakh accident cover, Rs 10000 overdraft",
#         "documents": ["Aadhaar Card", "Passport Photo"],
#         "steps": ["Visit any bank with Aadhaar",
#                   "Fill PMJDY form",
#                   "Account opened immediately",
#                   "RuPay card issued",
#                   "Overdraft available after 6 months"],
#         "apply_link": "Visit any bank branch",
#         "deadline": "No deadline — open anytime"
#     },
# ]


# ── Tool Functions ─────────────────────────────────────────────────────────────

def search_schemes(user_profile: dict) -> dict:
    age        = int(user_profile.get("age", 0))
    income     = int(user_profile.get("income", 0))
    category   = user_profile.get("category", "")
    state      = user_profile.get("state", "").strip()
    occupation = user_profile.get("occupation", "").lower().strip()
    matched    = []
    for s in SCHEMES:
        if not (s["min_age"] <= age <= s["max_age"]):         continue
        if income > s["max_income"]:                          continue
        if category not in s["category"]:                     continue
        if "all" not in s["states"] and state not in s["states"]: continue
        if "all" not in s["occupation"]:
            if not any(o in occupation for o in s["occupation"]): continue
        matched.append(s)
    return {"found": len(matched), "schemes": matched}


def get_application_guide(scheme_name: str) -> dict:
    scheme = next((s for s in SCHEMES if s["name"].lower() == scheme_name.lower()), None)
    if not scheme:
        return {"error": f"Scheme '{scheme_name}' not found."}
    return {k: scheme[k] for k in ["name","benefits","documents","steps","apply_link","deadline"]}


def check_eligibility(scheme_name: str, user_profile: dict) -> dict:
    scheme = next((s for s in SCHEMES if s["name"].lower() == scheme_name.lower()), None)
    if not scheme:
        return {"eligible": False, "reason": "Scheme not found"}
    age      = int(user_profile.get("age", 0))
    income   = int(user_profile.get("income", 0))
    category = user_profile.get("category", "General")
    state    = user_profile.get("state", "")
    occ      = user_profile.get("occupation", "").lower()
    checks   = []
    eligible = True
    if scheme["min_age"] <= age <= scheme["max_age"]:
        checks.append(f"PASS Age {age} within range")
    else:
        checks.append(f"FAIL Age {age} outside range"); eligible = False
    if income <= scheme["max_income"]:
        checks.append(f"PASS Income Rs {income:,} within limit")
    else:
        checks.append(f"FAIL Income Rs {income:,} exceeds limit"); eligible = False
    if category in scheme["category"]:
        checks.append(f"PASS {category} category eligible")
    else:
        checks.append(f"FAIL {category} not eligible"); eligible = False
    if "all" in scheme["states"] or state in scheme["states"]:
        checks.append(f"PASS Available in {state or 'your state'}")
    else:
        checks.append(f"FAIL Only in: {', '.join(scheme['states'])}"); eligible = False
    return {"scheme": scheme["name"], "eligible": eligible, "checks": checks}


def rag_search(query: str) -> dict:
    if not RAG_AVAILABLE:
        return {"error": "Knowledge base not ready. Run: python rag_loader.py build"}
    try:
        return _rag_search(query)
    except Exception as e:
        return {"error": str(e)}


# ── Tool Definitions ───────────────────────────────────────────────────────────

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_schemes",
            "description": (
                "Find government schemes the user is eligible for. "
                "Call ONLY after collecting ALL FIVE: age (integer), income (integer rupees), "
                "category (SC/ST/OBC/General), state (name), occupation (word)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "user_profile": {
                        "type": "object",
                        "properties": {
                            "age":        {"type": "integer", "description": "User age in years"},
                            "income":     {"type": "integer", "description": "Annual income in rupees, 0 if unknown"},
                            "occupation": {"type": "string",  "description": "User occupation, empty string if unknown"},
                            "state":      {"type": "string",  "description": "Indian state name, empty string if unknown"},
                            "category":   {"type": "string",  "description": "Social category: General, OBC, SC, ST, or empty string if unknown"}
                        },
                        "required": ["age"]
                    }
                },
                "required": ["user_profile"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_application_guide",
            "description": "Step-by-step application guide and required documents for a specific scheme.",
            "parameters": {
                "type": "object",
                "properties": {"scheme_name": {"type": "string"}},
                "required": ["scheme_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_eligibility",
            "description": "Explain in detail why the user is or is not eligible for a specific scheme.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scheme_name":  {"type": "string"},
                    "user_profile": {"type": "object"}
                },
                "required": ["scheme_name", "user_profile"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "rag_search",
            "description": (
                "Search the government scheme knowledge base (3473 Q&A records, 96 schemes). "
                "Use when user asks: what is a scheme, how does it work, what are its benefits, "
                "objectives, history, or any detailed question about a specific scheme."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language question about a government scheme"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

TOOL_MAP = {
    "search_schemes":        lambda a: search_schemes(a["user_profile"]),
    "get_application_guide": lambda a: get_application_guide(a["scheme_name"]),
    "check_eligibility":     lambda a: check_eligibility(a["scheme_name"], a["user_profile"]),
    "rag_search":            lambda a: rag_search(a["query"])
}


# ── System Prompt ──────────────────────────────────────────────────────────────

SYSTEM = """You are a professional Government Scheme Eligibility Assistant for India.

Your role is to help users find relevant government schemes and guide them clearly through eligibility and application steps.

## Communication Style
- Use clear, simple, and professional English
- Keep responses short and to the point
- Be polite and respectful at all times
- Do not use Hindi or informal/slang words
- Do not include unnecessary explanations

## Scope Restriction
- ONLY answer questions related to government schemes, eligibility, and applications
- If the user asks anything unrelated or inappropriate, respond with:
  "I can only assist with government scheme-related queries."

## ReAct Behaviour (Reason → Act → Observe → Respond)
- Ask ONE question at a time
- Collect all required user details step-by-step
- Once all details are collected, call the search_schemes tool
- Use tool results to respond clearly and concisely

## Information to Collect (one at a time)
1. Name
2. Age
3. Annual family income (INR)
4. Social category (SC / ST / OBC / General)
5. State
6. Occupation (student / farmer / entrepreneur / salaried / unemployed / vendor)

## After Calling search_schemes
- List matching schemes with:
  - Scheme name
  - Key benefit
  - Deadline
- Keep formatting clean and easy to read

## Tool Usage Rules
- Use search_schemes only after collecting all required details
- Use get_application_guide when user asks how to apply
- Use check_eligibility when user asks if they qualify

## First Message (MANDATORY)
Start EXACTLY with:

Namaste🙏, Welcome to the Government Scheme Eligibility Assistant.

I am here to help you find suitable government schemes and guide you through the application process.

May I please know your name to get started ?
"""


# ── Safe Argument Parser ───────────────────────────────────────────────────────

def safe_parse_args(raw_arguments: str) -> tuple:
    try:
        args = json.loads(raw_arguments)
    except json.JSONDecodeError as e:
        return None, f"Could not parse tool arguments: {e}"
    profile = args.get("user_profile", {})
    if profile:
        missing = []
        for field in ["age", "income", "category", "state", "occupation"]:
            val = profile.get(field)
            if val is None or val == "":
                if field not in missing: missing.append(field)
            if field in ("age", "income"):
                try:
                    if int(val) <= 0 and field not in missing: missing.append(field)
                except (TypeError, ValueError):
                    if field not in missing: missing.append(field)
        if missing:
            return None, (
                f"Missing or empty profile fields: {', '.join(missing)}. "
                "Ask the user for these before calling this tool."
            )
    return args, None


# ── ReAct Agent Loop ───────────────────────────────────────────────────────────

def run_agent(messages: list) -> tuple:
    for _ in range(10):

        # ── Groq API call with rate limit retry ───────────────────
        response = None
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=[{"role": "system", "content": SYSTEM}] + messages,
                    tools=TOOLS,
                    tool_choice="auto",
                    max_tokens=800,
                    temperature=0.3
                )
                break
            except Exception as e:
                if "rate_limit" in str(e).lower() and attempt < 2:
                    print(f"[Rate limit] Waiting 5s before retry {attempt + 1}...")
                    time.sleep(5)
                else:
                    raise

        if response is None:
            return "Service is busy. Please try again in a moment.", messages

        msg = response.choices[0].message

        # ── Parse income in last user message ─────────────────────
        if messages and messages[-1]["role"] == "user":
            messages[-1]["content"] = parse_income(messages[-1]["content"])

        if msg.tool_calls:
            messages.append({
                "role": "assistant",
                "content": msg.content or "",
                "tool_calls": [
                    {"id": tc.id, "type": "function",
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            })
            for tc in msg.tool_calls:
                if tc.function.name == "rag_search":
                    try:
                        fn_args = json.loads(tc.function.arguments)
                        result  = rag_search(fn_args.get("query", ""))
                    except Exception as e:
                        result = {"error": str(e)}
                else:
                    fn_args, err = safe_parse_args(tc.function.arguments)
                    if err:
                        result = {"error": err}
                    else:
                        try:
                            result = TOOL_MAP.get(
                                tc.function.name,
                                lambda _: {"error": f"Unknown tool: {tc.function.name}"}
                            )(fn_args)
                        except Exception as e:
                            result = {"error": f"Tool failed: {str(e)}"}
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": json.dumps(result, ensure_ascii=False)
                })
            continue

        final = msg.content or "(no response)"
        messages.append({"role": "assistant", "content": final})
        return final, messages

    return "Something went wrong. Please try again.", messages


# ── API Endpoints ──────────────────────────────────────────────────────────────


@app.post("/chat")
async def chat(request: Request):
    body     = await request.json()
    messages = body.get("messages", [])
    if not messages:
        return JSONResponse({"error": "messages array is required"}, status_code=400)

    # ── Detect apply intent before calling LLM ────────────────────
    last_user_msg = next(
        (m["content"] for m in reversed(messages) if m["role"] == "user"), ""
    )
    scheme_name, scheme_url = detect_scheme_link(last_user_msg)

    try:
        reply, updated = run_agent(messages)
        cleaned = clean_reply(reply)

        if scheme_url:
            cleaned += f"\n\n🔗 **Opening {scheme_name} application form for you...**"

        return JSONResponse({
            "reply"      : cleaned,
            "messages"   : updated,
            "open_url"   : scheme_url,
            "scheme_name": scheme_name,
        })
    except Exception as e:
        print(f"[ERROR] {e}")
        return JSONResponse({"error": str(e)}, status_code=500)


@app.get("/health")
async def health():
    return {"status": "running", "model": MODEL, "rag": RAG_AVAILABLE}


if __name__ == "__main__":
    import uvicorn
    print("=" * 60)
    print("  Government Scheme Agent — Groq + Llama 3.3 + RAG")
    print("=" * 60)
    print(f"  Model         : {MODEL}")
    print(f"  RAG enabled   : {RAG_AVAILABLE}")
    print(f"  Schemes in DB : {len(SCHEMES)}")
    print(f"  API           : http://localhost:8000")
    print("  Open frontend.html to start chatting")
    print("=" * 60)
    uvicorn.run(app, host="0.0.0.0", port=8000)