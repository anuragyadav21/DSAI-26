# 03_agents_advisory.py
# Three-Agent System: FDA Drug Shortage Public Advisory
# Pairs with 03_agents.py
# Tim Fraser

# This script implements a 3-agent workflow that fetches FDA drug shortage data,
# analyzes it through a Data Analyst and Risk Analyst, then produces a public advisory.
# Students learn sequential agent chaining and role-based prompts.

# 0. SETUP ###################################

## 0.1 Load Packages #################################

import pandas as pd  # for data manipulation

# pip install pandas requests (and tabulate for df_as_text)

## 0.2 Load Functions #################################

# Load helper functions for agent orchestration
from functions import agent_run, get_shortages, df_as_text

# 1. CONFIGURATION ###################################

# Select model (Gemma 3 4B via Ollama)
MODEL = "gemma3:4b"

# Category for FDA drug shortage query
# https://open.fda.gov/apis/drug/drugshortages/
INPUT_CATEGORY = "Psychiatry"

# 2. FETCH AND PREPARE DATA ###################################

# Get drug shortage data from FDA API
data = get_shortages(category=INPUT_CATEGORY, limit=500)

# Keep one row per drug: the most recent update
stat = (
    data.groupby("generic_name", group_keys=False)
    .apply(lambda x: x.loc[x["update_date"].idxmax()])
    .reset_index(drop=True)
)

# Convert dataframe to text for the first agent
data_as_text = df_as_text(stat)

# 3. AGENT 1 — DATA ANALYST ###################################

# Role: summarize current shortages in a structured table
role1 = """You are a Data Analyst. Analyze the medicine shortage data provided by the user and summarize current shortages.
Output format: Return a Markdown table with the following columns:
Drug Name | Status | Last Update | Notes
Constraints: Use only the data provided. Do not invent information."""

result1 = agent_run(role=role1, task=data_as_text, model=MODEL, output="text")

# 4. AGENT 2 — RISK ANALYST ###################################

# Role: evaluate healthcare impact of each shortage (input = Agent 1 output)
role2 = """You are a Risk Analyst. Evaluate the healthcare impact of each shortage from the analysis provided by the user.
Output format: Return results as bullet points in the format:
Medicine | Risk Level | Reason
Constraints: Keep explanations concise. Focus on patient impact."""

result2 = agent_run(role=role2, task=result1, model=MODEL, output="text")

# 5. AGENT 3 — PUBLIC HEALTH WRITER ###################################

# Role: write a short public advisory (input = Agent 2 output)
role3 = """You are a Public Health Writer. Write a short public advisory explaining the shortages, using the risk assessment provided by the user.
Output format:
Write a short public advisory.
Maximum 150 words.
Include a headline.
Use clear language for the general public.
Constraints: Use clear language for the general public. Mention the most critical shortages."""

result3 = agent_run(role=role3, task=result2, model=MODEL, output="text")

# 6. VIEW RESULTS ###################################

print("=== Agent 1: Data Analysis ===")
print(result1)
print()

print("=== Agent 2: Risk Assessment ===")
print(result2)
print()

print("=== Agent 3: Public Advisory ===")
print(result3)
