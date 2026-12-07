# COM6103 Assessment 1 – UK personal data breaches 2019–2026

Suhayb Mohammed · Student number 2402144 · Leeds Trinity University

**Live dashboard:** https://suhayb247.github.io/COM6103-ico-breaches/dashboard/

Interactive dashboard analysing 89,591 personal data breaches reported to the ICO (Q1 2019 – Q3 2026).

## Questions
1. Are cyber attacks a growing share of reported breaches?
2. Do cyber breaches affect more people than non-cyber breaches?
3. What makes the ICO investigate, and does reporting after the 72-hour deadline matter?

## Run it
```
pip install -r requirements.txt
python analysis.py          # cleans data, runs all tests, writes outputs/ and dashboard/data.js
```
Open `dashboard/index.html` in a browser (Plotly.js is bundled as dashboard/plotly-2.35.2.min.js; no internet needed).

## Files
- `data/ico_raw.csv.gz` – ICO download, unmodified apart from gzip compression (GitHub upload limit)
- `analysis.py` – all cleaning and analysis (every data change is logged)
- `outputs/cleaning_log.md` – record of each change to the data
- `outputs/results.json` – every number shown on the dashboard
- `outputs/q3_logistic_coefficients.csv` – full Q3 model
- `dashboard/` – the interactive dashboard

## Data licence
Contains information from the Information Commissioner's Office, *Data security incident trends*, licensed under the Open Government Licence v3.0.

## Repository note
The brief asks for the module GitHub repository provided on the assessment page. No repository link had been provided by 7 December 2026, despite requests to the module leader by email and Teams. To avoid missing the deadline, the work is in this personal repository, made **public** so markers can see the full commit history. It will be transferred to the module repository if one is provided.
