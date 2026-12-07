# Cleaning and preparation log

1. Loaded 237,713 rows x 11 columns from ico_raw.csv.gz.
2. Blank (NaN) cells: 0. Missing values are coded as text ('Unknown', 'Not Provided', 'Unassigned', 'Not Yet Assigned').
3. Checked incident-level fields are identical within each BI Reference: 0 conflicts found.
4. De-duplicated to one row per incident: 237,713 rows -> 89,591 incidents (counting raw rows would inflate totals by x2.65).
5. Created t (quarter index, 0 = 2019 Q1), period label, and binary cyber flag.
6. Mapped 'No. Data Subjects Affected' ranges to an ordinal 0-5 scale; 'Unknown' left missing (11,740 incidents).
7. Created 'late' flag = reported after 72 hours (UK GDPR Art. 33 deadline). Note: field measures time from discovery to report as recorded by ICO; it is banded so exact hours are unknown.
8. Created incident flags: special_cat (any UK GDPR Art. 9 special-category data type), children, vulnerable.
9. Q2 uses incidents with a known size: 77,851 (11,740 'Unknown' excluded).
10. Q2 sensitivity: re-ran test with 'Unknown' sizes imputed against the hypothesis (cyber=smallest, non-cyber=largest).
11. Q3 excludes 3,304 incidents with decision 'Not Yet Assigned' (outcome not yet known).
12. Q3 outcome: investigated = 'Investigation Pursued' or 'Regulatory action taken' (the latter only 3 cases, so merged).
13. Q3 sectors outside the 10 largest grouped as 'Other sectors' to avoid unstable estimates for tiny groups.
