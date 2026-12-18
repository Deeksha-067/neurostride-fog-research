# Literature review protocol (written before searching), 2026-12-18

Purpose: find out what is already known about the claims this paper might make, so that no novelty claim is made without checking.

## Questions
1. Q1 Prediction. Which studies predict FoG before onset from wearables, with what horizon, validation and metrics?
2. Q2 Event-level reporting. Which report events detected or predicted with false alarms per hour (not only window-level accuracy)?
3. Q3 Validation. Which warn about subject-independent validation, window leakage or inflated results in FoG machine learning?
4. Q4 Movement confound. Does any study control FoG detection or prediction scores for movement intensity or activity?
5. Q5 Abstention and uncertainty. Does any study use calibration, abstention or selective prediction for FoG?
6. Q6 Longer horizons. Does any study predict a risk period (more than 5 s ahead) rather than the immediate onset?
7. Q7 Models. What deep models (CNN, LSTM, transformer, pretrained or foundation models) have been used on Daphnet or other FoG data?

## Sources and rules
- Web search (PubMed, PMC, arXiv, MDPI, Frontiers, publisher pages, Google Scholar snippets). Blocked pages (login, bot challenge, 403) are not worked around.
- Included: peer-reviewed papers or preprints on wearable-sensor FoG detection or prediction, 2010 onward, plus the dataset papers.
- A study is cited only if its page was read; claims rest on read text. Studies known only from snippets are listed separately as "seen, not read" and are not used as evidence.
- Absence of a hit is reported as "not found in this search", never as "does not exist".
- Limits: single reviewer, English, web search only, no database export, no screening log.
