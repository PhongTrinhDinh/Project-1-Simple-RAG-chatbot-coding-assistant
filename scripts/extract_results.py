import json
import re

with open('data/evaluation/rag_evaluation_report.html', 'r', encoding='utf-8') as f:
    html = f.read()

# Decode unicode escapes in the whole HTML to make it searchable
import codecs
html_decoded = codecs.decode(html.encode('utf-8', 'ignore'), 'unicode_escape')

with open('data/evaluation/extracted.txt', 'w', encoding='utf-8') as out_f:
    out_f.write("--- EXTRACTED ALL STRINGS NEAR 'question' ---\n")
    # Let's find all occurrences of "question"
    matches = list(re.finditer(r'"question"', html_decoded))
    for m in matches:
        start = max(0, m.start() - 20)
        end = min(len(html_decoded), m.end() + 1500)
        chunk = html_decoded[start:end]
        out_f.write(f"\n--- MATCH ---\n{chunk}\n")
