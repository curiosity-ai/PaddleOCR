"""Scores `bench --pages --output-dir` markdown against the pages' truth.

  python3 score.py pages/truth.json <markdown_dir> [<other_markdown_dir> ...]

Text: each truth paragraph is matched to the best-fitting stretch of the output (so reading order does
not matter) and its character error rate taken. Tables: cells equal, position by position. Formulas:
the best-fitting stretch again, over LaTeX with spacing and sizing commands removed; the model has more
than one correct spelling of most formulas, so that figure is for comparing runs, not an error rate."""
import html, json, os, re, sys


def fit(needle, hay):
    """Edit distance of needle to its best-matching substring of hay."""
    prev = [0] * (len(hay) + 1)
    for i, c in enumerate(needle, 1):
        cur = [i]
        append = cur.append
        last = i
        for j, d in enumerate(hay, 1):
            v = prev[j - 1] + (c != d)
            if prev[j] + 1 < v: v = prev[j] + 1
            if last + 1 < v: v = last + 1
            append(v); last = v
        prev = cur
    return min(prev)


def distance(needle, hay):
    return 0 if needle in hay else fit(needle, hay)


def norm(s):
    s = html.unescape(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("–", "-")
    return re.sub(r"\s+", " ", s).strip()


def latex(s):
    s = re.sub(r"\\(left|right|displaystyle|quad|qquad|limits|,|;|!|:|bigl?|bigr?|mathrm|operatorname|text)(?![a-z])", "", html.unescape(s))
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^{\\prime}", "'").replace("\\prime", "'")
    return re.sub(r"[\s{}$]", "", s)


def tables(md):
    found = []
    for t in re.findall(r"<table.*?</table>", md, re.S):
        found.append([[norm(re.sub(r"<[^>]+>", "", c)) for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", r, re.S)]
                      for r in re.findall(r"<tr.*?</tr>", t, re.S)])
    return found


def score(page, md):
    body = norm(re.sub(r"<[^>]+>", " ", md))
    chars = sum(len(norm(t)) for t in page["text"])
    errors = sum(distance(norm(t), body) for t in page["text"])
    cells = [(k, r, c, v) for k, t in enumerate(page["tables"]) for r, row in enumerate(t) for c, v in enumerate(row)]
    got = [row for t in tables(md) for row in t]
    # Rows are concatenated over the page's tables: whether two adjacent tables come out as one is layout's call.
    want = [row for t in page["tables"] for row in t]
    right = sum(1 for r, row in enumerate(want) for c, v in enumerate(row)
                if r < len(got) and c < len(got[r]) and got[r][c] == norm(v))
    flat = latex(md)
    f_chars = sum(len(latex(f)) for f in page["formulas"])
    f_errors = sum(distance(latex(f), flat) for f in page["formulas"])
    return errors, chars, right, len(cells), f_errors, f_chars


truth = json.load(open(sys.argv[1]))
dirs = sys.argv[2:]
for d in dirs:
    print(f"\n{d}\n{'page':24}{'text CER':>16}{'cells':>12}{'formula':>16}")
    total = [0] * 6
    for page in truth:
        path = os.path.join(d, page["name"] + ".md")
        if not os.path.exists(path): continue
        s = score(page, open(path, encoding="utf8").read())
        total = [a + b for a, b in zip(total, s)]
        show = lambda s: (f"{s[0]:5}/{s[1]:<5}{100*s[0]/max(1,s[1]):4.2f}%" + (f"{s[2]:7}/{s[3]:<4}" if s[3] else " " * 12)
                          + (f"{s[4]:6}/{s[5]:<4}{100*s[4]/s[5]:4.1f}%" if s[5] else ""))
        print(f"{page['name']:24}{show(s)}")
    print(f"{'total':24}{show(total)}")
