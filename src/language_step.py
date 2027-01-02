import pandas as pd, re
from wordfreq import zipf_frequency

SINGLISH = set("me na ban one wage api nam dan ado mun una epa ma mona ne gon la wei ah mila ape ada kara mage ba eka".split())
SKIP = r":[^:\s]+:|@USER|\[URL\]|\[EMAIL\]|\[PHONE\]"

def language(text, source):
    text = re.sub(SKIP, " ", str(text))
    si = bool(re.search(r"[\u0D80-\u0DFF]", text))
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", text)]
    if si: return "SI_MIX" if words else "SI"
    if not words: return "OTHER"
    if source in ("olid", "hatexplain"): return "EN"   # English datasets
    sl = sum(w in SINGLISH or zipf_frequency(w, "en") < 3 for w in words)
    if sl == 0: return "EN"
    return "SINGLISH" if sl == len(words) else "SINGLISH_EN_MIX"

for s in ["train", "val", "test"]:
    d = pd.read_csv(f"{s}.csv")
    d["language"] = [language(t, src) for t, src in zip(d.text, d.source)]
    d.to_csv(f"{s}.csv", index=False, encoding="utf-8-sig")
    print(s, d.language.value_counts().to_dict())
