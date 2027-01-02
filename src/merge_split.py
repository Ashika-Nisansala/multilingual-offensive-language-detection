import pandas as pd, re, ast, glob, unicodedata, emoji
from sklearn.model_selection import train_test_split

def path(name):                       # file එක හොයාගැනීම
    return sorted(glob.glob("*" + name))[0]

parts = []
def add(source, text, label, **extra):
    parts.append(pd.DataFrame({"source": source, "raw": list(text), "label": list(label), **extra}))

# 1. Synthetic 5000 (තියෙන split එක එහෙමම)
d = pd.read_csv(path("dataset_5000_synthetic.csv"))
add("synthetic_5000", d.cleaned_text, d.label, split=d.split.values,
    parent_context=d.parent_context.values, thread_id=d.thread_id.values)
# 2. Synthetic v2
d = pd.read_csv(path("dataset_v2.csv"))
add("synthetic_v2", d.cleaned_text, d.label,
    parent_context=d.parent_context.values, thread_id=d.thread_id.values)
# 3. OLID (train + test)
lab = {"OFF": "Offensive", "NOT": "Not Offensive"}
d = pd.read_csv(path("olid-training-v1.0.tsv"), sep="\t", quoting=3)
add("olid", d.tweet, d.subtask_a.map(lab))
t = pd.read_csv(path("testset-levela.tsv"), sep="\t", quoting=3)
y = pd.read_csv(path("labels-levela.csv"), header=None, names=["id", "l"])
t = t.merge(y, on="id")
add("olid", t.tweet, t.l.map(lab))
# 4. HateXplain
for f in ["hatexplain_train.csv", "hatexplain_test.csv"]:
    d = pd.read_csv(path(f))
    add("hatexplain", d.post_tokens.map(lambda s: " ".join(ast.literal_eval(s))),
        d.post_label.map({"normal": "Not Offensive", "offensive": "Offensive", "hatespeech": "Offensive"}))
# 5. CCMS (සිංහල / Singlish)
d = pd.read_csv(path("sentence-level-annotation.csv"))
add("ccms", d.Sentence, d.Hate_speech.map({"Not offensive": "Not Offensive",
    "Abusive": "Offensive", "Hate-Inducing": "Offensive"}))
# tsd_train.csv එකේ තියෙන්නේ toxic spans විතරයි (label නෑ), ඒ නිසා එකතු කරන්නේ නෑ

df = pd.concat(parts, ignore_index=True)
print("එකතු කළාම:", len(df))

NORM = {"wedak":"wadak","hodayi":"hodai","chaater":"chater","thiyenwa":"thiyenawa",
        "nedda":"nadda","mcn":"machan","mchn":"machan","krnna":"karanna","laajja":"lajja"}
def clean(t):
    t = unicodedata.normalize("NFC", str(t))
    t = re.sub(r"https?://\S+|www\.\S+|\[URL\]|\bURL\b|<url>", "[URL]", t)
    t = re.sub(r"[\w.+-]+@[\w-]+\.[\w.]+", "[EMAIL]", t)
    t = re.sub(r"(?<!\d)(?:\+94|0)\d{2}[ -]?\d{3}[ -]?\d{4}(?!\d)", "[PHONE]", t)
    t = re.sub(r"@\w+|<user>", "@USER", t)
    t = emoji.demojize(t)
    t = re.sub(r"[A-Za-z]+", lambda m: NORM.get(m.group().lower(), m.group()), t)
    return re.sub(r"\s+", " ", t).strip()
df["text"] = df.raw.map(clean)

# Duplicates
key = df.text.str.lower()
bad = df.groupby(key).label.nunique()
conflict = key.isin(bad[bad > 1].index)
print("Labels ගැටෙන rows:", conflict.sum())
df = df[~conflict & df.label.notna() & (df.text != "")]
n = len(df)
df = df[~df.text.str.lower().duplicated()].copy()      # synthetic_5000 මුලින්ම තියෙන නිසා ඒවා ඉතිරි වෙනවා
print("Duplicates අයින් කළා:", n - len(df))

# 70 / 15 / 15 බෙදීම
def split3(ids, strata):
    tr, rest = train_test_split(ids, test_size=0.30, random_state=42, stratify=strata.loc[ids])
    va, te = train_test_split(rest, test_size=0.50, random_state=42, stratify=strata.loc[rest])
    return {"train": tr, "val": va, "test": te}

# v2: එකම thread එකේ comments එකම කොටසට
v2 = df.source == "synthetic_v2"
th = pd.Series(sorted(df.loc[v2, "thread_id"].unique()))
for s, ids in split3(th.index, pd.Series("a", index=th.index)).items():
    df.loc[v2 & df.thread_id.isin(th.loc[ids]), "split"] = s

rest = df.split.isna()
for s, ids in split3(df.index[rest], df.source + df.label).items():
    df.loc[ids, "split"] = s

df = df.drop(columns="raw")
for s in ["train", "val", "test"]:
    df[df.split == s].to_csv(f"{s}.csv", index=False, encoding="utf-8-sig")
print(df.split.value_counts())
print((df.split.value_counts(normalize=True) * 100).round(1))
print(pd.crosstab(df.source, df.split, margins=True))
print(pd.crosstab(df.source, df.label, margins=True))
si = df.text.str.contains("[\u0D80-\u0DFF]")
print("සිංහල අකුරු තියෙන rows:", si.sum())
