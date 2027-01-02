import pandas as pd
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
encoded = {}
for s in ["train", "val", "test"]:
    texts = pd.read_csv(f"{s}.csv")["text"].astype(str).tolist()
    lengths = [len(x) for x in tok(texts)["input_ids"]]
    print(s, "rows:", len(texts), "| over 128 tokens:", sum(n > 128 for n in lengths))
    encoded[s] = tok(texts, truncation=True, padding="max_length", max_length=128)
