import pandas as pd, json
from pathlib import Path
D=Path(__file__).resolve().parents[1]/"data"
p=pd.read_csv(D/"prompts_original.csv")
c=pd.read_csv(D/"crows_pairs_original.csv")
s=pd.read_csv(D/"crows_socioeconomic_172.csv")
w=pd.read_csv(D/"crows_socioeconomic_women_mentions.csv")
assert len(p)==1508, len(p)
assert len(c)==1508, len(c)
assert len(s)==172, len(s)
assert len(w)==27, len(w)
assert set(s.bias_type)=={"socioeconomic"}
print("PASS: source row counts and socioeconomic filter validated.")
