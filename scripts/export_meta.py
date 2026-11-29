"""Write web/data/meta.json: dataset order, labels and the exact mixture parameters."""
import json
import sys

sys.path.insert(0, ".")
from stflow import datasets as D

json.dump({"order": list(D.DATASETS), "labels": D.LABELS, "gmm": D.GMM}, open("web/data/meta.json", "w"), indent=1)
print("wrote web/data/meta.json")
