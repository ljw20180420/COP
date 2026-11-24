#!/usr/bin/env python

import subprocess
from io import StringIO

import numpy as np
import pandas as pd

pCBS = pd.read_csv("/home/ljw/new_fold/projects/COP/AI/dataset/pCBS.csv", header=0)

shear_DNA_len = 100
with open("AI_models/DeepZF/pCBS.fa", "w") as fd:
    for i, dna in enumerate(pCBS["DNA"]):
        start = (len(dna) - shear_DNA_len) // 2 + 1
        fd.write(f">{i}\n{dna[start : start + shear_DNA_len]}\n")

output = subprocess.run(
    [
        "/home/ljw/new_fold/projects/COP/.conda/bin/fimo",
        "--best-site",
        "--thresh",
        "1",
        "--no-qvalue",
        "--max-strand",
        "--max-stored-scores",
        "99999999",
        "AI_models/DeepZF/zinc_finger_protein_motifs/motifs/O88286.meme",
        "AI_models/DeepZF/pCBS.fa",
    ],
    capture_output=True,
)

df = (
    pd
    .read_csv(
        StringIO(output.stdout.decode()),
        sep="\t",
        names=[
            "index",
            "start",
            "end",
            "motif",
            "color",
            "strand",
            "score",
            "pValue",
            "qValue",
            "peak",
        ],
    )
    .loc[:, ["index", "pValue"]]
    .sort_values("index", ignore_index=False)
    .assign(score=lambda df: -np.log10(df["pValue"]))
)

breakpoint()

with open("AI_models/DeepZF/best_thres", "r") as fd:
    best_thres = float(fd.read().strip())

predict = df["score"] > best_thres
with open("AI_models/DeepZF/pCBS_bind_num", "w") as fd:
    fd.write(f"{sum(predict)}\n")
