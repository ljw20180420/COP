#!/usr/bin/env python

import os
import pathlib
import sys

import joblib
import numpy as np
import pandas as pd

from AI_models.bind_transformer.config import get_config
from AI_models.bind_transformer.tokenizers import (
    DNA_Tokenizer,
    Protein_Bert_Tokenizer,
    Second_Tokenizer,
)

os.chdir(pathlib.Path(__file__).resolve().parent)

sys.argv.extend(["--command", "inference"])

args = get_config([
    "AI_models/bind_transformer/config_default.ini",
    "AI_models/bind_transformer/config_custom.ini",
])

dna_tokenizer = DNA_Tokenizer(args.dna_length)
protein_tokenizer = Protein_Bert_Tokenizer(args.max_num_tokens)
second_tokenizer = Second_Tokenizer(args.max_num_tokens)

pCBS = pd.read_csv("/home/ljw/new_fold/projects/COP/AI/dataset/pCBS.csv", header=0)

df = pd.read_csv("preprocess/protein.tsv", sep="\t", header=0)
mask = df["Entry"] == "O88286"
protein = df.loc[mask, "sequence"].item()
second = df.loc[mask, "secondary_structure"].item()

ids = np.concat(
    [
        dna_tokenizer(pCBS["DNA"].to_list(), [0] * len(pCBS)).numpy(),
        np.repeat(protein_tokenizer([protein]).numpy(), repeats=len(pCBS), axis=0),
        np.repeat(second_tokenizer([second]).numpy(), repeats=len(pCBS), axis=0),
    ],
    axis=1,
)

models = []
bind_nums = []
for name in [
    "lightGBM",
    "SGD Classifier",
    "Perceptron",
    "PassiveAggressiveClassifier",
    "Decision Tree",
    "Random Forest",
    "AdaBoost",
    "Naive Bayes",
]:
    classifier = joblib.load(f"AI_models/scikit-learn/{name}.pkl")
    predict = classifier.predict(ids)
    bind_nums.append(sum(predict))
    pCBS.assign(
        predict=classifier.predict(ids),
    ).to_csv(f"AI_models/scikit-learn/{name}.csv", index=False)
    models.append(name)

pd.DataFrame({
    "model": models,
    "bind_num": bind_nums,
}).to_csv("AI_models/scikit-learn/pCBS_bind_num.csv", index=False)
