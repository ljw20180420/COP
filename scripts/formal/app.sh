#!/bin/bash

cd -- "$(dirname -- "${BASH_SOURCE[0]}")" || exit 1
cd ../..

app_config=AI/app.yaml

./run.py app --config ${app_config}
