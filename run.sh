#!/bin/sh
# Usage from project root: sh run.sh /approved/study_root unique_run_name
set -eu
umask 077
: "${1:?Specify the study root that contains data/raw}"
: "${2:?Use a new run name such as baseline03}"
python=.venv/bin/python
"$python" inventory.py "$1/data/raw"
"$python" audit/test_audit.py
"$python" -m unittest discover -s tests
"$python" -m oai.run --root "$1" --run "$2"
