#!/bin/bash
cd "$(dirname "$0")" || exit 1

if [ -x ".venv/bin/python" ]; then
    .venv/bin/python -m streamlit run app.py
    status=$?
else
    echo "The .venv folder is missing. Create it with Python 3.14, then run:"
    echo "  .venv/bin/python -m pip install -r requirements.txt"
    status=1
fi

# 130 is Ctrl+C, the normal way to stop the app.
if [ "$status" -ne 0 ] && [ "$status" -ne 130 ]; then
    echo
    echo "CranioLab could not start. Check the error above."
    read -r -p "Press Return to close."
fi
