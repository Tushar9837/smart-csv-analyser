# Smart CSV Analyser
Run on your computer:
    pip install -r requirements.txt
    streamlit run app.py
Publish: upload app.py, engine.py and requirements.txt to a GitHub repository,
then on share.streamlit.io create an app with app.py as the main file.

Limits: reads delimited text (CSV/TSV) only; very large files may be too slow.
Column types are guessed, so check the Cleaning tab. Ambiguous dates are read day first.
