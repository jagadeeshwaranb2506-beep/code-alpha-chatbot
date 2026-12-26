# CodeAlpha_FAQChatbot

A chatbot that answers frequently asked questions about the CodeAlpha AI internship. Built for Task 2 of the internship.

## How it works
1. Questions are lowercased and tokenized, stop words are removed and words are stemmed (NLTK).
2. Each FAQ question is turned into a TF-IDF vector (scikit-learn).
3. The user's question is compared with every FAQ using cosine similarity.
4. The best answer is shown if its score is at least 0.3. Otherwise the bot asks the user to rephrase.

## Files
- `app.py`: Streamlit chat interface
- `bot.py`: text preprocessing and matching
- `faqs.csv`: questions and answers
- `requirements.txt`: dependencies

## Run
```
pip install -r requirements.txt
streamlit run app.py
```

## Limitations
It matches words rather than meaning, so a question worded very differently from the FAQ may not be recognized.
