"""Tasks 1-3: preprocessing, BoW/TF-IDF, POS tagging and NER."""
import sys,re
import pandas as pd
import spacy
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer,TfidfVectorizer
from nlp_utils import STOP,clean,preprocess,tokenize
SAMPLE=('University students attended a technology workshop in Lahore. '
        'The instructor explained artificial intelligence and healthy study habits. '
        'The students prepared a research project for their final examination!')
text=open(sys.argv[1],encoding='utf-8').read() if len(sys.argv)>1 else SAMPLE
print('\n=== TASK 1: PREPROCESSING ===')
cleaned=clean(text); tokens=tokenize(cleaned); filtered=[t for t in tokens if t not in STOP]
print('Original:',text); print('\nLowercase + regex + no punctuation:',cleaned); print('\nTokens:',tokens)
print('\nStop words removed:',filtered); print('\nStemmed:',[PorterStemmer().stem(t) for t in filtered]); print('\nLemmatized:',preprocess(text).split())
print('\n=== TASK 2: BoW AND TF-IDF ===')
corpus=[preprocess(s) for s in re.split(r'[.!?]+',text) if preprocess(s)]
for name,vec in [('Bag of Words',CountVectorizer()),('TF-IDF',TfidfVectorizer())]:
    X=vec.fit_transform(corpus); out=pd.DataFrame(X.toarray(),columns=vec.get_feature_names_out())
    print(f'\n{name}: shape {X.shape} (sentences x vocabulary)'); print(out.round(2).T.to_string())
print('\n=== TASK 3: POS TAGGING ===')
try:
    nlp=spacy.load('en_core_web_sm'); doc=nlp(text)
    for t in doc:
        if not t.is_space: print(f'{t.text:15}{t.pos_:8}{t.tag_:6}{spacy.explain(t.tag_)}')
    print('\n=== TASK 3: NAMED ENTITY RECOGNITION ===')
    for e in doc.ents: print(f'{e.text:20}{e.label_:10}{spacy.explain(e.label_)}')
    if not doc.ents: print('No entities found.')
except OSError:
    print('spaCy English model is not installed. Run: python -m spacy download en_core_web_sm')
    print('POS tagging and NER are included and will run after installing the model.')
