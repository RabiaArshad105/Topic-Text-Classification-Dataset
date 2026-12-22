"""Self-contained English text preprocessing (no NLTK downloads required)."""
import re, string

STOP = set('a an the and or but if while of at by for with about against between into through during before after above below to from up down in out on off over under again further then once here there when where why how all any both each few more most other some such no nor not only own same so than too very can will just don should now is am are was were be been being have has had do does did having this that these those i me my we our you your he she it they them their what which who whom'.split())

def clean(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+|\S+@\S+', ' ', text)
    text = text.translate(str.maketrans(string.punctuation, ' ' * len(string.punctuation)))
    text = re.sub(r'\d+', ' ', text)
    return re.sub(r'\s+', ' ', text).strip()

def tokenize(text):
    return re.findall(r"[a-z]+(?:'[a-z]+)?", text.lower())

def _lemma(word):
    # Lightweight suffix normalization used when WordNet is unavailable.
    if len(word) > 5 and word.endswith('ies'): return word[:-3] + 'y'
    if len(word) > 5 and word.endswith('ing'): return word[:-3]
    if len(word) > 4 and word.endswith('ed'): return word[:-2]
    if len(word) > 4 and word.endswith('es'): return word[:-2]
    if len(word) > 3 and word.endswith('s') and not word.endswith('ss'): return word[:-1]
    return word

def preprocess(text):
    tokens = [t for t in tokenize(clean(text)) if t not in STOP and len(t) > 1]
    return ' '.join(_lemma(t) for t in tokens)
