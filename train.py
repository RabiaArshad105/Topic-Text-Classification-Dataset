"""Tasks 4-5: train and compare text-classification models."""
import sys, joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay
from nlp_utils import preprocess

DATA_FILE = sys.argv[1] if len(sys.argv) > 1 else 'topic-text-dataset.csv'
df = pd.read_csv(DATA_FILE)
# Accept common dataset column names while keeping the project interface simple.
if 'label' not in df.columns and 'category' in df.columns: df = df.rename(columns={'category':'label'})
if 'text' not in df.columns and 'message' in df.columns: df = df.rename(columns={'message':'text'})
df = df[['text','label']].dropna()
df['clean'] = df['text'].astype(str).map(preprocess)
df = df[df['clean'].str.len() > 0].drop_duplicates('clean')
print('Dataset:', DATA_FILE, '| rows:', len(df))
print('\nClass distribution:\n', df['label'].value_counts())
Xtr, Xte, ytr, yte = train_test_split(df['clean'], df['label'], test_size=0.2, stratify=df['label'], random_state=42)
best, best_f1 = None, -1
results=[]
for name, clf in [('Naive Bayes', MultinomialNB()), ('Logistic Regression', LogisticRegression(max_iter=2000, C=5))]:
    model = Pipeline([('tfidf', TfidfVectorizer(max_features=20000, ngram_range=(1,2))), ('clf', clf)]).fit(Xtr,ytr)
    pred=model.predict(Xte); acc=accuracy_score(yte,pred); f1=f1_score(yte,pred,average='macro')
    results.append({'Model':name,'Accuracy':acc,'Macro F1':f1})
    print(f'\n--- {name} ---\nAccuracy: {acc:.4f}  Macro F1: {f1:.4f}')
    print(classification_report(yte,pred,zero_division=0))
    if f1>best_f1: best,best_f1,best_name,best_pred=model,f1,name,pred
print('\nModel comparison:\n',pd.DataFrame(results).to_string(index=False))
print('Best model:',best_name)
joblib.dump(best,'model.joblib')
ConfusionMatrixDisplay.from_predictions(yte,best_pred,xticks_rotation=35,cmap='Blues')
plt.title(best_name+' - Topic Text Classification'); plt.tight_layout(); plt.savefig('confusion_matrix.png',dpi=160); plt.close()
# Save a reproducible test-set prediction file for the report/demo.
pd.DataFrame({'text':df.loc[Xte.index,'text'].values,'actual':yte.values,'predicted':best_pred}).to_csv('testing-results-with-predictions.csv',index=False)
for s in ['The football team won the championship match after strong training.','Doctors recommended regular exercise and healthy eating.','The software company released a new artificial intelligence application.','Tourists explored mountain villages during their summer holiday.','The bank reviewed interest rates and investment options.','University students prepared for their final examination.']:
    print(f'{best.predict([preprocess(s)])[0]:12} <- {s}')
