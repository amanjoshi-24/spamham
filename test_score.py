from sklearn.naive_bayes import *
from sklearn.dummy import *
from sklearn.ensemble import *
from sklearn.neighbors import *
from sklearn.tree import *
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.calibration import *
from sklearn.linear_model import *
from sklearn.multiclass import *
from sklearn.svm import *
import pandas as pd
import csv

# Load data
data = pd.read_csv('spam.csv', encoding='latin-1')
train_data = data[:4400]  # 4400 items
test_data = data[4400:]  # 1172 items

# Initialize classifier and vectorizer
classifier = OneVsRestClassifier(SVC(kernel='linear'))
vectorizer = TfidfVectorizer()

# Train the classifier
vectorize_text = vectorizer.fit_transform(train_data['v2'])
classifier.fit(vectorize_text, train_data['v1'])

# Prepare test results
csv_arr = []
for index, row in test_data.iterrows():
    answer = row['v1']
    text = row['v2']
    vectorize_text = vectorizer.transform([text])
    predict = classifier.predict(vectorize_text)[0]
    result = 'right' if predict == answer else 'wrong'
    csv_arr.append([len(csv_arr), text, answer, predict, result])

# Write results to CSV
with open('test_score.csv', 'w', newline='', encoding='utf-8') as csvfile:
    spamwriter = csv.writer(csvfile, delimiter=';', quotechar='"', quoting=csv.QUOTE_MINIMAL)
    spamwriter.writerow(['#', 'text', 'answer', 'predict', 'result'])
    for row in csv_arr:
        spamwriter.writerow(row)

print("Results saved to 'test_score.csv'")

