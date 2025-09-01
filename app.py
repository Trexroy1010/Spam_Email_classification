from flask import Flask, render_template, request
import nltk
import string
import pickle
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer

app = Flask(__name__)

# Load your trained model and tfidf vectorizer
model = pickle.load(open('model.pkl', 'rb'))
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))

ps = PorterStemmer()
nltk.download('stopwords')
nltk.download('punkt')

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    filtered = [ps.stem(word) for word in tokens if word.isalnum() and word not in stopwords.words('english')]
    return " ".join(filtered)

@app.route('/', methods=['GET', 'POST'])
def index():
    result = ""
    if request.method == 'POST':
        input_text = request.form['message']
        transformed = transform_text(input_text)
        vector_input = tfidf.transform([transformed]).toarray()
        prediction = model.predict(vector_input)[0]
        result = "Spam 🚫" if prediction == 1 else "Not Spam ✅"
    return render_template('index.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
