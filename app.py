from flask import *
from pickle import load
from nltk import word_tokenize
from string import punctuation
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
wnl = WordNetLemmatizer()

app = Flask(__name__)

def cleaner(text):
    text = text.lower()
    text = text.replace("."," ")
    text = word_tokenize(text)
    text = [x for x in text if x not in punctuation]
    text = [x for x in text if x not in stopwords.words("english")]
    text = [wnl.lemmatize(x) for x in text]
    text = ",".join(text)
    return text

f = open("spam_model.pkl","rb")
model = load(f)
f.close()

f = open("tfidf_vectorizer.pkl","rb")
tv = load(f)
f.close()

@app.route("/",methods=["GET","POST"])
def home():
    if request.method == "POST":
        text = request.form.get("text")
        clean_text = cleaner(text)
        vector_text = tv.transform([clean_text])
        result = model.predict(vector_text)
        result = result[0]
        if result == "ham":
            result = "Not Spam"
        return render_template("home.html",result=result)
    else:
        return render_template("home.html")
if __name__ == "__main__":
    app.run(debug=True,use_reloader=True)