import nltk
from nltk.chat.util import Chat, reflections

# --------------------------
# 1. CHATBOT (NLTK)
# --------------------------
pairs = [
    [r"hi|hey|hello", ["Hello! I am a chatbot"]],
    [r"what is nlp?", ["NLP allows computers to understand human language"]],
    [r"quit", ["Goodbye!"]]
]

chatbot = Chat(pairs, reflections)
print("Chatbot:", chatbot.respond("hi"))


# --------------------------
# 2. QUESTION ANSWERING
# --------------------------
from transformers import pipeline

qa_pipeline = pipeline("question-answering")

context = "Natural Language Understanding produces structured output."
question = "What does NLU produce?"

answer = qa_pipeline(question=question, context=context)
print("QA:", answer)


# --------------------------
# 3. SUMMARIZATION
# --------------------------
from transformers import pipeline

summarizer = pipeline("summarization")

text = "Text summarization is the process of shortening long text while keeping meaning."
summary = summarizer(text, max_length=30, min_length=10)
print("Summary:", summary)


# --------------------------
# 4. MACHINE TRANSLATION
# --------------------------
translator = pipeline("translation_en_to_fr")

translation = translator("Machine translation is useful")
print("Translation:", translation)


# --------------------------
# 5. NAMED ENTITY RECOGNITION
# --------------------------
import spacy

nlp = spacy.load("en_core_web_sm")

doc = nlp("Apple is buying a UK startup for $1 billion")

for ent in doc.ents:
    print("NER:", ent.text, ent.label_)


# --------------------------
# 6. TF-IDF
# --------------------------
from sklearn.feature_extraction.text import TfidfVectorizer
import pandas as pd

docs = [
    "The child makes the dog happy",
    "The dog makes the child happy"
]

vectorizer = TfidfVectorizer()
tfidf = vectorizer.fit_transform(docs)

df = pd.DataFrame(tfidf.toarray(), columns=vectorizer.get_feature_names_out())
print("TF-IDF:\n", df)


# --------------------------
# 7. TEXT CLASSIFICATION
# --------------------------
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

corpus = [
    "I need help with my bank account",
    "What is the weather today",
    "Transfer money",
    "Will it rain today"
]

labels = ["Banking", "Weather", "Banking", "Weather"]

vec = CountVectorizer()
X = vec.fit_transform(corpus)

model = MultinomialNB()
model.fit(X, labels)

test = vec.transform(["open account"])
print("Classification:", model.predict(test))


# --------------------------
# 8. SEMANTIC SEARCH
# --------------------------
from sklearn.metrics.pairwise import cosine_similarity

documents = [
    "pizza shop nearby",
    "new smartphone released",
    "pizza recipe"
]

query = ["Where can I order pizza?"]

vectorizer = TfidfVectorizer().fit(documents + query)

doc_vec = vectorizer.transform(documents)
query_vec = vectorizer.transform(query)

similarity = cosine_similarity(query_vec, doc_vec)
print("Semantic Search:", similarity)