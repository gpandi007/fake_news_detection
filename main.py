import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import nltk
import re
import string
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from tensorflow.keras.preprocessing import text, sequence
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Embedding, LSTM, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from wordcloud import WordCloud, STOPWORDS
from bs4 import BeautifulSoup
import warnings

warnings.filterwarnings('ignore')

def download_nltk_data():
    """Downloads necessary NLTK datasets if not already present."""
    try:
        nltk.data.find('corpora/stopwords')
    except nltk.downloader.DownloadError:
        nltk.download('stopwords')
    try:
        nltk.data.find('tokenizers/punkt')
    except nltk.downloader.DownloadError:
        nltk.download('punkt')
    try:
        nltk.data.find('corpora/wordnet')
    except nltk.downloader.DownloadError:
        nltk.download('wordnet')

def load_and_prepare_data():
    """Loads, merges, and prepares the news data."""
    real_data = pd.read_csv("data/True.csv")
    fake_data = pd.read_csv("data/Fake.csv")

    real_data['target'] = 1
    fake_data['target'] = 0

    data = pd.concat([real_data, fake_data], ignore_index=True, sort=False)

    # Combine text fields
    data['text'] = data['subject'] + " " + data['title'] + " " + data['text']
    data.drop(['title', 'subject', 'date'], axis=1, inplace=True)

    return data

def clean_text(text_to_clean):
    """Applies a series of cleaning steps to the text."""
    # 1. Remove HTML tags
    soup = BeautifulSoup(text_to_clean, "html.parser")
    text_to_clean = soup.get_text()

    # 2. Remove punctuation
    text_to_clean = re.sub(f'[{re.escape(string.punctuation)}]', '', text_to_clean)

    # 3. Remove non-alphabetic characters (keeps spaces)
    text_to_clean = re.sub(r'[^a-zA-Z\s]', '', text_to_clean)

    # 4. Convert to lowercase
    text_to_clean = text_to_clean.lower()

    # 5. Tokenize, remove stopwords, and lemmatize
    words = nltk.word_tokenize(text_to_clean)
    stopwords_english = set(stopwords.words('english'))
    lemmatizer = nltk.WordNetLemmatizer()
    final_text = [lemmatizer.lemmatize(word) for word in words if word not in stopwords_english]

    return " ".join(final_text)

def create_visualizations(data):
    """Generates and saves visualizations."""
    # Count plot and Pie chart
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    sns.countplot(x='target', data=data, ax=axes[0], palette="coolwarm")
    axes[0].set_title('Count of Real (1) and Fake (0) News')
    data['target'].value_counts().plot.pie(explode=[0.1, 0.1], autopct='%1.1f%%', ax=axes[1], shadow=True, colors=["#91f7b4", "#f7f7b4"])
    axes[1].set_title('Distribution of News')
    plt.savefig('output/count_distribution.png')
    plt.close()

    # WordCloud for Real News
    plt.figure(figsize=(15, 15))
    wc_real = WordCloud(max_words=500, width=1000, height=500, stopwords=STOPWORDS).generate(" ".join(data[data.target == 1].text))
    plt.imshow(wc_real, interpolation='bilinear')
    plt.axis('off')
    plt.title('WordCloud for Real News')
    plt.savefig('output/wordcloud_real.png')
    plt.close()

    # WordCloud for Fake News
    plt.figure(figsize=(15, 15))
    wc_fake = WordCloud(max_words=500, width=1000, height=500, stopwords=STOPWORDS).generate(" ".join(data[data.target == 0].text))
    plt.imshow(wc_fake, interpolation='bilinear')
    plt.axis('off')
    plt.title('WordCloud for Fake News')
    plt.savefig('output/wordcloud_fake.png')
    plt.close()

def train_and_evaluate_model(X_train, y_train, X_test, y_test):
    """Defines, trains, and evaluates the LSTM model."""
    max_features = 10000
    maxlen = 300

    # Tokenize and pad sequences
    tokenizer = text.Tokenizer(num_words=max_features)
    tokenizer.fit_on_texts(X_train)
    tokenized_train = tokenizer.texts_to_sequences(X_train)
    X_train_padded = sequence.pad_sequences(tokenized_train, maxlen=maxlen)

    tokenized_test = tokenizer.texts_to_sequences(X_test)
    X_test_padded = sequence.pad_sequences(tokenized_test, maxlen=maxlen)

    # Model definition
    model = Sequential([
        Embedding(max_features, output_dim=100, input_length=maxlen, trainable=False),
        LSTM(units=128, return_sequences=True, recurrent_dropout=0.25, dropout=0.25),
        LSTM(units=64, recurrent_dropout=0.1, dropout=0.1),
        Dense(units=32, activation='relu'),
        Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

    print(model.summary())

    # Training
    history = model.fit(X_train_padded, y_train, validation_split=0.3, epochs=5, batch_size=256,
                        callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])

    # Evaluation
    train_acc = model.evaluate(X_train_padded, y_train, verbose=0)[1]
    test_acc = model.evaluate(X_test_padded, y_test, verbose=0)[1]
    print(f"\nAccuracy on Training Data: {train_acc*100:.2f}%")
    print(f"Accuracy on Testing Data: {test_acc*100:.2f}%")

    # Plotting training history
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Train Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Loss')
    plt.legend()

    plt.savefig('output/training_history.png')
    plt.close()

    # Classification report
    y_pred_probs = model.predict(X_test_padded)
    y_pred = (y_pred_probs > 0.5).astype("int32")
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

if __name__ == "__main__":
    print("Step 1: Downloading NLTK data...")
    download_nltk_data()

    print("\nStep 2: Loading and preparing data...")
    news_data = load_and_prepare_data()

    print("\nStep 3: Cleaning text data...")
    # Applying cleaning function to the 'text' column
    news_data['text'] = news_data['text'].apply(clean_text)

    print("\nStep 4: Creating visualizations...")
    create_visualizations(news_data)
    print("Visualizations saved in 'output' directory.")

    print("\nStep 5: Splitting data and training model...")
    X_train, X_test, y_train, y_test = train_test_split(news_data['text'], news_data['target'], random_state=42)

    train_and_evaluate_model(X_train, y_train, X_test, y_test)

    print("\nProcess finished.")
