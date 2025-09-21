# Fake News Detection using NLP and LSTM

This project uses Natural Language Processing (NLP) and a Long Short-Term Memory (LSTM) neural network to classify news articles as "real" or "fake".

## Project Structure

- `main.py`: The main Python script to run the entire pipeline, from data loading to model training and evaluation.
- `requirements.txt`: A list of all the Python dependencies required for this project.
- `data/`: This directory contains the sample datasets.
  - `True.csv`: Sample real news articles.
  - `Fake.csv`: Sample fake news articles.
- `output/`: This directory will be created to store the output visualizations, such as word clouds and training history plots.

## How to Run the Code

Follow these steps to run the project on your local machine.

### 1. Clone the Repository

First, clone this repository to your local machine:

```bash
git clone <repository-url>
cd <repository-directory>
```

### 2. Set Up a Virtual Environment (Recommended)

It's a good practice to create a virtual environment to manage project-specific dependencies.

```bash
python -m venv venv
source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
```

### 3. Install Dependencies

Install all the required Python packages using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### 4. Run the Script

Execute the `main.py` script to start the process. The script will automatically:
- Download the necessary NLTK datasets (`stopwords`, `punkt`, `wordnet`).
- Load and preprocess the data from the `data/` directory.
- Generate and save visualizations to the `output/` directory.
- Train the LSTM model.
- Print the model's performance summary and a classification report.

```bash
python main.py
```

### 5. View the Output

After the script finishes, you can find the generated plots in the `output/` directory:
- `count_distribution.png`: Shows the distribution of real vs. fake news.
- `wordcloud_real.png`: A word cloud of the most frequent words in real news.
- `wordcloud_fake.png`: A word cloud of the most frequent words in fake news.
- `training_history.png`: Plots of the model's training and validation accuracy and loss.

The script will also print the final accuracy and a detailed classification report to the console.
