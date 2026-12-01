# Airline Sentiment Analysis (NLP · WordCloud · ML)

This repository contains an end-to-end analysis of airline customer tweets using Natural Language Processing (NLP) and Machine Learning.  
The project cleans and preprocesses raw text, tags each tweet with an emotion, trains a model that routes complaints to the right department, and visualizes insights using plots and word clouds.

Main notebook:  
`Airline_Review_Sentimental_Analysis_(NLP)_&_Visulalization_in_Wordcloud.ipynb`

## 📈 Results at a Glance

| What was measured | Result |
|---|---|
| Tweets analysed | 14,640 (9,178 negative, 3,099 neutral, 2,363 positive) |
| Best airline reputation index | Virgin America, −0.06 |
| Worst airline reputation index | US Airways, −0.68 |
| VADER emotion tags agreeing with human labels | 54% |
| Complaint routing accuracy (1,598 unseen complaints, 6 departments) | 67% |
| Complaints routed automatically (confidence ≥ 50%) | 51% |
| Accuracy on automatically routed complaints | 83% |

---

## 1. Project Overview

Airlines receive huge volumes of customer feedback on social media.  
The goal of this project is to:

- Classify each tweet into emotions such as **anger**, **joy**, and **neutral**.
- Compare emotions across airlines using visual analytics.
- Build a simple ML model that routes each complaint to the right department.
- Generate **WordClouds** to highlight common terms in negative tweets for each airline.

This analysis can help airlines understand pain points, service issues, and customer satisfaction trends.

---

## 2. Model Architecture

### 2.1 High-Level Pipeline


```
Raw Tweets
   ↓
Text Preprocessing
   ├─→ VADER lexicon → Emotion (anger / joy / neutral)
   └─→ TF-IDF → Logistic Regression → Complaint department
```


## ✈️ Real-World Use Case: Automatic Complaint Routing

An airline's social media team receives thousands of complaint tweets a day, and someone has to read each one to decide which team should handle it.
The last section of the notebook trains a model that does this routing automatically:

```
Complaint tweet → TF-IDF → Logistic Regression → Department (or Human Review if unsure)
```

- Trained on 7,988 human-labelled complaints (`negativereason` column), grouped into 6 departments: Customer Care, Flight Operations, Baggage Services, Cabin Crew & In-flight, Reservations, Airport Ground Staff.
- `route_complaint(tweet)` returns the department and a confidence score. Below 50% confidence the tweet goes to **Human Review** instead of being routed wrongly.
- On 1,598 unseen complaints: 67% overall accuracy; 51% are routed automatically, and 83% of those reach the right department. The other 49% go to a person.

```
Baggage Services   (100%)  <-  @united you lost my bag and nobody can find my suitcase
Flight Operations   (97%)  <-  @AmericanAir flight delayed 4 hours sitting on the tarmac
Customer Care       (86%)  <-  @SouthwestAir been on hold for 2 hours, no one answers the phone
Human Review        (25%)  <-  @JetBlue hmm
```

The heatmap shows where each airline's complaints go, e.g. Delta's are mostly flight operations (42%) while American's are mostly customer care (44%):

<img src="images/complaint_routing_heatmap.png" width="600" />

### Live demo app

`app.py` is a small Streamlit app: paste a complaint tweet and it shows the department, the confidence, and a chart of all six department scores.

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 🔥 Key Features

- Text preprocessing (lowercasing, link/mention removal, stopword removal)
- Emotion tagging with the VADER lexicon
- Complaint routing with a TF-IDF + Logistic Regression model
- WordClouds of negative tweets for each airline
- Sentiment distribution & data visualization
- Clean, structured Jupyter notebook for reproducible results

---

## 📂 Repository Structure
```
Airline-Sentiment-Analysis_23/
│── Airline_Review_Sentimental_Analysis_(NLP)_&_Visulalization_in_Wordcloud.ipynb
│── images
│── app.py
│── requirements.txt
│── README.md (you are here)
└── Dataset
```      


---

## 📊 Dataset Details

| Attribute | Info |
|----------|------|
| Source   | Kaggle |
| Format   | CSV |
| Fields   | text, airline, airline_sentiment, negativereason, etc |
| Size     | ~14,640 rows|

> dataset source link.
https://www.kaggle.com/datasets/tango911/airline-sentiment-tweets
---

## 🧠 ML/NLP Workflow

1. Load and inspect dataset  
2. Preprocess text (cleaning + normalization)  
3. Compute a Reputation Index per airline from the human sentiment labels  
4. Tag each tweet with an emotion using VADER and plot emotions per airline  
5. Create WordClouds of negative tweets per airline  
6. Convert complaint text into TF-IDF vectors  
7. Train a Logistic Regression model to route complaints to departments  
8. Evaluate on held-out complaints with a classification report

https://excalidraw.com/#room=c920f29d8f6eb32d3363,wi4Hrnw837srHfdQdOugJg   

---

## 🏗 Technologies Used

| Tech | Purpose |
|------|----------|
| Python | Core programming |
| Pandas, NumPy | Data handling |
| Scikit-Learn | Machine learning models |
| NLTK | Stopwords and VADER sentiment |
| Matplotlib, Seaborn | Visualizations |
| WordCloud | Text visualization |
| Google Colab / Jupyter | Notebook execution |

---

## Install dependencies:

pip install -r requirements.txt

## Run notebook:
jupyter notebook
open the .ipynb file from the repository folder and run cell-by-cell

## Visulization Plots:
<img src="images/reputation_index.png" width="500" />
<img src="images/wordcloud_united.png" width="500" />
<img src="images/emotion_distribution.png" width="500" />
<img src="images/emotion_heatmap.png" width="500" />


## 🚀 How to Run Locally

Clone the repository:

```bash
git clone https://github.com/<your-username>/Airline-Sentiment-Analysis_23.git
cd Airline-Sentiment-Analysis_23
```
