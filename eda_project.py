import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
import kagglehub
import os

# Download latest version
path = kagglehub.dataset_download("crowdflower/twitter-airline-sentiment")

print("Path to dataset files:", path)

# Find the CSV file in the downloaded path and load it into a DataFrame
csv_files = [f for f in os.listdir(path) if f.endswith('.csv')]
if csv_files:
    csv_file_path = os.path.join(path, csv_files[0])
    df = pd.read_csv(csv_file_path)
    print(f"Loaded {csv_files[0]} into DataFrame.")
else:
    print("No CSV files found in the dataset directory.")
    df = pd.DataFrame() # Initialize an empty DataFrame to prevent further errors if no CSV is found

# Basic info
print(df.head())
print(df.info())
print(df.isnull().sum())

# Drop duplicates
df = df.drop_duplicates()

# Fill or drop missing values (adjust as needed)
df = df.dropna(subset=["text"])

# Convert date column
df["tweet_created"] = pd.to_datetime(df["tweet_created"], errors="coerce")

# Feature engineering
df["text_length"] = df["text"].apply(len)

# If hashtags column exists as string like "#ai,#ml"
if "hashtags" in df.columns:
    df["hashtag_count"] = df["hashtags"].fillna("").apply(lambda x: len(str(x).split(",")))
else:
    df["hashtag_count"] = 0

# ------------------------
# 📊 Univariate Analysis
# ------------------------

# Check if 'likes' column exists before plotting
if 'likes' in df.columns:
    plt.figure()
    sns.histplot(df["likes"], bins=30)
    plt.title("Distribution of Likes")
    plt.show()
else:
    print("Warning: 'likes' column not found for univariate analysis.")

plt.figure()
sns.histplot(df["text_length"], bins=30)
plt.title("Distribution of Text Length")
plt.show()

# ------------------------
# 📈 Bivariate Analysis
# ------------------------

# Check if 'likes' column exists before plotting
if 'likes' in df.columns:
    plt.figure()
    sns.scatterplot(x="text_length", y="likes", data=df)
    plt.title("Text Length vs Likes")
    plt.show()

    # Check if 'retweets' column exists before plotting
    if 'retweet_count' in df.columns:
        plt.figure()
        sns.scatterplot(x="retweet_count", y="likes", data=df)
        plt.title("Retweets vs Likes")
        plt.show()
    else:
        print("Warning: 'retweet_count' column not found for bivariate analysis with likes.")
else:
    print("Warning: 'likes' column not found for bivariate analysis.")

# ------------------------
# ⏰ Time Analysis
# ------------------------

df["date_only"] = df["tweet_created"].dt.date
posts_per_day = df.groupby("date_only").size()

plt.figure()
posts_per_day.plot()
plt.title("Posts per Day")
plt.xlabel("Date")
plt.ylabel("Number of Posts")
plt.show()

# ------------------------
# 🔥 Top Hashtags (if available)
# ------------------------

if "hashtags" in df.columns:
    all_hashtags = df["hashtags"].dropna().str.split(",")
    all_hashtags = [tag.strip().lower() for sublist in all_hashtags for tag in sublist]

    hashtag_series = pd.Series(all_hashtags)
    top_hashtags = hashtag_series.value_counts().head(10)

    plt.figure()
    top_hashtags.plot(kind="bar")
    plt.title("Top 10 Hashtags")
    plt.show()

# ------------------------
# 📌 Correlation
# ------------------------

cols = ["likes", "retweet_count", "replies", "text_length", "hashtag_count"]
available_cols = [c for c in cols if c in df.columns]

# Add a check for 'likes' and 'replies' since they might not be present in this dataset
if 'likes' not in df.columns:
    print("Warning: 'likes' column not found for correlation heatmap.")
if 'replies' not in df.columns:
    print("Warning: 'replies' column not found for correlation heatmap.")


if available_cols:
    plt.figure()
    sns.heatmap(df[available_cols].corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()
else:
    print("Warning: No numeric columns available for correlation heatmap.")
