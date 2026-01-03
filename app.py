import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from wordcloud import WordCloud
from textblob import TextBlob
from nltk.corpus import stopwords
import emoji
import seaborn as sns
from parser import parse_chat
import re

# -------------------------------
# Page title
# -------------------------------
st.title("📱 WhatsApp Chat Analyzer")
st.markdown("Upload your WhatsApp chat text file and get interactive analysis.")

# -------------------------------
# User anonymization option
# -------------------------------
anonymize = st.checkbox("Anonymize users for privacy", value=False)

# -------------------------------
# File uploader
# -------------------------------
uploaded_file = st.file_uploader("Choose a WhatsApp chat (.txt)", type="txt")

if uploaded_file is not None:
    # Parse chat
    df = parse_chat(uploaded_file)

    if df.empty:
        st.warning("No messages found! Make sure the chat is exported in correct WhatsApp format.")
    else:
        # -------------------------------
        # Anonymize users
        # -------------------------------
        if anonymize:
            unique_users = df["Sender"].unique()
            mapping = {user: f"User_{i+1}" for i, user in enumerate(unique_users)}
            df["Sender"] = df["Sender"].map(mapping)

        # -------------------------------
        # Total messages
        # -------------------------------
        st.subheader("Total Messages")
        st.write(len(df))

        # -------------------------------
        # Top Users
        # -------------------------------
        st.subheader("Top 10 Most Active Users")
        user_counts = df["Sender"].value_counts().head(10)

        fig, ax = plt.subplots(figsize=(10,5))
        user_counts.plot(kind="bar", color="skyblue", ax=ax)
        ax.set_xlabel("User")
        ax.set_ylabel("Number of Messages")
        ax.set_title("Top 10 Most Active Users")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        # -------------------------------
        # Messages by hour
        # -------------------------------
        st.subheader("Messages by Hour of Day")
        df["Hour"] = df["DateTime"].dt.hour
        hour_counts = df["Hour"].value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(10,5))
        hour_counts.plot(kind="bar", color="orange", ax=ax)
        ax.set_xlabel("Hour")
        ax.set_ylabel("Number of Messages")
        ax.set_title("Messages by Hour")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)

        # -------------------------------
        # Messages over time (daily)
        # -------------------------------
        st.subheader("Messages Over Time (Daily)")
        df["DateOnly"] = df["DateTime"].dt.date
        daily_counts = df["DateOnly"].value_counts().sort_index()
        dates = list(daily_counts.index)

        fig, ax = plt.subplots(figsize=(12,5))
        ax.plot(dates, daily_counts.values, marker='o', color="green")
        ax.set_xlabel("Date")
        ax.set_ylabel("Number of Messages")
        ax.set_title("Messages Over Time")
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%d-%b'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        # -------------------------------
        # Wordcloud
        # -------------------------------
        st.subheader("Wordcloud")
        stop_words = set(stopwords.words("english"))
        all_text = " ".join(df["Message"])
        wc = WordCloud(width=800, height=400, stopwords=stop_words, background_color="white").generate(all_text)

        fig, ax = plt.subplots(figsize=(15,7))
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        st.pyplot(fig)

        # -------------------------------
        # Emoji Analysis
        # -------------------------------
        st.subheader("Top 10 Emojis")
        def extract_emojis(text):
            return [c for c in text if c in emoji.EMOJI_DATA]

        emoji_list = df["Message"].apply(extract_emojis)
        flat_emojis = [e for sublist in emoji_list for e in sublist]

        if flat_emojis:
            emoji_counts = pd.Series(flat_emojis).value_counts().head(10)
            fig, ax = plt.subplots(figsize=(8,4))
            emoji_counts.plot(kind="bar", color="pink", ax=ax)
            ax.set_xlabel("Emoji")
            ax.set_ylabel("Count")
            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.write("No emojis found in this chat.")

        # -------------------------------
        # Sentiment Analysis
        # -------------------------------
        st.subheader("Sentiment Analysis")
        def get_sentiment(text):
            polarity = TextBlob(text).sentiment.polarity
            if polarity > 0:
                return "Positive"
            elif polarity < 0:
                return "Negative"
            else:
                return "Neutral"

        df["Sentiment"] = df["Message"].apply(get_sentiment)
        sentiment_counts = df["Sentiment"].value_counts()

        fig, ax = plt.subplots(figsize=(6,4))
        sentiment_counts.plot(kind="bar", color=["green","red","grey"], ax=ax)
        ax.set_xlabel("Sentiment")
        ax.set_ylabel("Number of Messages")
        plt.xticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)

        # -------------------------------
        # User-specific stats
        # -------------------------------
        st.subheader("User-specific Stats")
        user_avg_length = df.groupby("Sender")["Message"].apply(lambda x: x.str.len().mean()).sort_values(ascending=False).head(10)
        st.write("Average Message Length per User (top 10):")
        st.bar_chart(user_avg_length)

        user_emoji_counts = df.copy()
        user_emoji_counts["Emojis"] = user_emoji_counts["Message"].apply(lambda x: len(extract_emojis(x)))
        top_emoji_users = user_emoji_counts.groupby("Sender")["Emojis"].sum().sort_values(ascending=False).head(10)
        st.write("Top Users by Emoji Count:")
        st.bar_chart(top_emoji_users)

        # -------------------------------
        # Media & Links Count
        # -------------------------------
        st.subheader("Media and Links Shared")
        media_count = df["Message"].str.contains("<Media omitted>", na=False).sum()
        links_count = df["Message"].str.contains(r'http[s]?://', regex=True).sum()
        st.write(f"Media Messages: {media_count}")
        st.write(f"Links Shared: {links_count}")

        # -------------------------------
        # Activity Heatmap (Hour × Weekday)
        # -------------------------------
        st.subheader("Activity Heatmap (Hour × Weekday)")
        df["Weekday"] = df["DateTime"].dt.day_name()
        heatmap_data = df.groupby(["Hour", "Weekday"]).size().unstack(fill_value=0)
        fig, ax = plt.subplots(figsize=(12,6))
        sns.heatmap(heatmap_data, cmap="YlGnBu", ax=ax)
        ax.set_xlabel("Weekday")
        ax.set_ylabel("Hour of Day")
        plt.tight_layout()
        st.pyplot(fig)
