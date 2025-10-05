import feedparser
import os
import requests
import tweepy
import schedule
import time
from dotenv import load_dotenv
from google.generativeai import GenerativeModel
from PIL import Image
import io

load_dotenv()

# News fetch: Use BBC RSS (free, real-time, production-ready)
def get_news(category='technology', count=1):
    rss_url = 'https://feeds.bbci.co.uk/news/technology/rss.xml'  # Change category URL as needed
    feed = feedparser.parse(rss_url)
    return [f"{entry.title}: {entry.summary}" for entry in feed.entries[:count]][0]

# Humorous text generation with Gemini (free tier: gemini-2.5-flash)
def generate_humor(news_snippet):
    model = GenerativeModel('gemini-2.5-flash')
    prompt = f"Transform this news into a short, wholesome, humorous tweet (under 280 characters). Keep it positive and fun, add 2-3 relevant hashtags: {news_snippet}"
    response = model.generate_content(prompt)
    return response.text.strip()

# Image generation with Hugging Face (free Inference API, Stable Diffusion)
def generate_image(prompt):
    API_URL = "https://api-inference.huggingface.co/models/runwayml/stable-diffusion-v1-5"
    headers = {"Authorization": f"Bearer {os.getenv('HF_API_TOKEN')}"}
    payload = {"inputs": f"{prompt} in cartoon style, lighthearted and fun"}
    response = requests.post(API_URL, headers=headers, json=payload)
    if response.status_code == 200:
        image = Image.open(io.BytesIO(response.content))
        image_path = 'meme_image.png'
        image.save(image_path)
        return image_path
    else:
        raise Exception(f"Image generation failed: {response.status_code}")

# Post to X
def post_to_x(text, image_path):
    auth = tweepy.OAuth1UserHandler(
        os.getenv('TWITTER_CONSUMER_KEY'),
        os.getenv('TWITTER_CONSUMER_SECRET'),
        os.getenv('TWITTER_ACCESS_TOKEN'),
        os.getenv('TWITTER_ACCESS_SECRET')
    )
    api = tweepy.API(auth)
    media = api.media_upload(image_path)
    api.update_status(status=text, media_ids=[media.media_id])

# Main bot run
def run_bot():
    try:
        news = get_news()
        humor = generate_humor(news)
        img_path = generate_image(humor)
        post_to_x(humor, img_path)
        print(f"Posted: {humor}")
    except Exception as e:
        print(f"Error: {e}")

# Schedule every 4 hours
schedule.every(4).hours.do(run_bot)

if __name__ == "__main__":
    run_bot()  # Run once on start
    while True:
        schedule.run_pending()
        time.sleep(60)
