import os
import json
import requests
import random
from datetime import datetime
import google.generativeai as genai
from diffusers import StableDiffusionPipeline
import torch
import tweepy

# Load secrets
NEWS_API_KEY = os.getenv('NEWSAPI_KEY')
GEMINI_API_KEY = os.getenv('GEMINI_API_KEY')
HF_TOKEN = os.getenv('HF_TOKEN')
X_CONSUMER_KEY = os.getenv('X_CONSUMER_KEY')
X_CONSUMER_SECRET = os.getenv('X_CONSUMER_SECRET')
X_ACCESS_TOKEN = os.getenv('X_ACCESS_TOKEN')
X_ACCESS_SECRET = os.getenv('X_ACCESS_SECRET')

# Configure Gemini
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel('gemini-pro')

# Set up X client (v2 posting)
client = tweepy.Client(
    consumer_key=X_CONSUMER_KEY,
    consumer_secret=X_CONSUMER_SECRET,
    access_token=X_ACCESS_TOKEN,
    access_token_secret=X_ACCESS_SECRET,
    bearer_token=os.getenv('X_BEARER_TOKEN'),
    wait_on_rate_limit=True  # Auto-respects rate limits
)

# Load or initialize logs
logs = []
try:
    with open('logs.json', 'r') as f:
        logs = json.load(f)
except FileNotFoundError:
    pass

def fetch_news():
    url = f"https://newsapi.org/v2/top-headlines?country=us&apiKey={NEWS_API_KEY}&pageSize=20"
    response = requests.get(url)
    if response.status_code == 200:
        articles = response.json()['articles']
        print(f"Fetched {len(articles)} news articles at {datetime.now()}")
        return [a['title'] + ' - ' + a['description'][:100] for a in articles[:16]]  # Unique: 16 articles
    else:
        print("News fetch failed")
        return []

def generate_unique_content(full_text):
    # Unique: Vary prompt with random style
    styles = ['in a formal tone', 'with humor', 'concisely', 'in detail']
    style = random.choice(styles)
    prompt = f"Summarize this news uniquely {style}: {full_text}"
    response = model.generate_content(prompt)
    return response.text[:200]  # Truncate for post

def generate_unique_image(content):
    # Unique: Prompt based on content
    prompt = f"A illustrative image for news: {content[:50]}"
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5", torch_dtype=torch.float16)
    pipe = pipe.to("cpu")  # GitHub CPU-only
    image = pipe(prompt).images[0]
    image.save("temp_image.png")
    return "temp_image.png"

def post_to_x(content, image_path=None):
    try:
        if image_path:
            media = client.media_upload(image_path)
            response = client.create_tweet(text=content, media_ids=[media.media_id])
        else:
            response = client.create_tweet(text=content)
        print(f"Posted to X: {response.data['id']}")
        return True, str(response.data['id'])
    except Exception as e:
        print(f"Post failed: {e}")
        return False, str(e)

# Main run: 16 unique posts
news_items = fetch_news()
new_logs = []
for i, full_text in enumerate(news_items, 1):
    print(f"Processing post {i}/16")
    content = generate_unique_content(full_text)
    image_path = generate_unique_image(content)
    success, post_id = post_to_x(content, image_path)
    log_entry = {
        'time': datetime.now().isoformat(),
        'post_number': i,
        'title': full_text[:50] + '...',
        'content': content,
        'post_id': post_id if success else 'Failed',
        'status': 'Success' if success else 'Failed'
    }
    new_logs.append(log_entry)
    # Clean up image
    os.remove(image_path)

# Append new logs and save
logs.extend(new_logs)
with open('logs.json', 'w') as f:
    json.dump(logs, f, indent=2)
print(f"Completed 16 unique posts. Total logs: {len(logs)}")
