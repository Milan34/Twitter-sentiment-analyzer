import os
import re
import requests
import random
from time import sleep
from urllib.parse import urlparse
from dotenv import load_dotenv
import matplotlib.pyplot as plt

from transformers import (
    pipeline,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BlipProcessor,
    BlipForConditionalGeneration
)
import torch
import torch.nn.functional as F
from PIL import Image
from io import BytesIO

# Load environment variables
load_dotenv()
BEARER_TOKEN = os.getenv("BEARER_TOKEN")

# Load Hugging Face models
sentiment_tokenizer = AutoTokenizer.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")
sentiment_model = AutoModelForSequenceClassification.from_pretrained("cardiffnlp/twitter-roberta-base-sentiment")

# Set device properly (CPU or GPU)
device = 0 if torch.cuda.is_available() else -1

# Load Zero Shot pipeline safely
zero_shot_pipeline = pipeline(
    "zero-shot-classification",
    model="valhalla/distilbart-mnli-12-1",
    device=device
)

# Load BLIP model for image captioning
blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")

def predict_sentiment(text):
    encoded = sentiment_tokenizer(text, return_tensors="pt")
    output = sentiment_model(**encoded)
    scores = F.softmax(output.logits, dim=1)[0]
    labels = ['Negative', 'Neutral', 'Positive']
    return labels[scores.argmax().item()]

def get_sentiment_emoji(sentiment):
    return {'Positive': '😊', 'Negative': '😠', 'Neutral': '😐'}.get(sentiment, '')

def generate_sentiment_pie_chart(sentiment):
    values = {
        'Positive': [70, 15, 15],
        'Negative': [10, 80, 10],
        'Neutral': [30, 30, 40]
    }
    sizes = values[sentiment]
    plt.figure(figsize=(4, 4))
    plt.pie(sizes, labels=['Positive', 'Negative', 'Neutral'],
            colors=['green', 'red', 'grey'], autopct='%1.1f%%')
    path = os.path.join('static/plot', 'sentiment_pie.png')
    plt.savefig(path)
    plt.close()
    return path

def predict_threat_score(text):
    labels = ["violent", "harmful", "aggressive", "threatening"]
    result = zero_shot_pipeline(text, candidate_labels=labels)
    return round(max(result["scores"]) * 100)

def generate_threat_graph(score):
    plt.figure(figsize=(4, 4))
    plt.bar(['Threat Level'], [score], color='orange')
    plt.ylim(0, 100)
    path = os.path.join('static/plot', 'threat_graph.png')
    plt.savefig(path)
    plt.close()
    return path

def predict_tweet_characteristics(text, threat=False, score=0):
    text = text.lower()
    if threat:
        if score >= 80:
            return [
                'Contains violent or aggressive intent',
                'High-risk expression',
                'Threatening language detected',
                'Potential danger identified'
            ]
        elif score >= 50:
            return [
                'Signs of aggression',
                'Moderate threat indicators',
                'Potential harmful intentions',
                'Caution advised'
            ]
        else:
            return [
                'Low threat detected',
                'Neutral communication',
                'No major threat indicators',
                'Safe tone'
            ]
    else:
        if '!' in text or text.count('very') > 1:
            return [
                'Highly emotional tone',
                'Strong emphasis',
                'Passionate expression',
                'Energetic language'
            ]
        elif '?' in text:
            return [
                'Curiosity in tone',
                'Questioning behavior',
                'Seeking information',
                'Open-ended remark'
            ]
        return [
            'Neutral tone',
            'Balanced statement',
            'Plain expression',
            'Calm communication'
        ]

def predict_spam_or_ham(text):
    text = text.lower()
    spam_words = ['buy', 'offer', 'free', 'win']
    return 'Spam' if sum(w in text for w in spam_words) >= 2 else 'Ham'

def extract_username(text_or_url):
    if "twitter.com" in text_or_url or "x.com" in text_or_url:
        try:
            segments = urlparse(text_or_url).path.strip('/').split('/')
            if segments:
                return segments[0]
        except Exception as e:
            print("URL parsing error:", e)
    match = re.search(r'@(\w+)', text_or_url)
    if match:
        return match.group(1)
    return None

def get_user_profile(username, retries=3, delay=1):
    if not username or not BEARER_TOKEN:
        return None
    url = f"https://api.twitter.com/2/users/by/username/{username}?user.fields=profile_image_url,public_metrics,description,name"
    headers = {"Authorization": f"Bearer {BEARER_TOKEN}"}
    for attempt in range(retries):
        try:
            response = requests.get(url, headers=headers, timeout=5)
            if response.status_code == 200:
                data = response.json().get("data", {})
                return {
                    'username': f"@{username}",
                    'name': data.get('name', 'Unknown'),
                    'bio': data.get('description', 'No bio available'),
                    'followers': data.get('public_metrics', {}).get('followers_count', 0),
                    'tweets': data.get('public_metrics', {}).get('tweet_count', 0),
                    'profile_image_url': data.get('profile_image_url')
                }
            elif response.status_code in [429, 503]:
                sleep(delay)
                continue
            else:
                return None
        except Exception:
            sleep(delay)
    return None

def is_image_url(text):
    return text.lower().startswith("http") and any(text.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png', '.gif', '.webp'])

def generate_caption_from_image(image_url):
    try:
        print("🧠 Fetching image:", image_url)
        response = requests.get(image_url, timeout=8)
        if response.status_code != 200:
            return None
        image = Image.open(BytesIO(response.content)).convert("RGB")
        inputs = blip_processor(image, return_tensors="pt")
        out = blip_model.generate(**inputs)
        caption = blip_processor.decode(out[0], skip_special_tokens=True)
        print("📝 Caption Generated:", caption)
        return caption
    except Exception as e:
        print("❌ Error generating caption:", e)
        return None
