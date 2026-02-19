from flask import Flask, render_template, request
from utils import (
    predict_sentiment, get_sentiment_emoji, generate_sentiment_pie_chart,
    predict_threat_score, generate_threat_graph, predict_tweet_characteristics,
    predict_spam_or_ham, extract_username, get_user_profile,
    is_image_url, generate_caption_from_image
)

app = Flask(__name__)


@app.route('/')
def home():
    return render_template('tweets.html')


@app.route('/analyze_sentiment', methods=['POST'])
def analyze_sentiment():
    tweet = request.form.get('tweet')
    if not tweet:
        return render_template('tweets.html', error="❌ Please enter a tweet or image URL.")

    if is_image_url(tweet):
        caption = generate_caption_from_image(tweet)
        if not caption:
            return render_template('tweets.html', error="⚠️ Failed to analyze the image URL.")

        sentiment = predict_sentiment(caption)
        emoji = get_sentiment_emoji(sentiment)
        characteristics = predict_tweet_characteristics(caption)

        username = extract_username(tweet)
        profile = get_user_profile(username) if username else None

        return render_template(
            'image_result.html',
            image_url=tweet,
            caption=caption,
            sentiment=sentiment,
            emoji=emoji,
            characteristics=characteristics,
            profile=profile,
            show_threat=False
        )

    # Text tweet analysis
    sentiment = predict_sentiment(tweet)
    emoji = get_sentiment_emoji(sentiment)
    pie_chart = generate_sentiment_pie_chart(sentiment)
    characteristics = predict_tweet_characteristics(tweet)
    spam_or_ham = predict_spam_or_ham(tweet)

    username = extract_username(tweet)
    profile = get_user_profile(username) if username else None

    return render_template(
        'Result.html',
        tweet=tweet,
        sentiment=sentiment,
        emoji=emoji,
        pie_chart=pie_chart,
        characteristics=characteristics,
        spam_or_ham=spam_or_ham,
        profile=profile
    )


@app.route('/analyze_threat', methods=['POST'])
def analyze_threat():
    tweet = request.form.get('tweet')
    caption = request.form.get('caption')  # New: get caption
    if not tweet:
        return render_template('tweets.html', error="❌ Please enter a tweet or image URL.")

    if is_image_url(tweet):
        # Use already generated caption
        if not caption:
            return render_template('tweets.html', error="⚠️ Caption missing for image analysis.")

        score = predict_threat_score(caption)
        graph = generate_threat_graph(score)
        characteristics = predict_tweet_characteristics(caption, threat=True, score=score)

        username = extract_username(tweet)
        profile = get_user_profile(username) if username else None

        return render_template(
            'image_result.html',
            image_url=tweet,
            caption=caption,
            score=score,
            graph=graph,
            characteristics=characteristics,
            profile=profile,
            show_threat=True
        )

    # Text tweet threat analysis
    score = predict_threat_score(tweet)
    graph = generate_threat_graph(score)
    characteristics = predict_tweet_characteristics(tweet, threat=True, score=score)

    username = extract_username(tweet)
    profile = get_user_profile(username) if username else None

    return render_template(
        'threat_analysis.html',
        tweet=tweet,
        score=score,
        graph=graph,
        characteristics=characteristics,
        profile=profile
    )

if __name__ == '__main__':
    app.run(debug=True)
