"""
Sentiment Analysis Module for Shop Reviews
Uses NLP techniques to analyze review sentiment and extract insights.
"""

import re
from collections import Counter


# Sentiment lexicon for tourism/shopping domain
POSITIVE_WORDS = {
    "amazing", "incredible", "stunning", "beautiful", "excellent", "wonderful",
    "fantastic", "great", "love", "best", "perfect", "outstanding", "unique",
    "authentic", "quality", "friendly", "recommend", "worth", "must-visit",
    "delicious", "divine", "fascinating", "mesmerizing", "treasure", "magical",
    "unforgettable", "gorgeous", "lovely", "superb", "brilliant", "impressive",
    "high-quality", "reasonable", "decent", "comfortable", "organized", "clean",
    "fresh", "cheap", "affordable", "bargain", "good", "nice", "happy",
}

NEGATIVE_WORDS = {
    "expensive", "overpriced", "crowded", "aggressive", "overwhelming",
    "disappointing", "poor", "bad", "terrible", "worst", "dirty", "rude",
    "scam", "fake", "low-quality", "broken", "dangerous", "waste",
    "avoid", "horrible", "awful", "mediocre", "tourist-trap", "ripoff",
}

INTENSITY_MODIFIERS = {
    "very": 1.5, "really": 1.5, "extremely": 2.0, "incredibly": 2.0,
    "absolutely": 2.0, "quite": 1.2, "pretty": 1.2, "somewhat": 0.8,
    "a bit": 0.7, "slightly": 0.6, "not": -1.0, "never": -1.0,
}

ASPECT_KEYWORDS = {
    "price": ["price", "cost", "expensive", "cheap", "affordable", "budget", "money", "dong", "bargain", "overpriced", "reasonable"],
    "quality": ["quality", "authentic", "genuine", "fake", "real", "good", "excellent", "poor", "craftsmanship"],
    "service": ["friendly", "helpful", "rude", "aggressive", "vendor", "staff", "service", "seller"],
    "variety": ["variety", "selection", "choice", "options", "range", "diverse", "limited"],
    "atmosphere": ["atmosphere", "experience", "vibe", "crowded", "clean", "organized", "comfortable"],
    "location": ["location", "convenient", "accessible", "far", "close", "nearby", "central"],
}


def preprocess_text(text):
    """Clean and tokenize review text."""
    text = text.lower()
    text = re.sub(r"[^\w\s'-]", " ", text)
    tokens = text.split()
    return tokens


def analyze_sentiment(text):
    """
    Analyze sentiment of a review text.

    Returns:
        dict with 'score' (-1 to 1), 'label' (positive/neutral/negative),
        'positive_words', 'negative_words'
    """
    tokens = preprocess_text(text)
    pos_found = []
    neg_found = []
    score = 0.0

    for i, token in enumerate(tokens):
        modifier = 1.0
        if i > 0 and tokens[i - 1] in INTENSITY_MODIFIERS:
            modifier = INTENSITY_MODIFIERS[tokens[i - 1]]

        if token in POSITIVE_WORDS:
            pos_found.append(token)
            score += 1.0 * modifier
        elif token in NEGATIVE_WORDS:
            neg_found.append(token)
            score -= 1.0 * modifier

    # Normalize score
    total_sentiment_words = len(pos_found) + len(neg_found)
    if total_sentiment_words > 0:
        normalized_score = score / total_sentiment_words
    else:
        normalized_score = 0.0

    # Clamp between -1 and 1
    normalized_score = max(-1.0, min(1.0, normalized_score))

    if normalized_score > 0.1:
        label = "Positive"
    elif normalized_score < -0.1:
        label = "Negative"
    else:
        label = "Neutral"

    return {
        "score": round(normalized_score, 3),
        "label": label,
        "positive_words": pos_found,
        "negative_words": neg_found,
        "confidence": round(min(total_sentiment_words / 3, 1.0), 2),
    }


def analyze_aspects(text):
    """
    Aspect-based sentiment analysis.
    Identifies which aspects (price, quality, etc.) are mentioned
    and their sentiment.
    """
    tokens = preprocess_text(text)
    token_set = set(tokens)
    aspects = {}

    for aspect, keywords in ASPECT_KEYWORDS.items():
        matches = token_set & set(keywords)
        if matches:
            # Find sentiment around aspect keywords
            aspect_sentiment = 0
            for match in matches:
                if match in POSITIVE_WORDS:
                    aspect_sentiment += 1
                elif match in NEGATIVE_WORDS:
                    aspect_sentiment -= 1

            # Also check surrounding context
            for i, token in enumerate(tokens):
                if token in matches:
                    context = tokens[max(0, i - 2) : i + 3]
                    for ctx_word in context:
                        if ctx_word in POSITIVE_WORDS:
                            aspect_sentiment += 0.5
                        elif ctx_word in NEGATIVE_WORDS:
                            aspect_sentiment -= 0.5

            if aspect_sentiment > 0:
                aspects[aspect] = "Positive"
            elif aspect_sentiment < 0:
                aspects[aspect] = "Negative"
            else:
                aspects[aspect] = "Mentioned"

    return aspects


def analyze_shop_reviews(shop):
    """
    Analyze all reviews for a shop.
    Returns comprehensive sentiment analysis.
    """
    reviews = shop.get("reviews", [])
    if not reviews:
        return {
            "overall_sentiment": "No reviews",
            "average_score": 0,
            "total_reviews": 0,
            "sentiment_distribution": {},
            "top_positive": [],
            "top_negative": [],
            "aspects": {},
        }

    sentiments = []
    all_positive = []
    all_negative = []
    aspect_counts = Counter()

    for review in reviews:
        result = analyze_sentiment(review["text"])
        sentiments.append(result)
        all_positive.extend(result["positive_words"])
        all_negative.extend(result["negative_words"])

        aspects = analyze_aspects(review["text"])
        for aspect, sentiment in aspects.items():
            aspect_counts[f"{aspect}_{sentiment}"] += 1

    # Aggregate
    avg_score = sum(s["score"] for s in sentiments) / len(sentiments)
    dist = Counter(s["label"] for s in sentiments)

    # Process aspects
    aspect_summary = {}
    for key, count in aspect_counts.items():
        aspect, sentiment = key.rsplit("_", 1)
        if aspect not in aspect_summary:
            aspect_summary[aspect] = {"positive": 0, "negative": 0, "mentioned": 0}
        aspect_summary[aspect][sentiment.lower()] = count

    if avg_score > 0.1:
        overall = "Positive"
    elif avg_score < -0.1:
        overall = "Negative"
    else:
        overall = "Mixed"

    return {
        "overall_sentiment": overall,
        "average_score": round(avg_score, 3),
        "total_reviews": len(reviews),
        "sentiment_distribution": dict(dist),
        "top_positive": Counter(all_positive).most_common(5),
        "top_negative": Counter(all_negative).most_common(5),
        "aspects": aspect_summary,
        "review_details": sentiments,
    }


def get_sentiment_summary(shops):
    """Get sentiment summary across all shops for analytics."""
    results = []
    for shop in shops:
        analysis = analyze_shop_reviews(shop)
        results.append(
            {
                "shop_name": shop["name"],
                "city": shop["city"],
                "rating": shop["rating"],
                "sentiment_score": analysis["average_score"],
                "overall_sentiment": analysis["overall_sentiment"],
                "review_count": analysis["total_reviews"],
            }
        )
    return results
