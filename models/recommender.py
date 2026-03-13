"""
AI-Powered Shopping Recommendation Engine
Uses content-based filtering + scoring algorithm to recommend shops.
"""

import json
import math
import os
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")


def load_shops():
    """Load shop data from JSON file."""
    path = os.path.join(DATA_DIR, "shops.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def haversine(lat1, lng1, lat2, lng2):
    """Calculate distance (km) between two GPS points using Haversine formula."""
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlng = math.radians(lng2 - lng1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1))
        * math.cos(math.radians(lat2))
        * math.sin(dlng / 2) ** 2
    )
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def filter_by_distance(shops, user_lat, user_lng, max_distance_km):
    """Filter shops within a given radius from user location."""
    results = []
    for shop in shops:
        dist = haversine(user_lat, user_lng, shop["lat"], shop["lng"])
        shop_copy = shop.copy()
        shop_copy["distance_km"] = round(dist, 2)
        if dist <= max_distance_km:
            results.append(shop_copy)
    return results


def filter_by_budget(shops, budget_min, budget_max):
    """Filter shops whose price range overlaps with user budget."""
    results = []
    for shop in shops:
        shop_min, shop_max = shop["price_range"]
        if shop_min <= budget_max and shop_max >= budget_min:
            results.append(shop)
    return results


def filter_by_category(shops, categories):
    """Filter shops by selected categories."""
    if not categories:
        return shops
    return [s for s in shops if s["category"] in categories]


def filter_by_city(shops, city):
    """Filter shops by city."""
    if not city or city == "All":
        return shops
    return [s for s in shops if s["city"] == city]


def compute_tag_similarity(shop_tags, user_tags):
    """Compute Jaccard similarity between shop tags and user preference tags."""
    if not user_tags or not shop_tags:
        return 0.0
    s1 = set(shop_tags)
    s2 = set(user_tags)
    intersection = s1 & s2
    union = s1 | s2
    return len(intersection) / len(union) if union else 0.0


def compute_recommendation_score(shop, user_prefs):
    """
    Compute an AI recommendation score for a shop based on multiple factors.

    Score formula (weighted):
    - Tag similarity (30%): how well shop tags match user preferences
    - Rating score (25%): normalized shop rating
    - Distance score (20%): closer = better
    - Budget fit (15%): how well price range fits user budget
    - Popularity (10%): based on review count

    Returns a score between 0 and 100.
    """
    weights = {
        "tag_sim": 0.30,
        "rating": 0.25,
        "distance": 0.20,
        "budget": 0.15,
        "popularity": 0.10,
    }

    # Tag similarity score (0-1)
    tag_score = compute_tag_similarity(shop["tags"], user_prefs.get("tags", []))

    # Rating score (0-1)
    rating_score = shop["rating"] / 5.0

    # Distance score (0-1, closer is better)
    max_dist = user_prefs.get("max_distance", 10)
    dist = shop.get("distance_km", max_dist)
    distance_score = max(0, 1 - (dist / max_dist))

    # Budget fit score (0-1)
    budget_min = user_prefs.get("budget_min", 0)
    budget_max = user_prefs.get("budget_max", 10000000)
    shop_min, shop_max = shop["price_range"]
    budget_center = (budget_min + budget_max) / 2
    shop_center = (shop_min + shop_max) / 2
    budget_range = max(budget_max - budget_min, 1)
    budget_score = max(0, 1 - abs(budget_center - shop_center) / budget_range)

    # Popularity score (0-1, normalized by max reviews ~2000)
    popularity_score = min(shop.get("review_count", 0) / 2000, 1.0)

    # Weighted sum
    total = (
        weights["tag_sim"] * tag_score
        + weights["rating"] * rating_score
        + weights["distance"] * distance_score
        + weights["budget"] * budget_score
        + weights["popularity"] * popularity_score
    )

    return round(total * 100, 1)


def content_based_recommendation(shops, user_prefs):
    """
    Content-based recommendation using TF-IDF on shop descriptions + tags.

    Compares user preference text with shop feature text using cosine similarity.
    """
    if not shops:
        return shops

    # Build feature text for each shop
    shop_texts = []
    for shop in shops:
        text = " ".join(
            [
                shop["description"],
                shop["category"],
                " ".join(shop["tags"]),
                shop["city"],
            ]
        )
        shop_texts.append(text)

    # Build user preference text
    user_text = " ".join(
        [
            " ".join(user_prefs.get("tags", [])),
            " ".join(user_prefs.get("categories", [])),
            user_prefs.get("search_query", ""),
        ]
    )

    if not user_text.strip():
        return shops

    all_texts = shop_texts + [user_text]

    # TF-IDF vectorization
    vectorizer = TfidfVectorizer(stop_words="english", max_features=500)
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    # Compute cosine similarity between user and each shop
    user_vector = tfidf_matrix[-1]
    shop_vectors = tfidf_matrix[:-1]
    similarities = cosine_similarity(user_vector, shop_vectors).flatten()

    # Add content similarity to shops
    for i, shop in enumerate(shops):
        shop["content_similarity"] = round(float(similarities[i]) * 100, 1)

    return shops


def get_recommendations(
    user_lat,
    user_lng,
    budget_min,
    budget_max,
    max_distance_km,
    categories=None,
    tags=None,
    city=None,
    search_query="",
    top_n=10,
):
    """
    Main recommendation pipeline:
    1. Load data
    2. Filter by city
    3. Filter by distance
    4. Filter by budget
    5. Filter by category
    6. Compute recommendation scores
    7. Content-based similarity
    8. Rank and return top N results
    """
    shops = load_shops()

    # Step 1: Filter by city
    shops = filter_by_city(shops, city)

    # Step 2: Filter by distance
    shops = filter_by_distance(shops, user_lat, user_lng, max_distance_km)

    # Step 3: Filter by budget
    shops = filter_by_budget(shops, budget_min, budget_max)

    # Step 4: Filter by category
    shops = filter_by_category(shops, categories)

    if not shops:
        return []

    # Build user preferences dict
    user_prefs = {
        "tags": tags or [],
        "categories": categories or [],
        "budget_min": budget_min,
        "budget_max": budget_max,
        "max_distance": max_distance_km,
        "search_query": search_query,
    }

    # Step 5: Compute recommendation scores
    for shop in shops:
        shop["ai_score"] = compute_recommendation_score(shop, user_prefs)

    # Step 6: Content-based similarity
    shops = content_based_recommendation(shops, user_prefs)

    # Step 7: Final score (blend of AI score and content similarity)
    for shop in shops:
        content_sim = shop.get("content_similarity", 0)
        ai_sc = shop.get("ai_score", 0)
        shop["final_score"] = round(0.6 * ai_sc + 0.4 * content_sim, 1)

    # Step 8: Sort by final score
    shops.sort(key=lambda x: x["final_score"], reverse=True)

    return shops[:top_n]


def get_shop_statistics(shops=None):
    """Get statistics about shop data for analytics."""
    if shops is None:
        shops = load_shops()

    stats = {
        "total_shops": len(shops),
        "cities": Counter(s["city"] for s in shops),
        "categories": Counter(s["category"] for s in shops),
        "avg_rating": np.mean([s["rating"] for s in shops]),
        "total_reviews": sum(s["review_count"] for s in shops),
        "price_ranges": {
            "budget": len([s for s in shops if s["price_range"][1] <= 300000]),
            "mid_range": len(
                [
                    s
                    for s in shops
                    if 300000 < s["price_range"][1] <= 2000000
                ]
            ),
            "premium": len([s for s in shops if s["price_range"][1] > 2000000]),
        },
    }
    return stats
