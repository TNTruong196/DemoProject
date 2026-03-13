"""
Analytics Service
Provides data visualization and shopping analytics.
"""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter

from models.recommender import load_shops, get_shop_statistics
from models.sentiment import get_sentiment_summary, analyze_shop_reviews


def create_shops_dataframe(shops=None):
    """Convert shops data to pandas DataFrame for analysis."""
    if shops is None:
        shops = load_shops()

    records = []
    for shop in shops:
        records.append({
            "Name": shop["name"],
            "City": shop["city"],
            "Category": shop["category"],
            "Rating": shop["rating"],
            "Reviews": shop["review_count"],
            "Price Min (VND)": shop["price_range"][0],
            "Price Max (VND)": shop["price_range"][1],
            "Tags": ", ".join(shop["tags"]),
            "AI Score": shop.get("final_score", shop.get("ai_score", 0)),
            "Distance (km)": shop.get("distance_km", 0),
        })

    return pd.DataFrame(records)


def chart_rating_distribution(shops=None):
    """Create rating distribution chart."""
    if shops is None:
        shops = load_shops()

    df = create_shops_dataframe(shops)
    fig = px.histogram(
        df, x="Rating", nbins=10,
        title="📊 Shop Rating Distribution",
        labels={"Rating": "Rating (out of 5)", "count": "Number of Shops"},
        color_discrete_sequence=["#FF6B6B"],
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_category_breakdown(shops=None):
    """Create category breakdown pie chart."""
    if shops is None:
        shops = load_shops()

    categories = Counter(s["category"] for s in shops)
    fig = px.pie(
        values=list(categories.values()),
        names=list(categories.keys()),
        title="🏷️ Shopping Categories",
        color_discrete_sequence=px.colors.qualitative.Set3,
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_city_comparison(shops=None):
    """Create city comparison bar chart."""
    if shops is None:
        shops = load_shops()

    city_data = {}
    for shop in shops:
        city = shop["city"]
        if city not in city_data:
            city_data[city] = {"count": 0, "total_rating": 0, "total_reviews": 0}
        city_data[city]["count"] += 1
        city_data[city]["total_rating"] += shop["rating"]
        city_data[city]["total_reviews"] += shop["review_count"]

    cities = []
    for city, data in city_data.items():
        cities.append({
            "City": city,
            "Shop Count": data["count"],
            "Avg Rating": round(data["total_rating"] / data["count"], 2),
            "Total Reviews": data["total_reviews"],
        })

    df = pd.DataFrame(cities)
    fig = px.bar(
        df, x="City", y="Shop Count",
        color="Avg Rating",
        title="🏙️ Shopping Places by City",
        hover_data=["Total Reviews"],
        color_continuous_scale="Viridis",
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_price_comparison(shops=None):
    """Create price range comparison chart."""
    if shops is None:
        shops = load_shops()

    df = create_shops_dataframe(shops)
    fig = px.bar(
        df, x="Name", y=["Price Min (VND)", "Price Max (VND)"],
        title="💰 Price Range Comparison",
        barmode="overlay",
        color_discrete_sequence=["#4ECDC4", "#FF6B6B"],
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_sentiment_overview(shops=None):
    """Create sentiment analysis overview chart."""
    if shops is None:
        shops = load_shops()

    sentiment_data = get_sentiment_summary(shops)
    df = pd.DataFrame(sentiment_data)

    fig = px.scatter(
        df, x="rating", y="sentiment_score",
        size="review_count", color="overall_sentiment",
        hover_name="shop_name",
        title="💬 Rating vs Sentiment Analysis",
        labels={
            "rating": "Shop Rating",
            "sentiment_score": "AI Sentiment Score",
        },
        color_discrete_map={
            "Positive": "#4ECDC4",
            "Negative": "#FF6B6B",
            "Mixed": "#FFE66D",
        },
    )
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_recommendation_scores(shops):
    """Create recommendation score chart for filtered results."""
    if not shops:
        return None

    df = create_shops_dataframe(shops)
    fig = px.bar(
        df, x="Name", y="AI Score",
        color="AI Score",
        title="🤖 AI Recommendation Scores",
        color_continuous_scale="RdYlGn",
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def chart_tags_wordcloud(shops=None):
    """Create tags frequency chart (alternative to wordcloud)."""
    if shops is None:
        shops = load_shops()

    all_tags = []
    for shop in shops:
        all_tags.extend(shop["tags"])

    tag_counts = Counter(all_tags)
    fig = px.bar(
        x=list(tag_counts.keys()),
        y=list(tag_counts.values()),
        title="🏷️ Popular Shopping Tags",
        labels={"x": "Tag", "y": "Frequency"},
        color=list(tag_counts.values()),
        color_continuous_scale="Sunset",
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig
