"""
🛍️ Smart Tourism Shopping Assistant
CTT009 – Computational Thinking Project
AI-Powered Shopping Recommendation System for Travelers in Vietnam

Main Streamlit Application
"""

import sys
import os

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from streamlit_folium import st_folium

from config import (
    APP_TITLE, APP_SUBTITLE, SHOP_CATEGORIES, PRODUCT_TAGS,
    CITIES, DEFAULT_LAT, DEFAULT_LNG,
    DEFAULT_DISTANCE_KM, MAX_DISTANCE_KM,
    DEFAULT_BUDGET_MIN, DEFAULT_BUDGET_MAX,
)
from models.recommender import get_recommendations, load_shops, get_shop_statistics
from models.sentiment import analyze_shop_reviews, analyze_sentiment
from models.chatbot import chatbot_response
from services.location import create_shop_map, create_city_overview_map
from services.analytics import (
    chart_rating_distribution, chart_category_breakdown,
    chart_city_comparison, chart_price_comparison,
    chart_sentiment_overview, chart_recommendation_scores,
    chart_tags_wordcloud, create_shops_dataframe,
)

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="Smart Tourism Shopping",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(120deg, #FF6B6B, #4ECDC4, #45B7D1);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 10px 0;
    }
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    .shop-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    .score-badge {
        background: linear-gradient(135deg, #4ECDC4, #44AF92);
        color: white;
        padding: 5px 15px;
        border-radius: 20px;
        font-weight: bold;
        display: inline-block;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.05);
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 20px;
    }
    .chat-message {
        padding: 10px 15px;
        border-radius: 15px;
        margin: 5px 0;
        max-width: 80%;
    }
    .user-message {
        background: #4ECDC4;
        color: white;
        margin-left: auto;
        text-align: right;
    }
    .bot-message {
        background: #f0f2f6;
        color: #333;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# Header
# ============================================================
st.markdown(f'<h1 class="main-header">{APP_TITLE}</h1>', unsafe_allow_html=True)
st.markdown(f'<p class="sub-header">{APP_SUBTITLE}</p>', unsafe_allow_html=True)

# ============================================================
# Sidebar - User Preferences
# ============================================================
with st.sidebar:
    st.image("https://img.icons8.com/3d-fluency/94/shopping-bag.png", width=80)
    st.title("🔧 Shopping Preferences")

    st.markdown("---")

    # City selection
    city = st.selectbox(
        "📍 Select City",
        ["All"] + list(CITIES.keys()),
        index=0,
    )

    if city != "All":
        user_lat = CITIES[city]["lat"]
        user_lng = CITIES[city]["lng"]
    else:
        user_lat = DEFAULT_LAT
        user_lng = DEFAULT_LNG

    st.markdown("---")

    # Budget range
    st.subheader("💰 Budget Range (VND)")
    budget_min, budget_max = st.slider(
        "Select price range",
        min_value=0,
        max_value=20000000,
        value=(DEFAULT_BUDGET_MIN, DEFAULT_BUDGET_MAX),
        step=50000,
        format="%d VND",
    )

    st.markdown("---")

    # Distance
    max_distance = st.slider(
        "📏 Max Distance (km)",
        min_value=1,
        max_value=MAX_DISTANCE_KM * 10,
        value=DEFAULT_DISTANCE_KM,
    )

    st.markdown("---")

    # Categories
    categories = st.multiselect(
        "🏷️ Categories",
        SHOP_CATEGORIES,
        default=[],
    )

    # Tags / Preferences
    tags = st.multiselect(
        "✨ Style Preferences",
        PRODUCT_TAGS,
        default=[],
    )

    st.markdown("---")

    # Search query
    search_query = st.text_input(
        "🔍 Search Keywords",
        placeholder="e.g., handmade silk souvenirs",
    )


# ============================================================
# Main Content - Tabs
# ============================================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🛍️ Recommendations",
    "🗺️ Map Explorer",
    "💬 AI Chatbot",
    "📊 Analytics",
    "🔬 Sentiment Analysis",
])


# ============================================================
# Tab 1: AI Recommendations
# ============================================================
with tab1:
    st.header("🤖 AI-Powered Shopping Recommendations")
    st.markdown(
        "Our AI engine analyzes **location, budget, preferences, ratings, and reviews** "
        "to find your ideal shopping destinations."
    )

    # Get recommendations
    recommendations = get_recommendations(
        user_lat=user_lat,
        user_lng=user_lng,
        budget_min=budget_min,
        budget_max=budget_max,
        max_distance_km=max_distance,
        categories=categories if categories else None,
        tags=tags if tags else None,
        city=city if city != "All" else None,
        search_query=search_query,
        top_n=10,
    )

    if recommendations:
        # Summary metrics
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("🏪 Results Found", len(recommendations))
        with col2:
            avg_score = sum(r["final_score"] for r in recommendations) / len(recommendations)
            st.metric("🤖 Avg AI Score", f"{avg_score:.1f}/100")
        with col3:
            avg_rating = sum(r["rating"] for r in recommendations) / len(recommendations)
            st.metric("⭐ Avg Rating", f"{avg_rating:.1f}/5")
        with col4:
            closest = min(r["distance_km"] for r in recommendations)
            st.metric("📍 Nearest", f"{closest} km")

        st.markdown("---")

        # Show each recommendation
        for i, shop in enumerate(recommendations):
            with st.expander(
                f"{'🥇' if i == 0 else '🥈' if i == 1 else '🥉' if i == 2 else '🏪'} "
                f"#{i+1} {shop['name']} — Score: {shop['final_score']}/100",
                expanded=(i < 3),
            ):
                col_info, col_score = st.columns([3, 1])

                with col_info:
                    st.markdown(f"### {shop['name']}")
                    st.caption(f"📍 {shop['name_vi']} | {shop['city']}")
                    st.markdown(f"**Category:** {shop['category']}")
                    st.markdown(f"**Description:** {shop['description']}")
                    st.markdown(
                        f"**Price Range:** {shop['price_range'][0]:,} - {shop['price_range'][1]:,} VND"
                    )
                    st.markdown(f"**Opening Hours:** {shop.get('opening_hours', 'N/A')}")
                    st.markdown(f"**Tags:** {', '.join(shop['tags'])}")

                with col_score:
                    st.markdown(f"### 🤖 AI Score")
                    st.markdown(f"## {shop['final_score']}/100")
                    st.markdown(f"⭐ **Rating:** {shop['rating']}/5")
                    st.markdown(f"📏 **Distance:** {shop['distance_km']} km")
                    st.markdown(f"📝 **Reviews:** {shop['review_count']}")
                    if shop.get("content_similarity"):
                        st.markdown(f"📊 **Relevance:** {shop['content_similarity']}%")

                # Show reviews
                if shop.get("reviews"):
                    st.markdown("**💬 Recent Reviews:**")
                    for review in shop["reviews"][:3]:
                        sentiment = analyze_sentiment(review["text"])
                        emoji = "😊" if sentiment["label"] == "Positive" else "😐" if sentiment["label"] == "Neutral" else "😟"
                        st.markdown(
                            f"  {emoji} **{review['user']}** (⭐{review['rating']}): "
                            f"_{review['text']}_"
                        )

        # Recommendation scores chart
        st.markdown("---")
        fig = chart_recommendation_scores(recommendations)
        if fig:
            st.plotly_chart(fig, width="stretch")

    else:
        st.warning(
            "😕 No shops found matching your criteria. "
            "Try adjusting your filters (increase distance, expand budget, or change categories)."
        )


# ============================================================
# Tab 2: Map Explorer
# ============================================================
with tab2:
    st.header("🗺️ Interactive Shopping Map")

    map_type = st.radio(
        "Choose map view:",
        ["🎯 Recommended Shops", "🌏 All Vietnam Overview"],
        horizontal=True,
    )

    if map_type == "🎯 Recommended Shops":
        if recommendations:
            st.markdown(f"Showing **{len(recommendations)}** recommended shops on the map")
            m = create_shop_map(recommendations, user_lat, user_lng)
            st_folium(m, width=None, height=500)
        else:
            st.info("No recommendations to show. Adjust your filters in the sidebar.")
    else:
        all_shops = load_shops()
        st.markdown(f"Overview of **{len(all_shops)}** shopping places across Vietnam")
        m = create_city_overview_map(all_shops)
        st_folium(m, width=None, height=500)


# ============================================================
# Tab 3: AI Shopping Chatbot
# ============================================================
with tab3:
    st.header("💬 AI Shopping Assistant")
    st.markdown(
        "Ask me anything about shopping in Vietnam! "
        "I can help with finding shops, bargaining tips, city recommendations, and more."
    )

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": "Hello! 👋 I'm your Smart Shopping Assistant for Vietnam. "
                "Ask me about:\n\n"
                "• 🎁 Where to buy souvenirs\n"
                "• 🧵 Silk and handicraft shops\n"
                "• ☕ Vietnamese coffee\n"
                "• 💰 Budget shopping tips\n"
                "• 🤝 How to bargain\n"
                "• 🏙️ Shopping in specific cities\n"
                "• ⚠️ Safety tips\n\n"
                "What would you like to know?",
            }
        ]

    # Display chat history
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    if prompt := st.chat_input("Type your shopping question here..."):
        # Add user message
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Generate response
        response = chatbot_response(prompt)
        st.session_state.chat_messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.markdown(response)


# ============================================================
# Tab 4: Analytics Dashboard
# ============================================================
with tab4:
    st.header("📊 Shopping Analytics Dashboard")

    all_shops = load_shops()
    stats = get_shop_statistics(all_shops)

    # Key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("🏪 Total Shops", stats["total_shops"])
    with col2:
        st.metric("🏙️ Cities", len(stats["cities"]))
    with col3:
        st.metric("⭐ Avg Rating", f"{stats['avg_rating']:.1f}")
    with col4:
        st.metric("📝 Total Reviews", f"{stats['total_reviews']:,}")
    with col5:
        st.metric("🏷️ Categories", len(stats["categories"]))

    st.markdown("---")

    # Charts row 1
    col_left, col_right = st.columns(2)
    with col_left:
        fig = chart_category_breakdown(all_shops)
        st.plotly_chart(fig, width="stretch")
    with col_right:
        fig = chart_city_comparison(all_shops)
        st.plotly_chart(fig, width="stretch")

    # Charts row 2
    col_left2, col_right2 = st.columns(2)
    with col_left2:
        fig = chart_rating_distribution(all_shops)
        st.plotly_chart(fig, width="stretch")
    with col_right2:
        fig = chart_tags_wordcloud(all_shops)
        st.plotly_chart(fig, width="stretch")

    # Price comparison
    st.markdown("---")
    fig = chart_price_comparison(all_shops)
    st.plotly_chart(fig, width="stretch")

    # Data table
    st.markdown("---")
    st.subheader("📋 Complete Shop Data")
    df = create_shops_dataframe(all_shops)
    st.dataframe(df, width="stretch", height=400)


# ============================================================
# Tab 5: Sentiment Analysis
# ============================================================
with tab5:
    st.header("🔬 AI Sentiment Analysis of Reviews")
    st.markdown(
        "Our AI analyzes customer reviews to extract sentiment, "
        "identify key aspects, and provide insights."
    )

    # Sentiment overview chart
    all_shops = load_shops()
    fig = chart_sentiment_overview(all_shops)
    st.plotly_chart(fig, width="stretch")

    st.markdown("---")

    # Select shop for detailed analysis
    shop_names = [s["name"] for s in all_shops]
    selected_shop_name = st.selectbox("Select a shop for detailed analysis:", shop_names)

    selected_shop = next(s for s in all_shops if s["name"] == selected_shop_name)
    analysis = analyze_shop_reviews(selected_shop)

    # Display results
    col1, col2, col3 = st.columns(3)
    with col1:
        sentiment_emoji = {"Positive": "😊", "Negative": "😟", "Mixed": "😐", "No reviews": "❓"}
        st.metric(
            "Overall Sentiment",
            f"{sentiment_emoji.get(analysis['overall_sentiment'], '❓')} {analysis['overall_sentiment']}",
        )
    with col2:
        st.metric("Sentiment Score", f"{analysis['average_score']:.3f}")
    with col3:
        st.metric("Reviews Analyzed", analysis["total_reviews"])

    # Sentiment distribution
    if analysis["sentiment_distribution"]:
        col_dist, col_words = st.columns(2)

        with col_dist:
            st.subheader("📊 Sentiment Distribution")
            dist = analysis["sentiment_distribution"]
            for label, count in dist.items():
                emoji = "😊" if label == "Positive" else "😟" if label == "Negative" else "😐"
                st.markdown(f"{emoji} **{label}:** {count} reviews")

        with col_words:
            st.subheader("🔤 Key Words Found")
            if analysis["top_positive"]:
                st.markdown("**Positive words:**")
                for word, count in analysis["top_positive"]:
                    st.markdown(f"  ✅ {word} ({count}x)")
            if analysis["top_negative"]:
                st.markdown("**Negative words:**")
                for word, count in analysis["top_negative"]:
                    st.markdown(f"  ❌ {word} ({count}x)")

    # Aspect analysis
    if analysis["aspects"]:
        st.subheader("🔍 Aspect-Based Analysis")
        for aspect, data in analysis["aspects"].items():
            col_aspect, col_detail = st.columns([1, 3])
            with col_aspect:
                st.markdown(f"**{aspect.title()}**")
            with col_detail:
                total = sum(data.values())
                if total > 0:
                    pos_pct = data.get("positive", 0) / total * 100
                    st.progress(pos_pct / 100, text=f"Positive: {pos_pct:.0f}%")

    # Individual review analysis
    st.markdown("---")
    st.subheader("📝 Individual Review Sentiment")

    if selected_shop.get("reviews"):
        for review in selected_shop["reviews"]:
            sentiment = analyze_sentiment(review["text"])
            emoji = "😊" if sentiment["label"] == "Positive" else "😐" if sentiment["label"] == "Neutral" else "😟"

            with st.container():
                st.markdown(
                    f"**{review['user']}** ⭐{review['rating']} | "
                    f"Sentiment: {emoji} {sentiment['label']} "
                    f"(score: {sentiment['score']:.2f}, confidence: {sentiment['confidence']:.0%})"
                )
                st.markdown(f"> _{review['text']}_")
                if sentiment["positive_words"]:
                    st.markdown(f"  ✅ Positive: {', '.join(sentiment['positive_words'])}")
                if sentiment["negative_words"]:
                    st.markdown(f"  ❌ Negative: {', '.join(sentiment['negative_words'])}")
                st.markdown("---")

    # Custom text analysis
    st.markdown("---")
    st.subheader("🧪 Try Your Own Text Analysis")
    custom_text = st.text_area(
        "Enter a review to analyze:",
        placeholder="e.g., The market was amazing with great prices but very crowded",
    )
    if custom_text:
        result = analyze_sentiment(custom_text)
        col1, col2 = st.columns(2)
        with col1:
            emoji = "😊" if result["label"] == "Positive" else "😐" if result["label"] == "Neutral" else "😟"
            st.markdown(f"### {emoji} {result['label']}")
            st.markdown(f"**Score:** {result['score']:.3f}")
            st.markdown(f"**Confidence:** {result['confidence']:.0%}")
        with col2:
            if result["positive_words"]:
                st.markdown(f"✅ **Positive:** {', '.join(result['positive_words'])}")
            if result["negative_words"]:
                st.markdown(f"❌ **Negative:** {', '.join(result['negative_words'])}")


# ============================================================
# Footer
# ============================================================
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #888; padding: 20px;">
        <p><b>🛍️ Smart Tourism Shopping Assistant</b></p>
        <p>CTT009 – Computational Thinking Project | AI-Powered Smart Tourism System</p>
        <p>Built with Streamlit, Python, scikit-learn, Folium, Plotly</p>
        <p>Data sources: OpenStreetMap, Manual Collection</p>
    </div>
    """,
    unsafe_allow_html=True,
)
