"""
Location & Map Services
Provides map visualization and location-based utilities.
"""

import folium
from folium.plugins import MarkerCluster


def create_shop_map(shops, user_lat=None, user_lng=None, zoom_start=13):
    """
    Create an interactive map with shop markers.

    Args:
        shops: List of shop dicts with lat/lng
        user_lat, user_lng: User's current location
        zoom_start: Initial zoom level

    Returns:
        folium.Map object
    """
    # Determine map center
    if user_lat and user_lng:
        center_lat, center_lng = user_lat, user_lng
    elif shops:
        center_lat = sum(s["lat"] for s in shops) / len(shops)
        center_lng = sum(s["lng"] for s in shops) / len(shops)
    else:
        center_lat, center_lng = 10.7769, 106.7009  # Default HCMC

    # Create map
    m = folium.Map(
        location=[center_lat, center_lng],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
    )

    # Add user location marker
    if user_lat and user_lng:
        folium.Marker(
            location=[user_lat, user_lng],
            popup="📍 Your Location",
            icon=folium.Icon(color="red", icon="user", prefix="fa"),
        ).add_to(m)

    # Category color mapping
    category_colors = {
        "Souvenirs": "blue",
        "Fashion & Clothing": "purple",
        "Local Handicrafts": "green",
        "Electronics": "gray",
        "Food & Snacks": "orange",
        "Jewelry & Accessories": "pink",
        "Art & Paintings": "darkred",
        "Traditional Medicine": "darkgreen",
        "Coffee & Tea": "cadetblue",
        "Leather Goods": "darkpurple",
    }

    # Add shop markers with clustering
    marker_cluster = MarkerCluster().add_to(m)

    for shop in shops:
        color = category_colors.get(shop["category"], "blue")
        score = shop.get("final_score", shop.get("ai_score", 0))
        distance = shop.get("distance_km", "N/A")

        # Build popup HTML
        popup_html = f"""
        <div style="width: 250px; font-family: Arial, sans-serif;">
            <h4 style="margin: 0 0 5px 0; color: #333;">{shop['name']}</h4>
            <p style="margin: 0; color: #666; font-size: 12px;">{shop['name_vi']}</p>
            <hr style="margin: 5px 0;">
            <p><b>Category:</b> {shop['category']}</p>
            <p><b>Rating:</b> {'⭐' * int(shop['rating'])} {shop['rating']}/5</p>
            <p><b>Price:</b> {shop['price_range'][0]:,} - {shop['price_range'][1]:,} VND</p>
            <p><b>Distance:</b> {distance} km</p>
            <p><b>AI Score:</b> {score}/100</p>
            <p><b>Hours:</b> {shop.get('opening_hours', 'N/A')}</p>
            <p style="font-size: 11px; color: #555;">{shop['description'][:100]}...</p>
        </div>
        """

        folium.Marker(
            location=[shop["lat"], shop["lng"]],
            popup=folium.Popup(popup_html, max_width=300),
            tooltip=f"{shop['name']} - ⭐{shop['rating']} - Score: {score}",
            icon=folium.Icon(color=color, icon="shopping-cart", prefix="fa"),
        ).add_to(marker_cluster)

    return m


def create_city_overview_map(shops):
    """
    Create an overview map showing all shops across Vietnam.
    """
    m = folium.Map(
        location=[16.0, 106.0],  # Center of Vietnam
        zoom_start=6,
        tiles="OpenStreetMap",
    )

    # Group shops by city
    cities = {}
    for shop in shops:
        city = shop["city"]
        if city not in cities:
            cities[city] = {"shops": [], "lat": shop["lat"], "lng": shop["lng"]}
        cities[city]["shops"].append(shop)

    # Add city markers
    for city, data in cities.items():
        shop_count = len(data["shops"])
        avg_rating = sum(s["rating"] for s in data["shops"]) / shop_count

        popup_html = f"""
        <div style="width: 200px;">
            <h4>{city}</h4>
            <p><b>{shop_count}</b> shopping places</p>
            <p>Avg Rating: {'⭐' * int(avg_rating)} {avg_rating:.1f}/5</p>
            <ul>
            {''.join(f"<li>{s['name']}</li>" for s in data['shops'][:5])}
            </ul>
        </div>
        """

        folium.CircleMarker(
            location=[data["lat"], data["lng"]],
            radius=10 + shop_count * 3,
            popup=folium.Popup(popup_html, max_width=250),
            tooltip=f"{city} - {shop_count} shops",
            color="crimson",
            fill=True,
            fill_opacity=0.6,
        ).add_to(m)

    return m
