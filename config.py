"""
Configuration for Smart Tourism Shopping System
CTT009 - Computational Thinking Project
"""

import os

# ============================================================
# API Keys - Set these as environment variables for security
# ============================================================
GOOGLE_MAPS_API_KEY = os.environ.get("GOOGLE_MAPS_API_KEY", "")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")

# ============================================================
# Application Settings
# ============================================================
APP_TITLE = "🛍️ Smart Tourism Shopping Assistant"
APP_SUBTITLE = "AI-Powered Shopping Recommendation for Travelers in Vietnam"
APP_ICON = "🛍️"

# ============================================================
# Default Location (Ho Chi Minh City center)
# ============================================================
DEFAULT_LAT = 10.7769
DEFAULT_LNG = 106.7009

# ============================================================
# Recommendation Settings
# ============================================================
MAX_DISTANCE_KM = 10
DEFAULT_DISTANCE_KM = 3
MAX_RESULTS = 10
DEFAULT_BUDGET_MIN = 50000  # VND
DEFAULT_BUDGET_MAX = 5000000  # VND

# ============================================================
# Categories
# ============================================================
SHOP_CATEGORIES = [
    "Souvenirs",
    "Fashion & Clothing",
    "Local Handicrafts",
    "Electronics",
    "Food & Snacks",
    "Jewelry & Accessories",
    "Art & Paintings",
    "Traditional Medicine",
    "Coffee & Tea",
    "Leather Goods",
]

PRODUCT_TAGS = [
    "affordable", "premium", "handmade", "authentic",
    "traditional", "modern", "eco-friendly", "unique",
    "gift", "local-specialty", "bargain", "luxury",
]

# ============================================================
# Vietnamese Cities
# ============================================================
CITIES = {
    "Ho Chi Minh City": {"lat": 10.7769, "lng": 106.7009},
    "Hanoi": {"lat": 21.0285, "lng": 105.8542},
    "Da Nang": {"lat": 16.0544, "lng": 108.2022},
    "Hoi An": {"lat": 15.8801, "lng": 108.3380},
    "Nha Trang": {"lat": 12.2388, "lng": 109.1967},
    "Da Lat": {"lat": 11.9404, "lng": 108.4583},
    "Hue": {"lat": 16.4637, "lng": 107.5909},
    "Phu Quoc": {"lat": 10.2899, "lng": 103.9840},
    "Sa Pa": {"lat": 22.3363, "lng": 103.8438},
    "Can Tho": {"lat": 10.0452, "lng": 105.7469},
}
