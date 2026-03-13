"""
AI Shopping Assistant Chatbot
Rule-based + NLP chatbot for shopping guidance during travel.
"""

import re
import random
from models.recommender import load_shops, filter_by_city, filter_by_distance


# Intent patterns and responses
INTENT_PATTERNS = {
    "greeting": {
        "patterns": [
            r"\b(hi|hello|hey|xin chào|chào)\b",
            r"\b(good morning|good afternoon|good evening)\b",
        ],
        "responses": [
            "Hello! 👋 I'm your Smart Shopping Assistant. How can I help you find the perfect shopping spots in Vietnam?",
            "Hi there! 🛍️ Ready to discover amazing shopping places? Tell me what you're looking for!",
            "Welcome! I'm here to help you find ideal shopping destinations. What are you interested in buying?",
        ],
    },
    "find_souvenirs": {
        "patterns": [
            r"\b(souvenir|gift|quà|lưu niệm)\b",
            r"\b(bring back|take home|gifts? for)\b",
        ],
        "responses": [
            "Great choice! 🎁 For souvenirs, I recommend:\n\n"
            "**Ho Chi Minh City:** Ben Thanh Market - iconic with wide variety\n"
            "**Hanoi:** Old Quarter (36 streets) - each street specializes in one craft\n"
            "**Hoi An:** Silk Village - beautiful handmade silk products\n\n"
            "What city are you visiting? I can give more specific recommendations!",
        ],
    },
    "find_silk": {
        "patterns": [
            r"\b(silk|lụa|ao dai|áo dài)\b",
            r"\b(fabric|vải|tailor)\b",
        ],
        "responses": [
            "Vietnam is famous for silk! 🧵\n\n"
            "**Best places for silk:**\n"
            "• **Hoi An Silk Village** - Watch artisans weave silk by hand. Custom tailoring in 24 hours!\n"
            "• **Hanoi Old Quarter** (Hang Gai street) - Traditional silk shops\n"
            "• **An Dong Market, HCMC** - Wholesale prices on fabrics\n\n"
            "Tip: Always check quality by rubbing the silk between fingers - real silk feels warm!",
        ],
    },
    "find_coffee": {
        "patterns": [
            r"\b(coffee|cà phê|cafe|beans|weasel)\b",
        ],
        "responses": [
            "Vietnamese coffee is world-famous! ☕\n\n"
            "**Best places to buy coffee:**\n"
            "• **District 1, HCMC** - Premium beans and phin filters\n"
            "• **Da Lat Night Market** - Highland coffee specialties\n"
            "• **Central Highlands** - Direct from coffee farms\n\n"
            "💡 Tip: Try weasel coffee (cà phê chồn) but buy from reputable shops. "
            "A phin filter makes a great souvenir (50,000-150,000 VND)!",
        ],
    },
    "find_handicrafts": {
        "patterns": [
            r"\b(handicraft|handmade|craft|thủ công|lacquer|ceramic|pottery)\b",
        ],
        "responses": [
            "Vietnam has incredible traditional crafts! 🎨\n\n"
            "**Top handicraft destinations:**\n"
            "• **Bat Trang Village** (near Hanoi) - 700-year-old ceramic tradition\n"
            "• **Saigon Lacquerware Workshop** - Watch 20-layer lacquer process\n"
            "• **Sapa Love Market** - Ethnic minority textiles & silver\n"
            "• **Dong Khoi Street, HCMC** - High-quality art galleries\n\n"
            "These make unique, authentic gifts! 🎁",
        ],
    },
    "budget_advice": {
        "patterns": [
            r"\b(cheap|budget|affordable|save|money|giá rẻ|tiết kiệm)\b",
            r"\b(how much|cost|price|bao nhiêu)\b",
        ],
        "responses": [
            "Here are my budget shopping tips! 💰\n\n"
            "**Budget-friendly markets:**\n"
            "• An Dong Market (HCMC) - Wholesale prices\n"
            "• Night Market Da Lat - Great deals\n"
            "• Floating Market Can Tho - Cheapest fruits\n\n"
            "**Money-saving tips:**\n"
            "1. Always negotiate - start at 40-50% of asking price\n"
            "2. Buy in bulk for better discounts\n"
            "3. Visit local markets instead of tourist areas\n"
            "4. Shop in the morning when vendors are eager\n"
            "5. Pay in VND, not USD - better rates!",
        ],
    },
    "bargaining_tips": {
        "patterns": [
            r"\b(bargain|negotiate|haggle|trả giá|mặc cả)\b",
        ],
        "responses": [
            "Bargaining is an art in Vietnam! Here are pro tips: 🤝\n\n"
            "1. **Start at 40-50%** of the quoted price\n"
            "2. **Be friendly** and smile - it goes a long way\n"
            "3. **Walk away** if they won't budge - they'll often call you back\n"
            "4. **Buy multiple items** from one vendor for bulk discounts\n"
            "5. **Morning shopping** - vendors may give lucky prices for first sale\n"
            "6. **Use cash** - some vendors add surcharge for cards\n"
            "7. **Learn basic Vietnamese**: 'Giảm giá được không?' (Can you discount?)\n\n"
            "⚠️ Don't bargain at fixed-price shops or malls!",
        ],
    },
    "city_recommendation": {
        "patterns": [
            r"\b(which city|best city|where should|thành phố nào)\b",
            r"\b(visit|go|travel to)\b.*\b(shop|buy|market)\b",
        ],
        "responses": [
            "Each city has unique shopping strengths! 🗺️\n\n"
            "🏙️ **HCMC** - Best overall: markets, malls, everything\n"
            "🏛️ **Hanoi** - Traditional crafts, Old Quarter, ceramic villages\n"
            "🏮 **Hoi An** - Silk, custom tailoring, lanterns\n"
            "🌊 **Da Nang** - Marble sculptures, seafood products\n"
            "🌸 **Da Lat** - Strawberry products, wine, dried flowers\n"
            "🏝️ **Phu Quoc** - Pearls, fish sauce, pepper\n"
            "👑 **Hue** - Royal court candies, conical hats\n"
            "🏔️ **Sa Pa** - Ethnic minority textiles & silver\n\n"
            "Which city are you visiting?",
        ],
    },
    "safety_tips": {
        "patterns": [
            r"\b(safe|safety|scam|careful|avoid|danger|warning|tips)\b",
            r"\b(pickpocket|theft|fraud)\b",
        ],
        "responses": [
            "Safety tips for shopping in Vietnam! ⚠️\n\n"
            "1. **Beware of counterfeit goods** - If the price seems too good, it probably is\n"
            "2. **Keep valuables secure** in crowded markets\n"
            "3. **Count your change** carefully\n"
            "4. **Use reputable shops** for expensive items (pearls, silk, art)\n"
            "5. **Get receipts** for expensive purchases\n"
            "6. **Check customs rules** for your home country before buying\n"
            "7. **Don't flash large amounts of cash**\n\n"
            "Most vendors are honest, but staying alert never hurts! 😊",
        ],
    },
    "thank_you": {
        "patterns": [
            r"\b(thank|thanks|cảm ơn|appreciate)\b",
        ],
        "responses": [
            "You're welcome! 😊 Happy shopping in Vietnam! Feel free to ask anything else.",
            "Glad I could help! 🛍️ Enjoy your shopping adventure!",
            "My pleasure! Have an amazing trip! Don't forget to bargain! 😉",
        ],
    },
    "goodbye": {
        "patterns": [
            r"\b(bye|goodbye|see you|tạm biệt)\b",
        ],
        "responses": [
            "Goodbye! 👋 Wishing you amazing shopping experiences in Vietnam! Tạm biệt!",
            "See you! Happy shopping and safe travels! 🛍️✈️",
        ],
    },
}

DEFAULT_RESPONSES = [
    "I'm not sure I understand. Could you rephrase that? 🤔\n\n"
    "I can help you with:\n"
    "• Finding shopping places (souvenirs, silk, coffee, etc.)\n"
    "• Budget and price advice\n"
    "• Bargaining tips\n"
    "• City recommendations\n"
    "• Safety tips",

    "Hmm, I didn't catch that. Try asking about:\n"
    "• 'Where can I buy souvenirs?'\n"
    "• 'Best market for budget shopping'\n"
    "• 'How to bargain in Vietnam'\n"
    "• 'Shopping tips for [city name]'",
]


def detect_city_in_text(text):
    """Detect if a Vietnamese city is mentioned in the text."""
    text_lower = text.lower()
    city_aliases = {
        "ho chi minh": "Ho Chi Minh City",
        "hcmc": "Ho Chi Minh City",
        "saigon": "Ho Chi Minh City",
        "sài gòn": "Ho Chi Minh City",
        "hanoi": "Hanoi",
        "hà nội": "Hanoi",
        "da nang": "Da Nang",
        "đà nẵng": "Da Nang",
        "hoi an": "Hoi An",
        "hội an": "Hoi An",
        "nha trang": "Nha Trang",
        "da lat": "Da Lat",
        "đà lạt": "Da Lat",
        "dalat": "Da Lat",
        "hue": "Hue",
        "huế": "Hue",
        "phu quoc": "Phu Quoc",
        "phú quốc": "Phu Quoc",
        "sapa": "Sa Pa",
        "sa pa": "Sa Pa",
        "can tho": "Can Tho",
        "cần thơ": "Can Tho",
    }
    for alias, city in city_aliases.items():
        if alias in text_lower:
            return city
    return None


def get_city_shops_response(city):
    """Generate response with shops in a specific city."""
    shops = load_shops()
    city_shops = filter_by_city(shops, city)
    if not city_shops:
        return f"I don't have shopping data for {city} yet. Try another city!"

    response = f"🏙️ **Shopping in {city}:**\n\n"
    for shop in city_shops:
        stars = "⭐" * int(shop["rating"])
        price_low = f"{shop['price_range'][0]:,}"
        price_high = f"{shop['price_range'][1]:,}"
        response += (
            f"**{shop['name']}** ({shop['name_vi']})\n"
            f"  {stars} {shop['rating']}/5 | {shop['category']}\n"
            f"  💰 {price_low} - {price_high} VND\n"
            f"  📝 {shop['description'][:80]}...\n\n"
        )
    return response


def chatbot_response(user_message):
    """
    Process user message and generate response.
    Uses pattern matching + context to determine intent.
    """
    if not user_message.strip():
        return "Please type a message! I'm here to help with shopping in Vietnam. 🛍️"

    # Check for city mention first
    city = detect_city_in_text(user_message)

    # Check for specific shopping query with city
    if city and re.search(r"\b(shop|buy|market|store|mall|where)\b", user_message, re.IGNORECASE):
        return get_city_shops_response(city)

    # Match against intent patterns
    for intent, data in INTENT_PATTERNS.items():
        for pattern in data["patterns"]:
            if re.search(pattern, user_message, re.IGNORECASE):
                response = random.choice(data["responses"])
                # If city detected, append city-specific info
                if city and intent not in ("greeting", "thank_you", "goodbye"):
                    response += f"\n\n📍 Since you mentioned **{city}**, here are shops there:\n"
                    response += get_city_shops_response(city)
                return response

    # If city mentioned but no specific intent
    if city:
        return get_city_shops_response(city)

    # Default response
    return random.choice(DEFAULT_RESPONSES)
