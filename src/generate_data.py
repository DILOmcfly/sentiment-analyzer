"""
Synthetic Hospitality Review Data Generator
============================================
Generates realistic hotel and restaurant reviews based on real hospitality
industry patterns. Reviews reflect authentic guest experiences across luxury
mountain resorts, fine dining, boutique hotels, and alpine restaurants.

Author: Diego Farango Lopez
Domain: Hospitality + Data Science
"""

import random
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# ============================================================
# REVIEW TEMPLATES — Based on real hospitality patterns
# ============================================================

HOTEL_POSITIVE = [
    "Absolutely stunning mountain views from our room. The staff went above and beyond to make our anniversary special. The concierge arranged a private dinner on the terrace with a view of the Matterhorn. Unforgettable experience!",
    "From the moment we arrived, we felt like royalty. The check-in was seamless, our room was immaculate, and the spa treatment was heavenly. The attention to detail here is remarkable.",
    "This resort exceeded all expectations. The ski-in/ski-out access was perfect, and the après-ski lounge had an incredible atmosphere. Staff remembered our names by day two!",
    "Five stars well deserved. The breakfast buffet was the best I've ever experienced — fresh pastries, local cheeses, and made-to-order eggs Benedict. The sommelier's wine recommendations were spot on.",
    "We've traveled extensively through the Swiss Alps, and this property stands out. Impeccable service, world-class dining, and a spa that rivals anything in Europe. Already planning our return visit.",
    "The suite was gorgeous with heated bathroom floors and a private balcony overlooking the valley. Turn-down service included local chocolates and a personalized note. Such thoughtful touches!",
    "Perfect family vacation. Kids' club was fantastic — our children didn't want to leave. The family suite was spacious and well-appointed. Pool area was clean and well-maintained.",
    "Exceptional wellness experience. The alpine herb sauna and outdoor hot pool under the stars were magical. The therapist customized my treatment perfectly. Left feeling completely renewed.",
    "The restaurant here deserves its own review — Michelin-worthy cuisine with locally sourced ingredients. The tasting menu was a journey through Swiss-Italian gastronomy. Chef's table experience was the highlight.",
    "Romantic getaway perfection. Rose petals in the room, couples massage, candlelit dinner — everything was arranged flawlessly. The staff's genuine warmth made it extra special.",
    "Outstanding winter sports resort. The equipment rental was top-notch, ski guides were knowledgeable and fun. After a day on the slopes, the heated pool and sauna were pure bliss.",
    "The boutique feel combined with five-star amenities is rare. Only 30 rooms means personalized attention. The manager personally checked in with us during dinner. Felt like staying with friends.",
    "Incredible value for the quality. Half-board included an outstanding four-course dinner every evening. The wine cellar tour was complimentary and the sommelier was passionate and knowledgeable.",
    "Arrived for a business retreat and was blown away. Conference facilities were modern, WiFi was excellent, and the team-building activities in the mountains were perfectly organized.",
    "Third visit and it keeps getting better. They upgraded us to a corner suite with panoramic views. The loyalty program here actually rewards returning guests. Can't recommend enough!",
    "The location is unbeatable — steps from the village center yet completely peaceful. Morning yoga on the terrace with mountain views was transcendent. Breakfast spread was phenomenal.",
    "Every single staff member was warm, professional, and genuinely happy. You can tell this is a great place to work, and it shows in the guest experience. Bravo!",
    "The chalet-style rooms blend traditional Alpine charm with modern luxury beautifully. Fireplace, sheepskin rugs, rain shower — everything you need for a cozy mountain retreat.",
    "Gluten-free and vegan options were abundant and delicious — not an afterthought like at many luxury hotels. The chef personally came to discuss my dietary needs. So impressive.",
    "Checked out this morning and I'm already missing it. Two weeks went by too fast. The long-stay package was excellent value, and the staff made us feel like part of the family.",
]

HOTEL_NEGATIVE = [
    "Extremely disappointed for the price we paid. Room was dated, carpet had stains, and the bathroom hadn't been properly cleaned. For a 'luxury' resort, this was unacceptable.",
    "The noise from the neighboring construction site was unbearable. Despite requesting a room change, we were told the hotel was fully booked. No compensation offered. Won't return.",
    "Checked in at 3pm as stated, but room wasn't ready until 5:30pm. Luggage was sent to wrong room. Front desk seemed overwhelmed and disorganized. Not the welcome we expected.",
    "Severely overpriced for what you get. The 'mountain view' room faced a parking lot. Breakfast buffet was mediocre — stale bread and lukewarm coffee. Save your money and go elsewhere.",
    "The spa was the main reason for our visit, but two of the three treatment rooms were closed for renovation — not mentioned anywhere on the website. Very misleading.",
    "WiFi was practically non-existent in the rooms. For business travelers, this is a dealbreaker. Asked three times for it to be fixed, got the same 'we're working on it' response.",
    "Found a hair in my soup at dinner and when I mentioned it, the waiter seemed annoyed rather than apologetic. Manager never appeared. The service attitude needs serious improvement.",
    "Air conditioning didn't work during an unusual heat wave. Maintenance came twice but couldn't fix it. We slept with windows open and were eaten alive by mosquitoes. Terrible.",
    "Booked a 'romantic package' that promised champagne and chocolates. Got a half-bottle of cheap prosecco and grocery store chocolates. False advertising at its finest.",
    "The elevator was out of service for three of our five days. Our room was on the 6th floor. Carrying luggage and ski equipment up six flights is not my idea of luxury.",
    "Rude reception staff who seemed bothered by questions. Asked about local restaurants and got a dismissive wave toward some outdated brochures. Zero hospitality spirit.",
    "Pool area was overcrowded and poorly maintained. Loungers were broken, towels were unavailable, and the water temperature was freezing. Not what the website photos suggest.",
    "Paid extra for half-board. The dinner menu had three choices and rarely changed during our week-long stay. By day four we were eating in the village. Waste of money.",
    "Housekeeping was inconsistent — some days the room was perfect, other days the beds weren't made until 4pm. Had to ask for fresh towels repeatedly.",
    "The hotel charges resort fees that aren't clearly disclosed at booking. An extra 45 CHF per person per day for 'wellness access' that should be included at these prices.",
    "Location advertised as 'walking distance to lifts' — it's a 20-minute uphill walk. Shuttle service was unreliable and often full. Very misleading marketing.",
    "Fire alarm went off at 3am due to a malfunction. Staff took 30 minutes to respond and offered no explanation or apology the next morning. Shocking lack of professionalism.",
    "The restaurant's wine list was impressive but the markup was absurd — 400% on bottles readily available in the village. Felt like being taken advantage of.",
    "Requested a quiet room and was placed next to the hotel's nightclub/bar. Music and noise until 2am. Complained and was told 'it's a resort, people like to have fun.'",
    "Checkout process took 45 minutes due to 'system issues.' Minibar charges were wrong — we were billed for items we never touched. Had to argue to get the charges removed.",
]

HOTEL_NEUTRAL = [
    "Decent hotel in a good location. Room was clean but small. Nothing particularly wrong, but nothing that wowed us either. Standard mountain resort experience.",
    "The hotel was adequate for our skiing trip. Beds were comfortable, but the room felt dated. Breakfast was okay — standard continental fare. Might try somewhere new next time.",
    "Mixed feelings about this stay. The views were genuinely spectacular and the spa was lovely, but the restaurant was overpriced for the quality and service was slow.",
    "Location is perfect and the building is beautiful. However, rooms need updating — furniture shows wear and the bathroom could use renovation. Good bones, needs investment.",
    "Staff were friendly but seemed understaffed. Waited 15 minutes for check-in, and dinner service was slow. The food itself was good when it arrived. Potential to be great.",
    "It's a comfortable hotel that does the basics well. Don't expect anything extraordinary — this is a solid three-star experience marketed as four-star.",
    "The room was fine, clean and warm. Views were nice on clear days. Restaurant was hit or miss — some dishes excellent, others forgettable. Average overall.",
    "Good for the location but overpriced for what it is. If rates were 20% lower, I'd rate it higher. It's not bad, just not worth the premium they charge.",
    "Stayed for a conference. Meeting rooms were well-equipped but the hotel corridors were confusing to navigate. Room service was efficient though limited in options.",
    "The hotel has character and history, which I appreciate. Some might call it charming, others might call it dated. Depends on your expectations and budget tolerance.",
]

RESTAURANT_POSITIVE = [
    "An extraordinary culinary experience in the heart of the Alps. The tasting menu was a masterclass in Swiss-Italian fusion. Each course was beautifully presented and perfectly seasoned. The service was attentive without being intrusive.",
    "Best fondue I've ever had — and I've tried fondue all over Switzerland. The cheese blend was rich and complex, the bread selection was creative, and the wine pairing was exceptional. Cozy ambiance with a roaring fireplace.",
    "The chef's passion shines through every dish. Locally sourced ingredients, creative preparations, and flavors that tell a story of the region. The venison with juniper berry sauce was unforgettable.",
    "Service was impeccable — our waiter was knowledgeable about every dish and wine, made excellent recommendations, and had a genuine warmth that made the evening special. This is what hospitality should be.",
    "Raclette night here is a must! The cheese is sourced from a single local farm, and you can taste the difference. The accompaniments — cornichons, pearl onions, local cured meats — were perfect.",
    "Celebrated our anniversary here and the team made it magical. Complimentary champagne, a special dessert with 'Happy Anniversary' written in chocolate, and a window table with valley views.",
    "The wine list is curated with love — smaller Swiss producers alongside international favorites. Our sommelier guided us through three perfect pairings. Fair prices for the quality too.",
    "Farm-to-table done right. The menu changes weekly based on what's available locally. Had the freshest trout I've ever tasted, caught that morning from the nearby stream. Simply prepared, absolutely divine.",
    "As a vegetarian, I'm often an afterthought at mountain restaurants. Not here — the vegetable tasting menu was creative, satisfying, and showed real culinary skill. The mushroom risotto with truffle was perfection.",
    "The breakfast here alone is worth the visit. Fresh-baked croissants, bircher muesli made from scratch, local honey, mountain cheese selection, and the best espresso in Zermatt.",
    "What a gem! Tucked away on a side street, this restaurant serves the best Rösti in the Valais. Crispy outside, tender inside, topped with a perfectly poached egg and local ham.",
    "Family dinner here was wonderful. Kids menu wasn't just pasta — they had smaller portions of real dishes. Staff were amazing with the children, and the view from the terrace was stunning.",
    "The alpine herb garden outside supplies the kitchen, and you can taste the freshness. The herb-crusted rack of lamb with rosemary jus was a highlight of our entire trip.",
    "Après-ski cocktails here are creative and strong. The bartender makes a 'Matterhorn Mule' that's become our tradition. Charcuterie board is generous and the atmosphere is lively.",
    "Fine dining without the stuffiness. Michelin-quality food with a relaxed, welcoming atmosphere. Staff in casual alpine wear, great music, and dishes that genuinely surprised us.",
    "The cheese board alone is worth the trip — eight local varieties, each with a story the server enthusiastically shared. Paired with a local Fendant wine. Pure Swiss bliss.",
    "Open kitchen concept lets you watch the brigade work — it's like dinner theater. The precision and teamwork were impressive. Made me appreciate the craft even more.",
    "Sunday brunch here is the best in the valley. Unlimited champagne, fresh seafood station, carving station, and an absurd dessert table. Book well in advance!",
    "The terrace dining with Matterhorn views at sunset is bucket-list worthy. They even provide blankets when it gets cool. Food is excellent and the setting is unmatched.",
    "Had dietary restrictions (celiac) and the kitchen handled it beautifully. Separate preparation area, clearly labeled items, and the chef came out to explain what was safe. Felt genuinely cared for.",
]

RESTAURANT_NEGATIVE = [
    "Waited 40 minutes for a table despite having a reservation. When we were finally seated, another 25 minutes passed before anyone took our drink order. For these prices, the service is appalling.",
    "The most overpriced meal I've had in Switzerland — and that's saying something. A simple pasta dish for 48 CHF that tasted like it came from a jar. Tourist trap of the highest order.",
    "Our waiter was dismissive and seemed annoyed by our questions about the menu. When my wife asked about allergens, he sighed and said 'everything has allergens.' Dangerous and rude.",
    "Fondue was disappointing — grainy texture, too much kirsch, and served with plain supermarket bread. For a restaurant that claims to specialize in Swiss cuisine, this was embarrassing.",
    "Food arrived cold. Sent it back and the replacement was barely warm. The manager offered a 10% discount which felt insulting given we waited over an hour for our main course.",
    "Found a piece of plastic in my salad. When I showed the waiter, he took the plate and brought back the same salad with the plastic removed. I watched him do it. Disgusting.",
    "The 'mountain view terrace' was next to the dumpsters. The smell was terrible and flies were constant. When we asked to move inside, we were told we'd have to wait another hour.",
    "Music was so loud we couldn't have a conversation. Asked twice for it to be turned down and was ignored. It's a restaurant, not a nightclub. Completely ruined the atmosphere.",
    "Steak ordered medium-rare came out well-done. Twice. Then the waiter argued with me about what medium-rare means. I've been dining out for 30 years — I know what I ordered.",
    "Billed for items we didn't order, including a bottle of water we specifically declined. When we disputed the charges, the staff became confrontational. Left a very bad taste — literally and figuratively.",
    "The 'locally sourced' menu claim is laughable when you can clearly taste frozen, pre-made components. The soup was definitely from a packet and the bread was day-old at best.",
    "Reservation for 7pm, seated at 7pm, but our table was still being cleared from the previous guests. Had to stand awkwardly at the entrance while they wiped down the table.",
    "The dessert menu looked amazing in photos but what arrived was a far cry from what was pictured. Small portions, poor presentation, and the chocolate fondant was raw in the center — not in a good way.",
    "Portions were laughably small for the prices charged. Left hungry and had to get a kebab on the way home after spending 200 CHF for two people. Not fine dining, just fine printing on the bill.",
    "The wine they brought was not what we ordered. When we pointed it out, they insisted it was correct. Had to pull up the wine list on my phone to prove our point. Embarrassing for them.",
    "Kitchen closed at 9pm on a Saturday night in a ski resort town. We arrived at 8:45 and were turned away despite the restaurant being half empty. Zero flexibility.",
    "Outdoor heaters didn't work, blankets were dirty, and the waitress suggested we 'just wear warmer clothes.' This is a restaurant charging premium prices, not a picnic.",
    "The kids were given crayons that stained the tablecloth, then we were charged a 'cleaning fee.' Absolutely outrageous. Family unfriendly despite claiming otherwise.",
    "Gluten-free options consisted of 'salad without croutons.' In 2024, this level of dietary accommodation is unacceptable, especially at a high-end establishment.",
    "Waited 20 minutes for the bill, then discovered an automatic 18% gratuity added without any mention. Combined with mediocre food and poor service, this felt like robbery.",
]

RESTAURANT_NEUTRAL = [
    "Standard tourist restaurant fare. Nothing offensive but nothing memorable either. Prices are typical for the area. If you're looking for fuel between ski runs, it does the job.",
    "Good location on the main street, decent atmosphere. Food was okay — the pizza was better than the pasta. Service was friendly but slow during peak hours.",
    "The view from the terrace is the real draw here. Food is average at best but you're paying for the scenery, and on a clear day, it's worth it.",
    "Hit or miss experience. Went twice — first visit was great (excellent steak, attentive service), second visit was disappointing (overcooked fish, long wait). Inconsistency is the issue.",
    "Adequate for a quick lunch. The daily special is usually the best bet — decent quality and reasonably priced by local standards. Skip the à la carte.",
    "It's fine. Not bad, not great. The kind of place you go when everywhere else is fully booked and you need to eat. Serves its purpose without any excitement.",
    "Nice décor and ambiance deserve better food. The presentation was beautiful but flavors were bland. With some seasoning courage, this could be a great spot.",
    "Breakfast was excellent but dinner was mediocre. Seems like they put more effort into the morning service. I'd recommend it for brunch only.",
    "The bar area is much better than the restaurant. Great cocktails and the bar snacks are tasty. Skip dinner and just come for drinks and appetizers.",
    "Reliable if unspectacular. We've been coming here for years because it's consistent — you know exactly what you're getting. Not exciting, but sometimes that's what you want.",
]

# ============================================================
# METADATA GENERATION
# ============================================================

HOTEL_NAMES = [
    "CERVO Mountain Resort", "The Omnia Zermatt", "Grand Hotel Zermatterhof",
    "Mont Cervin Palace", "Riffelalp Resort", "Hotel Schweizerhof Zermatt",
    "Backstage Boutique Hotel", "The Capra Zermatt", "Chalet Hotel Schönegg",
    "Hotel Alpenhof", "Berghotel Alpenrose", "Resort & Spa Nira Alpina",
    "Waldhotel Bellary", "Kulm Hotel St. Moritz", "Badrutt's Palace",
    "The Chedi Andermatt", "Bürgenstock Resort", "Victoria-Jungfrau",
    "Gstaad Palace", "Hotel & Spa Lenkerhof"
]

RESTAURANT_NAMES = [
    "After Seven - Alpine Dining", "Ristorante Capri", "Le Gourmet Restaurant",
    "Schäferstube", "Whymper Stube", "Zum See", "Chez Vrony",
    "Findlerhof", "Restaurant Alphitta", "Brasserie Uno",
    "The Grill at Cervo", "Myoko Japanese Kitchen", "La Ferme Valaisanne",
    "Prato Borni", "Alpine Kitchen & Bar", "Restaurant Heimberg",
    "Le Corbeau d'Or", "Stübli Traditional", "Alpenrose Gasthaus",
    "Bergrestaurant Blauherd"
]

REVIEWER_NAMES = [
    "TravellerMark_UK", "SophieExplores", "AlpineAdventurer", "FoodieInParis",
    "SwissGemsHunter", "MountainLover92", "CulinaryWanderer", "LuxurySeeker_NY",
    "BackpackerElena", "WinterSportsFan", "GourmetNomad", "FamilyTravels_DE",
    "SoloJourneyAsia", "WineAndDineClub", "NordicExplorer", "SunsetChaser",
    "TheHotelCritic", "AdventureCouple", "RelaxationPro", "DigitalNomadLife",
    "SkiPassionista", "CheeseLover_CH", "PeakExperience", "ValaisDiscovery",
    "TrailblazerTom", "EcoTraveller", "LakesAndPeaks", "CulturalCurious",
    "BoutiqueHunter", "GastronomyGeek", "AlpineFoodie", "WanderlustAnna",
    "TheSavvyGuest", "MatterHornFan", "SwissChocAddict", "HighAltDiner",
    "ResortReviewer", "PisteToPlate", "VallaisFoodie", "ZermattRegular"
]

NATIONALITIES = [
    "United Kingdom", "Germany", "Switzerland", "France", "United States",
    "Italy", "Netherlands", "Australia", "Japan", "South Korea",
    "Canada", "Brazil", "Spain", "Austria", "Belgium",
    "Sweden", "Norway", "China", "India", "Singapore"
]

CATEGORIES = ["hotel", "restaurant"]
SEASONS = ["winter", "spring", "summer", "autumn"]


def generate_rating(sentiment: str) -> int:
    """Generate a realistic rating based on sentiment."""
    if sentiment == "positive":
        return random.choices([4, 5], weights=[30, 70])[0]
    elif sentiment == "negative":
        return random.choices([1, 2], weights=[60, 40])[0]
    else:
        return random.choices([2, 3, 4], weights=[20, 60, 20])[0]


def generate_date() -> str:
    """Generate a random date within the last 2 years."""
    start = datetime(2023, 1, 1)
    end = datetime(2025, 1, 15)
    delta = end - start
    random_days = random.randint(0, delta.days)
    date = start + timedelta(days=random_days)
    return date.strftime("%Y-%m-%d")


def get_season(date_str: str) -> str:
    """Determine season from date."""
    month = int(date_str.split("-")[1])
    if month in [12, 1, 2, 3]:
        return "winter"
    elif month in [4, 5]:
        return "spring"
    elif month in [6, 7, 8]:
        return "summer"
    else:
        return "autumn"


def add_noise_to_review(review: str) -> str:
    """Add slight variations to make reviews more realistic."""
    # Sometimes add typos, extra punctuation, or casual language
    variations = [
        lambda r: r,  # No change (most common)
        lambda r: r,
        lambda r: r,
        lambda r: r + " Highly recommended!",
        lambda r: r + " Would definitely come back.",
        lambda r: "UPDATE: " + r,
        lambda r: r.replace(".", "!!", 1),
        lambda r: r + " ⭐⭐⭐⭐⭐" if "excellent" in r.lower() or "amazing" in r.lower() else r,
        lambda r: r + " 😊" if random.random() > 0.7 else r,
    ]
    return random.choice(variations)(review)


def generate_dataset(n_samples: int = 2000) -> pd.DataFrame:
    """
    Generate a complete hospitality review dataset.
    
    Distribution: ~45% positive, ~35% negative, ~20% neutral
    (reflects real-world review distributions where people are
    more likely to review when very happy or unhappy)
    """
    records = []
    
    # Define sentiment distribution
    sentiment_weights = {
        "positive": 0.45,
        "negative": 0.35,
        "neutral": 0.20
    }
    
    review_pools = {
        ("hotel", "positive"): HOTEL_POSITIVE,
        ("hotel", "negative"): HOTEL_NEGATIVE,
        ("hotel", "neutral"): HOTEL_NEUTRAL,
        ("restaurant", "positive"): RESTAURANT_POSITIVE,
        ("restaurant", "negative"): RESTAURANT_NEGATIVE,
        ("restaurant", "neutral"): RESTAURANT_NEUTRAL,
    }
    
    for i in range(n_samples):
        # Determine category
        category = random.choice(CATEGORIES)
        
        # Determine sentiment
        sentiment = random.choices(
            list(sentiment_weights.keys()),
            weights=list(sentiment_weights.values())
        )[0]
        
        # Select and modify review
        pool = review_pools[(category, sentiment)]
        review_text = add_noise_to_review(random.choice(pool))
        
        # Generate metadata
        date = generate_date()
        rating = generate_rating(sentiment)
        
        if category == "hotel":
            business_name = random.choice(HOTEL_NAMES)
        else:
            business_name = random.choice(RESTAURANT_NAMES)
        
        record = {
            "review_id": f"REV-{i+1:05d}",
            "business_name": business_name,
            "category": category,
            "reviewer": random.choice(REVIEWER_NAMES),
            "nationality": random.choice(NATIONALITIES),
            "date": date,
            "season": get_season(date),
            "rating": rating,
            "review_text": review_text,
            "sentiment": sentiment,  # Ground truth label
            "review_length": len(review_text),
            "helpful_votes": max(0, int(np.random.exponential(5))),
        }
        records.append(record)
    
    df = pd.DataFrame(records)
    
    # Sort by date
    df = df.sort_values("date").reset_index(drop=True)
    
    return df


if __name__ == "__main__":
    print("🏨 Generating Hospitality Review Dataset...")
    print("=" * 50)
    
    df = generate_dataset(2000)
    
    # Save to CSV
    output_path = "data/hospitality_reviews.csv"
    df.to_csv(output_path, index=False)
    
    print(f"✅ Generated {len(df)} reviews")
    print(f"📁 Saved to: {output_path}")
    print(f"\n📊 Dataset Summary:")
    print(f"   Categories: {df['category'].value_counts().to_dict()}")
    print(f"   Sentiments: {df['sentiment'].value_counts().to_dict()}")
    print(f"   Rating distribution: {df['rating'].value_counts().sort_index().to_dict()}")
    print(f"   Date range: {df['date'].min()} to {df['date'].max()}")
    print(f"   Avg review length: {df['review_length'].mean():.0f} chars")
    print(f"   Unique businesses: {df['business_name'].nunique()}")
    print(f"   Unique reviewers: {df['reviewer'].nunique()}")
