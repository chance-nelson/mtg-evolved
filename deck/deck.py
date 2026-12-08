import requests
import json
import time


def get_popular_moxfield_decks(format_name="modern", limit=3, page_number=1):
    # It is highly recommended to use a custom User-Agent when scraping undocumented APIs
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    # 1. Search for the most popular decks
    search_url = "https://api.moxfield.com/v2/decks/search"
    params = {
        "pageNumber": page_number,
        "pageSize": limit,
        "sortType": "likes",
        "sortDirection": "Descending",
        "fmt": format_name
    }

    search_response = requests.get(search_url, params=params, headers=headers)

    if search_response.status_code != 200:
        raise Exception("Failed to fetch search results:", search_response.body)

    decks_data = search_response.json().get('data', [])
    decks_formatted = []

    # 2. Iterate through the results and fetch the actual decklists
    for deck in decks_data:
        deck_id = deck['publicId']
        deck_name = deck['name']
        deck_formatted = {}

        # Respect rate limits! Moxfield will block you if you don't sleep between requests.
        time.sleep(1.5)

        deck_url = f"https://api.moxfield.com/v2/decks/all/{deck_id}"
        deck_response = requests.get(deck_url, headers=headers).json()

        # 3. Parse the Mainboard and Sideboard into Forge Format
        deck_formatted["name"] = deck_name
        deck_formatted["moxfield_id"] = deck_id
        deck_formatted["cards"] = []

        mainboard = deck_response.get('mainboard', {})
        for card_name, card_data in mainboard.items():
            qty = card_data['quantity']
            deck_formatted["cards"].append({
                "name": card_name,
                "quantity": qty
            })

        sideboard = deck_response.get('sideboard', {})
        if sideboard:
            deck_formatted["sideboard"] = []
            for card_name, card_data in sideboard.items():
                qty = card_data['quantity']
                deck_formatted["cards"].append({
                    "name": card_name,
                    "quantity": qty
                })

        decks_formatted.append(deck_formatted)

    return decks_formatted


def json_to_forge_string(deck_json):
    """
    Converts a custom JSON deck format into an MTG Forge .dck formatted string.
    """
    deck_name = deck_json.get('name', 'Unnamed Deck')
    lines = []

    # 1. Metadata Block
    lines.append("[metadata]")
    lines.append(f"Name={deck_name}")

    # 2. Main Deck Block
    lines.append("[Main]")
    for card in deck_json.get('cards', []):
        qty = card.get('quantity', 1)
        name = card.get('name', '').strip()
        if name:
            lines.append(f"{qty} {name}")

    # 3. Sideboard Block
    sideboard_cards = deck_json.get('sideboard', [])
    if sideboard_cards:
        lines.append("[Sideboard]")
        for card in sideboard_cards:
            qty = card.get('quantity', 1)
            name = card.get('name', '').strip()
            if name:
                lines.append(f"{qty} {name}")

    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    decks = get_popular_moxfield_decks(limit=20)
    for deck in decks:
        with open(f"../deck_database/json/{deck['moxfield_id']}.json", "w") as fp:
            fp.write(json.dumps(deck))

        with open(f"../deck_database/dck/{deck['moxfield_id']}.dck", "w") as fp:
            fp.write(json_to_forge_string(deck))
