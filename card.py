import re
import numpy as np
from FlagEmbedding import BGEM3FlagModel


TEXT_EMBEDDING_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)


def clean_rules_text(text, card_name, face_name=None):
    """
    Cleans MTG rules text for NLP embedding:
    1. Removes flavor text (if present).
    2. Strips out reminder text in parentheses, e.g., "(Flying)".
    3. Replaces occurrences of the card's name or face name with "THIS"
       to prevent the model from overfitting on specific proper nouns.
    """
    if not text:
        return ""

    # 1. Strip reminder text: (anything inside parentheses)
    text = re.sub(r'\([^)]*\)', '', text)

    # 2. Replace specific card names with a generic placeholder "THIS"
    names_to_replace = [card_name]
    if face_name:
        names_to_replace.append(face_name)
        # Handle cases where the face name might be part of a split card name
        if " // " in card_name:
            names_to_replace.extend(card_name.split(" // "))

    for name in sorted(names_to_replace, key=len, reverse=True):
        # Case-insensitive replacement of the name with "THIS"
        text = re.compile(re.escape(name), re.IGNORECASE).sub("THIS", text)

    # Clean up redundant whitespaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def generate_rules_text_embedding(text: str):
    output = TEXT_EMBEDDING_MODEL.encode([text], return_dense=True)
    return output["dense_vecs"][0]


def parse_stat(stat_str):
    """
    Safely parses MTG power or toughness.
    Handles numeric strings, variables like '*', '1+*', or '+1' values.
    Returns a float representing its base value.
    """
    if not stat_str:
        return 0.0
    stat_str = str(stat_str).strip()

    # Handle variable/dynamic stats like '*' or 'X'
    if '*' in stat_str or 'X' in stat_str or '?' in stat_str:
        # Check if it has a modifier, e.g., '1+*' or '2+*'
        modifier_match = re.search(r'(\d+)\s*\+', stat_str)
        if modifier_match:
            return float(modifier_match.group(1))
        return 0.0

    # Standard numbers
    try:
        # Strip out any random spaces or '+' characters from other formats
        cleaned = re.sub(r'[^\d\.-]', '', stat_str)
        return float(cleaned) if cleaned else 0.0
    except ValueError:
        return 0.0


def build_card_features(card_name, faces, do_text_embeddings=False):
    """
    Converts MTGJSON's `data` dictionary (Record<string, CardAtomic[]>)
    into structured aggregated feature vectors that elegantly handle multi-faced cards.
    """
    # Setup categorical schemas
    target_colors = ['W', 'U', 'B', 'R', 'G']
    target_types = [
        'Creature', 'Instant', 'Sorcery', 'Enchantment',
        'Artifact', 'Planeswalker', 'Land', 'Battle', 'Tribal',
        'Legendary', 'Snow', 'Basic'
    ]

    vectors_dict = {}

    print(card_name)

    # Handle cases where faces is passed as a single dictionary instead of an array
    if isinstance(faces, dict):
        faces = [faces]

    # We parse each face individually first
    face_features = []
    face_rules_texts_cleaned = []
    for face in faces:
        f_stats = {}

        # 1. Base Stats
        f_stats['mana_value'] = float(face.get('manaValue', 0.0))
        f_stats['power'] = parse_stat(face.get('power', '0'))
        f_stats['toughness'] = parse_stat(face.get('toughness', '0'))
        f_stats['loyalty'] = parse_stat(face.get('loyalty', '0'))

        # 2. Colors and Identity
        f_stats['color_identity'] = set(face.get('colorIdentity', []))
        f_stats['colors'] = set(face.get('colors', []))

        # 3. Type parsing
        f_stats['type_line'] = face.get('type', '')

        # 4. Metadata
        f_stats['edhrec_rank'] = face.get('edhrecRank')

        face_features.append(f_stats)

        if face.get("text"):
            face_rules_texts_cleaned.append(
                clean_rules_text(
                    face["text"],
                    card_name,
                    face_name=f_stats.get("faceName")
                )
            )

    # --- Aggregation logic across all faces ---
    combined_features = []
    primary_face = face_features[0]

    # Group A: Base Stats (Dual-resolution to capture front-side & max potential)
    # 1. Mana Value
    combined_features.append(min(primary_face['mana_value'] / 16.0, 1.0))
    max_mana_value = max(f['mana_value'] for f in face_features)
    combined_features.append(min(max_mana_value / 16.0, 1.0))

    # 2. Power
    combined_features.append(min(primary_face['power'] / 15.0, 1.0))
    max_power = max(f['power'] for f in face_features)
    combined_features.append(min(max_power / 15.0, 1.0))

    # 3. Toughness
    combined_features.append(min(primary_face['toughness'] / 15.0, 1.0))
    max_toughness = max(f['toughness'] for f in face_features)
    combined_features.append(min(max_toughness / 15.0, 1.0))

    # 4. Loyalty
    max_loyalty = max(f['loyalty'] for f in face_features)
    combined_features.append(min(max_loyalty / 10.0, 1.0))

    # Group B: Color Vectors (Logical OR across all faces)
    combined_identity = set().union(*(f['color_identity'] for f in face_features))
    for color in target_colors:
        combined_features.append(1.0 if color in combined_identity else 0.0)

    combined_colors = set().union(*(f['colors'] for f in face_features))
    for color in target_colors:
        combined_features.append(1.0 if color in combined_colors else 0.0)

    # Multicolored / Colorless tracking
    combined_features.append(1.0 if len(combined_colors) > 1 else 0.0)
    combined_features.append(1.0 if len(combined_colors) == 0 else 0.0)

    # Group C: Card Types (Logical OR across all faces)
    # This flags a split card with both card types! (e.g. Instant + Creature for adventure cards)
    for t in target_types:
        has_type = any(t in f['type_line'] for f in face_features)
        combined_features.append(1.0 if has_type else 0.0)

    # Group D: Extra Metadata (Rank is typically shared, but we take the best/min rank)
    valid_ranks = [f['edhrec_rank'] for f in face_features if f['edhrec_rank'] is not None]
    if valid_ranks:
        best_rank = min(valid_ranks)
        normalized_rank = max(0.0, (30000.0 - float(best_rank)) / 30000.0)
    else:
        # Fallback for cards without rank data
        normalized_rank = 0.0

    combined_features.append(normalized_rank)

    # rules text embedding
    if do_text_embeddings:
        text_embedding = [0 for i in range(1024)]
        if len(face_rules_texts_cleaned):
            text_embedding = generate_rules_text_embedding(
                ". ".join(face_rules_texts_cleaned)
            )

        return (
            np.array(combined_features, dtypes=np.float32),
            np.array(text_embedding, dtypes=np.float32)
        )

    # Convert to final float32 numpy array
    return np.array(combined_features, dtype=np.float32)


def vector_dist(vec_a, vec_b):
    return np.linalg.norm(vec_a - vec_b)


def card_name_to_snake_case(card_name: str) -> str:
    """
    Converts any MTG card name (including split, double-faced, or special character cards)
    into a clean, file-safe snake_case string.

    Examples:
        "Blight Mamba" -> "blight_mamba"
        "Fire // Ice" -> "fire_ice"
        "Delver of Secrets // Insectile Aberration" -> "delver_of_secrets_insectile_aberration"
        "A-Alrund's Epiphany" -> "a_alrund_s_epiphany"
    """
    if not card_name:
        return ""

    # Convert to lowercase
    lowered = card_name.lower()

    # Replace any sequence of non-alphanumeric characters with a single underscore
    # This automatically handles spaces, slashes, dashes, and punctuation
    cleaned = re.sub(r'[^a-z0-9]+', '_', lowered)

    # Strip any leading or trailing underscores that resulted from boundary characters
    return cleaned.strip('_')

if __name__ == "__main__":
    import json
    dataset = []
    do_text_embeddings = False
    with open("./card_database/atomic_cards.json", "r") as fp:
        dataset = json.loads(fp.read())

    cards = dataset["data"]

    for card_name, faces in cards.items():
        card_vec = build_card_features(card_name, faces, do_text_embeddings)
        if do_text_embeddings:
            with open(f"./vectors/card_metadata/{card_name_to_snake_case(card_name)}.vec", "wb") as fp:
                fp.write(card_vec[0].tobytes())

            with open(f"./vectors/card_text_embeddings/{card_name_to_snake_case(card_name)}.vec", "wb") as fp:
                fp.write(card_vec[1].tobytes())

        else:
            with open(f"./vectors/{card_name_to_snake_case(card_name)}.vec", "wb") as fp:
                fp.write(card_vec.tobytes())
