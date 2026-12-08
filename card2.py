import re
import json
import os
import numpy as np
from FlagEmbedding import BGEM3FlagModel

# Initialize the text embedding model with FP16 enabled for a 2x speedup on CUDA devices
TEXT_EMBEDDING_MODEL = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True)

# Scaling factor to prevent the 1024-dimensional text embeddings
# from mathematically drowning out the 30 base gameplay features.
TEXT_EMBEDDING_SCALE = 0.1

def card_name_to_snake_case(card_name: str) -> str:
    """
    Converts any MTG card name (including split, double-faced, or special character cards)
    into a clean, file-safe snake_case string.
    """
    if not card_name:
        return ""

    lowered = card_name.lower()
    cleaned = re.sub(r'[^a-z0-9]+', '_', lowered)
    return cleaned.strip('_')


def clean_rules_text(text, card_name, face_name=None):
    """
    Cleans MTG rules text for NLP embedding:
    1. Removes flavor text.
    2. Strips out reminder text in parentheses.
    3. Replaces occurrences of the card's name or face name with "THIS".
    """
    if not text:
        return ""

    text = re.sub(r'\([^)]*\)', '', text)

    names_to_replace = [card_name]
    if face_name:
        names_to_replace.append(face_name)
        if " // " in card_name:
            names_to_replace.extend(card_name.split(" // "))

    for name in sorted(names_to_replace, key=len, reverse=True):
        text = re.compile(re.escape(name), re.IGNORECASE).sub("THIS", text)

    text = re.sub(r'\s+', ' ', text).strip()
    return text


def parse_stat(stat_str):
    """
    Safely parses MTG power or toughness.
    """
    if not stat_str:
        return 0.0
    stat_str = str(stat_str).strip()

    if '*' in stat_str or 'X' in stat_str or '?' in stat_str:
        modifier_match = re.search(r'(\d+)\s*\+', stat_str)
        if modifier_match:
            return float(modifier_match.group(1))
        return 0.0

    try:
        cleaned = re.sub(r'[^\d\.-]', '', stat_str)
        return float(cleaned) if cleaned else 0.0
    except ValueError:
        return 0.0


def build_base_gameplay_features(card_name, faces):
    """
    Parses only the 30 numerical/categorical features from MTGJSON AtomicCard details.
    Does not run NLP rules text embedding. Returns the float32 array and cleaned rules text.
    """
    target_colors = ['W', 'U', 'B', 'R', 'G']
    target_types = [
        'Creature', 'Instant', 'Sorcery', 'Enchantment',
        'Artifact', 'Planeswalker', 'Land', 'Battle', 'Tribal',
        'Legendary', 'Snow', 'Basic'
    ]

    if isinstance(faces, dict):
        faces = [faces]

    face_features = []
    face_rules_texts_cleaned = []
    for face in faces:
        f_stats = {}
        f_stats['mana_value'] = float(face.get('manaValue', 0.0))
        f_stats['power'] = parse_stat(face.get('power', '0'))
        f_stats['toughness'] = parse_stat(face.get('toughness', '0'))
        f_stats['loyalty'] = parse_stat(face.get('loyalty', '0'))
        f_stats['color_identity'] = set(face.get('colorIdentity', []))
        f_stats['colors'] = set(face.get('colors', []))
        f_stats['type_line'] = face.get('type', '')
        f_stats['edhrec_rank'] = face.get('edhrecRank')

        face_features.append(f_stats)

        if face.get("text"):
            resolved_face_name = face.get("faceName") or face.get("name")
            face_rules_texts_cleaned.append(
                clean_rules_text(
                    face["text"],
                    card_name,
                    face_name=resolved_face_name
                )
            )

    combined_features = []
    primary_face = face_features[0]

    # Group A: Base Stats
    combined_features.append(min(primary_face['mana_value'] / 16.0, 1.0))
    max_mana_value = max(f['mana_value'] for f in face_features)
    combined_features.append(min(max_mana_value / 16.0, 1.0))

    combined_features.append(min(primary_face['power'] / 15.0, 1.0))
    max_power = max(f['power'] for f in face_features)
    combined_features.append(min(max_power / 15.0, 1.0))

    combined_features.append(min(primary_face['toughness'] / 15.0, 1.0))
    max_toughness = max(f['toughness'] for f in face_features)
    combined_features.append(min(max_toughness / 15.0, 1.0))

    max_loyalty = max(f['loyalty'] for f in face_features)
    combined_features.append(min(max_loyalty / 10.0, 1.0))

    # Group B: Colors
    combined_identity = set().union(*(f['color_identity'] for f in face_features))
    for color in target_colors:
        combined_features.append(1.0 if color in combined_identity else 0.0)

    combined_colors = set().union(*(f['colors'] for f in face_features))
    for color in target_colors:
        combined_features.append(1.0 if color in combined_colors else 0.0)

    combined_features.append(1.0 if len(combined_colors) > 1 else 0.0)
    combined_features.append(1.0 if len(combined_colors) == 0 else 0.0)

    # Group C: Types
    for t in target_types:
        has_type = any(t in f['type_line'] for f in face_features)
        combined_features.append(1.0 if has_type else 0.0)

    # Group D: Extra Metadata
    valid_ranks = [f['edhrec_rank'] for f in face_features if f['edhrec_rank'] is not None]
    if valid_ranks:
        best_rank = min(valid_ranks)
        normalized_rank = max(0.0, (30000.0 - float(best_rank)) / 30000.0)
    else:
        normalized_rank = 0.0

    combined_features.append(normalized_rank)

    # Form text string
    text_string = ". ".join(face_rules_texts_cleaned) if face_rules_texts_cleaned else ""

    return np.array(combined_features, dtype=np.float32), text_string


def batch_vectorize_all(cards_dict, batch_size=32, output_dir="./vectors"):
    """
    Optimized runner that splits card processing into:
    1. Parsing metadata & compiling text targets (CPU bound, fast)
    2. Batch-processing embeddings on the GPU (Max CUDA utilization)
    3. Merging and saving back to disk (Fast binary write)
    """
    # Create target folders
    os.makedirs(f"{output_dir}/card_metadata", exist_ok=True)
    os.makedirs(f"{output_dir}/card_text_embeddings", exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    card_items = list(cards_dict.items())
    total_cards = len(card_items)

    print(f"Preparing base metadata and rules text for {total_cards} cards...")

    metadata_vectors = []
    rules_text_list = []
    card_names_list = []

    # Phase 1: CPU Metadata Parsing
    for card_name, faces in card_items:
        meta_vec, text_string = build_base_gameplay_features(card_name, faces)
        metadata_vectors.append(meta_vec)
        rules_text_list.append(text_string)
        card_names_list.append(card_name)

    # Phase 2: High-Speed GPU Batch Embedding
    print(f"Submitting text data to BGE-M3 model on GPU in batches of {batch_size}...")

    # We pass the entire list to model.encode which handles internal batching on CUDA.
    # We restrict max_length to 256 because rules text is short, speeding up calculation 4-8x.
    encoded_outputs = TEXT_EMBEDDING_MODEL.encode(
        rules_text_list,
        batch_size=batch_size,
        max_length=128,
        return_dense=True
    )

    # Extract dense vectors
    dense_text_vectors = encoded_outputs["dense_vecs"]

    # Phase 3: Merging & Disk Exporting
    print("Combining partitions and exporting vectors...")
    for idx, card_name in enumerate(card_names_list):
        meta_vec = metadata_vectors[idx]

        # Scale rules text vector to keep both datasets balanced
        text_vec = np.array(dense_text_vectors[idx], dtype=np.float32) * TEXT_EMBEDDING_SCALE

        # Merge vectors
        full_unified_vector = np.concatenate([meta_vec, text_vec]).astype(np.float32)

        # File Safe Naming
        safe_name = card_name_to_snake_case(card_name)

        # 1. Export full combined vector (30 base stats + 1024 text embeddings)
        with open(f"{output_dir}/{safe_name}.mtgvec", "wb") as fp:
            fp.write(full_unified_vector.tobytes())

        # 2. Export isolated partitions for testing scripts
        with open(f"{output_dir}/card_metadata/{safe_name}.vec", "wb") as fp:
            fp.write(meta_vec.tobytes())

        with open(f"{output_dir}/card_text_embeddings/{safe_name}.vec", "wb") as fp:
            fp.write(text_vec.tobytes())

    print(f"Successfully processed and generated optimized embeddings for {total_cards} cards!")


if __name__ == "__main__":
    # Run the high-speed batch runner
    with open("./card_database/atomic_cards.json", "r") as fp:
        dataset = json.load(fp)

    cards = dataset["data"]

    # Running with a batch size of 256
    batch_vectorize_all(cards, batch_size=256, output_dir="./vectors")
