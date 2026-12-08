import os
import csv
import json
import argparse
from pathlib import Path
import numpy as np

def load_vectors(metadata_dir):
    """
    Loads all binary metadata vectors from the target directory.
    Returns a list of card names and a 2D numpy array of their vectors.
    """
    card_names = []
    vectors = []

    metadata_path = Path(metadata_dir)
    if not metadata_path.exists():
        raise FileNotFoundError(f"Directory not found: {metadata_dir}")

    print(f"Scanning {metadata_dir} for .vec files...")
    file_list = list(metadata_path.glob("*.vec"))

    if not file_list or len(file_list) == 1:
        print(f"Scanning {metadata_dir} for .mtgvec files...")
        file_list = list(metadata_path.glob("*.mtgvec"))

    if not file_list or len(file_list) == 1:
        print("No .vec or .mtgvec files found in the directory!")
        return card_names, np.array([])

    for file in file_list:
        # The file name (without extension) corresponds to the card
        card_name = file.stem
        try:
            with open(file, "rb") as fp:
                # CRITICAL: Always read using float32 to prevent scrambling
                vec = np.frombuffer(fp.read(), dtype=np.float32)
                if vec.size > 0:
                    card_names.append(card_name)
                    vectors.append(vec)
        except Exception as e:
            print(f"Error loading {file.name}: {e}")

    return card_names, np.array(vectors, dtype=np.float32)

def compute_distances_and_edges(card_names, vectors, metric="cosine", threshold=0.5):
    """
    Computes pairwise distances. Uses vectorized matrix operations where possible
    to handle larger subsets efficiently without nested loops.
    """
    num_cards = len(card_names)
    if num_cards == 0:
        return []

    print(f"Computing pairwise {metric} distances for {num_cards} cards (Threshold <= {threshold})...")
    edges = []

    if metric == "cosine":
        # Normalize vectors for cosine distance: 1 - (A . B) / (||A|| * ||B||)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        # Avoid division by zero for zero-vectors
        norms[norms == 0] = 1e-9
        normalized_vectors = vectors / norms

        # Calculate cosine similarity matrix
        similarity_matrix = np.dot(normalized_vectors, normalized_vectors.T)
        distance_matrix = 1.0 - similarity_matrix
    else:
        # Euclidean distance
        # Using expanded identity: ||u - v||^2 = ||u||^2 + ||v||^2 - 2(u . v)
        sq_norms = np.sum(vectors**2, axis=1, keepdims=True)
        dot_product = np.dot(vectors, vectors.T)
        # Prevent small negative values due to precision errors before square root
        dist_sq = np.maximum(sq_norms + sq_norms.T - 2 * dot_product, 0)
        distance_matrix = np.sqrt(dist_sq)

    # Extract upper triangle to avoid duplicate edges (A-B and B-A) and self-loops
    tri_rows, tri_cols = np.triu_indices(num_cards, k=1)

    # Filter by threshold
    valid_indices = distance_matrix[tri_rows, tri_cols] <= threshold
    filtered_rows = tri_rows[valid_indices]
    filtered_cols = tri_cols[valid_indices]
    filtered_dists = distance_matrix[tri_rows, tri_cols][valid_indices]

    for r, c, dist in zip(filtered_rows, filtered_cols, filtered_dists):
        edges.append({
            "source": card_names[r],
            "target": card_names[c],
            "distance": float(dist)
        })

    print(f"Found {len(edges)} valid edges meeting the threshold constraint.")
    return edges

def main():
    parser = argparse.ArgumentParser(description="Generate an MTG Card Metadata Edgelist.")
    parser.add_argument(
        "--dir",
        type=str,
        default="./vectors/card_metadata",
        help="Directory containing the binary .vec files."
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["cosine", "euclidean"],
        default="cosine",
        help="Distance metric to use."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.4,
        help="Maximum distance threshold allowed to form an edge connection."
    )
    parser.add_argument(
        "--output",
        type=str,
        default="mtg_metadata_edgelist.csv",
        help="Output filename (supports .csv or .json)."
    )

    args = parser.parse_args()

    try:
        card_names, vectors = load_vectors(args.dir)
        if len(card_names) == 0:
            return

        edges = compute_distances_and_edges(
            card_names,
            vectors,
            metric=args.metric,
            threshold=args.threshold
        )

        # Determine output format
        output_path = Path(args.output)
        if output_path.suffix == ".json":
            with open(output_path, "w") as fp:
                json.dump(edges, fp, indent=2)
        else:
            # Default to CSV
            with open(output_path, "w", newline="", encoding="utf-8") as fp:
                writer = csv.DictWriter(fp, fieldnames=["source", "target", "distance"])
                writer.writeheader()
                writer.writerows(edges)

        print(f"Successfully saved edgelist to {output_path.resolve()}")

    except Exception as e:
        print(f"Error executing generator: {e}")

if __name__ == "__main__":
    main()
