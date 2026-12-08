import random
from pathlib import Path
import numpy as np


def vector_dist(vec_a, vec_b):
    return np.linalg.norm(vec_a - vec_b)

vectors = []
for file in Path("vectors/card_metadata/").glob("*.vec"):
    with open(file, "rb") as fp:
        vectors.append([file, np.frombuffer(fp.read(), dtype=np.float32)])

distances = []
for i in range(10000):
    pairs = random.sample(vectors, 2)

    card_dist = vector_dist(pairs[0][1], pairs[1][1])
    dist = card_dist #+ (.3 * text_dist)
    if dist == 0:
        continue

    distances.append(dist)
    print(f"{pairs[0][0]} | {pairs[1][0]}: {dist}")


import statistics
print(f"AVERAGE DISTANCE: {sum(distances) / len(distances)}")
