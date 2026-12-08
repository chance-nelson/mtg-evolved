import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import re
from pathlib import Path


DATASET = []


logs_dir = Path("~/mtg-bot/match_logs/").expanduser()
logs = [file.name for file in logs_dir.glob("*.txt")]

for log in logs:
    with open(f"/home/chance/mtg-bot/match_logs/{log}", "r") as fp:
        lines = fp.readlines()[:-20]
        match_result = None
        for i in lines:
            if "Match Result" in i:
                match_result = i

        pattern = r"Match Result:\s*Ai\(1\)-(.*?):\s*(\d+)\s*Ai\(2\)-(.*?):\s*(\d+)"
        match = re.search(pattern, match_result)
        if match:
            d1, s1, d2, s2 = match.groups()
            DATASET.append({
                "deck": d1,
                "opponent": d2,
                "win_rate": int(s1)
            })
            DATASET.append({
                "deck": d2,
                "opponent": d1,
                "win_rate": int(s2)
            })

df = pd.DataFrame(DATASET)

# 3. Pivot the flat data into a square matrix
# Rows = Deck, Columns = Opponent, Values = Win Rate
matrix = df.pivot(index="deck", columns="opponent", values="win_rate")

# Safely update the diagonal directly in Pandas
#for i in range(min(matrix.shape)):
#    matrix.iat[i, i] = 50.0

# 5. Set up the matplotlib figure
plt.figure(figsize=(12, 10))

# 6. Create the seaborn heatmap
# 'RdYlGn' gives a classic Red-Yellow-Green gradient (bad matchup to good matchup)
# 'annot=True' prints the exact percentage inside the cells
sns.heatmap(
    matrix, 
    annot=True, 
    fmt=".1f", 
    cmap="RdYlGn", 
    vmin=20, vmax=80, # Caps the color extremes for better variance visibility
    linewidths=0.5, 
    cbar_kws={'label': 'Win Rate (%)'}
)

# 7. Clean up the formatting
plt.title("MTG Forge AI vs AI Meta Matrix", fontsize=16, pad=20)
plt.xlabel("Opponent Deck", fontsize=12)
plt.ylabel("Selected Deck", fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.yticks(rotation=0)
plt.tight_layout()

# 8. Save or display
plt.savefig("meta_heatmap.png", dpi=300)
plt.show()
