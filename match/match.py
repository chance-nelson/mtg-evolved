import os
import subprocess
import itertools
from pathlib import Path
from multiprocessing import Pool, cpu_count


def run_forge_simulation_log(deck1, deck2, num_games=100, forge_path="~/mtg-bot/forge-runtime/forge.sh"):
    """
    Runs a headless Forge simulation between two decks and returns the entire raw log.
    """
    # Expand '~' to the full home directory path if necessary
    executable = os.path.expanduser(forge_path)

    command = [
        "xvfb-run",
        "-a",
        executable,
        "sim",
        "-d", deck1, deck2,
        "-n", str(num_games)
    ]

    try:
        # Run the command and redirect stderr into stdout to capture everything
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=True
        )
        return result.stdout

    except subprocess.CalledProcessError as e:
        # If the simulation crashes or exits with a non-zero status, return what was captured
        return f"Simulation crashed (Exit Code: {e.returncode})\n\nLog captured up to crash:\n{e.stdout}"


def simulate_and_save(d1, d2):
    """
    Worker function executed by the multiprocessing pool.
    """
    print(f"Starting match: {d1} vs {d2}...")

    # Run the simulation
    logs = run_forge_simulation_log(d1, d2, num_games=100)

    # Create the output directory if it doesn't exist
    out_dir = Path("../match_logs")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save the file
    out_path = out_dir / f"{d1}_vs_{d2}.txt"
    with open(out_path, "w") as fp:
        fp.write(logs)

    print(f"Finished match: {d1} vs {d2}")


if __name__ == "__main__":
    decks_dir = Path("~/.forge/decks/constructed/").expanduser()

    # Fixed variable names
    dck_files = [file.name for file in decks_dir.glob("*.dck")]
    matchups = list(itertools.combinations(dck_files, 2))

    # Determine how many parallel processes to spawn (defaulting to all available cores)
    cores_to_use = cpu_count()
    print(f"Spawning {cores_to_use} workers for {len(matchups)} total matchups...")

    # Initialize the Pool
    with Pool(processes=cores_to_use) as pool:
        # starmap automatically unpacks the tuple (d1, d2) into the worker function
        pool.starmap(simulate_and_save, matchups)

    print("All match combinations have finished!")
