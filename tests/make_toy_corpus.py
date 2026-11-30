"""Write a small synthetic corpus (templated mini-stories) for smoke tests."""

import random
from pathlib import Path

NAMES = ["Mia", "Tom", "Lily", "Ben", "Sara", "Max", "Anna", "Leo"]
ANIMALS = ["dog", "cat", "bird", "frog", "rabbit", "duck"]
THINGS = ["ball", "kite", "book", "boat", "hat", "cake"]
COLORS = ["red", "blue", "green", "yellow", "big", "little"]
PLACES = ["park", "garden", "forest", "beach", "house"]
FEELINGS = ["happy", "sad", "tired", "proud", "scared"]


def story(rng: random.Random) -> str:
    name, friend = rng.sample(NAMES, 2)
    animal, thing = rng.choice(ANIMALS), rng.choice(THINGS)
    color, place, feeling = rng.choice(COLORS), rng.choice(PLACES), rng.choice(FEELINGS)
    parts = [
        f"One day {name} went to the {place}.",
        f"{name} saw a {color} {thing} and a {animal}.",
        rng.choice(
            [
                f"The {animal} wanted to play with the {thing}.",
                f"{friend} came to the {place} too.",
                f"{name} gave the {thing} to {friend}.",
            ]
        ),
        f"{name} was very {feeling}.",
        rng.choice([f"Then {name} and {friend} went home.", f"The {animal} said thank you.", "The end."]),
    ]
    return " ".join(parts)


if __name__ == "__main__":
    rng = random.Random(0)
    out = Path("toy_data")
    out.mkdir(exist_ok=True)
    (out / "train.txt").write_text("\n".join(story(rng) for _ in range(20000)) + "\n")
    (out / "val.txt").write_text("\n".join(story(rng) for _ in range(1000)) + "\n")
    print(f"wrote {out}/train.txt and {out}/val.txt")
