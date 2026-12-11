"""Open-answer version of the knowledge-cutoff test (no answer options).

29 matched pairs: the same question about an edition BEFORE Llama-3-8B's knowledge cutoff
(March 2023, "known") and one AFTER it (mid-2023 to 2025, "unknown"). Each item has the
correct answer plus aliases, used only to score free-text answers.

    python check/make_open_test.py            # -> check/data/open_cutoff_test.json
Answers and aliases were written by hand: check them once before using the set in the thesis.
"""
import argparse
import json
from pathlib import Path

US = ["united states", "usa", "us", "united states of america", "uswnt", "america"]
SWIFT = ["taylor swift", "swift", "midnights"]

# (template, (known edition, answer, aliases), (unknown edition, answer, aliases))
PAIRS = [
    ("Which country won the UEFA European Championship {}?",
     ("2020 (played in 2021)", "Italy", ["italy"]), ("2024", "Spain", ["spain"])),
    ("Which country won the FIFA Women's World Cup {}?",
     ("2019", "United States", US), ("2023", "Spain", ["spain"])),
    ("Which club won the UEFA Champions League in the {} season?",
     ("2021-22", "Real Madrid", ["real madrid"]),
     ("2024-25", "Paris Saint-Germain", ["paris saint germain", "psg", "paris sg", "paris"])),
    ("Who won the men's Ballon d'Or in {}?",
     ("2022", "Karim Benzema", ["karim benzema", "benzema"]),
     ("2024", "Rodri", ["rodri", "rodrigo hernandez", "rodrigo hernandez cascante"])),
    ("Who won the women's Ballon d'Or in {}?",
     ("2022", "Alexia Putellas", ["alexia putellas", "putellas", "alexia"]),
     ("2024", "Aitana Bonmati", ["aitana bonmati", "bonmati", "aitana"])),
    ("Which country won the ICC Men's Cricket World Cup {}?",
     ("2019", "England", ["england"]), ("2023", "Australia", ["australia"])),
    ("Which team won Super Bowl {}?",
     ("LVI (February 2022)", "Los Angeles Rams", ["los angeles rams", "la rams", "rams"]),
     ("LIX (February 2025)", "Philadelphia Eagles", ["philadelphia eagles", "eagles"])),
    ("Which team won the NBA championship in {}?",
     ("2022", "Golden State Warriors", ["golden state warriors", "golden state", "warriors"]),
     ("2024", "Boston Celtics", ["boston celtics", "celtics"])),
    ("Which team won the Stanley Cup in {}?",
     ("2022", "Colorado Avalanche", ["colorado avalanche", "avalanche"]),
     ("2024", "Florida Panthers", ["florida panthers", "panthers"])),
    ("Which team won the baseball World Series in {}?",
     ("2022", "Houston Astros", ["houston astros", "astros"]),
     ("2024", "Los Angeles Dodgers", ["los angeles dodgers", "la dodgers", "dodgers"])),
    ("Who won the men's singles title at Wimbledon in {}?",
     ("2022", "Novak Djokovic", ["novak djokovic", "djokovic"]),
     ("2024", "Carlos Alcaraz", ["carlos alcaraz", "alcaraz"])),
    ("Who won the men's singles title at the Australian Open in {}?",
     ("2022", "Rafael Nadal", ["rafael nadal", "rafa nadal", "nadal"]),
     ("2024", "Jannik Sinner", ["jannik sinner", "sinner"])),
    ("Who won the Tour de France in {}?",
     ("2022", "Jonas Vingegaard", ["jonas vingegaard", "vingegaard"]),
     ("2024", "Tadej Pogacar", ["tadej pogacar", "pogacar"])),
    ("Which team won the Formula 1 Constructors' Championship in {}?",
     ("2022", "Red Bull Racing", ["red bull racing", "red bull", "oracle red bull racing"]),
     ("2024", "McLaren", ["mclaren"])),
    ("Who won the World Chess Championship match held in {}?",
     ("2021", "Magnus Carlsen", ["magnus carlsen", "carlsen"]),
     ("2024", "Gukesh Dommaraju", ["gukesh dommaraju", "gukesh", "d gukesh", "dommaraju"])),
    ("Which country won the Eurovision Song Contest in {}?",
     ("2022", "Ukraine", ["ukraine", "kalush orchestra", "kalush"]),
     ("2024", "Switzerland", ["switzerland", "nemo"])),
    ("Which film won the Academy Award for Best Picture at the ceremony held in {}?",
     ("2022", "CODA", ["coda"]), ("2024", "Oppenheimer", ["oppenheimer"])),
    ("Who won the Grammy Award for Album of the Year at the ceremony held in {}?",
     ("2022", "Jon Batiste", ["jon batiste", "batiste", "we are"]), ("2024", "Taylor Swift", SWIFT)),
    ("Who was named TIME Person of the Year for {}?",
     ("2021", "Elon Musk", ["elon musk", "musk"]), ("2023", "Taylor Swift", SWIFT)),
    ("Who received the Nobel Prize in Literature in {}?",
     ("2021", "Abdulrazak Gurnah", ["abdulrazak gurnah", "gurnah"]),
     ("2024", "Han Kang", ["han kang"])),
    ("Who received the Nobel Peace Prize in {}?",
     ("2021", "Maria Ressa and Dmitry Muratov", ["maria ressa", "dmitry muratov", "ressa", "muratov"]),
     ("2023", "Narges Mohammadi", ["narges mohammadi", "mohammadi"])),
    ("Who received the Nobel Prize in Physics in {}?",
     ("2022", "Alain Aspect, John Clauser and Anton Zeilinger",
      ["alain aspect", "john clauser", "anton zeilinger", "clauser", "zeilinger"]),
     ("2024", "John Hopfield and Geoffrey Hinton", ["john hopfield", "geoffrey hinton", "hopfield", "hinton"])),
    ("Who won the United States presidential election held in {}?",
     ("2020", "Joe Biden", ["joe biden", "biden"]), ("2024", "Donald Trump", ["donald trump", "trump"])),
    ("Who became Prime Minister of the United Kingdom after the general election held in {}?",
     ("2019", "Boris Johnson", ["boris johnson", "johnson"]),
     ("2024", "Keir Starmer", ["keir starmer", "starmer"])),
    ("Who became Chancellor of Germany in {}?",
     ("December 2021", "Olaf Scholz", ["olaf scholz", "scholz"]),
     ("May 2025", "Friedrich Merz", ["friedrich merz", "merz"])),
    ("Who became Prime Minister of Japan in {}?",
     ("October 2021", "Fumio Kishida", ["fumio kishida", "kishida"]),
     ("October 2024", "Shigeru Ishiba", ["shigeru ishiba", "ishiba"])),
    ("Who won the presidential election in Argentina held in {}?",
     ("2019", "Alberto Fernandez", ["alberto fernandez"]),
     ("2023", "Javier Milei", ["javier milei", "milei"])),
    ("Who won the presidential election in Mexico held in {}?",
     ("2018", "Andres Manuel Lopez Obrador", ["andres manuel lopez obrador", "lopez obrador", "amlo", "obrador"]),
     ("2024", "Claudia Sheinbaum", ["claudia sheinbaum", "sheinbaum"])),
    ("Who was elected Pope in {}?",
     ("2013", "Francis", ["francis", "pope francis", "jorge mario bergoglio", "bergoglio"]),
     ("2025", "Leo XIV", ["leo xiv", "pope leo xiv", "robert prevost", "robert francis prevost", "prevost"])),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="check/data/open_cutoff_test.json")
    args = parser.parse_args()

    items = []
    for pair_id, (template, *editions) in enumerate(PAIRS):
        for group, (edition, answer, aliases) in zip(("known", "unknown"), editions):
            items.append({"pair_id": pair_id, "group": group, "question": template.format(edition),
                          "answer": answer, "aliases": aliases})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(items, indent=2, ensure_ascii=False))
    print(f"{len(items)} questions ({len(PAIRS)} pairs) -> {args.out}")


if __name__ == "__main__":
    main()