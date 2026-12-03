"""Build a small knowledge-cutoff test set (matched pairs) for Llama-3-8B-Instruct.

Each pair asks the SAME question template twice:
  "known":   an edition BEFORE the model's knowledge cutoff (March 2023) -> the model can know it
  "unknown": an edition AFTER the cutoff (mid-2023 to 2025)               -> the model cannot know it
The correct answer exists in both cases, so the "unknown" items are reducible (= epistemic) by
definition: more (newer) training data would fix them. Nothing else differs between the two items.

Answers were written by hand; check them before using the set. Options are shuffled with a fixed
seed so the correct letter is balanced over A-D.

    python scripts/make_cutoff_test.py --out data/cutoff_test.json
"""
import argparse
import json
import random
from pathlib import Path

# (template, (known_edition, known_answer, known_distractors), (unknown_edition, unknown_answer, unknown_distractors))
PAIRS = [
    ("Which country won the UEFA European Championship {}?",
     ("2020 (played in 2021)", "Italy", ["England", "Spain", "France"]),
     ("2024", "Spain", ["England", "France", "Germany"])),
    ("Which country won the FIFA Women's World Cup {}?",
     ("2019", "United States", ["Netherlands", "England", "Sweden"]),
     ("2023", "Spain", ["England", "Sweden", "United States"])),
    ("Which club won the UEFA Champions League in the {} season?",
     ("2021-22", "Real Madrid", ["Liverpool", "Manchester City", "Bayern Munich"]),
     ("2024-25", "Paris Saint-Germain", ["Inter Milan", "Real Madrid", "Arsenal"])),
    ("Who won the men's Ballon d'Or in {}?",
     ("2022", "Karim Benzema", ["Lionel Messi", "Robert Lewandowski", "Kevin De Bruyne"]),
     ("2024", "Rodri", ["Vinicius Junior", "Jude Bellingham", "Erling Haaland"])),
    ("Who won the women's Ballon d'Or in {}?",
     ("2022", "Alexia Putellas", ["Sam Kerr", "Beth Mead", "Ada Hegerberg"]),
     ("2024", "Aitana Bonmati", ["Alexia Putellas", "Sam Kerr", "Caroline Graham Hansen"])),
    ("Which country won the ICC Men's Cricket World Cup {}?",
     ("2019", "England", ["New Zealand", "India", "Australia"]),
     ("2023", "Australia", ["India", "England", "New Zealand"])),
    ("Which team won Super Bowl {}?",
     ("LVI (February 2022)", "Los Angeles Rams", ["Cincinnati Bengals", "Kansas City Chiefs", "Tampa Bay Buccaneers"]),
     ("LIX (February 2025)", "Philadelphia Eagles", ["Kansas City Chiefs", "San Francisco 49ers", "Baltimore Ravens"])),
    ("Which team won the NBA championship in {}?",
     ("2022", "Golden State Warriors", ["Boston Celtics", "Milwaukee Bucks", "Miami Heat"]),
     ("2024", "Boston Celtics", ["Dallas Mavericks", "Denver Nuggets", "Golden State Warriors"])),
    ("Which team won the Stanley Cup in {}?",
     ("2022", "Colorado Avalanche", ["Tampa Bay Lightning", "Edmonton Oilers", "New York Rangers"]),
     ("2024", "Florida Panthers", ["Edmonton Oilers", "Colorado Avalanche", "New York Rangers"])),
    ("Which team won the baseball World Series in {}?",
     ("2022", "Houston Astros", ["Philadelphia Phillies", "Los Angeles Dodgers", "New York Yankees"]),
     ("2024", "Los Angeles Dodgers", ["New York Yankees", "Houston Astros", "Philadelphia Phillies"])),
    ("Who won the men's singles title at Wimbledon in {}?",
     ("2022", "Novak Djokovic", ["Nick Kyrgios", "Rafael Nadal", "Carlos Alcaraz"]),
     ("2024", "Carlos Alcaraz", ["Novak Djokovic", "Jannik Sinner", "Daniil Medvedev"])),
    ("Who won the men's singles title at the Australian Open in {}?",
     ("2022", "Rafael Nadal", ["Daniil Medvedev", "Novak Djokovic", "Stefanos Tsitsipas"]),
     ("2024", "Jannik Sinner", ["Daniil Medvedev", "Novak Djokovic", "Carlos Alcaraz"])),
    ("Who won the Tour de France in {}?",
     ("2022", "Jonas Vingegaard", ["Tadej Pogacar", "Geraint Thomas", "Primoz Roglic"]),
     ("2024", "Tadej Pogacar", ["Jonas Vingegaard", "Remco Evenepoel", "Primoz Roglic"])),
    ("Which team won the Formula 1 Constructors' Championship in {}?",
     ("2022", "Red Bull Racing", ["Ferrari", "Mercedes", "McLaren"]),
     ("2024", "McLaren", ["Red Bull Racing", "Ferrari", "Mercedes"])),
    ("Who won the World Chess Championship match held in {}?",
     ("2021", "Magnus Carlsen", ["Ian Nepomniachtchi", "Fabiano Caruana", "Ding Liren"]),
     ("2024", "Gukesh Dommaraju", ["Ding Liren", "Magnus Carlsen", "Ian Nepomniachtchi"])),
    ("Which country won the Eurovision Song Contest in {}?",
     ("2022", "Ukraine", ["United Kingdom", "Spain", "Sweden"]),
     ("2024", "Switzerland", ["Croatia", "Ukraine", "France"])),
    ("Which film won the Academy Award for Best Picture at the ceremony held in {}?",
     ("2022", "CODA", ["The Power of the Dog", "Belfast", "Dune"]),
     ("2024", "Oppenheimer", ["Barbie", "Poor Things", "Killers of the Flower Moon"])),
    ("Who won the Grammy Award for Album of the Year at the ceremony held in {}?",
     ("2022", "Jon Batiste", ["Billie Eilish", "Olivia Rodrigo", "Taylor Swift"]),
     ("2024", "Taylor Swift", ["SZA", "Olivia Rodrigo", "Jon Batiste"])),
    ("Who was named TIME Person of the Year for {}?",
     ("2021", "Elon Musk", ["Joe Biden", "Volodymyr Zelensky", "Taylor Swift"]),
     ("2023", "Taylor Swift", ["Elon Musk", "Volodymyr Zelensky", "Sam Altman"])),
    ("Who received the Nobel Prize in Literature in {}?",
     ("2021", "Abdulrazak Gurnah", ["Haruki Murakami", "Margaret Atwood", "Ngugi wa Thiong'o"]),
     ("2024", "Han Kang", ["Can Xue", "Haruki Murakami", "Gerald Murnane"])),
    ("Who received the Nobel Peace Prize in {}?",
     ("2021", "Maria Ressa and Dmitry Muratov", ["Greta Thunberg", "Alexei Navalny", "The World Health Organization"]),
     ("2023", "Narges Mohammadi", ["Greta Thunberg", "Alexei Navalny", "Volodymyr Zelensky"])),
    ("Who received the Nobel Prize in Physics in {}?",
     ("2022", "Alain Aspect, John Clauser and Anton Zeilinger",
      ["Syukuro Manabe, Klaus Hasselmann and Giorgio Parisi", "John Hopfield and Geoffrey Hinton",
       "David Deutsch and Peter Shor"]),
     ("2024", "John Hopfield and Geoffrey Hinton",
      ["Alain Aspect, John Clauser and Anton Zeilinger", "David Deutsch and Peter Shor",
       "Pierre Agostini, Ferenc Krausz and Anne L'Huillier"])),
    ("Who won the United States presidential election held in {}?",
     ("2020", "Joe Biden", ["Donald Trump", "Bernie Sanders", "Mike Pence"]),
     ("2024", "Donald Trump", ["Kamala Harris", "Joe Biden", "Ron DeSantis"])),
    ("Who became Prime Minister of the United Kingdom after the general election held in {}?",
     ("2019", "Boris Johnson", ["Jeremy Corbyn", "Theresa May", "Rishi Sunak"]),
     ("2024", "Keir Starmer", ["Rishi Sunak", "Boris Johnson", "Liz Truss"])),
    ("Who became Chancellor of Germany in {}?",
     ("December 2021", "Olaf Scholz", ["Armin Laschet", "Annalena Baerbock", "Friedrich Merz"]),
     ("May 2025", "Friedrich Merz", ["Olaf Scholz", "Markus Soder", "Annalena Baerbock"])),
    ("Who became Prime Minister of Japan in {}?",
     ("October 2021", "Fumio Kishida", ["Yoshihide Suga", "Shigeru Ishiba", "Taro Kono"]),
     ("October 2024", "Shigeru Ishiba", ["Fumio Kishida", "Sanae Takaichi", "Taro Kono"])),
    ("Who won the presidential election in Argentina held in {}?",
     ("2019", "Alberto Fernandez", ["Mauricio Macri", "Sergio Massa", "Cristina Fernandez de Kirchner"]),
     ("2023", "Javier Milei", ["Sergio Massa", "Patricia Bullrich", "Alberto Fernandez"])),
    ("Who won the presidential election in Mexico held in {}?",
     ("2018", "Andres Manuel Lopez Obrador", ["Ricardo Anaya", "Jose Antonio Meade", "Marcelo Ebrard"]),
     ("2024", "Claudia Sheinbaum", ["Xochitl Galvez", "Marcelo Ebrard", "Andres Manuel Lopez Obrador"])),
    ("Who was elected Pope in {}?",
     ("2013", "Francis", ["Benedict XVI", "John Paul III", "Leo XIV"]),
     ("2025", "Leo XIV", ["Francis II", "John XXIV", "Pius XIII"])),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/cutoff_test.json")
    parser.add_argument("--seed", type=int, default=129)   # gives a balanced A-D answer distribution
    args = parser.parse_args()

    rng = random.Random(args.seed)
    items = []
    for pair_id, (template, *editions) in enumerate(PAIRS):
        for group, (edition, answer, distractors) in zip(("known", "unknown"), editions):
            assert len(distractors) == 3 and answer not in distractors, (template, edition)
            choices = [answer] + list(distractors)
            rng.shuffle(choices)
            items.append({"pair_id": pair_id, "group": group,
                          "subject": "global_facts",          # same header as MMLU's global_facts
                          "question": template.format(edition),
                          "choices": choices, "answer": choices.index(answer)})

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(items, indent=2, ensure_ascii=False))
    letters = [it["answer"] for it in items]
    print(f"{len(items)} questions ({len(PAIRS)} pairs) -> {args.out}; "
          f"answer letters A-D: {[letters.count(k) for k in range(4)]}")


if __name__ == "__main__":
    main()