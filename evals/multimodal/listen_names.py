"""Optional macOS development check. Use the installed voices and a new output directory."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from listen import listen, pcm

CASES = [
    ("Please call Priya Sharma tomorrow morning.", "Priya Sharma"),
    ("The report was written by Sarah Miller.", "Sarah Miller"),
    ("Introduce me to Arjun Mehta at the conference.", "Arjun Mehta"),
    ("The next station is Shivaji Nagar.", "Shivaji Nagar"),
    ("We are flying to San Francisco on Monday.", "San Francisco"),
    ("Meet me in Bengaluru after lunch.", "Bengaluru"),
    ("I use GitHub to review changes.", "GitHub"),
    ("Open the project in Visual Studio Code.", "Visual Studio Code"),
    ("The service uses PostgreSQL for storage.", "PostgreSQL"),
]


def words(text):
    return " " + " ".join(re.findall("[a-z0-9]+", text.casefold())) + " "


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir()
    failed = False
    for voice in ("Aman", "Samantha"):
        for i, (sentence, name) in enumerate(CASES):
            path = args.out / f"{voice}-{i}.wav"
            subprocess.run(["say", "-v", voice, "-r", "165", "-o", str(path),
                            "--data-format=LEI16@16000", sentence], check=True)
            text, _ = listen(pcm(path))
            hit = words(name) in words(text)
            failed |= not hit
            print(json.dumps(dict(voice=voice, name=name, reference=sentence, result=text,
                                  hit=hit, exact=words(text) == words(sentence))), flush=True)
    if failed:
        raise SystemExit("Name mismatch. Check the saved transcripts.")


if __name__ == "__main__":
    main()
