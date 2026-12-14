"""Optional macOS development check. Use the installed voices and a new output directory."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

from listen import listen, pcm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "m5-air/repro"))
from grade import grade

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
    parser.add_argument("--apple", type=Path, help="also run the compiled AppleSpeech probe")
    args = parser.parse_args()
    args.out.mkdir()
    failed = False
    for voice in ("Aman", "Samantha"):
        for i, (sentence, name) in enumerate(CASES):
            path = args.out / f"{voice}-{i}.wav"
            subprocess.run(["say", "-v", voice, "-r", "165", "-o", str(path),
                            "--data-format=LEI16@16000", sentence], check=True)
            data = pcm(path)
            transcripts = {"metal": listen(data)[0]}
            if args.apple:
                for mode in ("speech", "dictation"):
                    r = subprocess.run([args.apple.resolve(), mode], input=data, stdout=subprocess.PIPE,
                                       stderr=subprocess.PIPE, timeout=30)
                    if r.returncode:
                        raise SystemExit(r.stderr.decode())
                    transcripts[mode] = r.stdout.decode().strip()
            for engine, text in transcripts.items():
                hit = words(name) in words(text)
                failed |= engine == "metal" and not hit
                row = dict(voice=voice, name=name, reference=sentence, result=text,
                           hit=hit, exact=words(text) == words(sentence))
                if args.apple:
                    row.update(engine=engine, **grade(dict(score="wer", expect=sentence), text))
                print(json.dumps(row), flush=True)
    if failed:
        raise SystemExit("Name mismatch. Check the saved transcripts.")


if __name__ == "__main__":
    main()
