"""Create the 40 deterministic document controls in a private run directory."""
import json
from pathlib import Path
import sys

import run as archive


def controls():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(archive.checkpoint_tokenizer_path()))

    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids

    # Move a record, remove it, and replace the answer while keeping the
    # same question and distractors. Place the split at exact cache boundaries.
    filler = ids("".join(f"Log {i}: pallet {(i * 19) % 101} cleared dock {i % 7}.\n" for i in range(1600)))
    scenarios = (
        ("routing", "Orion preliminary tag: A14. Orchid final tag: K17.",
         "Orion final routing tag", "What is Orion's final routing tag?", "B62", "C86"),
        ("api", "Cobalt v1 retained read_config. Quartz v2 retains read_options.",
         "Cobalt v2 retained method", "Which method does Cobalt v2 retain?", "parse_env", "load_env"),
        ("handoff", "Kestrel uses desk 702. Keswick uses desk 720. Desk 720 owner: Devin.",
         "Desk 702 owner", "Who owns Kestrel's desk?", "Mira", "Omar"),
        ("locale", "Pune 09:00 meeting room: Hill. Mumbai 14:00 meeting room: Bay.",
         "Pune 14:00 meeting room", "Which room hosts Pune at 14:00?", "Café", "पुणे"),
    )
    tail = [124900, 207, 124899, 63514, 207] + ids("Acknowledged.") + [124900, 207]
    for i, n in enumerate((511, 512, 513, 1023, 1025, 4095, 4097, 8193)):
        domain, distractors, field, query, primary, alternate = scenarios[i % len(scenarios)]
        header = [124894, 124899, 5922, 207] + ids("Remember these records.\n" + distractors + "\n")
        question = [124899, 5922, 207] + ids(
            query + " Return only the exact value, or UNKNOWN if absent."
        ) + [124900, 207, 124899, 63514, 207, 124901, 124902]
        for label, tag, pos in (("early", primary, 0), ("middle", primary, 0.5),
                                ("late", primary, 1), ("changed", alternate, 0.5),
                                ("absent", "UNKNOWN", 0.5)):
            record = f"\n{field}: {tag}.\n" if label != "absent" else "\nReview pending.\n"
            note = ids(record)
            room = n - len(header) - len(tail) - len(note)
            # Cut between log entries. Re-encode the joined text so a boundary
            # never introduces a token sequence the normal tokenizer cannot emit.
            text = tok.decode(filler[:room - 8], skip_special_tokens=False)
            text = text[:text.rfind("\n") + 1]
            cut = text.rfind("\n", 0, int(len(text) * pos)) + 1
            source = tok.decode(header, skip_special_tokens=False) + text[:cut] + record + text[cut:]
            end = tok.decode(tail, skip_special_tokens=False)
            gap = n - len(ids(source + end))
            prefix = ids(source + " x" * gap + end)
            both = prefix + question
            if len(prefix) != n or ids(tok.decode(both, skip_special_tokens=False)) != both:
                raise ValueError(f"noncanonical prompt at {n} for {label}")
            yield dict(name=f"{domain}-{n}-{label}", prefix=prefix, nextTurn=question,
                       prefixText=tok.decode(prefix, skip_special_tokens=False),
                       promptText=tok.decode(both, skip_special_tokens=False),
                       limit=16, exact=True, expected=[tag])


def document_plan(cases):
    def user(text):
        return text.rsplit("<|im_start|>user\n", 1)[1].split("<|im_end|>")[0]

    requests = [dict(request=dict(document=user(c["prefixText"]), question=user(c["promptText"]),
                                  limit=c["limit"]), expected=c["expected"][0]) for c in cases]
    return dict(family="prefill-records", mode="documents", cases=requests)


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as plan:
        json.dump(document_plan(list(controls())), plan)
