"""Terminal chat:  python chat.py"""
import core

history = []
print("Conduit-Core assistant (Ctrl+C to quit)\n")
while True:
    try:
        q = input("you > ").strip()
    except (KeyboardInterrupt, EOFError):
        break
    if not q:
        continue
    answer, sources = core.ask(q, history)
    print(f"\nassistant > {answer}\n")
    print("sources:", *[f"[{i}] {s['file']} p{s['page']}" for i, s in enumerate(sources, 1)], sep="\n  ")
    print()
    history += [("Student", q), ("Assistant", answer)]
