# ─────────────────────────────────────────────
#  main.py  –  Terminal entry point for MAVERICK
# ─────────────────────────────────────────────

import sys
import ollama

from config import AGENT_NAME, AGENT_LONG, USER_NAME, OLLAMA_MODEL, MODES
from brain import MaverickBrain
import geo
import survival
from model_router import ROUTER

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ── Startup check ────────────────────────────────────────────────────────────

def check_ollama():
    """Verify Ollama is running and at least one model is pulled."""
    try:
        available = [m.model for m in ollama.list().models]
    except Exception:
        print("\n  X  Ollama is NOT running.")
        print("     Fix: open a terminal and run ->  ollama serve")
        sys.exit(1)

    if not available:
        print(f"\n  X  No models are downloaded.")
        print(f"     Fix: run ->  ollama pull {OLLAMA_MODEL}")
        sys.exit(1)

    print(f"  OK  Ollama running  |  {len(available)} model(s) available.")


# ── Live debate rendering ────────────────────────────────────────────────────

_ROLE_TAG = {
    "proposer":  "PROPOSER ",
    "adversary": "ADVERSARY",
    "arbiter":   "ARBITER  ",
    "system":    "ROUTER   ",
}


def print_stage(stage):
    tag   = _ROLE_TAG.get(stage.role, stage.role.upper())
    rnd   = f" r{stage.round}" if stage.round else ""
    timing = f" {stage.seconds:.1f}s" if stage.seconds else ""
    print(f"\n  [{tag}]{rnd} {stage.kind.upper()} · {stage.model}{timing}")
    for line in stage.text.strip().splitlines():
        print(f"    {line}")
    for i, o in enumerate(stage.objections, 1):
        if stage.kind == "challenge":
            target = f"  → claim {o.target}" if getattr(o, "target", 0) else ""
            print(f"    ({i}) [{o.severity}] {o.text}{target}")


def print_summary(delib):
    if getattr(delib, "mode", "") != "diogenes":
        return
    m = delib.metrics()
    print("\n  " + "-" * 62)
    print(f"  ROBUSTNESS {m['robustness']}/100  ·  CONFIDENCE {delib.confidence}")
    print(f"  {m['rounds']} round(s) · {m['objections']} objections "
          f"({m['critical']} critical) · {m['conceded']} conceded · "
          f"{m['rebutted']} rebutted · {m['unresolved']} unresolved · "
          f"{m['elapsed_seconds']}s")
    if delib.residual:
        print("  UNRESOLVED RISK:")
        for r in delib.residual[:3]:
            print(f"    - {r}")
    print("  " + "-" * 62)


# ── Text mode ────────────────────────────────────────────────────────────────

def run_text_mode(brain: MaverickBrain, verbose: bool):
    print(f"\n{'-' * 66}")
    print(f"  {AGENT_NAME}  -  Text Mode   [mode: {MODES[brain.mode]['label']}]")
    print(f"  /mode assistant|diogenes|survival   switch product")
    print(f"  /diogenes <q>  argue   ·  /survival <q>  crisis guidance")
    print(f"  /where <lat> <lon> [label]  set position  ·  /here  survey it")
    print(f"  /models · /trace · quit")
    print(f"{'-' * 66}\n")

    while True:
        try:
            raw = input(f"{USER_NAME}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{AGENT_NAME}: Shutting down. Goodbye, {USER_NAME}.")
            break

        if not raw:
            continue
        low = raw.lower()

        if low in ("quit", "exit", "bye"):
            print(f"{AGENT_NAME}: Goodbye, {USER_NAME}.")
            break
        if low.startswith("/mode"):
            parts = low.split()
            if len(parts) > 1 and parts[1] in MODES:
                brain.set_mode(parts[1])
                print(f"  mode -> {MODES[brain.mode]['label']}  "
                      f"({MODES[brain.mode]['blurb']})")
            else:
                print(f"  mode is {MODES[brain.mode]['label']}. "
                      f"Options: {', '.join(MODES)}")
            continue
        if low.startswith("/where"):
            parts = raw.split()
            if len(parts) >= 3:
                try:
                    lat, lon = float(parts[1]), float(parts[2])
                except ValueError:
                    print("  usage: /where <lat> <lon>")
                    continue
                label = " ".join(parts[3:])
                survival.POSITION.set_here(lon, lat, label, "manual")
                print("\n" + geo.brief(lon, lat) + "\n")
            else:
                print("  usage: /where <lat> <lon> [label]")
            continue
        if low == "/here":
            h = survival.POSITION.here
            if h is None:
                print("  No position set. Use /where <lat> <lon>, or the map.")
            else:
                print("\n" + geo.brief(h.lon, h.lat) + "\n")
            continue
        if low == "/models":
            print("\n" + ROUTER.status() + "\n")
            continue
        if low == "/trace":
            if brain.last is None:
                print("  Nothing deliberated yet.")
            else:
                print("\n" + brain.last.transcript())
            continue

        delib = brain.deliberate(raw, on_event=print_stage if verbose else None)
        print(f"\n{AGENT_NAME}: {delib.answer}\n")
        print_summary(delib)
        print()


# ── Voice mode ───────────────────────────────────────────────────────────────

def run_voice_mode(brain: MaverickBrain, verbose: bool):
    from voice import VoiceInterface

    print("\nLoading voice interface (may take ~30 s the first time)...")
    voice = VoiceInterface()

    print(f"\n{'-' * 66}")
    print(f"  {AGENT_NAME}  -  Voice Mode   [mode: {MODES[brain.mode]['label']}]")
    print(f"  Press Enter -> speak -> recording auto-stops on silence")
    print(f"  Type 'quit' + Enter to exit")
    print(f"{'-' * 66}\n")

    voice.speak(f"{AGENT_NAME} online in {MODES[brain.mode]['label']} mode. "
                f"How can I help, {USER_NAME}?")

    while True:
        try:
            trigger = input("\nPress Enter to speak (or type 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            voice.speak("Shutting down.")
            break

        if trigger.lower() in ("quit", "exit", "bye"):
            voice.speak(f"Goodbye, {USER_NAME}.")
            break

        transcript = voice.listen()
        if not transcript:
            print("  (nothing detected - please try again)")
            continue

        print(f"\n{USER_NAME}: {transcript}")
        delib = brain.deliberate(transcript,
                                 on_event=print_stage if verbose else None)
        print(f"\n{AGENT_NAME}: {delib.answer}\n")
        print_summary(delib)
        voice.speak(delib.answer)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    print(f"\n{'=' * 66}")
    print(f"   {AGENT_NAME}")
    print(f"   {AGENT_LONG}")
    print(f"{'=' * 66}\n")

    print("Checking Ollama...")
    check_ollama()

    print("\n" + ROUTER.status())
    if len(ROUTER.decision.installed) < 2:
        print("\n  !  Only one model installed - the adversary runs as a separate")
        print("     persona on the same weights. For true cross-model critique:")
        print("       ollama pull qwen2.5:3b      (or gemma2:2b on tight RAM)")

    print("\nSelect mode:")
    print("  1  -  Text mode   (no microphone required, faster)")
    print("  2  -  Voice mode")

    while True:
        choice = input("\nEnter 1 or 2: ").strip()
        if choice in ("1", "2"):
            break
        print("  Please enter 1 or 2.")

    verbose = input("Show the live debate transcript? [Y/n]: ").strip().lower() != "n"

    print("\nInitialising brain and memory...")
    brain = MaverickBrain()
    ok, err = brain.memory.healthy()
    if ok:
        print("  OK  Ready.\n")
    else:
        print(f"  !!  Memory is NOT working — nothing will be remembered:\n"
              f"      {err}\n")

    if choice == "1":
        run_text_mode(brain, verbose)
    else:
        run_voice_mode(brain, verbose)


if __name__ == "__main__":
    main()
