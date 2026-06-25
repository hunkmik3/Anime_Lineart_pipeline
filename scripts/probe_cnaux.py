"""Smoke-test controlnet_aux detector APIs in THIS venv (ground truth, no network needed for import)."""
import inspect
import controlnet_aux as ca

print("controlnet_aux version:", getattr(ca, "__version__", "?"))
print("dir:", [n for n in dir(ca) if n[0].isupper()])

for name in ["LineartAnimeDetector", "LineartDetector", "HEDdetector",
             "PidiNetDetector", "CannyDetector", "MangaLineExtration",
             "LineartStandardDetector"]:
    cls = getattr(ca, name, None)
    if cls is None:
        print(f"\n## {name}: NOT PRESENT")
        continue
    print(f"\n## {name}")
    fp = getattr(cls, "from_pretrained", None)
    if fp:
        try:
            print("  from_pretrained:", inspect.signature(fp))
        except (ValueError, TypeError):
            print("  from_pretrained: <no sig>")
    try:
        print("  __init__:", inspect.signature(cls.__init__))
    except (ValueError, TypeError):
        print("  __init__: <no sig>")
    try:
        print("  __call__:", inspect.signature(cls.__call__))
    except (ValueError, TypeError):
        print("  __call__: <no sig>")
