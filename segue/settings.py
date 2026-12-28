import json
import os
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

HOME = Path(os.environ.get("APPDATA", Path.home() / ".config")) / "Segue"
DATA = Path(os.environ.get("LOCALAPPDATA", HOME.parent)) / "Segue"  # large files
LEADS = 45, 250  # seconds that the head start may be set to


@dataclass
class Settings:
    source: str = ""
    speakers: str = ""
    lead: int = 60        # seconds of head start
    max_blend: int = 24   # longest overlap in seconds, 8 (short) to 40 (long)
    random_length: bool = False  # every mix gets a length of its own by chance instead
    stems: bool = True
    edm: bool = False     # look for drop to drop mixes without being asked
    keep: bool = True     # press play again when the music pauses by itself while nobody is at the PC
    glow: bool = True     # the window glows while songs are mixed
    vary: bool = True     # no kind of mix comes twice in a row
    off: list = field(default_factory=list)  # effects that are switched off; new ones start on

    @classmethod
    def load(cls):
        try:
            raw = json.loads((HOME / "settings.json").read_text("utf-8"))
            s = cls(**{f.name: raw[f.name] for f in fields(cls) if f.name in raw})
            s.lead, s.max_blend = min(LEADS[1], max(LEADS[0], int(s.lead))), min(40, max(8, int(s.max_blend)))
            s.off = [str(k) for k in s.off]
            return s
        except (OSError, ValueError, TypeError):
            return cls()

    def save(self):
        HOME.mkdir(parents=True, exist_ok=True)
        (HOME / "settings.json").write_text(json.dumps(asdict(self), indent=2), "utf-8")
