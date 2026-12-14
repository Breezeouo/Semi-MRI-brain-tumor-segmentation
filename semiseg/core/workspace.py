"""A workspace folder holds many cases plus a local, never-exported ID map."""
from __future__ import annotations

import csv
import json
from pathlib import Path

from semiseg.core.case import Case, now


class Workspace:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        (self.root / "cases").mkdir(parents=True, exist_ok=True)

    @property
    def id_map_file(self) -> Path:
        return self.root / "id_map_LOCAL_ONLY.csv"

    def case_dirs(self) -> list[Path]:
        return sorted(p for p in (self.root / "cases").iterdir() if (p / "case.json").exists())

    def summaries(self) -> list[dict]:
        out = []
        for d in self.case_dirs():
            try:
                m = json.loads((d / "case.json").read_text(encoding="utf-8"))
                out.append({"case_id": m["case_id"], "status": m.get("status", "new"), "sequences": m.get("sequences", []),
                            "layers": m.get("layers", []), "annotator": m.get("annotator", ""), "folder": d})
            except Exception:
                continue
        return out

    def next_case_id(self, prefix: str = "CASE") -> str:
        used = {s["case_id"] for s in self.summaries()}
        i = 1
        while f"{prefix}-{i:05d}-000" in used:
            i += 1
        return f"{prefix}-{i:05d}-000"

    def add_case(self, case: Case, source_hint: str = "") -> Path:
        folder = self.root / "cases" / case.case_id
        case.save(folder, images=True)
        new = not self.id_map_file.exists()
        with open(self.id_map_file, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["case_id", "imported", "source"])
            w.writerow([case.case_id, now(), source_hint])
        return folder

    def load(self, case_id: str) -> Case:
        return Case.load(self.root / "cases" / case_id)
