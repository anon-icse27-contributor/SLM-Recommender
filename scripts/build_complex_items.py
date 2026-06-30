#!/usr/bin/env python3
"""Build the COMPLEX contamination-control clean item set (split="complex").

Ten harder requirements on the same two out-of-corpus UPPAAL models (smart-farming drone swarm
and automotive emergency braking), to test whether the strategies separate on more involved
queries. Every formula stays within UPPAAL's TCTL (a single path-quantifier level, max nesting
depth 1) but is "complex" through data quantifiers (forall/exists), implications, conjunctions,
and leads-to targets. Every ``candidate_tctl`` here is the GROUND TRUTH and was confirmed
SATISFIED by verifyta 5.0.0 on its model.

    python3 scripts/build_complex_items.py
    python3 -m council.faultgen --items data/items/complex.jsonl --models-dir data/models \
        --multi-fault --min-faults 2 --max-faults 3 --max-per-item 5 \
        --faults-out data/faults/complex_faults.jsonl --all-out data/items/complex_all.jsonl \
        --balanced-out data/items/complex_balanced.jsonl --seed 0

Or simply: ``make build-complex-eval``.
"""
import json
import pathlib

DRONE = "data/models/synthetic_drone_swarm.xml"
AUTO = "data/models/synthetic_automotive_braking.xml"

# (id, model_name, model_path, query_class, requirement_nl, tctl)  -- tctl is verifyta-verified TRUE.
ITEMS = [
    # --- Automotive Notbrems-Assistent (AEB) ---
    ("auto_C1", "automotive_braking", AUTO, "bounded",
     "Das Fahrzeug hält stets beide Zeitschranken ein: nach dem Erkennen eines Hindernisses reagiert es binnen zwei Zeiteinheiten, und ein Bremsvorgang dauert höchstens vier Zeiteinheiten.",
     "A[] ((Vehicle.Detect imply Vehicle.x <= 2) && (Vehicle.Brake imply Vehicle.x <= 4))"),
    ("auto_C2", "automotive_braking", AUTO, "liveness",
     "Sobald ein Hindernis erkannt wird, kommt das Fahrzeug schließlich zum Stillstand, und beim Erreichen des Stillstands ist seine interne Uhr auf null zurückgesetzt.",
     "Vehicle.Detect --> (Vehicle.Stop && Vehicle.x == 0)"),
    ("auto_C3", "automotive_braking", AUTO, "safety",
     "Das System ist jederzeit verklemmungsfrei, und während des Bremsens überschreitet die Uhr niemals vier Zeiteinheiten.",
     "A[] (not deadlock && (Vehicle.Brake imply Vehicle.x <= 4))"),
    ("auto_C4", "automotive_braking", AUTO, "reachability",
     "Es muss möglich sein, dass das Fahrzeug bremst und dabei die Uhr mindestens die minimale Bremsdauer von zwei Zeiteinheiten erreicht hat.",
     "E<> (Vehicle.Brake && Vehicle.x >= 2)"),
    ("auto_C5", "automotive_braking", AUTO, "liveness",
     "Ein bremsendes Fahrzeug kommt schließlich zum Stehen, wobei seine Uhr beim Übergang in den Stillstand auf null zurückgesetzt ist.",
     "Vehicle.Brake --> (Vehicle.Stop && Vehicle.x == 0)"),
    # --- Smart-Farming-Drohnenschwarm ---
    ("drone_C1", "drone_swarm", DRONE, "safety",
     "Zu keinem Zeitpunkt sind mehr als zwei Drohnen gleichzeitig in der Luft, und jede überwachende Drohne hält dabei stets die Batteriegrenze von acht Zeiteinheiten ein.",
     "A[] (flying <= 2 && forall (i : drone_id) (Drone(i).Survey imply Drone(i).x <= 8))"),
    ("drone_C2", "drone_swarm", DRONE, "safety",
     "Wann immer sich alle Drohnen gleichzeitig im Ruhezustand befinden, ist der Luftraum leer, es fliegt also keine einzige Drohne.",
     "A[] ((forall (i : drone_id) Drone(i).Idle) imply flying == 0)"),
    ("drone_C3", "drone_swarm", DRONE, "reachability",
     "Es muss möglich sein, dass zwei verschiedene Drohnen gleichzeitig unterschiedliche Aufgaben erfüllen: die eine überwacht das Feld, während die andere an der Basis lädt.",
     "E<> (exists (i : drone_id) (exists (j : drone_id) (i != j && Drone(i).Survey && Drone(j).Charge)))"),
    ("drone_C4", "drone_swarm", DRONE, "liveness",
     "Steigt die erste Drohne auf, so beginnt sie schließlich mit der Überwachung und hält dabei die Batteriegrenze von acht Zeiteinheiten ein.",
     "Drone(1).Ascend --> (Drone(1).Survey && Drone(1).x <= 8)"),
    ("drone_C5", "drone_swarm", DRONE, "safety",
     "Niemals überwachen alle drei Drohnen gleichzeitig das Feld, da der Luftraum auf zwei gleichzeitig fliegende Drohnen begrenzt ist.",
     "A[] not (Drone(1).Survey && Drone(2).Survey && Drone(3).Survey)"),
]


def main() -> None:
    out = pathlib.Path("data/items/complex.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for iid, model_name, model_path, qclass, nl, tctl in ITEMS:
            rec = {
                "id": iid,
                "model_name": model_name,
                "model_path": model_path,
                "requirement_nl": nl,
                "candidate_tctl": tctl,
                "ground_truth_tctl": tctl,
                "label": "correct",
                "fault_type": "none",
                "source": "synthetic",
                "query_class": qclass,
                "split": "complex",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(ITEMS)} complex control items -> {out}")


if __name__ == "__main__":
    main()
