#!/usr/bin/env python3
"""Build the contamination-control clean item set (split="control").

Two brand-new UPPAAL models in domains absent from the thesis corpus -- a smart-farming drone swarm
and an automotive emergency-braking assistant -- with German NL requirements and TCTL queries. Every
``candidate_tctl`` here is the GROUND TRUTH and was confirmed satisfied by verifyta 5.0.0 on its
model (the two negative-control queries that must fail were also checked). Run faultgen on the output
to obtain the incorrect class, exactly as for the thesis set.

    python3 scripts/build_control_items.py
    python3 -m council.faultgen --items data/items/control.jsonl --models-dir data/models \
        --faults-out data/faults/control_faults.jsonl --all-out data/items/control_all.jsonl --seed 0
"""
import json
import pathlib

DRONE = "data/models/synthetic_drone_swarm.xml"
AUTO = "data/models/synthetic_automotive_braking.xml"

# (id, model_name, model_path, query_class, requirement_nl, tctl)  -- tctl is verifyta-verified TRUE.
ITEMS = [
    # --- Smart-Farming-Drohnenschwarm ---
    ("drone_Q1", "drone_swarm", DRONE, "safety",
     "Zu keinem Zeitpunkt dürfen mehr als zwei Drohnen gleichzeitig in der Luft sein.",
     "A[] flying <= 2"),
    ("drone_Q2", "drone_swarm", DRONE, "reachability",
     "Es muss möglich sein, dass die erste Drohne mit der Feldüberwachung beginnt.",
     "E<> Drone(1).Survey"),
    ("drone_Q3", "drone_swarm", DRONE, "bounded",
     "Jede Drohne bleibt höchstens acht Zeiteinheiten in der Überwachung, damit die Batterie reicht.",
     "A[] forall (i : drone_id) (Drone(i).Survey imply Drone(i).x <= 8)"),
    ("drone_Q4", "drone_swarm", DRONE, "liveness",
     "Wenn die erste Drohne aufsteigt, kehrt sie schließlich in den Ruhezustand zurück.",
     "Drone(1).Ascend --> Drone(1).Idle"),
    ("drone_Q5", "drone_swarm", DRONE, "deadlock",
     "Das System ist verklemmungsfrei.",
     "A[] not deadlock"),
    ("drone_Q6", "drone_swarm", DRONE, "reachability",
     "Es muss möglich sein, dass die erste und die zweite Drohne gleichzeitig überwachen.",
     "E<> (Drone(1).Survey && Drone(2).Survey)"),
    ("drone_Q7", "drone_swarm", DRONE, "liveness",
     "Wenn die erste Drohne lädt, wird sie schließlich wieder einsatzbereit.",
     "Drone(1).Charge --> Drone(1).Idle"),
    # --- Automotive Notbrems-Assistent (AEB) ---
    ("auto_R1", "automotive_braking", AUTO, "bounded",
     "Nach dem Erkennen eines Hindernisses muss das Fahrzeug innerhalb von höchstens zwei Zeiteinheiten reagieren.",
     "A[] (Vehicle.Detect imply Vehicle.x <= 2)"),
    ("auto_R2", "automotive_braking", AUTO, "reachability",
     "Es muss möglich sein, dass das Fahrzeug zum Stillstand kommt.",
     "E<> Vehicle.Stop"),
    ("auto_R3", "automotive_braking", AUTO, "liveness",
     "Sobald ein Hindernis erkannt wird, kommt das Fahrzeug schließlich zum Stehen.",
     "Vehicle.Detect --> Vehicle.Stop"),
    ("auto_R4", "automotive_braking", AUTO, "bounded",
     "Der Bremsvorgang dauert höchstens vier Zeiteinheiten.",
     "A[] (Vehicle.Brake imply Vehicle.x <= 4)"),
    ("auto_R5", "automotive_braking", AUTO, "deadlock",
     "Das System ist verklemmungsfrei.",
     "A[] not deadlock"),
    ("auto_R6", "automotive_braking", AUTO, "liveness",
     "Ein bremsendes Fahrzeug kommt schließlich zum Stehen.",
     "Vehicle.Brake --> Vehicle.Stop"),
]


def main() -> None:
    out = pathlib.Path("data/items/control.jsonl")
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
                "split": "control",
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"wrote {len(ITEMS)} control items -> {out}")


if __name__ == "__main__":
    main()
