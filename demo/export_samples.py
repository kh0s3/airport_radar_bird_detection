"""Export the curated classroom samples to demo/samples/ (small .npz files, committed to Git).

Every sample comes from a split the models never trained on (test, validation or the unseen
human recordings) and stores the RAW 128 x 49 STFT power, so the app runs the real CV
enhancement pipeline live. Samples are picked by explicit rules (printed below), not by hand:
  * clear, typical examples: highest-SNR-but-not-extreme samples the final model gets right
  * the hovering-drone story: a test drone that ResNet50 recognises at every speed from
    -8 to +8 m/s while the S3 CNN (trained without Doppler augmentation) loses it
  * an honest limitation: one human recording the unknown-object gate does NOT flag

Usage (from the project root):  .venv\\Scripts\\python demo\\export_samples.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_core as dc  # noqa: E402
from src import dataset_loader as dl  # noqa: E402

V = list(range(-8, 9))


def main() -> None:
    data = dl.load_processed()
    enh = dl.enhance_all(data)
    bundle = dc.load_models()
    cls_idx = {c: i for i, c in enumerate(dc.CLASSES)}

    def candidates(label, split, snr=(20, 60)):
        m = (data["label"] == label) & (data["split"] == split) & (data["snr_db"] >= snr[0]) & (data["snr_db"] <= snr[1])
        return np.flatnonzero(m)

    def best_correct(label, split, cls=None, snr=(20, 60), n=40):
        """Candidates the final model classifies correctly; the one with the most typical SNR."""
        idx = candidates(label, split, snr)
        if len(idx) == 0:
            idx = np.flatnonzero((data["label"] == label) & (data["split"] == split))
        idx = idx[np.argsort(np.abs(data["snr_db"][idx] - np.median(data["snr_db"][idx])))][:n]
        target = cls_idx[cls or data["cls"][idx[0]]]
        p = dc.predict(bundle, [enh[i] for i in idx])
        ok = idx[(p.argmax(1) == target)]
        ok = [i for i in ok if dc.knn_score(bundle, enh[i]) <= bundle["knn"]["threshold"]]
        return int(ok[0] if ok else idx[0])

    picks = []

    def add(key, title, story, i, extra=None):
        picks.append((key, title, story, int(i), extra or {}))

    add("seagull", "Single seagull", "Narrow body line at flight speed with a faint wing-tip velocity spread "
        "(slow 3-5 Hz wing beat).", best_correct("seagull", "test"))
    add("pigeon", "Single pigeon", "Real pigeon recording (validation split, never trained on): faster 7-10 Hz wing "
        "beat gives a wider wing-tip velocity spread.", best_correct("pigeon", "val"))
    add("black_headed_gull", "Single black-headed gull", "Typical gull flying at constant speed.",
        best_correct("black-headed gull", "test"))
    add("flock", "Real mixed bird flock", "Real recording of seagulls and black-headed gulls flying together: "
        "several body lines overlap in one radar cell.", best_correct("seagull and black-headed gull", "test"))

    # hovering-drone story: ResNet50 drone at every shift, S3 loses it at some shift
    drones = np.flatnonzero((data["cls"] == "drone") & (data["split"] == "test") & (data["snr_db"] >= 25))
    best, best_gap = None, -1
    for i in drones:
        sw = dc.shift_sweep(bundle, enh[i], V)
        r, s3 = sw["ResNet50 fine-tuned"], sw["S3 CNN (no Doppler augmentation)"]
        if r.min() > 0.5 and s3[V.index(0)] > 0.5:
            gap = float(r.min() - s3.min())
            if gap > best_gap:
                best, best_gap = int(i), gap
    add("drone_hover", "Commercial drone (hovering)", "Rotor blade flashes spread over +/-15 m/s around a 0 m/s body "
        "line. Move the radial-velocity slider: ResNet50 keeps the drone, the S3 model (no Doppler augmentation) "
        "loses it once it flies.", best, {"shortcut_gap": best_gap})
    other = [l for l in ("D1", "D6", "D2", "D3") if l != str(data["label"][best])]
    add("drone_2", f"Second drone type ({dl.DRONE_NAMES[other[0]]})", "A different airframe: blade flashes differ "
        "but the micro-Doppler pattern is still recognised.", best_correct(other[0], "test"))
    add("clutter_reflector", "Static perimeter clutter (corner reflector)", "A fixed reflector: one strong 0 m/s "
        "line and no micro-motion.", best_correct("CR", "test", snr=(30, 60)))
    add("trash", "Wind-blown trash (simulated)", "Plastic sheet drifting with the wind: irregular smear, no periodic "
        "wing beat or blade flash (validation split).", best_correct("sim_trash", "val"))

    # unknown objects: one flagged run, one missed walk (limitation)
    an = np.flatnonzero(data["split"] == "anomaly")
    scores = {int(i): dc.knn_score(bundle, enh[i]) for i in an}
    tau = bundle["knn"]["threshold"]
    run = [i for i in an if data["label"][i] == "human_run" and scores[int(i)] > tau]
    walk_missed = [i for i in an if data["label"][i] == "human_walk" and scores[int(i)] <= tau]
    run_i = max(run, key=lambda i: scores[int(i)] if scores[int(i)] < 3 * tau else -1)
    walk_i = sorted(walk_missed, key=lambda i: scores[int(i)])[len(walk_missed) // 2]
    add("human_run", "Unseen object: running person", "No person was ever in the training data. Limb swing "
        "lands far from every known example, so the kNN gate flags it as UNKNOWN.", run_i)
    add("human_walk_missed", "Unseen object: walking person (missed)", "Honest limitation: this walking person "
        "looks close enough to known targets that the gate does not fire (the gate catches 41% of people).", walk_i)

    dc.SAMPLES.mkdir(parents=True, exist_ok=True)
    for old in dc.SAMPLES.glob("*.npz"):
        old.unlink()
    manifest = []
    for n, (key, title, story, i, extra) in enumerate(picks, start=1):
        f = f"{n:02d}_{key}.npz"
        meta = {"key": key, "title": title, "story": story, "label": str(data["label"][i]),
                "class": str(data["cls"][i]), "split": str(data["split"][i]), "source": str(data["source"][i]),
                "recording": str(data["group"][i]), "snr_db": round(float(data["snr_db"][i]), 1),
                "is_flock": bool(data["is_flock"][i]), "dataset_index": i, **extra}
        np.savez_compressed(dc.SAMPLES / f, power=data["power"][i].astype(np.float32), meta=json.dumps(meta))
        d = dc.decide(bundle, enh[i])
        manifest.append({"file": f, **meta})
        print(f"{f:<28} {meta['label']:<30} {meta['split']:<8} SNR {meta['snr_db']:>5}  -> {d['decision']:<8} "
              f"p={max(d['probs'].values()):.2f}  kNN {d['knn_score']:.4f} (tau {d['threshold']:.4f})")
    (dc.SAMPLES / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    size = sum(p.stat().st_size for p in dc.SAMPLES.iterdir())
    print(f"{len(manifest)} samples, {size / 1024:.0f} KB in {dc.SAMPLES}")


if __name__ == "__main__":
    main()
