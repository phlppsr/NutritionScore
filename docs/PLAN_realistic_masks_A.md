# Anleitung: Realistischer Test mit SAM-Masken (Variante A)

> **Für wen:** Für jemanden, der das Repo `NutritionScore` und den aktuellen Projektstand hat, aber die Details nicht kennt. Am Ende weißt du, *was* du baust, *warum* und *wie jede Datei aussehen muss*.
> **Deine Aufgabe:** Den Code schreiben (Abschnitte 6–10) und lokal testen (Abschnitt 9). Danach **entweder** selbst ausführen, wenn du eine NVIDIA-GPU hast (Abschnitt 11, Weg 1), **oder** Philipp Bescheid geben, dann startet er den Lauf auf Kaggle (Abschnitt 11, Weg 2).
> **Arbeite in einem eigenen Branch** (Abschnitt 3). `main` bleibt unangetastet, bis Philipp die Änderungen geprüft hat.
> **Aufwand:** ca. 3–4 h Code und lokale Tests. Ausführung: ca. 1 h auf einer GPU (davon ca. 30–40 min SAM).

---

## 1. Kurz gesagt

Unser bestes Modell **M3-R** bekommt beim Testen bisher die **perfekten, von Hand gezeichneten Masken** (eine Maske pro Zutat, aus Hand et al.). In der Praxis gibt es die nicht. Wir ersetzen sie beim Testen durch Masken, die **SAM** (Segment Anything Model, Meta) automatisch erzeugt, und messen, wie viel Genauigkeit das kostet.

**Trainiert wird nichts neu.** Wir nehmen die fertigen Gewichte und werten nur auf dem Test-Split (154 Gerichte) neu aus.

---

## 2. Hintergrund in 10 Zeilen

- Aufgabe: Aus einem Foto von oben die 5 Nährwerte eines Gerichts schätzen (Masse, Kalorien, Fett, Kohlenhydrate, Protein). Daten: Nutrition5k, 1.017 Gerichte (777 Train / 86 Val / 154 Test).
- Fehlermaß: **Mean PMAE** = mittlerer absoluter Fehler geteilt durch den Mittelwert der echten Werte, in %, gemittelt über die 5 Nährwerte. Kleiner ist besser.
- **B1** (Baseline): ganzes Foto → ResNet-101 → 5 Gerichtswerte. Braucht **keine Masken**, ist also schon „realistisch“. Ergebnis: **22,29 %** (Mittel über 3 Seeds).
- **M3-R** (unser bestes Modell): Pro Zutatenmaske sagt das Netz **Gramm** voraus (aus Bildmerkmalen in der Maske, der Klasse und der **Maskenfläche**). Nährwerte = Gramm × feste Nährwerttabelle der Klasse. Dazu schätzt ein **Residual Head** den Teil des Gerichts, den die Masken nicht zeigen (Öl, Soße). Ergebnis: **22,11 %**, also gleichauf mit B1, aber nur mit perfekten Masken und bekannten Klassen.
- Die **Fläche** ist der wichtigste Hebel von M3-R. Genau sie wird mit unsauberen Masken unsicher. Deshalb ist der realistische Test die entscheidende Frage: Hält M3-R mit, wenn die Masken nicht perfekt sind?
- **Alle bisherigen Ergebnisse liegen im Repo unter `results/`** (pro Lauf `results/<exp>/seed<seed>/` mit `config.yaml`, `train_log.csv`, `metrics.json`, `eval_per_dish.csv`). Tabellen: `results/aggregate/summary.md`, neu erzeugen mit `python -m scripts.aggregate_results --outputs results`.
- **Die trainierten Gewichte (`best.pt`) sind nicht im Repo:** je ca. 180 MB, zu groß für GitHub (Limit 100 MB pro Datei), und sie liegen nur bei Philipp auf Kaggle. Für deine lokalen Tests brauchst du sie nicht (Abschnitt 9, T3 nimmt ein Dummy-Modell).

---

## 3. Setup, Branch und Git

**Umgebung:** Python-venv nach `requirements.txt` (torch, torchvision, numpy, pandas, pillow, pyyaml). CPU reicht für alles außer SAM.

**Daten:** `data/` ist nicht in Git. Hol dir den Ordner von Philipp (gleiche Struktur). Gebraucht werden:
- `data/hand_annotations/data/masks/` (Hand-Masken) und die CSVs in `data/hand_annotations/data/`
- `data/nutrition5k/imagery/realsense_overhead/<dish_id>/rgb.png` und `data/nutrition5k/metadata/`
- `data/subset_filtered.csv`, `data/subset_manifest.csv`

Check: `python -m src.data.dataset` läuft ohne Fehler.

**Branch:**
```
git switch main
git pull
git switch -c realistic-masks-sam
```

- Pro Schritt unten **ein Commit** (z. B. `sam_masks script`, `dataset: pred_mask_dir`, `evaluate: --mask-dir`, `aggregate: sam rows`).
- Kein Merge nach `main` ohne Philipps OK.
- In `.gitignore` ergänzen: `features/sam_gtcheck/`, `features/sam_smoke/` (Testausgaben) und `checkpoints/` (SAM-Gewichte).

---

## 4. Was genau Variante A misst – und was nicht

**Variante A = „realistische Segmentierung, bekannte Klassen“.**

| Teil | Bisher (Hand-Masken) | Variante A |
|---|---|---|
| Form und Fläche der Masken | perfekt (Hand) | **von SAM** |
| Welche Zutaten gefunden werden | alle | nur die, die SAM trifft |
| Klasse jeder Maske | bekannt | **von der zugeordneten Hand-Maske übernommen (Oracle)** |
| Falsche SAM-Masken (Teller, Tisch, Krümel) | – | werden verworfen |

Ablauf pro Testbild:
1. SAM erzeugt automatisch viele Masken (alles, was nach „Objekt“ aussieht: Zutaten, Teller, Tisch, Teile von Zutaten).
2. Jede **Hand-Maske** bekommt höchstens **eine** SAM-Maske zugeordnet: die mit der größten Überlappung (**IoU** = Schnittfläche / Vereinigungsfläche), aber nur wenn **IoU ≥ 0,5**.
3. Die zugeordnete SAM-Maske ersetzt die Hand-Maske und erbt deren Klasse. Hand-Masken ohne Treffer fehlen (= „nicht gefunden“). SAM-Masken ohne Treffer fallen weg.
4. M3-R rechnet mit diesen Masken (inklusive neu berechneter Fläche). Der **Gerichtswert wird mit dem echten Gerichtswert verglichen** wie bisher.

**Grenzen (gehören in den Report):**
- Die Klasse kommt vom Ground Truth (Oracle). Ein echtes System müsste sie selbst erkennen.
- Falsch-positive SAM-Masken werden verworfen. Das ist **optimistisch**: Ein echtes System würde sie mitzählen.
- Die Schwelle 0,5 ist eine Konvention (wie bei COCO), nicht getunt.
- Das Modell wurde auf Hand-Masken trainiert. SAM-Masken haben einen anderen „Stil“ (Ränder, Zerstückelung). Genau dieser Effekt wird mitgemessen, und das ist gewollt.
- **Nie auf dem Test-Split tunen.** Falls du SAM-Parameter oder die Schwelle ändern willst, nur auf `--split val` ausprobieren.

---

## 5. Überblick: Welche Dateien sich ändern

```
scripts/sam_masks.py          NEU   SAM laufen lassen, Masken zuordnen, Label-PNGs + Statistik schreiben (SAM braucht GPU)
src/data/dataset.py           ÄNDERN  optional Masken aus einem anderen Ordner lesen (pred_mask_dir)
src/evaluate.py               ÄNDERN  Flag --mask-dir, eigene Ausgabeordner <exp>_<tag>
scripts/aggregate_results.py  ÄNDERN  neue Zeilen und Vergleiche für *_sam; *_gtcheck/*_smoke überspringen
.gitignore                    ÄNDERN  features/sam_gtcheck/, features/sam_smoke/, checkpoints/
```

**Nicht anfassen:** Training (`train.py`), Losses, Modelle, Configs, Daten. Der normale Ablauf (ohne `--mask-dir`) muss **bitgenau** dieselben Ergebnisse liefern wie vorher (Regressionstest in 9).

**Die Kernidee für sauberen Code:** SAM-Ergebnisse werden im **gleichen Format wie die Hand-Masken** gespeichert: ein Label-Bild (PNG, 480 × 640, uint8), 0 = Hintergrund, jede Zutat ein Wert. **Und zwar mit demselben `label_value` wie die zugeordnete Hand-Maske.** Dadurch passt jede SAM-Maske direkt zu ihrer Zeile in der Zutatentabelle (`dish_id`, `label_value` → Klasse). Der Rest der Pipeline (Dataset, Zuschnitt, Fläche, Modell) bleibt unverändert.

---

## 6. Schritt 1: `scripts/sam_masks.py` (neu)

### 6.1 Aufruf

```
# Selbsttest ohne SAM: die "Vorhersage" sind die Hand-Masken selbst (geht lokal auf CPU)
python -m scripts.sam_masks --split test --source gt  --out features/sam_gtcheck [--limit 5]

# Echter Lauf (GPU: bei dir lokal oder bei Philipp auf Kaggle)
python -m scripts.sam_masks --split test --source sam --checkpoint /kaggle/working/sam_vit_h.pth --out features/sam
```

Argumente: `--split` (test|val), `--source` (sam|gt), `--checkpoint`, `--model-type` (Standard `vit_h`), `--iou-thr` (Standard 0.5), `--out`, `--limit` (nur die ersten n Gerichte, zum Testen).

### 6.2 Ausgaben (in `--out`)

| Datei | Inhalt |
|---|---|
| `<dish_id>.png` | Label-Bild uint8 [480, 640]: 0 = Hintergrund, sonst der `label_value` der zugeordneten Hand-Maske |
| `matching.csv` | eine Zeile pro **Hand-Maske**: `dish_id, label_value, annotation_name, matched (0/1), iou, gt_pixels, pred_pixels` |
| `dishes.csv` | eine Zeile pro Gericht: `dish_id, n_sam, n_gt, n_matched, gt_food_pixels, covered_pixels, extra_pixels` |

Definitionen für `dishes.csv`:
- `gt_food_pixels` = Pixel, die in irgendeiner Hand-Maske liegen.
- `covered_pixels` = davon die Pixel, die im neuen Label-Bild > 0 sind.
- `extra_pixels` = Pixel, die im neuen Label-Bild > 0 sind, aber in keiner Hand-Maske (SAM-Masken reichen über die Zutat hinaus).

### 6.3 Funktionen (genau so aufbauen)

```python
ROOT = Path(__file__).resolve().parents[1]

def load_rgb(data_root, dish_id) -> np.ndarray:
    """rgb.png -> uint8 [480, 640, 3] (RGB)."""
    # Pfad: data_root/"nutrition5k"/"imagery"/"realsense_overhead"/dish_id/"rgb.png", PIL .convert("RGB")

def load_gt(ingredient_table, data_root, dish_id):
    """-> (rows DataFrame, label_values list[int], gt_masks bool [K, 480, 640])"""
    # rows = get_dish_ingredients(...), label_values = rows["label_value"].tolist(),
    # gt_masks = split_mask(load_mask(data_root, dish_id), label_values)   -- NICHT zuschneiden!

def build_generator(checkpoint, model_type, device):
    """SAM laden. Import von segment_anything NUR hier drin (damit --source gt ohne SAM läuft)."""
    # from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    # sam = sam_model_registry[model_type](checkpoint=checkpoint).to(device)
    # return SamAutomaticMaskGenerator(sam)        # Standardparameter, nicht auf Test tunen

def predict_sam(generator, image) -> np.ndarray:
    """-> bool [M, 480, 640]. generator.generate(image) gibt eine Liste von Dicts;
    die Maske steht unter d["segmentation"] (bool [H, W]). Bei 0 Masken: np.zeros((0, 480, 640), bool)."""

def iou_matrix(pred, gt) -> np.ndarray:
    """pred [M, H, W], gt [K, H, W] bool -> IoU [M, K] float"""

def match(iou, thr) -> list[tuple[int, int, float]]:
    """Paare (p, g, iou): jede Hand-Maske g höchstens eine SAM-Maske p und umgekehrt, nur iou >= thr."""

def build_label_map(pred, matches, label_values, shape) -> np.ndarray:
    """-> uint8 [480, 640]; Pixel der zugeordneten SAM-Maske p bekommen label_values[g]."""

def main(): ...
```

### 6.4 Details, die stimmen müssen

**`iou_matrix` – schnell und ohne Schleife:**
- `P = pred.reshape(M, -1).astype(np.float32)`, `G = gt.reshape(K, -1).astype(np.float32)`
- Schnittmengen auf einen Schlag: `inter = P @ G.T` → [M, K] (Skalarprodukt zweier 0/1-Vektoren = Zahl gemeinsamer Pixel).
- `union = P.sum(1)[:, None] + G.sum(1)[None, :] - inter`, `iou = inter / np.maximum(union, 1)`.
- Bei M = 0 einfach `np.zeros((0, K))` zurückgeben.

**`match` – Greedy reicht, weil die Hand-Masken sich nicht überlappen:**
- Alle Paare mit `iou >= thr` nach IoU absteigend sortieren, nacheinander annehmen, wenn weder `p` noch `g` schon vergeben ist.
- Warum das optimal ist (für Rückfragen): Bei IoU > 0,5 liegt mehr als die Hälfte von `p` in `g`. Da sich Hand-Masken nicht überlappen, kann eine SAM-Maske höchstens **eine** Hand-Maske mit IoU > 0,5 treffen. Konflikte gibt es nur auf Seite der Hand-Maske (mehrere verschachtelte SAM-Masken), und dort nimmt Greedy die beste. Kein Hungarian-Algorithmus (und kein scipy) nötig.

**`build_label_map` – Überlappungen auflösen:**
- SAM-Masken dürfen sich überlappen. Male die zugeordneten Masken **nach Fläche absteigend**: `label_map[pred[p]] = label_values[g]`. Kleinere Masken übermalen größere, d. h. eine Zutat *auf* einer anderen gewinnt.
- `label_values` sind Python-ints ≤ 255 → `uint8` passt. Prüfe trotzdem `max(label_values) < 256` mit `assert`.
- Wichtig: Eine zugeordnete SAM-Maske kann durch Übermalen **ganz verschwinden**. Prüfe danach, welche Labels wirklich im Bild stehen (`np.unique`), und schreibe in `matching.csv` bei solchen Masken `matched = 0`. Sonst passen CSV und PNG nicht zusammen.

**Speichern:** `Image.fromarray(label_map).save(out / f"{dish_id}.png")` (uint8 → PNG Modus „L“, verlustfrei). **Kein JPG.**

**Bei `--source gt`:** `pred = gt_masks` (dann ist jede IoU der Diagonale 1). Das Ergebnis-PNG muss **identisch** mit der Hand-Maske sein (siehe 6.6).

**Am Ende ausgeben** (Werte für den Report):
- Anteil zugeordneter Hand-Masken (`matched`-Mittel), getrennt nach Maskengröße wäre ein Bonus.
- Mittlere IoU der Zuordnungen.
- Pixel-Abdeckung `Σ covered / Σ gt_food`, Anteil `Σ extra / Σ gt_food`.
- Anzahl Gerichte mit **0** Zuordnungen.
- Mittlere Zahl SAM-Masken pro Bild, Laufzeit pro Bild.

**Gerät:** `torch.device("cuda" if torch.cuda.is_available() else "cpu")`. Auf CPU ist SAM ViT-H sehr langsam, also nur auf Kaggle.

### 6.5 SAM installieren und Checkpoint (nur für den echten Lauf, siehe Abschnitt 11)

```
pip install -q git+https://github.com/facebookresearch/segment-anything.git
wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O /kaggle/working/sam_vit_h.pth   # ca. 2,4 GB
```

Ausgabe von `generator.generate(image)`: Liste von Dicts mit u. a. `segmentation` (bool [H, W]), `area`, `predicted_iou`, `stability_score`. `image` muss **uint8 [H, W, 3] RGB** sein.

### 6.6 Selbsttest (lokal, ohne SAM und ohne GPU)

```
python -m scripts.sam_masks --split test --source gt --out features/sam_gtcheck --limit 5
python -c "import numpy as np; from PIL import Image; from pathlib import Path; d='DISH_ID'; a=np.array(Image.open(f'features/sam_gtcheck/{d}.png')); b=np.array(Image.open(f'data/hand_annotations/data/masks/{d}.png')); print(a.shape, a.dtype, np.array_equal(a, b))"
```

Erwartung: `(480, 640) uint8 True` für alle 5 Gerichte; `matching.csv` alle `matched = 1`, `iou = 1.0`. Ist es `False`, prüfe, ob die Hand-Maske Labels enthält, die nicht in der Zutatentabelle stehen (`np.unique`).

---

## 7. Schritt 2: `src/data/dataset.py`

**Ziel:** Das Dataset kann die Masken optional aus einem anderen Ordner lesen. Ohne den neuen Parameter verhält es sich **exakt wie vorher**.

1. Neuer Parameter in `NutritionDataset.__init__`: `pred_mask_dir=None` (Pfad zu einem Ordner mit `<dish_id>.png` im Hand-Format). Speichern als `self.pred_mask_dir`.
2. Sicherheits-Checks im `__init__`:
   - `pred_mask_dir` **nicht** zusammen mit `height_source` (die Höhen-CSV gehört zu Hand-Masken) → `ValueError`.
   - **nicht** zusammen mit `with_crops` (B2) → `ValueError`.
3. In `__getitem__`, direkt nach `ingredients = get_dish_ingredients(...)`:
   ```python
   num_gt_masks = len(ingredients)
   if self.pred_mask_dir is None:
       mask = load_mask(self.data_root, dish_id)                     # wie bisher
   else:
       mask = np.array(Image.open(Path(self.pred_mask_dir) / f"{dish_id}.png"))
       present = set(np.unique(mask).tolist()) - {0}
       keep = ingredients["label_value"].isin(present)
       if keep.any():
           ingredients = ingredients[keep].reset_index(drop=True)
       else:
           # SAM hat nichts gefunden: eine Platzhalter-Zeile mit leerer Maske.
           # Fläche 0 -> das Netz sagt fast 0 g voraus, das Gericht besteht nur aus dem Residual.
           ingredients = ingredients.iloc[:1].reset_index(drop=True)
   label_values = ingredients["label_value"].tolist()
   single_masks = split_mask(mask, label_values)
   ```
   **Reihenfolge beachten:** `label_values` erst **nach** dem Filtern bilden, sonst passen Masken und Klassen nicht zusammen. Der Platzhalter-Fall funktioniert, weil `split_mask` für ein Label, das nicht im Bild steht, eine leere Maske liefert.
4. `y_dish` bleibt der **echte** Gerichtswert (nicht filtern!). `area_frac` wird automatisch aus der neuen Maske berechnet (das ist gewollt).
5. Ins Item zusätzlich `"num_gt_masks": num_gt_masks` (int). In `collate_fn` als `torch.tensor([...])` [B] mitgeben, **nur** wenn der Key im ersten Item steht (Muster wie `height`).
6. `from PIL import Image` ist schon importiert. `Path` ebenfalls.

---

## 8. Schritt 3: `src/evaluate.py`

1. Neues Argument: `parser.add_argument("--mask-dir", default=None, help="folder with predicted label masks, e.g. features/sam")`.
2. Wenn gesetzt:
   - Modelle ohne Masken ablehnen: `if cfg["model"] in ("b1", "b2"): raise SystemExit("B1 needs no masks, B2 is not supported")`.
   - Dataset mit `pred_mask_dir=ROOT / args.mask_dir`.
   - **Eigener Ausgabeordner**, damit die Hand-Ergebnisse nicht überschrieben werden:
     ```python
     tag = Path(args.mask_dir).name                         # "sam"
     out_dir = ROOT / "outputs" / f"{cfg['exp_id']}_{tag}" / run_dir.name    # outputs/m3r_sam/seed43
     out_dir.mkdir(parents=True, exist_ok=True)
     shutil.copy(run_dir / "config.yaml", out_dir / "config.yaml")     # import shutil oben ergänzen
     ```
     Die Gewichte werden weiter aus `run_dir / "best.pt"` geladen. Ohne `--mask-dir` ist `out_dir = run_dir` (alter Ablauf).
3. **Spalte `num_ingr`** in `eval_per_dish.csv`: Im SAM-Modus soll sie die Zahl der **Hand-Masken** enthalten (`batch["num_gt_masks"]`), damit die Auswertung „nach Zahl der Zutaten“ mit den Hand-Läufen vergleichbar bleibt. Die Zahl der benutzten SAM-Masken (`mask_valid.sum`) zusätzlich als Spalte `num_pred_masks` schreiben. `predict_all` muss dafür beide Zahlen zurückgeben; `write_per_dish_csv` bekommt eine optionale zusätzliche Spalte.
4. Ausgabe am Ende wie bisher, aber `saved to <out_dir>`.

---

## 9. Tests (Pflicht, bevor du SAM-Zahlen glaubst)

**Lokal, ohne GPU und ohne echte Gewichte (das machst du in jedem Fall).** Reihenfolge einhalten:

**T1 – Selbsttest der Masken** (Abschnitt 6.6), diesmal für den **ganzen** Test-Split:
```
python -m scripts.sam_masks --split test --source gt --out features/sam_gtcheck
```
Erwartung: 154 PNGs, **alle** identisch mit den Hand-Masken (in einer Schleife über alle 154 prüfen), `matching.csv` überall `matched = 1`, `iou = 1.0`. Philipp hat die Logik vorab nachgerechnet: Für alle 154 Testgerichte kommt exakt das Original-PNG heraus, das größte Label ist 11.

**T2 – Dataset-Vergleich:**
```python
from pathlib import Path
import torch
from src.data.dataset import NutritionDataset
a = NutritionDataset(Path("data"), Path("splits"), "test", Path("configs"))
b = NutritionDataset(Path("data"), Path("splits"), "test", Path("configs"), pred_mask_dir=Path("features/sam_gtcheck"))
for i in [0, 1, 2, 50, 100, 153]:
    x, y = a[i], b[i]
    print(i, torch.equal(x["masks"], y["masks"]), torch.equal(x["mask_class"], y["mask_class"]),
          torch.equal(x["area_frac"], y["area_frac"]), y["num_gt_masks"])
```
Erwartung: überall `True True True` (ohne Augmentation sind die Items deterministisch).

**T3 – Evaluate über beide Wege mit einem Dummy-Modell.** Für den Vergleich reicht **irgendein** Modell, weil im Eval-Modus alles deterministisch ist:
```
python -m src.train --config configs/m3r.yaml --overfit 8 --epochs 1          # ca. 1 min, schreibt outputs/m3r_overfit/seed42/best.pt
python -m src.evaluate --run outputs/m3r_overfit/seed42
python -m src.evaluate --run outputs/m3r_overfit/seed42 --mask-dir features/sam_gtcheck
```
Erwartung: Beide zeigen **exakt denselben** `mean PMAE` (der Wert selbst ist schlecht, ca. 95–97 %, weil das Modell kaum trainiert ist; das ist egal). Der zweite Aufruf schreibt in einen **eigenen** Ordner (`outputs/<exp_id>_sam_gtcheck/seed42/`), der erste bleibt unverändert. Auf CPU dauert jeder Aufruf ein paar Minuten. Zusätzlich: Mit einem B1-Lauf und `--mask-dir` muss `evaluate` mit einer klaren Meldung abbrechen.

**T4 – SAM-Smoke-Test (optional, empfohlen).** Prüft Installation und SAM-Aufruf. Lokal mit dem **kleinen** Modell `vit_b` (Checkpoint `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth`, ca. 375 MB, nach `checkpoints/`) und nur 2 Bildern aus **Val**:
```
pip install git+https://github.com/facebookresearch/segment-anything.git
python -m scripts.sam_masks --split val --source sam --model-type vit_b --checkpoint checkpoints/sam_vit_b_01ec64.pth --out features/sam_smoke --limit 2
```
Erwartung: 2 PNGs, plausible Statistik (einige Zutaten gefunden, IoU der Treffer ≥ 0,5), Zeit pro Bild notieren. Fehlt ein Paket (z. B. `cv2`): `pip install opencv-python`. `checkpoints/` und `features/sam_smoke/` nicht committen.

**T5 – Nichts kaputt:** `python -m src.models.nutrition_net`, `python -m src.losses` und `python -m src.data.dataset` laufen wie vorher. `python -m scripts.aggregate_results --outputs results` liefert dieselben Tabellen wie `results/aggregate/summary.md`.

**Mit Gewichten (Weg 1 bei dir, Weg 2 bei Philipp auf Kaggle)**, mit **denselben Gewichten** (z. B. `outputs/m3r/seed43`):

| Aufruf | Erwartung |
|---|---|
| `python -m src.evaluate --run outputs/m3r/seed43` | **22,89 %** (alter Wert; M3-R Seed 42 = 21,25, Seed 44 = 22,19; M3 = 23,71 / 23,26 / 24,18; M1 = 27,80 / 27,84 / 27,35) |
| `python -m src.evaluate --run outputs/m3r/seed43 --mask-dir features/sam_gtcheck` | **exakt derselbe Wert** (Hand-Masken über den neuen Pfad) |

Weicht die zweite Zeile ab, ist im Dataset- oder Evaluate-Code ein Fehler (meist Reihenfolge `label_values`/Filter). Erst danach den SAM-Ordner auswerten.

---

## 10. Schritt 4: `scripts/aggregate_results.py`

- In `MODELS` ergänzen (nach `m4gt`):
  `"m1_sam": "M1 with SAM masks"`, `"m3_sam": "M3 with SAM masks"`, `"m3r_sam": "M3-R with SAM masks (realistic segmentation, oracle classes)"`.
- In `COMPARISONS` ergänzen:
  `("m3r_sam", "m3r", "SAM instead of Hand masks")`, `("m3r_sam", "b1", "realistic M3-R vs. B1")`, `("m3_sam", "m3", "SAM masks, M3")`, `("m1_sam", "m1", "SAM masks, M1")`.
- In `collect_runs` werden `_overfit`/`_timing` schon übersprungen. Ergänze `_gtcheck` und `_smoke`, damit Testläufe nie in den Tabellen landen.
- Sonst nichts. Das Skript findet neue Läufe selbst (Ordner `<exp>_sam/seed*/` unter `results/` oder in einer Ergebnis-Zip in `outputs/`) und mittelt über die vorhandenen Seeds.

---

## 11. Schritt 5: Ausführen – lokal oder über Philipp

Bis hierhin brauchst du weder GPU noch Gewichte. Für die echte Auswertung fehlen zwei Dinge:
- **SAM-Masken** für die 154 Testbilder. SAM ViT-H braucht praktisch eine **NVIDIA-GPU** (auf CPU dauert ein Bild mehrere Minuten).
- **Trainierte Gewichte** (`best.pt`, ca. 180 MB pro Lauf). Die liegen **nur bei Philipp auf Kaggle**, nicht im Repo.

Entscheide dich für einen der beiden Wege.

### Weg 1: Du führst es selbst aus (nur mit NVIDIA-GPU)

1. **Gewichte bei Philipp anfragen:** mindestens `m3r` Seed 43 und 44, gern auch `m3` und `m1` (je `best.pt` + `config.yaml`). Er lädt sie aus dem Kaggle-Output herunter und schickt sie dir direkt (z. B. per Cloud-Link), **nicht über GitHub** (zu groß). Ablegen als `outputs/<exp>/seed<seed>/best.pt` und `config.yaml`.
2. **SAM installieren** (in die Projekt-venv):
   ```
   pip install git+https://github.com/facebookresearch/segment-anything.git
   ```
   Checkpoint herunterladen: `https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth` (ca. 2,4 GB), z. B. nach `checkpoints/` (**nicht committen**, in `.gitignore` aufnehmen).
3. **Erst kurz testen:** `python -m scripts.sam_masks --split test --source sam --checkpoint checkpoints/sam_vit_h_4b8939.pth --out features/sam --limit 2`. Notiere die Sekunden pro Bild. Dann ohne `--limit`.
4. **Auswerten**, für jeden vorhandenen Lauf (Beispiel M3-R Seed 43):
   ```
   python -m src.evaluate --run outputs/m3r/seed43                                  # Regressionstest: 22,89 %
   python -m src.evaluate --run outputs/m3r/seed43 --mask-dir features/sam_gtcheck   # muss exakt gleich sein
   python -m src.evaluate --run outputs/m3r/seed43 --mask-dir features/sam          # das eigentliche Ergebnis
   ```
   Auf CPU geht das Auswerten auch (einige Minuten pro Lauf). Nur SAM braucht die GPU.
5. Die neuen Ordner `outputs/<exp>_sam/seed*/` nach `results/` kopieren (ohne `best.pt`), `python -m scripts.aggregate_results --outputs results` ausführen und `results/aggregate/summary.md` plus die SAM-Statistik aus Schritt 3 an Philipp schicken.
6. Branch pushen (`git push -u origin realistic-masks-sam`). Gewichte und Checkpoint nicht committen.

### Weg 2: Übergabe an Philipp (ohne GPU)

1. Code fertig und **lokale Tests T1–T5 aus Abschnitt 9 bestanden**.
2. Branch pushen: `git push -u origin realistic-masks-sam`.
3. Philipp eine kurze Nachricht schicken mit:
   - Branch-Name und letztem Commit,
   - Ergebnis von T1 (alle 154 PNGs gleich, `matching.csv` alle `matched = 1`),
   - Ergebnis von T2 (gleiche `masks`, `mask_class`, `area_frac`),
   - die zwei `mean PMAE`-Zeilen aus T3 (müssen gleich sein),
   - Zeit pro Bild aus T4, falls gemacht,
   - was du **nicht** testen konntest und wo du von dieser Anleitung abgewichen bist.

   Wenn eine Erwartung nicht erfüllt ist: **nicht weiterraten**, sondern Philipp die genaue Fehlermeldung schicken.
4. Philipp baut die Code-Zip aus dem Branch und startet die Zelle unten auf Kaggle. Die Ergebnisse (`sam_results.zip`) wertet ihr dann gemeinsam mit `aggregate_results` aus.

### Für Philipp: Kaggle-Zelle (Weg 2)

**Vorher:** Code-Zip aus dem Branch bauen (Snippet im Projekt-Doc, Abschnitt 6) und als neue Version des Code-Datasets hochladen. Als Inputs zusätzlich die **Outputs der Kaggle-Versionen mit den Gewichten** einbinden (*Add Input* → *Your Work*): den Seed-Lauf vom 19.11. (B1, M3-R, M3, M1 mit Seed 43/44) und, falls vorhanden, die Einzelläufe mit Seed 42. Erst kurz interaktiv mit `--limit 2` testen (Installation, Pfade, Zeit pro Bild), dann als Commit-Version (*Save Version → Save & Run All*):

```bash
%%bash
pip install -q git+https://github.com/facebookresearch/segment-anything.git
wget -q https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth -O /kaggle/working/sam_vit_h.pth

# the code dataset is the only input that contains the new script (old notebook outputs also contain a repo copy!)
SCRIPT=$(find /kaggle/input -path "*scripts/sam_masks.py" | head -1)
echo "code: $SCRIPT"
SRC=$(dirname $(dirname $SCRIPT))
rm -rf /kaggle/working/NutritionScore && cp -r $SRC /kaggle/working/NutritionScore
cd /kaggle/working/NutritionScore
rm -rf data && ln -s /kaggle/input/datasets/philippschafer/nutritiondata/data data
sed -i 's/num_workers: 0/num_workers: 2/' configs/*.yaml

# 1) masks: self-test with the Hand masks, then SAM
python -m scripts.sam_masks --split test --source gt  --out features/sam_gtcheck
python -m scripts.sam_masks --split test --source sam --checkpoint /kaggle/working/sam_vit_h.pth --out features/sam

# 2) every available weight: Hand masks (regression), Hand masks via new path (must be equal), SAM
for W in $(find /kaggle/input -path "*outputs/*/seed*/best.pt"); do
  RUN=$(dirname $W); EXP=$(basename $(dirname $RUN)); SEED=$(basename $RUN)
  case $EXP in m1|m3|m3r) ;; *) continue ;; esac
  mkdir -p outputs/$EXP/$SEED && cp $RUN/best.pt $RUN/config.yaml outputs/$EXP/$SEED/
  sed -i 's/num_workers: 0/num_workers: 2/' outputs/$EXP/$SEED/config.yaml
  echo "=== $EXP $SEED"
  python -m src.evaluate --run outputs/$EXP/$SEED                                 | grep "mean PMAE"
  python -m src.evaluate --run outputs/$EXP/$SEED --mask-dir features/sam_gtcheck | grep "mean PMAE"
  python -m src.evaluate --run outputs/$EXP/$SEED --mask-dir features/sam
done

zip -qr /kaggle/working/sam_results.zip features/sam outputs -x "*.pt" -x "outputs/*_sam_gtcheck/*"
ls -la /kaggle/working/sam_results.zip
```

**Erwartung im Log:** Ganz oben `code: .../scripts/sam_masks.py` (sonst ist die alte Code-Version eingebunden). Für jeden Lauf drei Zeilen `mean PMAE`. Die ersten beiden müssen **gleich** sein und dem alten Wert entsprechen (Tabelle in 9). Die SAM-Zusammenfassung (Abdeckung, IoU, Gerichte ohne Treffer) steht nach dem `sam_masks`-Aufruf.

**Erwartete Werte der ersten beiden Zeilen** (aus `results/`): M3-R Seed 42 / 43 / 44 = 21,25 / 22,89 / 22,19; M3 = 23,71 / 23,26 / 24,18; M1 = 27,80 / 27,84 / 27,35. Weichen sie ab → abbrechen und prüfen.

**Danach:** `sam_results.zip` herunterladen, die Ordner `outputs/*_sam/seed*/` nach `results/` kopieren, `features/sam/` in den Repo-Ordner entpacken, `python -m scripts.aggregate_results --outputs results` und im Branch committen.

---

## 12. Auswertung und Report

**Tabellen** (kommen aus `results/aggregate/summary.md`):
- M3-R mit Hand-Masken vs. mit SAM-Masken vs. B1 (Mittel über die vorhandenen Seeds, Bootstrap).
- Dasselbe für M3 und M1 (zeigt, ob Modelle mit Fläche empfindlicher auf schlechte Masken reagieren).
- Fehler nach Zahl der Zutaten: Leiden Gerichte mit vielen kleinen Zutaten stärker?
- Bias (Summe Vorhersage / Summe echt): Fehlende Zutaten sollten zu Unterschätzung führen, teilweise aufgefangen vom Residual Head.

**Segmentierungs-Statistik** (aus der Ausgabe von `sam_masks.py`): Anteil gefundener Zutaten, mittlere IoU, Pixel-Abdeckung, Gerichte ohne Treffer.

**Bilder** (optional, sehr hilfreich für die Viva): Für 3–4 Testgerichte Foto, Hand-Maske und SAM-Label-Bild nebeneinander, einmal gut, einmal schlecht.

**Formulierung:** „realistic segmentation with oracle class labels“. Die Grenzen aus Abschnitt 4 nennen.

---

## 13. Checkliste / typische Fallen

- [ ] Eigener Branch `realistic-masks-sam`, ein Commit pro Schritt, am Ende pushen.
- [ ] Lokale Tests T1–T5 aus Abschnitt 9 bestanden, bevor irgendetwas auf GPU/Kaggle läuft.
- [ ] Entweder selbst ausgeführt (Weg 1, Ergebnisse an Philipp) oder Philipp Bescheid gegeben (Weg 2), inklusive was nicht getestet werden konnte.
- [ ] Masken **nicht** zuschneiden in `sam_masks.py`. Das macht das Dataset (`crop_left_strip`).
- [ ] Bild an SAM als **uint8 RGB [H, W, 3]**, nicht als normalisierter Tensor.
- [ ] Label-Bild als **PNG uint8**, Labels = `label_value` der **Hand**-Maske.
- [ ] Nach dem Übermalen prüfen, welche Labels wirklich im PNG stehen (`matching.csv` daran angleichen).
- [ ] Im Dataset `label_values` erst **nach** dem Filtern bilden.
- [ ] `y_dish` nie verändern.
- [ ] Regressionstest: neuer Pfad mit Hand-Masken = alter Pfad, exakt (lokal mit Dummy-Modell in T3, mit echten Gewichten in Weg 1/2).
- [ ] Nichts auf dem Test-Split tunen (Parameter höchstens auf Val).
- [ ] `segment_anything` nur in `build_generator` importieren.
- [ ] Keine `best.pt`, keinen SAM-Checkpoint, kein `features/sam_gtcheck/` oder `features/sam_smoke/` ins Git.
- [ ] Ohne `--mask-dir` verhält sich alles wie vorher (B1-, M4-, Training-Läufe unverändert).
