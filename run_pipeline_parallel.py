# -*- coding: utf-8 -*-
"""
Паралелно пускане на ocr_pipeline върху test_set -> CSV с точните полета.

  python run_pipeline_parallel.py --no-line-cls --assume-upright --workers 3 \
      --csv results/rapidocr/base_nocls.csv --name base_nocls
"""
import argparse, csv, json, os, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT); sys.path.insert(0, ROOT)

_engine = None
_cfg = {}
FIELDS = ["model", "file", "condition", "page", "error", "egn", "egn_ok", "egn_review",
          "sheet", "sheet_ok", "sheet_review", "review", "cer", "rotation", "text"]


def _init(cfg):
    global _engine, _cfg
    _cfg = cfg
    from ocr_pipeline import DocumentOCR
    _engine = DocumentOCR(use_cls=not cfg["no_line_cls"], assume_upright=cfg["assume_upright"],
                          rec_model=cfg.get("rec_model"), rec_dict=cfg.get("rec_dict"))


def _job(item):
    f, condition, page, gt = item
    t0 = time.time()
    try:
        r = _engine.read(os.path.join(_cfg["test_set"], f))
        fld = r.get("fields") or {}
        e = (fld.get("egn") or {}); s = (fld.get("sheet_no") or {})
        return dict(model=_cfg["name"], file=f, condition=condition, page=page, error="",
                    egn=e.get("value"), egn_ok=(e.get("value") == gt.get("egn")),
                    egn_review=e.get("review"), sheet=s.get("value"),
                    sheet_ok=(gt.get("sheet") is not None and s.get("value") == gt.get("sheet")),
                    sheet_review=s.get("review"), review=fld.get("needs_review"),
                    cer=None, rotation=r.get("rotation"), text=r.get("text"), sec=time.time() - t0)
    except Exception as ex:
        return dict(model=_cfg["name"], file=f, condition=condition, page=page, error=repr(ex),
                    egn=None, egn_ok=False, egn_review=True, sheet=None, sheet_ok=False,
                    sheet_review=True, review=True, cer=None, rotation=None, text="", sec=time.time() - t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default="data/real_photos/test_set")
    ap.add_argument("--manifest", default="data/real_photos/test_set/manifest.jsonl")
    ap.add_argument("--print-labels", default="data/print_set/print_set_v2_labels.jsonl")
    ap.add_argument("--csv", default="results/rapidocr/base_nocls.csv")
    ap.add_argument("--name", default="base_nocls")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-line-cls", action="store_true")
    ap.add_argument("--assume-upright", action="store_true")
    ap.add_argument("--rec-model")
    ap.add_argument("--rec-dict", default="tools/PaddleOCR/ppocr/utils/dict/ppocrv5_cyrillic_dict.txt")
    a = ap.parse_args()
    labs = {}
    for l in open(a.print_labels, encoding="utf-8"):
        r = json.loads(l); labs[r["page"]] = r
    man = [json.loads(l) for l in open(a.manifest, encoding="utf-8")]
    man = [r for r in man if r.get("accepted")]
    if a.limit:
        man = man[:a.limit]
    import re
    items = []
    for r in man:
        lab = labs[r["page"]]
        m = re.search(r"ЛИСТ № (\d+)", lab["text"])
        d = re.search(r"(\d{2}\.\d{2}\.\d{4})", lab["text"])
        items.append((r["file"], r["condition"], r["page"], dict(egn=lab["pii"]["egn"],
                                                                   sheet=m.group(1) if m else None,
                                                                   date=d.group(1) if d else None)))
    cfg = dict(test_set=a.test_set, name=a.name, no_line_cls=a.no_line_cls,
               assume_upright=a.assume_upright, rec_model=a.rec_model,
               rec_dict=a.rec_dict if a.rec_model else None)
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    t0 = time.time(); done = 0
    with open(a.csv, "w", encoding="utf-8-sig", newline="") as fo:
        w = csv.DictWriter(fo, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        with Pool(a.workers, initializer=_init, initargs=(cfg,)) as pool:
            for row in pool.imap_unordered(_job, items, chunksize=1):
                w.writerow(row); fo.flush(); done += 1
                print(f"\r{done}/{len(items)}  {time.time()-t0:.0f}s  {row['file']}", end="", flush=True)
    print(f"\nГотово: {a.csv}  ({done} снимки за {time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
