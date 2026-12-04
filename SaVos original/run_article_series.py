from mot17_occlusion import ROOT
from run_article_pilot import main


if __name__ == "__main__":
    main(default_output=ROOT / "mot17_runs" / "article_series",
         default_manifest=ROOT / "mot17_series_manifest.json")
