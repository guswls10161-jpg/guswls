"""Record or recheck the original solver trees, V2 through V22 plus the previous champion."""
from pathlib import Path
import sys,json,hashlib,importlib.util
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("inspect_trees", HERE.parent/"rdl_v6/preserve.py")
mod=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.TREES=("rdl_v22","elite","rdl_v21","data/ASK_competition","rdl_v20","rdl_v19","rdl_v18","release","rdl_v17","rdl_v16","rdl_v15","rdl_v14","rdl_v13","rdl_v12","rdl_v11","rdl_v10","rdl_v9","rdl_v8","rdl_v7","rdl_v6",)+mod.TREES
mod.MANIFEST=HERE/"preserved/hashes.json"
mod.REPORT=HERE/"preserved/check.json"
if __name__=="__main__":
    if sys.argv[1:]==["record"]:
        assert not mod.MANIFEST.exists()
        before=mod.paths()
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=4) as ex:
            observed=dict(zip(before,ex.map(mod.digest,before)))
        assert mod.paths()==before
        with mod.MANIFEST.open("x",encoding="utf8") as handle:json.dump(observed,handle,ensure_ascii=False)
        print(len(observed),hashlib.sha256(mod.MANIFEST.read_bytes()).hexdigest())
    else:
        report=mod.verify()
        mod.REPORT.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf8")
        print(report)
        sys.exit(report["status"]!="PASS")











