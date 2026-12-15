import sys

from common import DATASET, DATASET_REVISION, RUN_ID_FROM, RUN_ID_TO
from huggingface_hub import HfApi, snapshot_download

out = sys.argv[1]
names = [e.path for e in HfApi().list_repo_tree(DATASET, path_in_repo="runs", repo_type="dataset", revision=DATASET_REVISION)]
runs = sorted(n for n in names if RUN_ID_FROM <= n.rsplit("/", 1)[1] < RUN_ID_TO)
print(len(runs), "runs", runs[0], runs[-1], flush=True)
snapshot_download(DATASET, repo_type="dataset", revision=DATASET_REVISION, allow_patterns=[f"{r}/*" for r in runs],
                  local_dir=out, max_workers=8)
