"""Log only approved aggregate measurements using the local offline store."""
import argparse
import json
import os
from pathlib import Path

import wandb


def log(path, tag):
    raw = json.loads(path.read_text())
    rows = raw if isinstance(raw, list) else raw.get("rows",[raw])
    with wandb.init(project=path.resolve().parents[1].name, name=tag, mode="offline",
                    settings=wandb.Settings(disable_git=True,disable_code=True,x_disable_stats=True)) as run:
        for i,row in enumerate(rows):
            flat = {}
            def visit(prefix,value):
                if isinstance(value,dict):
                    for key,obj in value.items():
                        visit(f"{prefix}/{key}" if prefix else key,obj)
                elif isinstance(value,(int,float)):
                    flat[prefix]=value
            visit("",row)
            run.log(flat,step=i)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("file",type=Path)
    p.add_argument("--tag",default="offline-study")
    args=p.parse_args()
    log(args.file,args.tag)
