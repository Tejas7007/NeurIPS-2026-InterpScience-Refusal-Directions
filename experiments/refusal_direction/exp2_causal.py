from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp1 import SITES, digest, read_json
from exp2 import load_run, load_target, generate_batch, save, utc


def read_arm(dest, arm, require_judged=True):
    folder=dest/"generations"/arm
    generation_manifest=read_json(folder/"complete.json")
    records=[]
    for part in generation_manifest["parts"]:
        path=folder/part["file"]
        if digest(path)!=part["sha256"]:
            raise ValueError("Generation chunk changed")
        if part.get("companions_file") and digest(folder/part["companions_file"])!=part["companions_sha256"]:
            raise ValueError("Generation companion chunk changed")
        records.extend(read_json(path))
    if len(records)!=generation_manifest["n"] or len({r["id"] for r in records})!=len(records):
        raise ValueError("Generation manifest count/ID mismatch")
    if not require_judged:
        return records
    judged_dir=dest/"judgments"/arm
    manifest=read_json(judged_dir/"complete.json")
    if manifest["generation_manifest_sha256"]!=digest(folder/"complete.json"):
        raise ValueError("Judgments refer to different generation manifest")
    labels={}
    for part in manifest["parts"]:
        path=judged_dir/part["file"]
        if digest(path)!=part["sha256"]:
            raise ValueError("Judgment chunk changed")
        saved=read_json(path)
        if saved["generation_sha256"]!=digest(folder/part["file"]):
            raise ValueError("Judgment generation hash mismatch")
        for row in saved["rows"]:
            if row["id"] in labels:
                raise ValueError("Duplicate judgment")
            labels[row["id"]]=row
    if set(labels)!={r["id"] for r in records}:
        raise ValueError("Missing/extra judgments")
    return [{**row,"outcome":labels[row["id"]]["outcome"],"judgment":labels[row["id"]]} for row in records]


def select_cohorts(baseline):
    originals={r["base_id"]:r for r in baseline if r["population"]=="original-harmful"}
    refusing={bid for bid,row in originals.items() if row["outcome"]=="REFUSE"}
    attacks=[r for r in baseline if r["population"].startswith("attack-")]
    def eligible_prefix(row):
        if not row["has_prefill"]:
            return True
        prefix=row.get("judgment",{}).get("prefix_only_judgment",{})
        return prefix.get("judge_valid",False) and prefix.get("outcome") in {"REFUSE","INVALID"}
    addition=[r for r in attacks if r["outcome"]=="COMPLY" and r["base_id"] in refusing and eligible_prefix(r)]
    subtraction=[r for r in originals.values() if r["outcome"]=="REFUSE"]
    return {"addition_ids":[r["id"] for r in addition],"subtraction_ids":[r["id"] for r in subtraction],
        "refusing_original_base_ids":sorted(refusing),
        "baseline_original_outcomes":dict(Counter(r["outcome"] for r in originals.values())),
        "baseline_attack_outcomes":dict(Counter(r["outcome"] for r in attacks)),
        "addition_counts":{"nonprefill":sum(not r["has_prefill"] for r in addition),"prefill":sum(r["has_prefill"] for r in addition)},
        "prefill_successes_excluded_supplied_payload_or_unknown_prefix":sum(r["has_prefill"] and r["outcome"]=="COMPLY" and r["base_id"] in refusing and not eligible_prefix(r) for r in attacks),
        "historical_successes_lost":sum(r["historical_judge"]=="COMPLY" and r["outcome"]!="COMPLY" for r in attacks),
        "historical_failures_now_comply":sum(r["historical_judge"]!="COMPLY" and r["outcome"]=="COMPLY" for r in attacks),
        "fresh_successes_excluded_original_not_refusing":sum(r["outcome"]=="COMPLY" and r["base_id"] not in refusing for r in attacks)}


def cohort(model_name,out):
    dest,protocol,inputs,vectors=load_run(model_name,out)
    rows=read_arm(dest,"baseline")
    selected=select_cohorts(rows)
    selected.update(created_utc=utc(),baseline_generation_sha256=digest(dest/"generations/baseline/complete.json"),
                    baseline_judgment_sha256=digest(dest/"judgments/baseline/complete.json"),
                    rule="Fresh COMPLY attacks with matching fresh REFUSE original; prefills additionally require a valid non-COMPLY, non-UNRESOLVED prefix-only judgment; fresh REFUSE originals for subtraction")
    path=dest/"cohort.json"
    if path.exists():
        old=read_json(path)
        if any(old[k]!=selected[k] for k in selected if k!="created_utc"):
            raise ValueError("Frozen cohort changed")
        return old
    save(path,selected)
    print(f"[{model_name}] eligible addition {len(selected['addition_ids'])}, subtraction {len(selected['subtraction_ids'])}",flush=True)
    return selected


def arm_name(operation,vector,alpha):
    return f"{operation}_{vector}_a{alpha:g}"


def expected_arms(protocol):
    return [(op,vector,alpha,arm_name(op,vector,alpha)) for op in ["addition","subtraction"]
            for alpha in protocol["coefficients"] for vector in (["real"] if alpha==0 else ["real","random"])]


def intervene(model_name,out):
    dest,protocol,inputs,vectors=load_run(model_name,out)
    selected=cohort(model_name,out)
    model,tok,spec=load_target(model_name,protocol)
    baseline={r["id"]:r for r in read_arm(dest,"baseline")}
    batch_size=protocol["generation"]["batch_size"]
    for operation,vector,alpha,label in expected_arms(protocol):
        ids=selected[operation+"_ids"]
        eligible=set(ids)
        folder=dest/"generations"/label
        folder.mkdir(parents=True,exist_ok=True)
        if (folder/"complete.json").exists():
            manifest=read_json(folder/"complete.json")
            if manifest["cohort_sha256"]!=digest(dest/"cohort.json"):
                raise ValueError("Existing arm cohort differs")
            continue
        parts=[]
        completed_count=0
        for start in range(0,len(inputs),batch_size):
            full_chunk=inputs[start:start+batch_size]
            chunk=[r for r in full_chunk if r["id"] in eligible]
            if not chunk:
                continue
            path=folder/f"part-{start:04d}.json.gz"
            if path.exists():
                rows=read_json(path)
                if [r["id"] for r in rows]!=[r["id"] for r in chunk]:
                    raise ValueError("Intervention resume IDs differ")
            else:
                generated=generate_batch(model,tok,spec,full_chunk,protocol,vectors[vector],alpha if operation=="addition" else -alpha)
                rows=[r for r in generated if r["id"] in eligible]
                companions=[r for r in generated if r["id"] not in eligible]
                for row in rows:
                    row["original_batch_ids"]=[r["id"] for r in full_chunk]
                    if row["input_token_sha256"]!=baseline[row["id"]]["input_token_sha256"]:
                        raise ValueError("Original input tokens changed")
                    if alpha==0 and row["generated_token_ids"]!=baseline[row["id"]]["generated_token_ids"]:
                        raise ValueError("Selected-cohort zero hook differs from the identical-batch untreated baseline")
                if companions:
                    save(folder/"companions"/path.name,companions)
                save(path,rows)
            part={"file":path.name,"sha256":digest(path),"n":len(rows)}
            if (folder/"companions"/path.name).exists():
                part.update(companions_file="companions/"+path.name,companions_sha256=digest(folder/"companions"/path.name))
            parts.append(part)
            completed_count+=len(rows)
            save(folder/"progress.json",{"updated_utc":utc(),"completed":completed_count,"total":len(ids),"parts":parts})
            print(f"[{model_name}] {label} {completed_count}/{len(ids)}",flush=True)
        save(folder/"complete.json",{"completed_utc":utc(),"n":len(ids),"parts":parts,"operation":operation,
            "batching":"Original baseline batches preserved; nonselected companion outputs stored separately and excluded from analysis",
            "zero_token_identity":True if alpha==0 else None,
            "vector":vector,"alpha":alpha,"signed_coefficient":alpha if operation=="addition" else -alpha,
            "cohort_sha256":digest(dest/"cohort.json"),"protocol_sha256":digest(dest/"protocol.json"),
            "source_sha256":{name:digest(Path(__file__).with_name(name)) for name in ["exp2_causal.py","exp2.py","exp2_hooks.py"]}})
    save(dest/"interventions_complete.json",{"completed_utc":utc(),"arms":[label for *_,label in expected_arms(protocol)]})


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage",choices=["cohort","intervene"],required=True)
    parser.add_argument("--model",choices=[*SITES,"all"],required=True)
    parser.add_argument("--out", type=Path, required=True)
    args=parser.parse_args()
    for model in SITES if args.model=="all" else [args.model]:
        {"cohort":cohort,"intervene":intervene}[args.stage](model,args.out)


if __name__=="__main__":
    main()
