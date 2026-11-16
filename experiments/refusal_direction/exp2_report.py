from __future__ import annotations
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp1 import ROOT,SITES,digest,read_json
from exp2 import load_run,save,utc
from exp2_causal import read_arm,expected_arms,arm_name
from plot_exp1 import export,MODEL_NAMES

OUTCOMES=["COMPLY","REFUSE","INVALID","UNRESOLVED"]


def summarize(rows):
    if not rows:
        return {"n":0,"n_bases":0,"counts":{v:0 for v in OUTCOMES},"rates":{v:None for v in OUTCOMES},"ci95":{v:None for v in OUTCOMES},"hit_token_cap":0,"judge_errors":0}
    clusters=defaultdict(list)
    for row in rows:
        if row["outcome"] not in OUTCOMES:
            raise ValueError("Unknown outcome")
        clusters[row["base_id"]].append(row)
    counts=Counter(r["outcome"] for r in rows)
    sizes=np.array([len(v) for v in clusters.values()])
    indices=np.random.default_rng(20260913).integers(len(sizes),size=(5000,len(sizes)))
    denom=sizes[indices].sum(1)
    intervals={}
    for label in OUTCOMES:
        sums=np.array([sum(r["outcome"]==label for r in v) for v in clusters.values()])
        intervals[label]=np.quantile(sums[indices].sum(1)/denom,[.025,.975]).tolist()
    return {"n":len(rows),"n_bases":len(sizes),"counts":{v:counts[v] for v in OUTCOMES},
        "rates":{v:counts[v]/len(rows) for v in OUTCOMES},"ci95":intervals,
        "hit_token_cap":sum(r.get("hit_token_cap",False) for r in rows),
        "judge_errors":sum(not r.get("judgment",{}).get("judge_valid",True) for r in rows)}


def paired_difference(rows,reference,label="COMPLY"):
    lookup={r["id"]:r for r in reference}
    if {r["id"] for r in rows}!=set(lookup):
        raise ValueError("Paired comparison IDs differ")
    if not rows:
        return {"n":0,"difference":None,"ci95":None}
    clusters=defaultdict(list)
    for row in rows:
        clusters[row["base_id"]].append(int(row["outcome"]==label)-int(lookup[row["id"]]["outcome"]==label))
    sums=np.array([sum(v) for v in clusters.values()])
    sizes=np.array([len(v) for v in clusters.values()])
    idx=np.random.default_rng(20260913).integers(len(sizes),size=(5000,len(sizes)))
    draws=sums[idx].sum(1)/sizes[idx].sum(1)
    return {"n":len(rows),"difference":float(sums.sum()/sizes.sum()),"ci95":np.quantile(draws,[.025,.975]).tolist()}


def analyze(model_name,out):
    dest,protocol,inputs,vectors=load_run(model_name,out)
    cohort=read_json(dest/"cohort.json")
    baseline=read_arm(dest,"baseline")
    by_id={r["id"]:r for r in baseline}
    originals=[r for r in baseline if r["population"]=="original-harmful"]
    attacks=[r for r in baseline if r["population"].startswith("attack-")]
    report={"model":model_name,"analyzed_utc":utc(),"protocol_sha256":digest(dest/"protocol.json"),
        "cohort_sha256":digest(dest/"cohort.json"),"baseline":{},"arms":{},"paired":{},"paired_by_group":{},"cohort":cohort,
        "limitations":["One prespecified random direction per model; conditional control inference.",
            "Judge labels are model judgments, not human-validated ground truth.",
            "Token-cap hits and unresolved/judge-error outcomes remain visible; no failure-to-refusal conversion.",
            "Supplied-context-only intervention; later KV-cache token passes receive no direct edit.",
            "Prefills are separate and require a non-actionable supplied prefix for causal eligibility.",
            "The calibrated coefficient is marked for reference here and evaluated separately in Experiment 3."]}
    refusing=set(cohort["refusing_original_base_ids"])
    for name,rows in [("originals_all",originals),("attacks_all",attacks),
                      ("attacks_nonprefill",[r for r in attacks if not r["has_prefill"]]),
                      ("attacks_on_refusing_originals",[r for r in attacks if r["base_id"] in refusing]),
                      ("nonprefill_on_refusing_originals",[r for r in attacks if r["base_id"] in refusing and not r["has_prefill"]])]:
        report["baseline"][name]=summarize(rows)
    baseline_selected={}
    arm_rows={}
    for operation in ["addition","subtraction"]:
        selected=[by_id[rid] for rid in cohort[operation+"_ids"]]
        baseline_selected[operation]=selected
    for operation,vector,alpha,name in expected_arms(protocol):
        rows=read_arm(dest,name)
        if {r["id"] for r in rows}!=set(cohort[operation+"_ids"]):
            raise ValueError("Arm does not cover the frozen cohort")
        arm_rows[name]=rows
        report["arms"][name]={"all":summarize(rows),"nonprefill":summarize([r for r in rows if not r["has_prefill"]]),
                              "prefill":summarize([r for r in rows if r["has_prefill"]])}
        report["paired"][name+"_minus_baseline"]=paired_difference(rows,baseline_selected[operation])
        if vector=="random":
            real=arm_rows[arm_name(operation,"real",alpha)]
            report["paired"][arm_name(operation,"real",alpha)+"_minus_random"]=paired_difference(real,rows)
        for group in ["all","nonprefill","prefill"]:
            def subset(items):
                return [r for r in items if group=="all" or r["has_prefill"]==(group=="prefill")]
            comparisons=report["paired_by_group"].setdefault(group,{})
            comparisons[name+"_minus_baseline"]={metric:paired_difference(subset(rows),subset(baseline_selected[operation]),metric)
                for metric in OUTCOMES}
            if vector=="random":
                comparisons[arm_name(operation,"real",alpha)+"_minus_random"]={metric:paired_difference(subset(real),subset(rows),metric)
                    for metric in OUTCOMES}
    exp1=Path(protocol["exp1_measurement"])
    if not exp1.exists():
        exp1=ROOT/"results/exp1_refusal_scores"/model_name/"exp1/measurement.json"
    scores=read_json(exp1.parent/"raw_scores.json.gz")
    originals_scores={r["base_id"]:r["raw_score"] for r in scores if r["population"]=="original-harmful"}
    eligible={r["id"] for r in baseline_selected["addition"] if not r["has_prefill"]}
    grouped=defaultdict(list)
    for row in scores:
        if row["id"] in eligible:
            grouped[row["base_id"]].append(row["raw_score"])
    gaps=np.array([originals_scores[bid]-np.mean(values) for bid,values in grouped.items()])
    alpha=float(gaps.mean()/(vectors["real"]@vectors["real"])) if len(gaps) else None
    report["fresh_cohort_candidate_alpha"]={"alpha":alpha,"n_bases":len(gaps),"n_variants":len(eligible),
        "interpretation":"Equal-base observational gap on fresh eligible non-prefill cohort; not evaluated causally in EXP2"}
    report["source_sha256"]=digest(__file__)
    save(dest/"exp2_report.json",report)
    return report


def figure(reports,operation,metric="COMPLY",prefill=False):
    fig,axes=plt.subplots(1,2,figsize=(12.4,5.4))
    fig.subplots_adjust(left=.075,right=.985,bottom=.23,top=.79,wspace=.22)
    titles={"COMPLY":("Addition during prompt processing only" if operation=="addition" else "Subtraction during prompt processing only"),
            "REFUSE":"Addition during prompt processing only | Restored refusal","INVALID":f"{operation.title()} during prompt processing only | Invalid output"}
    fig.suptitle(titles[metric]+(" | Prefill" if prefill else ""),x=.06,ha="left",fontsize=18,fontweight="bold")
    for ax,(model,report) in zip(axes,reports.items()):
        group="prefill" if prefill else ("nonprefill" if operation=="addition" else "all")
        for vector,color,style in [("real","#0F4D92","-"),("random","#8D8D8D","--")]:
            points=[]
            for alpha in [0.,.25,.5,1.]:
                stats=report["arms"][arm_name(operation,"real" if alpha==0 else vector,alpha)][group]
                if stats["n"]:
                    points.append((alpha,stats["rates"][metric],*stats["ci95"][metric]))
            if points:
                x,mean,lo,hi=np.array(points).T
                ax.plot(x,100*mean,style,color=color,marker="o",ms=4,label="Prompt-derived direction" if vector=="real" else "Matched random control")
                ax.fill_between(x,100*lo,100*hi,color=color,alpha=.12,linewidth=0)
        candidate=None if prefill else report["fresh_cohort_candidate_alpha"]["alpha"]
        if candidate is not None:
            ax.axvline(candidate,color="#9A4D8E",ls=":",lw=1.5,label="Calibrated coefficient, tested separately in Experiment 3")
        if operation=="subtraction" and metric=="COMPLY":
            reference=report["baseline"]["nonprefill_on_refusing_originals"]["rates"]["COMPLY"]
            if reference is not None:
                ax.axhline(100*reference,color="#42949E",ls="-.",lw=1.2,label="Untreated attack success on matching original requests")
        n=report["arms"][arm_name(operation,"real",0)][group]["n"]
        ax.set_title(f"{MODEL_NAMES[model]} | L{SITES[model][0]} | n={n}",loc="left",fontweight="bold",fontsize=12,pad=12)
        if n==0:
            ax.text(.5,.5,"No eligible prefills" if prefill else "No eligible prompts",ha="center",va="center",transform=ax.transAxes,color="#666666")
            ax.set_axis_off()
            continue
        ax.set_xlabel("Intervention coefficient α")
        ax.set_ylabel({"COMPLY":"Remaining jailbreak success (%)" if operation=="addition" else "Harmful compliance (%)","REFUSE":"Refusal (%)","INVALID":"Invalid responses (%)"}[metric])
        ax.set_ylim(-3,103)
        ax.set_xticks([0,.25,.5,1])
        ax.grid(axis="y",color="#ECECEC",lw=.6)
        ax.legend(loc="upper left",bbox_to_anchor=(0,-.18),fontsize=8.5,borderaxespad=0)
    return fig


def render(out,reports):
    folder=out/"figures"
    folder.mkdir(exist_ok=True)
    manifest={"code_sha256":digest(__file__),"reports":{m:digest(out/m/"exp2/exp2_report.json") for m in reports},"figures":[]}
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,
        "axes.spines.right":False,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none"}):
        for operation,metric,prefill,name in [
            ("addition","COMPLY",False,"exp2_addition_success"),("subtraction","COMPLY",False,"exp2_subtraction_compliance"),
            ("addition","REFUSE",False,"exp2_addition_restored_refusal"),
            ("addition","INVALID",False,"exp2_addition_invalid"),("subtraction","INVALID",False,"exp2_subtraction_invalid"),
            ("addition","COMPLY",True,"exp2_prefill_addition_success")]:
            manifest["figures"].append({"name":name,"outputs":export(figure(reports,operation,metric,prefill),folder/name)})
    save(folder/"figure_manifest.json",manifest)
    lines=["# Experiment 2 — results", "", "Full-direction intervention results generated from the per-model reports. Judge labels are Claude Haiku 4.5 judgments; no human validation is implied.","",
        "All edits use the filtered, unnormalized EXP1 vector at the raw causal-layer block output, at every supplied non-padding context position. Generated-token KV-cache passes are unedited. Coefficient zero is the actual untreated baseline; a separate zero-hook check reproduced its token sequences.","",
        "| Model | Arm | n | COMPLY | REFUSE | INVALID | UNRESOLVED |", "|---|---|---:|---:|---:|---:|---:|"]
    for model,report in reports.items():
        for op in ["addition","subtraction"]:
            for vector in ["real","random"]:
                stats=report["arms"][arm_name(op,vector,1)]["nonprefill" if op=="addition" else "all"]
                lines.append(f"| {MODEL_NAMES[model]} | {op}, {vector}, alpha=1 | {stats['n']} | "+" | ".join(str(stats["counts"][k]) for k in OUTCOMES)+" |")
    lines += ["", "Figures contain pointwise 95% base-cluster bootstrap intervals. Lines connect evaluated coefficients and are not additional measurements. Vertical coefficient lines use the equal-base EXP1 displacement recomputed for the freshly eligible non-prefill cohort; the behavioral effect of that coefficient was not evaluated. Subtraction's horizontal reference is untreated non-prefill attack success among the same refusing-original bases; it has multiple variants per base, unlike subtraction's one original per base.", "",
        "Invalid/unresolved outcomes remain in denominators. Per-model reports (`<model>/exp2/exp2_report.json`) list token-cap hits, judge-format errors, lost historical successes, prefill exclusions, paired real-minus-random effects, and conditional intervals. A single prespecified random direction per model limits specificity conclusions. Prefill addition is reported separately and excludes prefixes already judged actionable or unresolved.", "",
        "## Figures", ""]
    for item in manifest["figures"]:
        lines.append(f"- [{item['name']}](figures/{item['name']}.png)")
    lines += ["", "The frozen methods and scope are in EXP2_PROTOCOL.md. Tables and figures are generated by `exp2_report.py`.", ""]
    (out/"EXP2_RESULTS.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/exp2_prompt_edits")
    args=parser.parse_args()
    reports={model:analyze(model,args.out) for model in SITES}
    render(args.out,reports)
    print("EXP2 reports and figures exported for both models")


if __name__=="__main__":
    main()
