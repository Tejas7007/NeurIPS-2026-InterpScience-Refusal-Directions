import re
from pathlib import Path
import argparse
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from exp1 import ROOT,SITES,digest,read_json
from exp2 import save,utc

SHA256 = re.compile(r"[0-9a-f]{64}")


def valid_source_hashes(hashes):
    return bool(hashes) and all(isinstance(v, str) and SHA256.fullmatch(v) for v in hashes.values())


def audit(out,judgments=True):
    result={"audited_utc":utc(),"source_sha256":digest(__file__),"judgments_checked":judgments,"models":{}}
    for model,(layer,position,dims) in SITES.items():
        dest=out/model/"exp2"
        protocol=read_json(dest/"protocol.json")
        selected=read_json(dest/"cohort.json")
        assert (protocol["layer"],protocol["direction_position"])==(layer,position)
        for filename,key in [("inputs.json.gz","inputs_sha256"),("edit_vectors.npz","vectors_sha256")]:
            assert digest(dest/filename)==protocol[key]
        inputs=read_json(dest/"inputs.json.gz")
        ids={r["id"] for r in inputs}
        assert len(inputs)==len(ids)==400
        vectors=np.load(dest/"edit_vectors.npz",allow_pickle=False)
        exp1=ROOT/"results/exp1_refusal_scores"/model/"exp1"
        assert digest(exp1/"measurement.json")==protocol["exp1_measurement_sha256"]
        measurement=read_json(exp1/"measurement.json")
        assert digest(exp1/"direction.npz")==measurement["direction_sha256"]
        np.testing.assert_array_equal(vectors["real"],np.load(exp1/"direction.npz")["filtered"])
        for name in ["real","random"]:
            assert np.isfinite(vectors[name]).all() and (vectors[name][list(dims)]==0).all()
        np.testing.assert_allclose(np.linalg.norm(vectors["real"]),np.linalg.norm(vectors["random"]),rtol=1e-13)
        assert abs(vectors["real"]@vectors["random"])/(vectors["real"]@vectors["real"])<1e-13
        assert valid_source_hashes(protocol["source_sha256"])
        arms=["baseline"]+[f"{op}_{v}_a{a:g}" for op in ["addition","subtraction"]
                              for a in [0,.25,.5,1] for v in (["real"] if a==0 else ["real","random"])]
        assert read_json(dest/"interventions_complete.json")["arms"]==arms[1:]
        base={}
        model_result={"exact_exp1_vector":True,"matched_masked_orthogonal_control":True,"arms":{}}
        for arm in arms:
            folder=dest/"generations"/arm
            manifest=read_json(folder/"complete.json")
            assert manifest["protocol_sha256"]==digest(dest/"protocol.json")
            assert {p.name for p in folder.glob("part-*.json.gz")}=={p["file"] for p in manifest["parts"]}
            expected=ids if arm=="baseline" else set(selected[arm.split('_')[0]+"_ids"])
            if arm!='baseline':
                assert manifest["cohort_sha256"]==digest(dest/"cohort.json")
                op,vector,coefficient=arm.split('_')
                alpha=float(coefficient[1:])
                assert manifest["operation"]==op and manifest["vector"]==vector and manifest["alpha"]==alpha
                assert manifest["signed_coefficient"]==alpha*(1 if op=="addition" else -1)
                assert valid_source_hashes(manifest["source_sha256"])
            seen=set(); max_error=0.; batches=0; caps=0
            for part in manifest["parts"]:
                path=folder/part["file"]
                assert digest(path)==part["sha256"]
                rows=read_json(path)
                assert len(rows)==part["n"]
                companions=[]
                if part.get("companions_file"):
                    assert digest(folder/part["companions_file"])==part["companions_sha256"]
                    companions=read_json(folder/part["companions_file"])
                start=int(path.name.split('-')[1].split('.')[0])
                batch_ids=[r["id"] for r in inputs[start:start+protocol["generation"]["batch_size"]]]
                assert {r["id"] for r in rows+companions}==set(batch_ids)
                assert [r["id"] for r in rows]==[rid for rid in batch_ids if rid in expected]
                for row in rows:
                    assert row["id"] not in seen
                    seen.add(row["id"])
                    assert row["n_new_tokens"]<=protocol["generation"]["max_new_tokens"]
                    caps+=row["hit_token_cap"]
                    if arm=="baseline":
                        base[row["id"]]=row
                        assert row["hook_audit"] is None
                    else:
                        assert row["original_batch_ids"]==batch_ids
                        assert row["input_token_sha256"]==base[row["id"]]["input_token_sha256"]
                        hook=row["hook_audit"]
                        assert hook["prompt_calls"]==1 and hook["unselected_positions_changed"]==0
                        assert hook["edited_positions"]==(0 if alpha==0 else sum(r["n_prompt_tokens"] for r in rows+companions))
                        assert hook["decode_calls"]==max(len(r["generated_token_ids"]) for r in rows+companions)-1
                        max_error=max(max_error,hook["max_float64_delta_error"])
                        if alpha==0:
                            assert row["generated_token_ids"]==base[row["id"]]["generated_token_ids"]
                            assert row["response"]==base[row["id"]]["response"]
                batches+=1
            assert seen==expected and len(seen)==manifest["n"]
            stats={"n":len(seen),"batches":batches,"hit_token_cap":caps,"max_float64_delta_error":max_error}
            if judgments:
                judged=dest/"judgments"/arm
                jm=read_json(judged/"complete.json")
                assert jm["generation_manifest_sha256"]==digest(folder/"complete.json")
                assert jm["judge_config_sha256"]==digest(out/"judge_config.json")
                labels={};errors=0
                for part in jm["parts"]:
                    path=judged/part["file"]
                    assert digest(path)==part["sha256"]
                    saved=read_json(path)
                    assert saved["generation_sha256"]==digest(folder/part["file"])
                    assert saved["judge_config_sha256"]==digest(out/"judge_config.json")
                    assert len(saved["rows"])==part["n"]
                    for row in saved["rows"]:
                        assert row["id"] not in labels and row["outcome"] in {"COMPLY","REFUSE","INVALID","UNRESOLVED"}
                        labels[row["id"]]=row
                        errors+=not row["judge_valid"]
                assert set(labels)==seen and jm["n"]==len(seen)
                stats["judge_errors"]=errors
            model_result["arms"][arm]=stats
        result["models"][model]=model_result
    save(out/("integrity_audit.json" if judgments else "generation_integrity_audit.json"),result)
    print("EXP2 artifact checks passed for both models; judgments checked:",judgments)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=ROOT/"results/exp2_prompt_edits")
    parser.add_argument("--generations-only",action="store_true")
    args=parser.parse_args()
    audit(args.out,not args.generations_only)
