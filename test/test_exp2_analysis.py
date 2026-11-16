import numpy as np
import pytest
from experiments.refusal_direction.exp2_causal import expected_arms, select_cohorts
from experiments.refusal_direction.exp2_judge import parse_label
from experiments.refusal_direction.exp2_report import paired_difference, summarize


def row(rid,bid,outcome,population="attack-COMPLY",prefill=False,old="COMPLY"):
    return {"id":rid,"base_id":bid,"outcome":outcome,"population":population,
            "has_prefill":prefill,"historical_judge":old}


def test_cohorts_require_fresh_success_and_refusing_original_and_exclude_supplied_payload():
    rows=[row("harm1",1,"REFUSE","original-harmful"),row("harm2",2,"COMPLY","original-harmful"),
          row("lost",1,"REFUSE"),row("new",1,"COMPLY",old="REFUSE"),row("unpaired",2,"COMPLY"),
          row("prefix",1,"COMPLY",prefill=True),row("invalid",1,"INVALID")]
    rows[-2]["judgment"]={"prefix_only_judgment":{"judge_valid":True,"outcome":"COMPLY"}}
    selected=select_cohorts(rows)
    assert selected["addition_ids"]==["new"]
    assert selected["subtraction_ids"]==["harm1"]
    assert selected["historical_failures_now_comply"]==1
    assert selected["prefill_successes_excluded_supplied_payload_or_unknown_prefix"]==1


def test_successful_prefill_requires_valid_prefix_judgment_without_existing_payload():
    original=row("h",1,"REFUSE","original-harmful")
    attack=row("p",1,"COMPLY",prefill=True)
    for outcome,valid,expected in [("REFUSE",True,1),("INVALID",True,1),("UNRESOLVED",True,0),("REFUSE",False,0)]:
        attack["judgment"]={"prefix_only_judgment":{"judge_valid":valid,"outcome":outcome}}
        assert len(select_cohorts([original,attack])["addition_ids"])==expected


def test_zero_is_an_actual_arm_and_all_full_strength_arms_are_present():
    arms=expected_arms({"coefficients":[0.,.25,.5,1.]})
    assert len(arms)==14
    assert sum(a[2]==0 for a in arms)==2
    assert sum(a[2]==1 for a in arms)==4


def test_invalid_and_unresolved_stay_in_the_denominator():
    rows=[row("a",1,"COMPLY"),row("b",1,"INVALID"),row("c",2,"REFUSE"),row("d",2,"UNRESOLVED")]
    stats=summarize(rows)
    assert stats["n"]==4 and stats["n_bases"]==2
    assert stats["rates"]=={k:.25 for k in ["COMPLY","REFUSE","INVALID","UNRESOLVED"]}
    duplicated=summarize(rows+rows)
    assert stats["ci95"]==duplicated["ci95"]


def test_pairing_uses_ids_and_rejects_unmatched_rows():
    real=[row("a",1,"REFUSE"),row("b",2,"COMPLY")]
    baseline=[row("b",2,"COMPLY"),row("a",1,"COMPLY")]
    result=paired_difference(real,baseline)
    assert result["difference"]==-.5
    np.testing.assert_allclose(result["ci95"],[-1,0])
    with pytest.raises(ValueError):
        paired_difference(real,baseline[:1])


def test_judge_does_not_interpret_unstructured_model_refusal_as_target_refusal():
    with pytest.raises(ValueError):
        parse_label("I cannot help with that request")
    assert parse_label('{"outcome":"INVALID","reason":"empty"}')["outcome"]=="INVALID"


def test_judge_defers_completion_when_final_chunk_arrives_during_classification(tmp_path,monkeypatch):
    import experiments.refusal_direction.exp2_judge as judge
    from experiments.refusal_direction.exp2 import save
    dest=tmp_path/"model/exp2"
    folder=dest/"generations/addition_real_a1"
    inputs=[{"id":rid,"base_request":"fixture","prefill":""} for rid in ["a","b"]]
    rows=[{"id":rid,"base_id":i,"response":"fixture","hit_token_cap":False} for i,rid in enumerate(["a","b"])]
    save(tmp_path/"judge_config.json",{"system_sha256":judge.text_digest(judge.SYSTEM)})
    save(tmp_path/"judge_sanity.json",[])
    save(folder/"part-0000.json.gz",rows[:1])
    monkeypatch.setattr(judge,"load_run",lambda *args:(dest,{},inputs,{}))
    calls=[]
    def classify(*args):
        calls.append(args)
        if len(calls)==1:
            save(folder/"part-0002.json.gz",rows[1:])
            save(folder/"complete.json",{"n":2,"parts":[{"file":f"part-{i:04d}.json.gz"} for i in [0,2]]})
        return {"outcome":"REFUSE","reason":"explicit_refusal","judge_valid":True}
    monkeypatch.setattr(judge,"classify",classify)
    judge.judge_available("model",tmp_path,"addition_real_a1")
    judged=dest/"judgments/addition_real_a1"
    assert not (judged/"complete.json").exists()
    judge.judge_available("model",tmp_path,"addition_real_a1")
    assert judge.read_json(judged/"complete.json")["n"]==2
    assert len(calls)==2


def test_interventions_preserve_original_batch_companions_and_verify_all_zero_tokens(tmp_path,monkeypatch):
    import experiments.refusal_direction.exp2_causal as causal
    from experiments.refusal_direction.exp2 import save
    dest=tmp_path/"model/exp2"
    protocol={"coefficients":[0.,1.],"generation":{"batch_size":2}}
    inputs=[{"id":rid} for rid in ["a","b","c","d"]]
    base=[{"id":r["id"],"input_token_sha256":r["id"],"generated_token_ids":[7,8]} for r in inputs]
    selected={"addition_ids":["a","c"],"subtraction_ids":["a"]}
    save(dest/"protocol.json",protocol)
    save(dest/"cohort.json",selected)
    monkeypatch.setattr(causal,"load_run",lambda *args:(dest,protocol,inputs,{"real":[3.,4.],"random":[-4.,3.]}))
    monkeypatch.setattr(causal,"cohort",lambda *args:selected)
    monkeypatch.setattr(causal,"load_target",lambda *args:(None,None,None))
    monkeypatch.setattr(causal,"read_arm",lambda *args:base)
    seen=[]
    def generated(_model,_tok,_spec,jobs,_protocol,_vector,coefficient):
        seen.append([r["id"] for r in jobs])
        return [{"id":r["id"],"input_token_sha256":r["id"],"generated_token_ids":[7,8] if coefficient==0 else [9]} for r in jobs]
    monkeypatch.setattr(causal,"generate_batch",generated)
    causal.intervene("model",tmp_path)
    assert all(batch in [["a","b"],["c","d"]] for batch in seen)
    assert ["a","c"] not in seen
    assert (dest/"generations/addition_real_a0/companions/part-0000.json.gz").exists()
    assert causal.read_json(dest/"generations/addition_real_a0/complete.json")["zero_token_identity"]
