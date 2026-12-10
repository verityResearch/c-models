import json

from cmsamples_catalog import corpus_records


def test_tier_judge_records_file_by_split_and_category(tmp_path):
    cand = {'target_domain': 'english', 'behavior': 'direct', 'system': 's',
            'turns': [{'role': 'user', 'content': 'Q'}], 'response': 'A'}
    def record(split):
        raw = json.dumps({'partition': split, 'structure_id': 'fam'})
        return {'accepted': True, 'candidate': cand, 'sample_sha256': split,
                'binding': 'b', 'task': {'domain': 'teacher', 'historical_origins': [
                    {'raw_json': raw, 'origin': {'host': 'hp', 'path': '/x/T3V1/english-teacher/train.jsonl',
                                                  'line': 1, 'row_sha256': 'r'}}]}}
    dump = tmp_path / 'd.dump'
    dump.write_text('hdr x\n' + ''.join(json.dumps(record(s)) + '\n' for s in ('train', 'eval')))
    train, ev = corpus_records(dump, None)
    assert train['category'] == 'english-direct' and train['structure_id'] == 'fam'
    assert train['training_eligible'] and not train['independent_evaluation_eligible']
    assert ev['independent_evaluation_eligible'] and not ev['training_eligible']
    assert train['provenance']['tier_source']['tier'] == 'T3V1'
    assert train['provenance']['tier_source']['origin'] == {'row_sha256': 'r'}  # no host, path or line


def test_self_contained_drops_every_source_reference_and_is_idempotent():
    from cmsamples_catalog import self_contained
    prov = {'accepted_commit': 'c', 'tier_source': {'tier': 'T3V1', 'split': 'train', 'binding': 'b',
            'origin': {'host': 'hp', 'path': '/home/x/.logs/T3V1/a.jsonl', 'line': 4, 'row_sha256': 'r'}}}
    clean = self_contained(prov)
    assert clean['tier_source']['origin'] == {'row_sha256': 'r'}
    assert '/home' not in json.dumps(clean) and self_contained(clean) == clean
    assert self_contained({'accepted_commit': 'c'}) == {'accepted_commit': 'c'}


def test_training_card_is_the_exact_chat_the_builder_trains_on():
    from cmsamples_catalog import training_card
    from build_teacher_datasets_from_release import chat, tier_chat
    teacher = {'target_domain': 'english', 'behavior': 'direct', 'system': 's',
               'turns': [{'role': 'user', 'content': 'Q'}], 'response': 'A'}
    card = training_card('teacher', teacher, training=True)
    assert (card['messages'], card['target_turn_indices']) == tier_chat('teacher', teacher)
    assert card['use'] == 'train' and card['schema'] == 'cmsamples-training-card/1'
    english = {'instruction': 'Q', 'response': 'A'}
    card = training_card('english', english, training=False)
    assert card['messages'] == chat('english', english) and card['use'] == 'evaluation_only'
    assert card['target_turn_indices'] == [2]


def test_code_verified_rows_carry_their_own_status(tmp_path):
    cand = {'target_domain': 'english', 'behavior': 'direct', 'system': 's',
            'turns': [{'role': 'user', 'content': 'Q'}], 'response': 'A'}
    raw = json.dumps({'partition': 'train', 'structure_id': 'fam'})
    rec = {'accepted': True, 'acceptance': 'code_verified', 'candidate': cand, 'sample_sha256': 'x', 'binding': 'b',
           'task': {'domain': 'teacher', 'historical_origins': [
               {'raw_json': raw, 'origin': {'host': 'hp', 'path': '/x/T3V2/english-teacher/train.jsonl', 'line': 1,
                                            'row_sha256': 'r'}}]}}
    dump = tmp_path / 'd.dump'
    dump.write_text('hdr x\n' + json.dumps(rec) + '\n')
    (out,) = corpus_records(dump, None)
    assert out['status'].startswith('code-verified tier row') and out['provenance']['tier_source']['tier'] == 'T3V2'


def test_normalized_response_collapses_numbers_case_and_whitespace():
    from build_teacher_datasets_from_release import normalized_response
    a = [{"content": "I cannot finish:  the modulus for step 2 is NOT stated."}]
    b = [{"content": "i cannot finish: the modulus for step 7 is not stated."}]
    c = [{"content": "I cannot finish: the multiplier for step 2 is not stated."}]
    assert normalized_response(a, [0]) == normalized_response(b, [0]) != normalized_response(c, [0])


def test_problem_key_groups_twins_and_renamings_but_not_different_constants():
    from build_teacher_datasets_from_release import problem_key, JSON_ASK_LINES
    def msgs(src, tail="\n\nWhat does f_1(S) return for seed S=3? Trace without running.\n"):
        return [{"role": "system", "content": "s"}, {"role": "user", "content": src + tail}]
    a = problem_key(msgs("int f_1(int s){ return s * 5 - 3; }"))
    b = problem_key(msgs("int f_7(int s){ return s * 5 - 3; }", "\n\nWhat does f_7(S) return for seed S=-9? Trace without running.\n"))
    c = problem_key(msgs("int f_1(int s){ return s * 4 - 3; }"))
    asked = problem_key([{"role": "user", "content": "Implement f_1: build the list ((not stated))+1. " + JSON_ASK_LINES[0]}])
    plain = problem_key([{"role": "user", "content": "Implement f_1: build the list ((not stated))+1."}])
    assert a == b and a != c and asked == plain


def test_near_duplicate_report_flags_digit_only_and_high_jaccard_copies():
    from build_teacher_datasets_from_release import near_duplicate_report
    def row(i, user, asst):
        return {"id": i, "messages": [{"role": "user", "content": user}, {"role": "assistant", "content": asst}], "target_turn_indices": [1]}
    train = [row("t1", "Report the sum of the list 3 4 5 after rotating it by 2 positions to the left side", "Final: 12"),
             row("t2", "A completely different question about syllogisms and quantifiers in English text", "Yes")]
    evals = [row("e1", "Report the sum of the list 7 8 9 after rotating it by 6 positions to the left side", "Final: 24"),
             row("e2", "Name the capital of France and describe its river in two sentences", "Paris")]
    rep = near_duplicate_report(train, evals)
    assert rep["eval_rows_flagged"] == 1 and rep["flagged"][0]["id"] == "e1" and rep["flagged"][0]["digits_blanked_exact"]


def test_problem_key_normalises_before_stripping_suffixes_and_handles_digit_stems():
    from build_teacher_datasets_from_release import problem_key, JSON_ASK_LINES
    base = "Implement f_1: build the list ((not stated))+1."
    assert problem_key([{"role": "user", "content": base + "  " + JSON_ASK_LINES[0].upper()}]) == problem_key([{"role": "user", "content": base}])
    assert problem_key([{"role": "user", "content": base + "\nANSWER IN JSON WITH THE KEYS MISSING AND NEXT_ACTION."}]) == problem_key([{"role": "user", "content": base}])
    a = problem_key([{"role": "user", "content": "static int wl1_20(int a) { return a % 31; }"}])
    b = problem_key([{"role": "user", "content": "static int wl1_75(int a) { return a % 31; }"}])
    c = problem_key([{"role": "user", "content": "static int wl1_75(int a) { return a % 29; }"}])
    assert a == b and a != c


def test_problem_key_cuts_the_question_line_after_normalising_it():
    from build_teacher_datasets_from_release import problem_key
    src = "int f_1(int s) { return s % 7; }"
    a = problem_key([{"role": "user", "content": src + "\n\nWhat does f_1(S) return for seed S=3? Trace without running.\n"}])
    b = problem_key([{"role": "user", "content": src + "\n \n  WHAT   DOES f_1(S) return for seed S=9? trace without running."}])
    assert a == b


def test_train_near_duplicate_report_clusters_renamings_and_leaves_distinct_rows():
    from build_teacher_datasets_from_release import train_near_duplicate_report
    def row(text):
        return {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "x"}]}
    base = "implement the function that reduces the seed modulo {} then builds a bounded list and returns the checksum of its values"
    rows = [row(base.format(n)) for n in (53, 54, 55)] + [row("explain why every syllogism with two negative premises proves nothing about the middle term")]
    rep = train_near_duplicate_report(rows)
    assert rep["clusters"] == 1 and rep["rows_in_clusters"] == 3 and rep["largest_cluster"] == 3
    assert train_near_duplicate_report(rows[3:])["clusters"] == 0


def test_select_extra_rows_hits_share_caps_roles_and_drops_base_collisions(tmp_path):
    import json
    from build_teacher_datasets_from_release import select_extra_rows, problem_key
    d = tmp_path / "T1V2" / "strict-c-teacher"; d.mkdir(parents=True)
    rows = []
    for role, n in (("iclar_modulus", 60), ("iclar_depth", 20), ("iclar_threshold", 20), ("iclar_item_count", 20)):
        for i in range(n):
            rows.append({"id": f"{role}-{i}", "family": role, "target_turn_indices": [2],
                         "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"{role} unique prompt number {i} {role}"},
                                  {"role": "assistant", "content": f"answer {role} {i}"}]})
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    taken = {problem_key(rows[0]["messages"])}
    chosen, rep = select_extra_rows(tmp_path, 88, 0.12, 0.25, taken)   # 12 of 100 rows
    assert rep["wanted"] == 12 and rep["added"] == 12 and rep["problem_key_collisions_with_base"] == 1
    assert max(rep["by_role"].values()) <= rep["role_cap_rows"] == 3
    assert select_extra_rows(tmp_path, 88, 0.12, 0.25, taken)[0] == chosen


def test_extra_rows_count_into_the_joint_response_cap(tmp_path):
    import json
    from build_teacher_datasets_from_release import select_extra_rows, normalized_response
    d = tmp_path / "T1V2" / "strict-c-teacher"; d.mkdir(parents=True)
    rows = []
    for i in range(30):    # all thirty share one answer text; only the prompt differs
        rows.append({"id": f"r{i:02d}", "family": "iclar_modulus", "target_turn_indices": [2],
                     "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": f"unique prompt number {i} here"},
                                  {"role": "assistant", "content": "I cannot implement f_9 yet: the modulus is not stated."}]})
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    key = ("strict-c-clarification", normalized_response(rows[0]["messages"], [2]))
    responses = {key: 17}          # the signed base already holds 17 copies of this response
    import collections
    chosen, rep = select_extra_rows(tmp_path, 70, 0.30, 1.0, set(), collections.Counter(responses), 20)
    assert len(chosen) == 3 and rep["skipped_by_response_cap"] == 27


def test_extra_rows_count_into_the_joint_problem_cap(tmp_path):
    import collections, json
    from build_teacher_datasets_from_release import select_extra_rows, problem_key
    d = tmp_path / "T1V2" / "strict-c-teacher"; d.mkdir(parents=True)
    rows = [{"id": f"p{i:02d}", "family": "f", "target_turn_indices": [2],
             "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "Implement the same problem text for every row of this test."},
                          {"role": "assistant", "content": f"distinct answer number {chr(97 + i)}{chr(110 + i)}"}]} for i in range(12)]
    (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    chosen, rep = select_extra_rows(tmp_path, 40, 0.5, 1.0, set(), problems=collections.Counter(), problem_cap=6)
    assert len(chosen) == 6 and rep["problem_key_collisions_with_base"] == 6
