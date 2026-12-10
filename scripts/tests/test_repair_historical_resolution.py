import pytest
from repair_historical_resolution import revise, build

PROMPT = ("Scenario frame: silver vignette / operations analyst. In clause form, consider: "
          "(1) either amber lineP or granite lineQ; (2) if not amber lineP, then meadow lineR; "
          "(3) if not granite lineQ, then meadow lineR. Does this clause set ENTAIL "
          "'meadow lineR'? Answer VALID or INVALID.")


def test_exact_template_repair():
    original = {'instruction':PROMPT, 'response':'VALID -- wrong', 'evidence':'wrong'}
    result = revise(original)
    assert result['instruction'] == PROMPT
    assert result['response'] == 'INVALID'
    assert 'amber lineP=true' in result['evidence']
    assert 'meadow lineR=false' in result['evidence']
    assert original['response'] == 'VALID -- wrong'


@pytest.mark.parametrize('prompt', [PROMPT.replace('if not amber', 'if amber'),
    PROMPT.replace('if not granite', 'if granite'), PROMPT + ' Additional premise: R.',
    PROMPT.replace('either amber', 'either not amber'),
    PROMPT.replace("ENTAIL 'meadow lineR'", "ENTAIL 'granite lineQ'")])
def test_other_semantics_refused(prompt):
    with pytest.raises(ValueError):
        revise({'instruction':prompt, 'response':'VALID -- wrong'})


def test_already_correct_refused():
    with pytest.raises(ValueError):
        revise({'instruction':PROMPT, 'response':'INVALID'})


def test_build_retains_lineage_and_exclusions(tmp_path):
    import json
    row = {'id':'parent', 'domain':'english', 'candidate':{'instruction':PROMPT,
           'response':'VALID -- wrong'}, 'origins':[{'source':'fixture'}]}
    (tmp_path/'historical-inventory.json').write_text(json.dumps([row]))
    (tmp_path/'result.json').write_text(json.dumps({'outcomes':[{'id':'parent','status':'judge_reject'}]}))
    result = build([tmp_path, tmp_path], set())
    assert len(result['records']) == 1
    repaired = result['records'][0]
    assert repaired['parent_id'] == 'parent'
    assert repaired['origins'][0] == row['origins'][0]
    assert repaired['training_eligible'] is False
    with pytest.raises(ValueError): build([tmp_path], {'parent'})
    (tmp_path/'result.json').write_text(json.dumps({'outcomes':[{'id':'parent','status':'judge_uncertain'}]}))
    with pytest.raises(ValueError): build([tmp_path], set())
