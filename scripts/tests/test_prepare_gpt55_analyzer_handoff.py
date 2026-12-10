from pathlib import Path
import prepare_gpt55_analyzer_handoff as workflow

def test_explicit_model_effort_sandbox():
    argv = workflow.command(Path('/tmp/c-models/test'))
    assert argv[argv.index('--model') + 1] == 'gpt-5.5'
    assert 'model_reasoning_effort="low"' in argv
    assert argv[argv.index('--sandbox') + 1] == 'workspace-write'
    assert '--add-dir' not in argv

def test_complete_scope_and_review_findings():
    text = workflow.prompt(Path('/tmp/c-models/test'))
    for expected in ('ALL291', '62 root-blocked', 'exact-mode switch',
                     'uninitialized-array', 'Six original oracle failures remain failures',
                     'production integration are parent-owned'):
        assert expected in text
