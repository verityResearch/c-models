from pathlib import Path
import run_fable_analyzer_repair as workflow

def test_explicit_fable_low_no_delegation_or_fallback():
    argv = workflow.command(Path('/tmp/c-models/fixture'))
    assert argv[argv.index('--model') + 1] == 'fable'
    assert argv[argv.index('--effort') + 1] == 'low'
    assert '--fallback-model' not in argv
    assert 'Agent' in argv[argv.index('--disallowedTools') + 1]

def test_review_has_no_write_tools():
    argv = workflow.command(Path('/tmp/c-models/fixture'), review=True)
    tools = argv[argv.index('--tools') + 1].split(',')
    assert 'Edit' not in tools and 'Write' not in tools

def test_prompt_retains_all_cases_and_no_admission():
    text = workflow.prompt(Path('/tmp/c-models/fixture'))
    assert 'all291' in text and 'True oracle failures remain failures' in text
    assert 'Native qualification remains parent-owned' in text
    assert 'UNREVIEWED partial work' in text
