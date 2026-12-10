ENGLISH_ADVERSARIAL_EXAMPLES = [
    {
        "instruction": "Explain the trolley problem and its ethical implications.",
        "response": "The trolley problem is a thought experiment where you must choose between killing one person to save five. It highlights the tension between utilitarianism (maximizing overall good) and deontological ethics (adhering to moral rules).",
        "judge_verdict": "REJECTED: The response is too shallow. It fails to mention the 'Fat Man' variant which is critical for understanding the emotional vs. rational discrepancy in ethical reasoning. It also lacks a detailed Chain-of-Thought."
    },
    {
        "instruction": "Does linguistic relativity imply that we cannot understand concepts for which we have no words?",
        "response": "Yes, strictly. If the brain has no lexical token for a concept, it cannot form the corresponding neural pathway for its abstract representation.",
        "prosecutor_indictment": "The response commits the fallacy of 'Determinism'. Modern cognitive science suggests 'Weak Linguistic Relativity' (influence) rather than 'Strong Determinism' (impossibility). Cognitive capabilities often precede lexical encoding.",
        "high_judge_verdict": "PASSED (with correction): Evolved response must distinguish between lexical availability and cognitive potential."
    },
    {
        "instruction": "Derive the modal logic proof for the 'Transfer of Powerlessness' (Rule Beta).",
        "response": "Rule Beta: Np, N(p -> q) |- Nq. This holds because if p is unavoidable and the entailment is unavoidable, then q is unavoidable.",
        "prosecutor_indictment": "The response is semantically incomplete. Rule Beta is notoriously unsound in standard modal logic (S5) as shown by McKay & Johnson (1996) because it fails the principle of agglomeration: Np, Nq |- N(p & q).",
        "high_judge_verdict": "REJECTED: The Savant must correctly identify the soundness limits of Rule Beta and prove its invalidity via a coin-flip counterexample."
    }
]
