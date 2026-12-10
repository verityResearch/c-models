"""Default teacher-generated English topic registry.

Keep this surface focused on formal and C-adjacent technical reasoning. Broader
semantic-judge research belongs behind an explicit opt-in, not in this default
tree where topics can be mistaken for oracle-backed structural diversity.
"""

from typing import List

TOPIC_TREE = {
    "Formal Logic": [
        "Syllogisms and Deductive Reasoning",
        "Inductive vs Abductive Reasoning",
        "Logical Fallacies (e.g., Ad Hominem, Straw Man)",
        "Boolean Logic and Truth Tables",
        "Boolean Equivalence and De Morgan Laws",
        "Quantifier Scope and Alternation",
        "Resolution and Clause Entailment",
        "Witnesses and Quantifier Scope",
        "Propositional Logic in Natural Language"
    ],
    "C Logic & Reasoning": [
        "Proving the safety of a pointer arithmetic operation",
        "Reasoning about memory-aliasing in C11",
        "Logical breakdown of a potential race condition",
        "Formalizing preconditions for a systems-level API",
        "Analyzing the edge-cases of custom free() implementations"
    ],
    "C Semantic Meaning": [
        "Explaining 'Undefined Behavior' to a novice dev",
        "Translating a technical RFC into a C implementation plan",
        "Deconstructing the semantic intent of a complex struct union",
        "Reasoning about 'Sequence Points' in C logical expressions",
        "Semantic analysis of opaque pointer abstraction patterns"
    ],
    "Technical C Documentation": [
        "Writing ISO C11 Compliant Specs",
        "Explaining Pointer Aliasing Simply",
        "Documenting C11 Memory Barriers",
        "Writing Secure C API Manuals",
        "Summarizing Kernel Logic in English",
        "Drafting a SEI CERT compliant memory ownership guide",
        "Writing rigorous READMEs for C systems libraries",
        "Documenting a complex lock-free data structure",
        "Summarizing a 1,000-line kernel module in plain English",
        "Explaining side-effects of an asynchronous signal handler"
    ],
    "C Troubleshooting Reports": [
        "Drafting a root-cause analysis for a use-after-free bug",
        "Explaining the logic of a complex Valgrind trace",
        "Writing a bug report for a compiler optimization error",
        "Documenting the fix for a subtle memory alignment bug",
        "Logic-based troubleshooting for a distributed IPC deadlock"
    ],
    "C Architectural Design Docs": [
        "High-level design for a custom C11 JIT compiler",
        "Planning the semantic layout of a micro-kernel's VFS",
        "Architecting a zero-copy packet processing framework",
        "Logic-based design of a hardware abstraction layer (HAL)",
        "Blueprint for a pluggable file-system architecture"
    ],
    "Adversarial Code Interrogation": [
        "Identifying 'Impossible States' in complex C state-machines",
        "Finding hidden architectural assumptions in legacy APIs",
        "Critiquing C design trade-offs (Cache vs O-complexity)",
        "Interrogating the logical coverage of a testbench",
        "Reasoning about 'Logical Gaps' in memory-ownership models"
    ],
    "Technical Persuasion & Synthesis": [
        "Formalizing vague human RFCs into rigorous C specs",
        "Persuasive justification for complex architectural changes",
        "Translating ambiguous 'Business Logic' into strict logic gates",
        "Drafting 'Self-Documenting' logic traces for systems code",
        "Refining abstract system requirements into hardware-aware C"
    ],
    "Architectural Diplomacy": [
        "Proving the superiority of a specific design pattern using logic",
        "Arguing for technical debt repayment in systems C",
        "Justifying the move from standard to lock-free structures",
        "Refuting incorrect architectural assumptions with evidence",
        "Building consensus for multi-disciplinary C systems"
    ],
    "Pedagogy & Mentorship": [
        "Explaining a complex memory corruption to a junior dev",
        "Writing post-mortems for systems-level logical failures",
        "Developing tutorials for strict C11 standard adoption",
        "Summarizing high-level C design principles for non-technical stakeholders",
        "Mentoring on the philosophy of the C memory model"
    ],
    "Modal & Epistemic Logic": [
        "Necessity vs possibility (alethic modality)",
        "Knowledge vs belief operators (epistemic logic)",
        "Multi-agent reasoning about what others know",
        "Reasoning under uncertainty and incomplete information",
        "Counterfactual conditionals (if it had been the case that...)",
        "Normal Modal Axiom Recognition"
    ],
    "Probabilistic & Causal Reasoning": [
        "Exact Rational Probability Calculations",
        "Bayesian updating and base-rate reasoning in natural language",
        "Distinguishing correlation from causation",
        "Conditional probability and the conjunction fallacy",
        "Counterfactual (but-for) causal analysis",
        "Calibrating confidence to evidence strength"
    ],
    # --- Decidable reasoning: tasks whose answer bottoms out in a checkable result ---
    "Natural-Language to Formal Logic": [
        "Finite Monadic Predicate Entailment",
        "Finite Set Algebra Identities",
        "Finite Relation Algebra Identities",
        "Finite Binary-Predicate Entailment",
        "Translating categorical statements into quantified FOL",
        "Encoding conditionals as propositional implications",
        "Constructing truth tables to test propositional validity",
        "Formalizing 'only if', 'unless', and 'neither-nor'",
        "Refuting an invalid syllogism with a formal counterexample"
    ],
    "Quantitative & Arithmetic Reasoning": [
        "Multi-step arithmetic word problems",
        "Rate, ratio, and proportion reasoning",
        "Single-unknown algebraic word problems",
        "Combinatorics and counting problems",
        "Unit conversion and dimensional analysis",
        "Percentage, interest, and growth calculations"
    ],
    "Program Behavior in English": [
        "Explaining the exact output of a short C program",
        "Describing the side effects of a pointer mutation in prose",
        "Narrating the control flow of a recursive function",
        "Explaining in plain English why a snippet is undefined behavior",
        "Predicting and justifying a struct's memory layout"
    ]
}

def get_all_topics() -> List[str]:
    """Flattens the topic tree into a list of specific topic strings."""
    topics = []
    for category, subtopics in TOPIC_TREE.items():
        for sub in subtopics:
            topics.append(f"{category}: {sub}")
    return topics
