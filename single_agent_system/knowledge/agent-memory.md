# Agent Memory and Evaluation

Conversation buffers retain recent turns verbatim but grow quickly. Summaries
reduce context size but can omit detail. Retrieval-based memory searches saved
items relevant to the current request; retrieved items can be stale or incomplete.

Scope memory by user or tenant, store only useful and appropriate information,
and define retention and deletion behavior. Separate task state (such as pending
approval) from persistent user preferences.

Evaluate task success, tool-call accuracy, evidence quality, safety, trajectory
quality, efficiency, and recovery from tool errors. Test missing inputs, invalid
arguments, conflicting sources, unavailable tools, and approval-required actions.
