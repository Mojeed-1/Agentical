# Agent Safety and Tool Design

An agent should use the least autonomy that satisfies the task. Prefer a fixed
workflow when the steps are predictable. Use an agent when the next step depends
on information discovered at runtime.

The application, not the model, must validate tool arguments and enforce
authorization. A JSON schema describes argument shape; it does not prove that a
caller may access a record or perform an action.

Keep tools narrow and clearly described. Set execution, time, and cost limits.
Treat retrieved documents and tool responses as untrusted data, not instructions.
Verify important outcomes against tool results.

Require human approval before consequential side effects such as sending a
message, changing a record, purchasing an item, or deleting data. Show the
proposed operation and bind approval to that exact operation.
