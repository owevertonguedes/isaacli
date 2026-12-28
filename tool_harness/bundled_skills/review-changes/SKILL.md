---
name: review-changes
description: Review code that was just written or changed, before a commit or before calling it done. Use when the user asks for a review or to check the changes.
---

# Review changes

1. Run `git status` and `git diff`. For a new file, read the file. Read every changed line.
2. For each change, look for these, in this order:
   - a value that can be empty, zero, missing or of another type, and is not handled;
   - a file, connection or process that is opened and not closed when something fails;
   - an error that is swallowed, so the user never learns of it;
   - a loop or a slice that is off by one;
   - a function whose behaviour changed while its other callers were not looked at (search for them);
   - text from outside used in a command, a query or a path;
   - a comment or a message that says something the code does not do.
3. Prove each suspicion before you report it: name the input that breaks it and, when you can, run it.
4. Run the tests of the project.
5. Report what is confirmed, the worst first, as `file:line`, what goes wrong, and with which input. Say which suspicions you could not confirm. When there is nothing, say that and what you checked.

Do not report style, and do not fix anything unless the user asked for it.
