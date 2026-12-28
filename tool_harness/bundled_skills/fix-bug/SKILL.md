---
name: fix-bug
description: Find and fix a defect. Use when a test fails, a program crashes or gives a wrong result, or the user says something does not work.
---

# Fix a bug

1. **See it fail.** Run the failing test or command and read the whole message. If there is none, write the smallest one that shows the problem. Do not change code before this.
2. **Find where the wrong value is born.** Start at the line in the message and read backwards: who calls it, with what. Read the real code, do not guess from names. The line that crashes is often not the line that is wrong.
3. **Say the cause in one sentence** that explains everything you saw. If something is left unexplained, go back to step 2.
4. **Fix the cause, once.** Look for other callers of the function you are about to change. One fix in the shared function is better than a guard in each caller. Do not rewrite what is not broken, and never change a test only to make it pass.
5. **Run it again**, first the test that failed, then the others.
6. Tell the user the cause, what you changed and the result of the run. If it still fails, say so.

Two attempts failed? The cause is not what you think. Undo them and go back to step 2 with a new idea.
