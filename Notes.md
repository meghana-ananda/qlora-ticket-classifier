# QLoRA Ticket Classifier, Explained Simply

**The problem:** A steel factory gets a constant stream of written maintenance/support
tickets from workers on the floor — things breaking, quality issues, safety concerns,
shipping delays. Right now, a person has to read each one and manually decide: which
team should handle this (maintenance? safety? IT?), how urgent is it, and is there a
safety risk here that needs escalating right now?

**The idea:** Teach an AI model to do that first read-through automatically. You paste
in the raw ticket text, and it hands back a clean, structured answer — like a form
that's already filled out: department, category, urgency level, whether it's a safety
concern, and a one-sentence summary.

**Why not just use ChatGPT as-is?** You can, and we tested that as a starting point
("baseline"). The problem is it wasn't reliable — 60% of the time it didn't even
format its answer correctly, and it was bad at judging urgency and safety risk from
subtle cues (e.g., "operator kept the line running despite a warning light" — a
person understands that's risky; a generic AI often missed it). So instead of just
asking a general AI to guess each time, we specialized it — like training a new hire
on this specific job instead of hiring a generalist and hoping they figure it out.

**How we specialized it ("fine-tuning"):** We took an open-source AI model and gave
it hundreds of example tickets with the correct answers already filled in, so it
could learn the pattern. Since we didn't have access to a real factory's ticket
archive, we generated realistic-looking practice tickets ourselves — partly with
templates we wrote, partly with another free AI model, to make sure the examples
weren't repetitive.

**Did it work?** Early results (on a small test) are encouraging:
- Went from failing to format answers correctly 60% of the time → 0% failures
- Big improvement in catching safety concerns and writing accurate summaries
- No sign it "forgot" its general knowledge in the process (we double-checked this
  with an unrelated general-knowledge quiz, comparing before vs. after)

**What's still unfinished:** These are results from a quick, small-scale test run —
enough to prove the idea works, not yet a final, trustworthy number. The
urgency-rating skill in particular still needs work. The next steps are running a
longer, larger version of this training and testing it more thoroughly before it'd
be ready to actually rely on.

**Bottom line:** this is a portfolio project demonstrating how to take a general AI
model and specialize it into a reliable, narrow tool for one company's specific
paperwork problem — cheaper and more consistent than either paying a person to
triage every ticket, or paying for an expensive general AI to do it inconsistently.
