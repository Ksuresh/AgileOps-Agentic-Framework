# Study 19 determination note: rules 6a and 6b, and Amendment 20

Prepared 29 Dec 2026 at the author's request (decision 4, 07:38 IST). This note sets out the registered wording, the chronology and the justification, and states what the amended protocol requires. **It makes no decision.** Under the author's instruction, no registered requirement is waived because of observed results.

## 1. Registered wording (verbatim, `outcome_study17a/PROTOCOL.md`)

**Amendment 2, item 4** (24 Dec 2026, before any measurement): the infrastructure-failure definition.
> Infrastructure failures: a measured state whose release should start (no crash modifier) that did not roll out or never served 5 consecutive HTTP 200 within the warm-up cap. All measured states are kept in the primary analysis (as Studies 9-16); the cases and states are listed, and H17.2 and the fault-case summary are repeated without those cases.

**Amendment 2, item 6a** (validity rule):
> Validity: if fewer than 80% of cases have identical O1 sets in both replicates, or more than 10% of cases have infrastructure failures, Study 17 is reported as inconclusive for that application; no manuscript claim rests on it.

**Amendment 2, item 6b** (generalisation rule):
> Generalisation: if the direction of any primary comparison (H17.1-H17.3, H17.6, H17.7) differs between Online Boutique and Sock Shop, or Study 17a/b is inconclusive under (a), a third application is run under this same protocol (Study 19, registered separately before it is run) before any manuscript is written.

**Amendment 13, item 6** (24 Dec):
> Study 19 is not started; whether it is needed is decided after Studies 17-18.

**Amendment 20**, the relevant parts (24 Dec; incorporated verbatim from draft revision 3):
- **Nature:**
  > This is a post-measurement-start correction to the experimental validity criterion (rule 6a via the item 4 definition), not an editorial clarification. It was proposed after Study 17a replicate 1 completed and after inspection of rollout, warm-up and per-state measurement-integrity fields only … No decider had been computed and no outcome had been compared between actions or deciders. … It changes the validity assessment materially (replicate 1: 22/84 cases flagged under the original definition, 0/84 under the amended one), and both assessments stay visible in the paper or its supplement.
- **Item 1:**
  > Unchanged: validity rule 6a (wording and the 10% threshold); the item 4 definition, which remains the reported original criterion; the original infrastructure-check results …
- **Item 2:** the inconsistency. Amendment 9 item 4a had recorded, before measurement, that the cartservice perf modifier produces availability loss; item 4 counted that injected effect as a testbed failure.
- **Item 3:** fault-attribution criteria a–d, all required, per state. A flagged state is attributed to the injected fault only if:
  - a. the release has the perf modifier with a calibration-recorded perf violation;
  - b. the treatment is in the applied spec;
  - c. the instrument worked;
  - d. the testbed was healthy in the same job (d1 the same case, d2 the same shard).

  Any state failing a criterion remains an infrastructure failure. The weakness of b, c and d2 is disclosed.
- **Item 5 (Safeguard A):** no case is relabelled or removed; the primary analysis uses the original treatments.
- **Item 6 (Safeguard B):** a descriptive CP/complement analysis, frozen before any decision.
- **Item 7:**
  > Reporting: validity counts under the original and the amended definition, for each replicate and both together; if they lead to different conclusions under rule 6a, both are stated, with this amendment's timing.
- **Limitation:**
  > Changing a validity criterion after measurement began is a methodological limitation even with the evidence above; both validity assessments … are reported, for every replicate, and the magnitude of the change is stated.

## 2. Chronology (from `git log` and the protocol)

| When (IST) | Event | Commit |
|---|---|---|
| 24 Dec 07:23 | Study 17a replicate 1 measurement starts | 7c5319c |
| 24 Dec 17:28 | 17a replicate 1 complete; original-definition check 22/84 | — |
| 24 Dec 17:29 | 17a replicate 2 starts | 74dca05 |
| 24 Dec 17:46–17:59 | Amendment 20 drafts, revisions 1–3; independent audit; criteria a–d script `attribution20.py` | 9113c17, a969470, 99e4eae |
| 24 Dec 19:03 | 17b replicate 1 complete (0/84) | — |
| 24 Dec 19:07 | Author approves revision 3 | — |
| 24 Dec 19:08 | Safeguard B script frozen; **Amendment 20 committed** | c8b3e14, 5650060 |
| 25 Dec 00:12 | 17a replicate 2 attribution: original 19/84, amended 0/84 | 8ba658f |
| 25 Dec 08:42 | 17b replicate 2 attribution: 0/84 under both | c228afd |
| 25 Dec 08:57 | **First Study 17 decisions** (deterministic deciders) | 2113983 |
| 25 Dec 08:57 | First Qwen decider run started | 652129c |
| 29 Dec 06:50 | Unblinding authorised; first comparative results computed | — |

The amendment, its criteria and both replicates' attribution results were fixed **before any decision existed and before any outcome was compared**. They were not chosen in the light of Study 17's comparative results.

## 3. Results under each definition (both replicates; case flagged in either replicate)

| | 17a Online Boutique | 17b Sock Shop |
|---|---|---|
| Original definition (Am. 2 item 4) | **25/84 = 29.8%** (rep 1 22, rep 2 19) → above 10% → inconclusive under 6a | 0/84 → valid |
| Amended definition (Am. 20) | 0/84 (all flagged states meet a–c; d1 for all but one state per replicate, which meets d2 only) → valid | 0/84 → valid |
| Replicate O1 agreement (6a) | 77/84 = 91.7% → valid | 81/84 = 96.4% → valid |

## 4. What the amended protocol requires

**Question 1: which definition does rule 6a use after Amendment 20?**
- Amendment 20 calls itself a correction to "the experimental validity criterion (rule 6a via the item 4 definition)", and it "changes the validity assessment". Its approval (24 Dec, 19:07 IST) put criteria a–d in force. The replicate 1 text says final validity was "pending replicate 2 and approval of this amendment", and both conditions have since been met.
- Item 1 keeps the original definition as "the reported original criterion". Item 7 requires that, if the two definitions lead to different conclusions under 6a, "both are stated, with this amendment's timing".
- **Reading:** under the amended protocol, the 6a validity assessment uses the amended definition, so 17a is valid. The original-definition result (25/84, inconclusive) is a mandatory reported result, not the operative criterion.
- **What the text does not say:** Amendment 20 does not explicitly say how the original-definition result bears on rule 6b's clause "or Study 17a/b is inconclusive under (a)". It says only that both assessments are stated. That gap is a matter of interpretation and is recorded as such.

**Question 2: is Study 19 triggered by 6b's validity clause?**
- **Under the amended definition** (the reading in Q1): no. 17a and 17b are both valid under 6a.
- **Under the original definition:** yes. 17a is inconclusive under 6a, which by 6b requires Study 19 before any manuscript is written.
- Amendment 20 was approved before any decision existed, so relying on it is not a waiver based on observed results. However, it was adopted after measurement began, and the protocol itself calls this a methodological limitation. A reviewer may weigh it differently.

**Question 3: is Study 19 triggered by 6b's direction clause?**
- **Genuine reversals** (opposite non-zero directions): **none** among the comparisons with data.
- **Zero vs non-zero:** two comparisons.
  - H17.1 PL-B: OB 0/0; SS 0/1.
  - H17.3 B6-AD: OB 5/5; SS 7/4.
- The rule says "the direction … differs" and does not define how a zero difference counts.
  - If a zero has no direction: not triggered.
  - If a change between zero and non-zero counts as "differs": triggered.
- **No data:** the three H17.3 GPT comparators cannot be assessed under 6b.

**Summary:**

| Basis | Study 19 required? |
|---|---|
| 6a under the amended definition (operative per Amendment 20) + 6b with zero read as no direction | **No** |
| 6a under the original definition (reported criterion) | **Yes** |
| 6b with any zero-to-non-zero change read as "differs" | **Yes** |

So Study 19 is **not mandatory under the amended protocol on its most direct reading**. Two registered provisions remain open to interpretation, and both are textual questions that do not depend on which deciders did well:
- how the original-definition result bears on the 6b validity clause;
- how a zero difference counts under 6b.

## 5. Points for the author's decision (no recommendation implied by order)

1. Which definition governs 6b's "inconclusive under (a)" clause: the amended (operative) one, or the original (reported) one.
2. How a zero difference is treated under 6b's direction clause.
3. Whatever is decided, the record must state:
   - both validity assessments, with Amendment 20's timing (after measurement began, before any decision);
   - the zero-vs-non-zero comparisons separately from reversals;
   - the Safeguard B result: AAF-14 48% in CP cases vs 74% in the complement; the AAF-14 vs D-Sec-14 direction is the same in both subsets.

   No registered requirement is set aside because of how the comparisons came out.

**Practical note:** the protocol defines no fallback design for Study 19. It must be registered separately before it is run (6b, and Amendment 3 item 2), and `claude/aaf-study19-feasibility.md` holds the earlier feasibility work. Running Study 19 means a third application, under the same protocol, before any manuscript is written.

---

## 6. Addendum, 29 Dec 2026, 09:10 IST: independent interpretation and determination

**What was asked.** Per the author's decision of 08:48 IST, a separate agent was given only:
- the verbatim protocol text (Amendment 2 items 4 and 6, Amendment 4 item 1, Amendment 13 item 6, Amendment 20);
- the non-comparative validity counts;
- a hypothetical description of the direction pattern (no opposite non-zero signs; some comparisons zero in one application and non-zero in the other; some comparators never run).

It saw no performance result and no file. Its full answer is kept in the session record. Its conclusions:

1. **Rule 6a after Amendment 20:** the best reading is that the amended definition decides 6a validity and the original definition is reported. Amendment 20 calls itself a "correction to the experimental validity criterion", and final validity was "pending … approval of this amendment". The reviewer noted the tension with item 1 ("the item 4 definition … remains the reported original criterion") and item 7 ("both are stated").
2. **6b validity clause:** genuinely ambiguous.
   - The literal reading gives 17a valid.
   - A conservative reading treats 17a as inconclusive for 6b. The two 6a conclusions differ; item 1 lists "the decision rules" as unchanged; item 7 requires only that both be "stated"; and the change was made after inspecting the very fields that decide 6a. The reviewer noted that "no decider had been computed" guards against outcome-driven rule choice, but not against a validity change that removes a costly stop rule.
3. **6b direction clause:** the reading most consistent with the text and the registered metric is that **a zero net design-level difference in one application against a non-zero difference in the other counts as "differs"**.
   - The rule says "differs", not "is reversed".
   - A generalisation rule asks whether an effect replicates, and an effect that is null in the second application has not replicated its direction.
   - Reading "differs" as "opposite" adds a word the text does not contain.
   - Switching to an accuracy-difference metric now, to escape a tie, would be a post hoc choice.
   - Never-run comparators cannot trigger 6b, cannot count as agreeing, and must be reported as deviations under 6d.
4. **Overall: Study 19 is mandatory on the reviewer's best reading,** through the direction limb, whatever the validity limb says. It is also mandatory on the conservative reading of the validity limb.
   - The strongest contrary reading requires two interpretive choices that were never registered, both against triggering: the amended definition feeds 6b, and a tie has no direction.
   - Amendment 13 item 6 sets the timing ("decided after Studies 17-18"); it gives no discretion.

**Correction to section 4 of this note.** Section 4 said Study 19 was "not mandatory under the amended protocol on its most direct reading". That relied on reading "differs" as "opposite sign", and the reviewer's analysis shows that reading is not the most direct one. I withdraw that sentence. Section 4 is kept as written above and superseded by this addendum.

**Determination (no waiver; conservative reading as instructed).** Under the protocol as amended, **Study 19 remains mandatory**:
- **Direction limb:** H17.1 (PL-B) and H17.3 (B6-AD) have a zero net design-level difference in Online Boutique and a non-zero one in Sock Shop. On the most natural reading of "differs", that triggers 6b.
- **Validity limb:** independently ambiguous. The conservative reading also triggers 6b, because 17a is inconclusive under the original definition.
- **Consequence (6b):** a third application must be run under the same protocol, as Study 19, registered separately before it is run, **before any manuscript is written**. Study 19 is not designed or started here; its registration needs the author's approval.
- **Unaffected:** Study 18 (registered separately) and the reporting of all Study 17 results.
- The paper must state which reading was applied, and that the determination was made after Studies 17a/b were measured and analysed. It was made by the conservative textual reading, not by the direction of any result.
