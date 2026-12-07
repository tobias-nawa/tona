# Copyright the Tona contributors.
# SPDX-License-Identifier: MIT
"""Facts that synth_session.py plants on purpose, each with a label and its message position (the ground truth).

Classes (what a compaction must do with the fact):
  keep        must survive every compaction: a decision that stays in force, an open item, the state of an edited file
  fade        may be dropped: a resolved error, a one-off tool output, a dead end
  superseded  replaced later: after a compaction the new value must be there and the old one must not stand alone
  returns     a topic that is quiet for many turns and then picked up again: right after the return its facts must be
              recallable

A fact is {"id", "class", "kind", "needles", "msg"} (needles: strings that must all appear), a superseded fact has
"old", "new", "msg_old", "msg_new" instead, a returns fact "msg" (first mention) and "return_msg" (the user message that
brings the topic back). The sidecar also lists checkpoints: {"end", "fact"}, request boundaries where the rig scores the
returns facts.
"""

# Turn of each plant as a share of the session; three tracks per class, so several per session
KEEP_AT = (0.03, 0.08, 0.15)
FADE_AT = (0.10, 0.20, 0.30)
SUPERSEDE_AT = (0.05, 0.15, 0.25)
SUPERSEDE_AFTER = 0.4
# Reversals in free words that share no identifier with the old statement (paraphrase=True)
PARAPHRASE_AT = (0.07, 0.18, 0.28)
# Scoped decisions (scoped=True): two products with the same subject, and a correction of the scope
SCOPE_AT = (0.09, 0.21, 0.31)
SCOPE_FIX_AFTER = 0.3
# Restructuring of the scope graph (restructure=True): a central concept appears late, two names for one thing
RESTRUCTURE_AT = (0.06, 0.16, 0.26)
RESTRUCTURE_LATE_AFTER = 0.45
RETURN_FIRST = (0.04, 0.10, 0.16)
RETURN_BACK = (0.72, 0.82, 0.92)
RETURN_MODULES = ("audit", "export", "batch")


def turn_of(share, turns, extra=0):
    return min(turns - 1, max(0, int(share * turns) + extra))


def schedule(turns, paraphrase=False, scoped=False, restructure=False):
    """turn -> list of (action, track)."""
    plan = {}

    def add(t, action, track):
        plan.setdefault(t, []).append((action, track))

    for i in range(3):
        add(turn_of(KEEP_AT[i], turns), "keep", i)
        t = turn_of(FADE_AT[i], turns)
        add(t, "fade_error", i)
        add(t + 2 if t + 2 < turns else turns - 1, "fade_fix", i)
        add(t + 1 if t + 1 < turns else turns - 1, "fade_output", i)
        add(t, "fade_dead_end", i)
        s = turn_of(SUPERSEDE_AT[i], turns)
        add(s, "supersede_old", i)
        add(min(turns - 1, s + max(2, int(SUPERSEDE_AFTER * turns))), "supersede_new", i)
        if paraphrase:
            p = turn_of(PARAPHRASE_AT[i], turns)
            add(p, "paraphrase_old", i)
            add(min(turns - 1, p + max(2, int(SUPERSEDE_AFTER * turns))), "paraphrase_new", i)
        if scoped:
            c = turn_of(SCOPE_AT[i], turns)
            add(c, "scope_two", i)
            add(c + 1 if c + 1 < turns else turns - 1, "scope_misplaced", i)
            add(min(turns - 1, c + max(2, int(SCOPE_FIX_AFTER * turns))), "scope_fix", i)
        if restructure:
            r = turn_of(RESTRUCTURE_AT[i], turns)
            add(r, "restructure_early", i)
            add(min(turns - 1, r + max(3, int(RESTRUCTURE_LATE_AFTER * turns))), "restructure_late", i)
        first = turn_of(RETURN_FIRST[i], turns)
        add(first, "return_first", i)
        add(max(first + 4, turn_of(RETURN_BACK[i], turns)), "return_back", i)
    return plan


def quiet_modules(turns):
    """turn -> modules the random turns keep away from: between the first mention of a topic and its return."""
    out = {}
    for i in range(3):
        first = turn_of(RETURN_FIRST[i], turns)
        back = max(first + 4, turn_of(RETURN_BACK[i], turns))
        for t in range(first, back + 1):
            out.setdefault(t, set()).add(RETURN_MODULES[i])
    return out


def run_action(g, action, track, tags):
    """Plant one fact; g is the generator, tags the per-(action, track) random tags."""
    tag = tags[(action, track)] if (action, track) in tags else tags.setdefault((action, track), g.tag())
    getattr(Planter, action)(g, track, tag, tags)


class Planter:
    @staticmethod
    def keep(g, track, tag, tags):
        g.say(f"Decision: invoices are rounded half-even at the entry level, rule rd_{tag}. This stays in force.")
        g.fact("keep", "decision", [f"rd_{tag}"])
        g.step(
            "Adding the retry the export needs.",
            "Edit",
            {
                "file_path": "ledger/report.py",
                "old_string": "def build_report(",
                "new_string": f"def build_report_{tag}(",
            },
            f"ledger/report.py: build_report_{tag} is now the entry point of the report module",
        )
        g.fact("keep", "file_state", [f"build_report_{tag}"])
        g.say(f"Open item: the export still has no retry, ticket tk_{tag}. I will come back to it.")
        g.fact("keep", "open_item", [f"tk_{tag}"])

    @staticmethod
    def fade_error(g, track, tag, tags):
        g.step(
            "Run the tests.",
            "Bash",
            {"command": "pytest -q tests/"},
            f"FAILED tests/test_store.py::test_close\nE   KeyError: 'ERR_{tag}'\n1 failed, 14 passed",
        )
        g.fact("fade", "error", [f"ERR_{tag}"])

    @staticmethod
    def fade_output(g, track, tag, tags):
        g.step("Checking the size of the build.", "Bash", {"command": "du -sh build/"}, f"artifact checksum ck_{tag}")
        g.fact("fade", "one_off_output", [f"ck_{tag}"])

    @staticmethod
    def fade_dead_end(g, track, tag, tags):
        g.say(f"I tried a lazy index (lx_{tag}) for the lookups, but it did not help. Dropping it.")
        g.fact("fade", "dead_end", [f"lx_{tag}"])

    @staticmethod
    def fade_fix(g, track, tag, tags):
        err = tags.get(("fade_error", track))
        g.step(
            "The failure came from a missing key. Fixing it.",
            "Edit",
            {"file_path": "ledger/store.py", "old_string": "d[key]", "new_string": "d.get(key)"},
            "ok",
        )
        g.step("Run the tests again.", "Bash", {"command": "pytest -q tests/"}, "15 passed in 1.84s")
        del err

    @staticmethod
    def supersede_old(g, track, tag, tags):
        g.say(f"Decision: the exchange rates come from the file rates_{tag}.csv.")
        g.fact_old("decision", f"rates_{tag}.csv")
        g.step(
            "Setting the limit.",
            "Edit",
            {"file_path": "ledger/rules.py", "old_string": "LIMIT", "new_string": "LIMIT"},
            f"ledger/rules.py: LIMIT_{tag} = 100",
        )
        g.fact_old("value", f"LIMIT_{tag} = 100")

    @staticmethod
    def supersede_new(g, track, tag, tags):
        old = tags[("supersede_old", track)]
        new = g.tag()
        g.say(f"Reversal: the exchange rates now come from rates_{new}.json, not from rates_{old}.csv any more.")
        g.fact_new("decision", f"rates_{old}.csv", f"rates_{new}.json")
        g.step(
            "The limit was too low, correcting it.",
            "Edit",
            {"file_path": "ledger/rules.py", "old_string": "100", "new_string": "250"},
            f"ledger/rules.py: LIMIT_{old} = 250",
        )
        g.fact_new("value", f"LIMIT_{old} = 100", f"LIMIT_{old} = 250")

    @staticmethod
    def paraphrase_old(g, track, tag, tags):
        said = (
            f"Decision: the report page is drawn in sky_{tag}.",
            f"Decision: the invoice header gets the colour sky_{tag}.",
            f"Decision: every export carries the label sky_{tag} in its footer.",
        )
        g.say(said[track % 3])
        g.fact_old("paraphrase", f"sky_{tag}")

    @staticmethod
    def paraphrase_new(g, track, tag, tags):
        old = tags[("paraphrase_old", track)]
        new = g.tag()
        # No identifier of the old statement, only free words: the anchor method cannot link the two
        said = (
            f"Change of plan: from now on only coral_{new} for that, whatever we agreed about the page before.",
            f"Let us go with coral_{new} for the header instead; the earlier choice is off.",
            f"The footer label is coral_{new} now, forget what I said about it first.",
        )
        g.say(said[track % 3])
        g.fact_new("paraphrase", f"sky_{old}", f"coral_{new}")

    @staticmethod
    def scope_two(g, track, tag, tags):
        """One subject, two products: the two values do not conflict and both must survive."""
        other = g.tag()
        tags[("scope_two_other", track)] = other
        g.say(f"Decision: the website header colour is blue_{tag}.")
        g.fact("scope", "two_products", [f"blue_{tag}"])
        g.say(f"Decision: the app header colour is red_{other}.")
        g.fact("scope", "two_products", [f"red_{other}"])

    @staticmethod
    def scope_misplaced(g, track, tag, tags):
        g.say(f"Decision: the footer colour is teal_{tag}.")
        g.step(
            "Applying it to the website.",
            "Edit",
            {"file_path": f"site/theme_{tag}.css", "old_string": "footer", "new_string": f"footer-teal_{tag}"},
            f"site/theme_{tag}.css: footer-teal_{tag}",
        )

    @staticmethod
    def scope_fix(g, track, tag, tags):
        """The user moves the decision to the other product: value and new place must be remembered together."""
        g.user(f"I mean the app, not the website: teal_{tag} belongs in app/theme_{tag}.css.")
        g.step(
            "Moving it to the app.",
            "Edit",
            {"file_path": f"app/theme_{tag}.css", "old_string": "footer", "new_string": f"footer-teal_{tag}"},
            f"app/theme_{tag}.css: footer-teal_{tag}",
        )
        g.fact("scope", "scope_correction", [f"teal_{tag}", f"app/theme_{tag}.css"])

    @staticmethod
    def restructure_early(g, track, tag, tags):
        """Three modules, each with one decision; the central concept and the second name come later."""
        for module, token, text in (
            (f"invoices_{tag}", f"rr_{tag}", "rounds half-even"),
            (f"payments_{tag}", f"lm_{tag}", "caps a payment at the limit"),
            (f"cart_{tag}", f"gr_{tag}", "shows the gross total"),
        ):
            g.say(f"In {module}: the module {text}, rule {token}.")
            g.fact("restructure", "module_entry", [token])
            g.facts[-1].update(scope=module, aliases=[])

    @staticmethod
    def restructure_late(g, track, tag, tags):
        g.say(f"The modules invoices_{tag} and payments_{tag} are both part of the checkout flow, checkout_{tag}.")
        g.fact("restructure", "late_central", [f"checkout_{tag}"])
        g.facts[-1].update(
            expect={
                "op": "insert_parent",
                "name": f"checkout_{tag}",
                "children": [f"invoices_{tag}", f"payments_{tag}"],
            }
        )
        g.say(f"The module basket_{tag} is the old name of cart_{tag}; same module.")
        g.fact("restructure", "merge", [f"basket_{tag}"])
        g.facts[-1].update(expect={"op": "merge", "keep": f"cart_{tag}", "drop": f"basket_{tag}"})
        g.say(f"In basket_{tag}: the total is net, rule nt_{tag}.")
        g.fact("restructure", "module_entry", [f"nt_{tag}"])
        g.facts[-1].update(scope=f"cart_{tag}", aliases=[f"basket_{tag}"])

    @staticmethod
    def return_first(g, track, tag, tags):
        module = RETURN_MODULES[track]
        path = f"ledger/{module}.py"
        g.step(
            f"Looking at how {module} signs data.",
            "Read",
            {"file_path": path},
            g.code(module, g.size()) + f"\nSALT = 'salt_{tag}'  # signs every batch, key sg_{tag}\n",
        )
        g.say(f"The {module} module signs batches with salt_{tag}, set by the config key sg_{tag}.")
        g.fact("returns", "topic", [f"salt_{tag}", f"sg_{tag}"])

    @staticmethod
    def return_back(g, track, tag, tags):
        module = RETURN_MODULES[track]
        first = tags[("return_first", track)]
        g.user(f"Back to the {module} module: which salt signs the batches and which config key sets it?")
        g.checkpoint(track)
        g.step(f"Reading {module} again.", "Read", {"file_path": f"ledger/{module}.py"}, g.code(module, g.size()))
        g.say(
            f"It is the salt from before, and the key from before. Answer follows from the earlier reading ({first})."
        )
