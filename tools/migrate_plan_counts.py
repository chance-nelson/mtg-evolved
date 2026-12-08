#!/usr/bin/env python3
"""One-off migration: strip hand-typed precedent counts out of the plan's prose.

Every count in the plan was typed by hand in an earlier session. Measured against the current tree,
26 of them were wrong — `surveil` 283 vs 270, `protection-per-colour` 175 vs 4, `random-discard`
31 vs 1. A number that a reader cannot reproduce is worse than no number, because it reads like
evidence.

The counts now live in one generated table inside `docs/CARD-IMPLEMENTATION-PLAN.md`
(`python3 tools/argentum_precedents.py --write`). This script removes the hand-typed duplicates and
leaves the durable evidence in place: the named precedent files, which are what an implementer
actually opens.

It fails loudly if a rule does not fire, so the plan cannot drift away from this script silently.
"""
from __future__ import annotations

import sys
from pathlib import Path

DOC = Path(__file__).resolve().parent.parent / "docs" / "CARD-IMPLEMENTATION-PLAN.md"

# (what to find, what to leave). Each rule is scoped by surrounding words so it cannot hit the
# card's own rules text (e.g. "mill 13", "6/4", "twenty or more cards").
RULES: list[tuple[str, str]] = [
    # ---- §5 per-batch tables ----
    ("for graveyard exile (779 cards touch it)", "for graveyard exile"),
    ("`AlternativePayment.kt` / `SelfAlternativeCost.kt`; mill in 374 cards",
     "`AlternativePayment.kt` / `SelfAlternativeCost.kt`; `mill`"),
    ("Shuffle triggers exist (13 cards, e.g. `Guile.kt`)", "Shuffle triggers exist (`Guile.kt` is one)"),
    ("`Ponder.kt` / `GiltLeafSeer.kt` family (291 cards)", "`Ponder.kt` / `GiltLeafSeer.kt` family"),
    ("Draw-replacement (2467 cards touch draw); graveyard-count condition is thin",
     "Draw-replacement is common; `graveyard-size-gate` is not"),
    ("Delve in 58 cards (`WoodElvesReprint.kt`, `QueensBayPaladin.kt`)",
     "Delve (`WoodElvesReprint.kt`, `QueensBayPaladin.kt`)"),
    ("Surveil in 283 cards (`SageOfDays.kt`); delirium in 68 (`HandThatFeeds.kt`); must-attack in 86 (`HaktosTheUnscarred.kt`)",
     "Surveil (`SageOfDays.kt`); delirium (`HandThatFeeds.kt`); must-attack (`HaktosTheUnscarred.kt`)"),
    ("`PersistentConstrictor.kt` for delirium-as-replacement; damage-instead in 65 cards",
     "`PersistentConstrictor.kt` for delirium-as-replacement; damage-instead"),
    ("`ExpandTheSphere.kt`; lands-onto-battlefield-tapped in 303 cards",
     "`ExpandTheSphere.kt`; lands-onto-battlefield-tapped"),
    ("`FathomTrawl.kt` (reveal-until, 147 cards); \"in a random order\" in 265",
     "`FathomTrawl.kt` (reveal-until); \"in a random order\""),
    ("set base P/T. Overload in 45 cards (`Overload.kt`)", "set base P/T. Overload (`Overload.kt`)"),
    ("Can't-be-countered in 147 cards (`DestinySpinner.kt`); can't-be-targeted in 14 (`GroundSeal.kt`)",
     "Can't-be-countered (`DestinySpinner.kt`); can't-be-targeted (`GroundSeal.kt`)"),
    ("reveal-top-of-library appears in 24 cards (`DuskmantleSeer.kt`)",
     "reveal-top-of-library (`DuskmantleSeer.kt`)"),
    ("Landfall in 175 cards (`StoneSeederHierophant.kt`); the player-plus-their-creature target pair in `GiantsIre.kt` and 81 others",
     "Landfall (`StoneSeederHierophant.kt`); the player-plus-their-creature target pair in `GiantsIre.kt`"),
    ("`ReplacementEffect.kt` + 63 cards with a graveyard replacement (`RestInPeace.kt`, `DryadMilitant.kt`)",
     "`ReplacementEffect.kt` + the graveyard-replacement family (`RestInPeace.kt`, `DryadMilitant.kt`)"),
    ("Swap its `ModifyStats` inner ability for protection-per-colour, which 175 cards grant (`PaladinEnVec.kt`)",
     "Swap its `ModifyStats` inner ability for protection-per-colour (`PaladinEnVec.kt`)"),
    ("Living weapon in 5 cards (`Drossclaw.kt`, `MandibularKite.kt`); 0/0 tokens in 525",
     "Living weapon (`Drossclaw.kt`, `MandibularKite.kt`); 0/0-token creation"),
    ("Affinity in 71 cards (`CantankerousKeepers.kt`); landcycling in 39 (`MaraudingBrinefang.kt`)",
     "Affinity (`CantankerousKeepers.kt`); landcycling (`MaraudingBrinefang.kt`)"),
    ("Cast triggers + counter in 16 cards (`DecreeOfSilence.kt`)", "Cast triggers + counter (`DecreeOfSilence.kt`)"),
    ("Evoke in 49 cards (`Cloudthresher.kt`); reveal-hand-and-choose in 151 (`LilianaVess.kt`)",
     "Evoke (`Cloudthresher.kt`); reveal-hand-and-choose (`LilianaVess.kt`)"),
    ("(`LuminatePrimordial.kt` family, 21 cards)", "(`LuminatePrimordial.kt` family)"),
    ("Lose-all-abilities in 92 cards (`KitesailLarcenist.kt`); end-step sacrifice in 4 (`GrubStoriedMatriarch.kt`)",
     "Lose-all-abilities (`KitesailLarcenist.kt`); end-step sacrifice (`GrubStoriedMatriarch.kt`)"),
    ("Converge in 37 cards (`SunderingArchaic.kt`); colours-of-mana-spent in 21 SDK files",
     "Converge (`SunderingArchaic.kt`); the colours-of-mana-spent read"),
    ("Colour-of-choice protection in 50 cards (`ThornscapeMaster.kt`, `Addle.kt`); protection-until-end-of-turn in 63 (`CrimsonAcolyte.kt`)",
     "Colour-of-choice protection (`ThornscapeMaster.kt`, `Addle.kt`); protection-until-end-of-turn (`CrimsonAcolyte.kt`)"),
    ("273 cards carry \"at the beginning of the next\" wording; `Liberate.kt`",
     "The \"at the beginning of the next\" wording is common; `Liberate.kt`"),
    ("`CostAtom.Sacrifice(filter, count)` takes a count and a filter (`CostAtom.kt:163`); annihilator in 10 cards (`BreakerOfCreation.kt`)",
     "`CostAtom.Sacrifice(filter, count)` takes a count and a filter (`CostAtom.kt:163`); annihilator (`BreakerOfCreation.kt`)"),
    ("`StatsStaticAbilities.kt`) and domain counts in 60 cards (`GaeasMight.kt`); choose-one in 220",
     "`StatsStaticAbilities.kt`) and domain counts (`GaeasMight.kt`); choose-one"),
    ("Kicker in 267 cards; opponent-discards triggers in 63 (`StonyVoicedGoblins.kt`); random discard in 31 (`AetherRift.kt`)",
     "Kicker; opponent-discards triggers (`StonyVoicedGoblins.kt`); random discard (`AetherRift.kt`)"),

    # ---- Appendix A precedent column ----
    ("147 reveal-until cards (`SelvalasStampede.kt`), 265 \"in a random order\"",
     "`reveal-until`, \"in a random order\" (`SelvalasStampede.kt`)"),
    ("`AlternativePayment.kt`, 374 mill cards", "`AlternativePayment.kt`, `mill`"),
    ("147 can't-be-countered, 14 can't-be-targeted; object-colour filters",
     "`cant-be-countered`, `cant-be-targeted`; object-colour filters"),
    ("283 surveil, 68 delirium, 86 must-attack (`HaktosTheUnscarred.kt`)",
     "`surveil`, `delirium`, `must-attack` (`HaktosTheUnscarred.kt`)"),
    ("92 lose-all-abilities, 4 end-step sacrifice", "`lose-all-abilities`, `end-step-sacrifice`"),
    ("`ConditionalStaticAbility` + `Conditions.YouControlAtLeast(3, Artifact)`; 175 protection-per-colour cards",
     "`ConditionalStaticAbility` + `Conditions.YouControlAtLeast(3, Artifact)`; `protection-each-color`"),
    ("273 cards with \"at the beginning of the next\" wording, `Liberate.kt`",
     "`next-end-step`, `Liberate.kt`"),
    ("`Explore()` in `Effects.kt`, 24 reveal-top cards", "`Explore()` in `Effects.kt`, `reveal-top-card`"),
    ("49 evoke, 151 reveal-hand-choose-discard", "`evoke`, `reveal-hand`"),
    ("10 annihilator, `CostAtom.Sacrifice(filter, count)`", "`annihilator`, `CostAtom.Sacrifice(filter, count)`"),
    ("58 delve, `exiledWithSource()`", "`delve`, `exiledWithSource()`"),
    ("5 living-weapon cards, 525 0/0-token references", "`living-weapon`, `zero-zero-token`"),
    ("779 graveyard-exile, 12 leave-battlefield triggers", "`graveyard-exile`, `leave-bf-to-graveyard`"),
    ("4 SDK grant-flashback files, `SphinxOfForgottenLore.kt`", "`flashback-sdk`, `SphinxOfForgottenLore.kt`"),
    ("`CartographersSurvey.kt`, 303 play-land-tapped", "`CartographersSurvey.kt`, `put-land-battlefield`"),
    ("37 converge, colours-of-mana-spent in 21 SDK files", "`converge`, `mana-spent-sdk`"),
    ("13 shuffle triggers, 291 reorder-top cards", "`shuffle-trigger`, `reorder-library`"),
    ("63 graveyard-replacement cards, `ReplacementEffect.kt`, 6 graveyard sweeps",
     "`graveyard-replacement`, `ReplacementEffect.kt`, `graveyard-sweep`"),
    ("`Lignify.kt` is the same grammar, 161 base-P/T cards, 45 overload",
     "`Lignify.kt` is the same grammar, `base-pt-setter`, `overload`"),
    ("175 landfall, `GiantsIre.kt` target pair", "`landfall`, `GiantsIre.kt` target pair"),
    ("50 colour-of-choice protection, 63 timed protection", "`protection-color-choice`, `timed-protection`"),
    ("71 affinity, 39 landcycling", "`affinity`, `landcycling`"),
    ("`Keyword.FLASH`, `Keyword.LIFELINK`; 21 cards read a creature's power as they exile it",
     "`Keyword.FLASH`, `Keyword.LIFELINK`, `power-read`"),
    ("515 life-payment/`{P}` cards, `Winnow.kt`", "`pay-life`, `hybrid-mana`, `Winnow.kt`"),
    ("`SetBasePowerToughnessDynamicStatic`, 60 domain, 220 choose-one",
     "`SetBasePowerToughnessDynamicStatic`, `domain`, `choose-one`"),
    ("267 kicker, 63 opponent-discard triggers, 31 random discard",
     "`kicker`, `opponent-discard-trigger`, `random-discard`"),
    ("68 delirium, 65 damage-instead", "`delirium`, `damage-replacement`"),
    ("2467 draw cards, 2 graveyard-size conditions", "`draw-cards`, `graveyard-size-gate`"),
    ("16 counter-on-cast, `ColoredManaSymbols`, 6 colourless-spent reads",
     "`counter-unless-spell`, `ColoredManaSymbols`, `colorless-spent`"),
]

INSTRUCTIONS = [
    ("**How to read the table.**",
     "**How to read this table.** The precedent column names the files an implementer should open — "
     "that is the durable part, and every file named here was checked to exist at the commit the "
     "plan was last verified. Where the column names a capability instead of a file (`surveil`, "
     "`graveyard-size-gate`), the word is a probe key: `python3 tools/argentum_precedents.py --key "
     "<key>` prints the pattern and how many card files match it today. The counts themselves are "
     "in the generated table in §A2 and are never typed into prose again — a hand-typed count is "
     "evidence a reader cannot check.\n\n"),
]


def main() -> int:
    text = DOC.read_text()
    misses = []
    for old, new in RULES:
        n = text.count(old)
        if n != 1:
            misses.append((n, old[:70]))
            continue
        text = text.replace(old, new)
    for marker, block in INSTRUCTIONS:
        if marker not in text:
            misses.append((0, marker))
            continue
        if "The precedent column names the files" not in text:
            text = text.replace(marker, block.rstrip("\n") + "\n\n**Original note**:", 1)
    DOC.write_text(text)
    if misses:
        print("rules that did not fire exactly once:")
        for n, m in misses:
            print(f"  matches={n}  {m}")
        return 1
    print(f"removed {len(RULES)} hand-typed counts from {DOC.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
