"""Darija fact extraction (vericlaim/agents/darija.py), on the statements of
docs/audio/DARIJA_RECORDING_SCRIPTS.md. Pure text: no speech model needed."""

import re

import pytest

from vericlaim.agents import darija

# Scenario -> (text, date, type, zones, (amount, currency field), weak words)
SCRIPTS = {
    "S1-A": ("السلام عليكم، بغيت نصرّح بواحد الحادثة. نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا كنركن الطوموبيل "
             "فالباركينغ، ضربت فواحد البوطو بالجنب الليسر. الباب القدّامي الليسر تفعّص. الگاراج عطاني دوفي ديال "
             "تمنطاش ألف وخمسمية درهم.", "2026-11-17", "collision", {"left", "side"}, 18500, []),
    "S1-B": ("السلام عليكم، بغيت نديكلاري un sinistre. نهار 17 novembre 2026، كنت كنمانوفري فالparking، وضربت "
             "un poteau بالcôté gauche ديال الطوموبيل. la portière avant gauche تفعّصات. الgarage عطاني un devis "
             "ديال 18 500 درهم.", "2026-11-17", "collision", {"left", "side"}, 18500, []),
    "S1-C": ("السلام عليكم، أود التصريح بحادث. في السابع عشر من نوفمبر ألفين وستة وعشرين، وأثناء ركن السيارة في "
             "الموقف، اصطدمت بعمود بالجانب الأيسر من السيارة. الباب الأمامي الأيسر متضرر. وقدّم لي المرآب تقديرًا "
             "للإصلاح بقيمة ثمانية عشر ألفًا وخمسمائة درهم.", "2026-11-17", "collision", {"left", "side"}, 18500, []),
    "S2-A": ("نهار ربعة وعشرين نونبر ألفين وستة وعشرين، وأنا كنركن الطوموبيل فالباركينغ، ضربت فواحد البوطو "
             "بالجنب الليسر. الباب القدّامي الليسر تفعّص. الدوفي ديال الگاراج فيه تمنطاش ألف وخمسمية درهم.",
             "2026-11-24", "collision", {"left", "side"}, 18500, []),
    "S2-B": ("نهار 24 novembre 2026، كنت كنپاركي فالparking وضربت un poteau بالcôté gauche. la portière avant "
             "gauche تفعّصات. الdevis ديال الgarage فيه 18 500 درهم.",
             "2026-11-24", "collision", {"left", "side"}, 18500, []),
    "S2-C": ("في الرابع والعشرين من نوفمبر ألفين وستة وعشرين، وأثناء ركن السيارة في الموقف، اصطدمت بعمود بالجانب "
             "الأيسر. الباب الأمامي الأيسر متضرر، وتقدير الإصلاح ثمانية عشر ألفًا وخمسمائة درهم.",
             "2026-11-24", "collision", {"left", "side"}, 18500, []),
    "S3-A": ("نهار سبعطاش نونبر ألفين وستة وعشرين، وأنا راجع اللور فالباركينغ، ضربت فواحد البوطو. البارشوك "
             "اللوراني هو اللي تهرّس. الدوفي جا تمنطاش ألف وخمسمية درهم.", "2026-11-17", "collision", {"rear"}, 18500, []),
    "S3-B": ("نهار 17 novembre 2026، كنت كنرجع en marche arrière فالparking وضربت un poteau. le pare-chocs "
             "arrière هو اللي تهرّس. الdevis جا 18 500 درهم.", "2026-11-17", "collision", {"rear"}, 18500, []),
    "S4-A": ("نهار سبعطاش نونبر ألفين وستة وعشرين، الطوموبيل حبسات عليا فالباركينغ. الموطور تخسر فجأة، ما ضربت "
             "فحتى شي حاجة، ما كان حتى شي تصادم. الگاراج عطاني دوفي ديال تمنطاش ألف وخمسمية درهم.",
             "2026-11-17", "mechanical_failure", {"engine"}, 18500, []),
    "S4-B": ("نهار 17 novembre 2026، الطوموبيل tombat en panne فالparking. le moteur تخسر d'un coup، ما كان حتى "
             "choc. الgarage عطاني un devis ديال 18 500 درهم.", "2026-11-17", "mechanical_failure", {"engine"}, 18500, []),
    "S4-C": ("في السابع عشر من نوفمبر ألفين وستة وعشرين، تعطلت السيارة في الموقف. توقف المحرك فجأة، ولم يقع أي "
             "اصطدام. قدّم لي المرآب تقديرًا بقيمة ثمانية عشر ألفًا وخمسمائة درهم.",
             "2026-11-17", "mechanical_failure", {"engine"}, 18500, []),
    "S5-A": ("نهار سبعطاش نونبر ألفين وستة وعشرين، فالباركينغ، ضربت فواحد البوطو بالجنب الليسر ديال الطوموبيل. "
             "الگاراج عطاني دوفي ديال جوج وربعين ألف درهم.", "2026-11-17", "collision", {"left", "side"}, 42000, []),
    "S5-B": ("نهار 17 novembre 2026، فالparking، ضربت un poteau بالcôté gauche. الgarage عطاني un devis ديال "
             "42 000 درهم.", "2026-11-17", "collision", {"left", "side"}, 42000, []),
    "S6-A": ("ما عرفتش مزيان كيفاش وقعات. كانت الطوموبيل واقفة فالباركينغ فالليل، و ما كان حتى شي واحد. فالصباح "
             "ديال سبعطاش نونبر ألفين وستة وعشرين لقيت الباب الليسر مفعوص. الدوفي فيه تمنطاش ألف وخمسمية درهم.",
             "2026-11-17", None, {"left", "side"}, 18500, ["night", "no witness", "unknown"]),
    "S6-B": ("ما عرفتش كيفاش وقعات، الطوموبيل كانت garée فالparking pendant la nuit، وما كان حتى témoin. le "
             "matin ديال 17 novembre 2026 لقيت la portière gauche مفعوصة. الdevis فيه 18 500 درهم.",
             "2026-11-17", None, {"left", "side"}, 18500, ["night", "no witness", "unknown"]),
    "S7-A": ("نهار سبعطاش فالشهر حداش، ضربت بالجنب الشمال ديال الطوموبيل فواحد البوطو فالباركينغ. الباب تفعّص. "
             "الدوفي جا مليون وتمنمية وخمسين ألف.", (17, 11), "collision", {"left", "side"}, 18500, []),
}


@pytest.mark.parametrize("sid", list(SCRIPTS))
def test_recording_scripts(sid):
    text, iso, itype, zones, mad, weak = SCRIPTS[sid]
    f = darija.extract_facts(text, 0.0, 20.0)
    if isinstance(iso, tuple):  # year not said
        assert (f["date"]["day"], f["date"]["month"], f["date"]["year"]) == (*iso, None)
    else:
        assert f["date"]["date"] == iso
    assert (f.get("type") or {}).get("incident_type") == itype
    assert set(f["zone"]["zones"]) == zones
    assert f["amount"]["amount_mad"] == mad
    assert sorted((f.get("weak") or {}).get("words", [])) == sorted(weak)
    # every value comes with the words it was read from, copied from the transcript
    for key in ("date", "amount"):
        assert f[key]["span"] and f[key]["span"] in re.sub(r"(?<=\d)[ .,](?=\d{3}(?!\d))", "", text)


@pytest.mark.parametrize("words,value", [
    ("سبعطاش", 17), ("ربعة وعشرين", 24), ("ألفين وستة وعشرين", 2026), ("تمنطاش ألف وخمسمية", 18500),
    ("جوج وربعين ألف", 42000), ("مليون وتمنمية وخمسين ألف", 1_850_000), ("ثمانية عشر ألفًا وخمسمائة", 18500),
    ("تلاتة آلاف", 3000), ("18 500", 18500), ("١٧", 17),
])
def test_darija_numbers(words, value):
    _, norm = darija.tokens(words)
    assert darija.numbers(norm)[0][2] == value


@pytest.mark.parametrize("text,mad,unit", [
    ("الدوفي جا تمنطاش ألف وخمسمية درهم", 18500, "MAD"),
    ("الدوفي جا مليون وتمنمية وخمسين ألف", 18500, "CENTIME"),   # "مليون" alone = centimes
    ("خلصت عشرين ألف ريال", 1000, "RIAL"),                     # 1 dirham = 20 rials
    ("الدوفي فيه 1850 DH", 1850, "MAD"),
])
def test_money_units(text, mad, unit):
    a = darija.extract_facts(text, 0, 1)["amount"]
    assert (a["amount_mad"], a["unit"]) == (mad, unit)


def test_amount_in_euros_is_kept_in_euros():
    a = darija.extract_facts("الگاراج عطاني دوفي ديال 1850 أورو", 0, 1)["amount"]
    assert a["amount_eur"] == 1850 and "amount_mad" not in a


def test_a_year_or_a_price_word_is_not_an_amount():
    f = darija.extract_facts("نهار سبعطاش نونبر 2026 سولت على التمن ديال الدوفي", 0, 1)
    assert "amount" not in f


@pytest.mark.parametrize("text", [
    "ما ضربت فحتى شي حاجة", "ما كان حتى شي تصادم", "ماضربتش", "بلا ما نضرب حتى شي حاجة", "ولم يقع أي اصطدام",
])
def test_negated_collision_is_not_a_collision(text):
    assert "type" not in darija.extract_facts(text, 0, 1)


def test_reversing_is_a_direction_not_a_damaged_zone():
    f = darija.extract_facts("وأنا راجع اللور ضربت فواحد البوطو بالجنب الليسر", 0, 1)
    assert "rear" not in f["zone"]["zones"] and "left" in f["zone"]["zones"]


def test_the_word_for_incident_is_not_a_collision():
    """Every statement opens with "بغيت نصرح بواحد الحادثة", engine failures included."""
    assert "type" not in darija.extract_facts("السلام عليكم بغيت نصرح بواحد الحادثة", 0, 1)


def test_every_word_list_is_written_in_the_normalised_spelling():
    """A word with ى, ة or أ would never match, because the text is normalised before matching."""
    lists = [darija._UNITS, darija._ORDINALS, darija._THOUSAND, darija._MONTHS, darija._CURRENCY,
             darija._COLLISION, darija._THEFT, darija._NEG_WORDS, darija._DOOR, *darija._ZONE_WORDS.values()]
    bad = [w for words in lists for w in words if darija.normalise(w) != w]
    patterns = [darija._MECHANICAL, darija._REVERSING, darija._NEG_LEAD, *(rx for _, rx in darija._WEAK)]
    bad += [w for rx in patterns for w in re.findall(r"[؀-ۿ]+", rx.pattern) if darija.normalise(w) != w]
    assert bad == []
