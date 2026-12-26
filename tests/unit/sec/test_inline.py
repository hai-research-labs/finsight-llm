"""finsight.sec.inline: the tagged figures of a report and the part of the company they mean."""

from __future__ import annotations

from datetime import date

from finsight.sec.inline import TaggedFact, labels, read_facts

SEGMENT = "us-gaap:StatementBusinessSegmentsAxis"
REPORT = f"""
<html xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"><body>
<div style="display:none"><ix:header><ix:resources>
<xbrli:context id="year"><xbrli:entity><xbrli:identifier>1</xbrli:identifier></xbrli:entity>
 <xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate>
 </xbrli:period></xbrli:context>
<xbrli:context id="mills"><xbrli:entity><xbrli:identifier>1</xbrli:identifier><xbrli:segment>
 <xbrldi:explicitMember dimension="{SEGMENT}">nue:SteelMillsMember</xbrldi:explicitMember>
 </xbrli:segment></xbrli:entity>
 <xbrli:period><xbrli:startDate>2025-01-01</xbrli:startDate><xbrli:endDate>2025-12-31</xbrli:endDate>
 </xbrli:period></xbrli:context>
<xbrli:context id="day"><xbrli:entity><xbrli:identifier>1</xbrli:identifier></xbrli:entity>
 <xbrli:period><xbrli:instant>2025-12-31</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="eps"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure>
 </xbrli:unitNumerator><xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure>
 </xbrli:unitDenominator></xbrli:divide></xbrli:unit>
</ix:resources></ix:header></div>
<table><tr><td>Net sales</td><td>
<ix:nonFraction name="us-gaap:Revenues" contextRef="year" unitRef="usd" scale="6"
 format="ixt:num-dot-decimal">32,494</ix:nonFraction></td><td>
<ix:nonFraction name="us-gaap:Revenues" contextRef="mills" unitRef="usd"
 scale="9">24.6</ix:nonFraction>
</td></tr></table>
<p>Again <ix:nonFraction name="us-gaap:Revenues" contextRef="year" unitRef="usd" scale="6"
 >32,494</ix:nonFraction> and a loss of (<ix:nonFraction name="us-gaap:NetIncomeLoss"
 contextRef="year" unitRef="usd" scale="6" sign="-">15</ix:nonFraction>),
 <ix:nonFraction name="us-gaap:EarningsPerShareBasic" contextRef="year" unitRef="eps"
 >7.31</ix:nonFraction>, debt <ix:nonFraction name="us-gaap:DebtCurrent" contextRef="day"
 unitRef="usd" scale="6" format="ixt:fixed-zero">\u2014</ix:nonFraction>,
 <ix:nonFraction name="us-gaap:Assets" contextRef="gone" unitRef="usd">1</ix:nonFraction></p>
</body></html>"""

START, END = date(2025, 1, 1), date(2025, 12, 31)


def test_each_figure_has_its_value_unit_period_and_part() -> None:
    assert read_facts(REPORT) == [
        TaggedFact("us-gaap:Revenues", 32_494e6, "USD", START, END, ()),
        TaggedFact(
            "us-gaap:Revenues", 24.6e9, "USD", START, END, ((SEGMENT, "nue:SteelMillsMember"),)
        ),
        TaggedFact("us-gaap:NetIncomeLoss", -15e6, "USD", START, END, ()),
        TaggedFact("us-gaap:EarningsPerShareBasic", 7.31, "USD/shares", START, END, ()),
        TaggedFact("us-gaap:DebtCurrent", 0.0, "USD", None, END, ()),
    ]  # the repeated figure once, and none for a context that does not exist


def test_days_of_a_period() -> None:
    facts = read_facts(REPORT)
    assert facts[0].days == 365
    assert facts[-1].days == 0  # a balance


def test_labels_are_the_words_of_the_report() -> None:
    def entry(**roles: str) -> dict[str, object]:
        return {"lang": {"en-us": {"role": roles}}}

    meta = {
        "instance": {
            "nue-20251231.htm": {
                "tag": {
                    "nue_SteelMillsMember": entry(
                        label="Steel Mills [Member]", terseLabel="Steel mills"
                    ),
                    "country_US": entry(label="United States"),
                    "us-gaap_Revenues": entry(verboseLabel="Net sales"),
                    "nue_NoWords": {},
                    "nue_RodMember": entry(label="Rod &amp; Bar [Member]"),
                }
            }
        }
    }
    assert labels(meta) == {
        "nue:SteelMillsMember": "Steel mills",
        "country:US": "United States",
        "us-gaap:Revenues": "Net sales",
        "nue:RodMember": "Rod & Bar",
    }
