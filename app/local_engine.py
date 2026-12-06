"""Offline answer engine: brochure RAG without any AI API.

Pipeline for each question:
  1. Understand the question: which vehicles, what intent (features / compare / variants /
     recommend / specific question), which areas (engine, safety, comfort, technology, size),
     and, for recommendations, the customer's requirements.
  2. Retrieve: hybrid search per vehicle and per area, plus spec extraction over every passage
     of each vehicle's brochure.
  3. Compose a structured Markdown answer (tables, lists) in which every value is copied
     verbatim from a brochure passage and cited as [S<chunk id>]. Missing facts are reported as
     "Not stated" - nothing is estimated or invented.
Optionally, a local LLM (Ollama) then writes a short summary from those extracted facts only.
"""
import html
import re
from dataclasses import dataclass, field

from . import retrieval
from .config import KNOWN_MODELS

# ------------------------------------------------------------------ vocabulary
# Self-describing values: the value text itself identifies the spec (e.g. "160 PS", "253 Nm").
VALUE_SPECS = [  # key, label, value pattern, question-mention pattern
    ("engine", "Engine",
     r"\b\d\.\d\s*l\s*(?:U2\s*)?(?:turbo\s*)?(?:T-?GDi|GDi|MPi|CRDi|Kappa)(?:\s*(?:petrol|diesel))?",
     r"engine|displacement|\bcc\b|petrol|diesel"),
    ("power", "Max power", r"\b\d{2,3}(?:\.\d)?\s*kW\s*\(\s*\d{2,3}(?:\.\d)?\s*PS\s*\)|\b\d{2,3}(?:\.\d)?\s*(?:PS|bhp)\b",
     r"power|\bps\b|bhp|kw"),
    ("torque", "Max torque", r"\b\d{2,3}(?:\.\d)?\s*Nm(?:\s*\(\s*\d{1,2}(?:\.\d)?\s*kgm\s*\))?", r"torque|\bnm\b"),
    ("transmission", "Transmission",
     r"\b\d\s*-?\s*speed\s*(?:MT|AT|DCT|IVT|iMT|AMT|manual|automatic)\b|\b(?:i?VT|IVT|DCT|AMT|iMT)\b",
     r"transmission|gear|automatic|manual|\bdct\b|\bivt\b|\bamt\b"),
    ("fuel", "Fuel efficiency", r"\b\d{1,2}(?:\.\d{1,2})?\s*km\s*/\s*l\b|\b\d{1,2}(?:\.\d{1,2})?\s*kmpl\b",
     r"mileage|fuel efficien|kmpl|km/l"),
    ("airbags", "Airbags", r"\b\d{1,2}\s*airbags?(?:\s*\(?standard\)?)?", r"airbag"),
    ("adas", "ADAS", r"(?:Hyundai\s*SmartSense\s*)?Level\s*\d\s*ADAS(?:\s*with\s*\d+\s*features)?|Hyundai\s*SmartSense|\bADAS\b",
     r"adas|smartsense"),
    ("seating", "Seating", r"\b[4-8]\s*(?:-|\s)?seat(?:er|s)\b", r"seat(er|ing)|seats"),
]
# Labelled numbers: a label followed by a number within the plausible range.
DIM_SPECS = [  # key, label, label pattern, unit, (min, max)
    ("length", "Length", r"\blength\b", "mm", (3000, 5500)),
    ("width", "Width", r"\bwidth\b", "mm", (1500, 2100)),
    ("height", "Height", r"\bheight\b", "mm", (1300, 2000)),
    ("wheelbase", "Wheelbase", r"wheel\s*base", "mm", (2200, 3200)),
    ("clearance", "Ground clearance", r"ground clearance", "mm", (140, 280)),
    ("boot", "Boot space", r"boot space|luggage (capacity|space)|cargo (space|volume|capacity)|\bboot\b", "l", (150, 1000)),
    ("tank", "Fuel tank", r"fuel tank", "l", (25, 90)),
]
SPEC_LABEL = {k: label for k, label, *_ in VALUE_SPECS + DIM_SPECS}
SPEC_MENTION = {k: pat for k, _, _, pat in VALUE_SPECS} | {k: lab for k, _, lab, *_ in DIM_SPECS}
DISCLAIMER = re.compile(r"segment|defined by|advised|refer (to )?(the )?owner|lies between|depends upon|for illustration|"
                        r"disclaimer|subject to change|may vary|terms and conditions", re.I)
GRID_NOISE = re.compile(r"(?:(?<!\w)(?:S|O|-|–|●|○|•|✓|NA)(?!\w)[\s^*]*){3,}")

FEATURES = {  # area -> [(label, pattern)]
    "safety": [
        ("Electronic stability control", r"\besc\b|electronic stability"),
        ("Hill start / descent assist", r"hill[- ](start|assist|descent|hold)"),
        ("Tyre pressure monitoring", r"\btpms\b|tyre pressure|tire pressure"),
        ("360° / surround view camera", r"360.{0,8}camera|surround view"),
        ("Rear parking camera", r"rear (view |parking )?camera"),
        ("Parking sensors", r"parking sensors?"),
        ("Blind spot monitoring", r"blind.?spot"),
        ("ISOFIX child seat mounts", r"isofix"),
        ("Disc brakes", r"disc brakes?"),
    ],
    "comfort": [
        ("Ventilated seats", r"ventilated (front )?seats?"),
        ("Sunroof", r"panoramic sunroof|sunroof"),
        ("Automatic climate control", r"(dual[- ]zone|automatic|fully automatic) (climate|temperature|ac)|\bfatc\b|climate control"),
        ("Rear AC vents", r"rear ac vents?|rear air.?con"),
        ("Cruise control", r"cruise control"),
        ("Captain seats", r"captain seats?"),
        ("Powered driver seat", r"power(ed)?[- ]?(adjustable )?driver seat|\d+[- ]way power"),
        ("Electronic parking brake", r"electronic parking brake|\bepb\b"),
        ("Ambient lighting", r"ambient (mood )?light"),
        ("Push-button start / smart key", r"push[- ]button start|smart key|keyless"),
    ],
    "technology": [
        ("Touchscreen infotainment", r"\d+(\.\d+)?\s*(\"|”|inch|in\b|cm)\)?[^.\n]{0,25}(touch ?screen|infotainment)|touch ?screen"),
        ("Digital instrument cluster", r"digital (instrument )?cluster|digital display"),
        ("Connected car (Bluelink)", r"bluelink|connected car"),
        ("Android Auto / Apple CarPlay", r"android auto|apple carplay|carplay"),
        ("Wireless phone charging", r"wireless (phone |smartphone )?charg"),
        ("Premium sound system", r"\bbose\b|premium (sound|audio)|\d+\s*speakers?"),
        ("Over-the-air updates", r"\bota\b|over[- ]the[- ]air"),
        ("Voice commands", r"voice (command|recognition|assist)"),
    ],
}

AREAS = {
    "engine": ("Engine & Performance", ["engine", "power", "torque", "transmission", "fuel"],
               r"engine|power|torque|performance|pick-?up|accelerat|transmission|gear|mileage|fuel|efficien|petrol|diesel|turbo|speed|bhp|\bps\b"),
    "safety": ("Safety", ["airbags", "adas"], r"safe|airbag|adas|crash|ncap|brake|protect|secure|stability"),
    "comfort": ("Comfort & Convenience", ["seating"], r"comfort|seat|sunroof|\bac\b|climate|cabin|legroom|space|convenien|luxury"),
    "technology": ("Technology", [], r"tech|infotainment|screen|display|connected|bluelink|carplay|android|speaker|audio|music|camera|charg|digital"),
    "dimensions": ("Dimensions & Practicality", ["length", "width", "height", "wheelbase", "clearance", "boot", "tank"],
                   r"dimension|size|length|width|height|boot|luggage|cargo|clearance|wheelbase|tank|big|compact|parking"),
}
AREA_QUERIES = {
    "engine": "engine power torque transmission fuel efficiency",
    "safety": "safety airbags ADAS stability control",
    "comfort": "comfort seats sunroof climate control convenience",
    "technology": "infotainment touchscreen connected car technology",
    "dimensions": "dimensions length width height wheelbase boot space ground clearance",
}

VARIANT_NAMES = ["Executive", "Prestige", "Platinum", "Signature", "Era", "Magna", "Sportz", "Asta (O)", "Asta",
                 "SX (O)", "SX(O)", "SX Tech", "SX", "S (O)", "S(O)", "EX", "Corporate", "Knight", "N Line",
                 "Smart", "Smart Plus", "Premium", "Limited"]

INTENT = {
    "variants": r"\bvariants?\b|\btrims?\b|\bversions?\b",
    "recommend": r"recommend|suggest|should i|which (one|car|is better|should|would)|best (for|option|choice)|\bchoose\b|\bbuy\b|budget|suitable|ideal|\bprefer|\bi (need|want|mostly|drive|commute|use)\b|\b(my|our) (family|budget|commute|needs)",
    "compare": r"compar|\bvs\.?\b|versus|differen|\bbetter\b|against",
    "features": r"feature|\blist\b|everything|all about|tell me about|overview|highlight|what does .* (have|offer|come with)",
}

REQUIREMENTS = [  # key, label, pattern in the question
    ("automatic", "Automatic transmission", r"automatic|\bat\b|\bdct\b|\bivt\b|\bamt\b|no clutch|traffic"),
    ("manual", "Manual transmission", r"\bmanual\b"),
    ("diesel", "Diesel engine", r"diesel"),
    ("petrol", "Petrol engine", r"petrol|gasoline"),
    ("city", "City driving (compact size)", r"\bcity\b|urban|traffic|parking|compact|narrow"),
    ("highway", "Highway / long drives", r"highway|long (drive|trip|distance)|touring|road trip"),
    ("family", "Family / seating space", r"family|kids|children|7[- ]?seat|seven|six|6[- ]?seat|space|roomy|parents"),
    ("safety", "Safety", r"safe|airbag|adas|crash|secure"),
    ("mileage", "Fuel efficiency", r"mileage|fuel efficien|economical|running cost|kmpl"),
    ("performance", "Performance", r"performance|power|fast|sporty|turbo|pick-?up|fun to drive"),
    ("features", "Features & technology", r"feature|tech|sunroof|infotainment|luxury|premium|connected"),
    ("budget", "Budget", r"budget|cheap|afford|price|cost|value for money|modest|lakh"),
]


# ------------------------------------------------------------------ helpers
@dataclass
class Fact:
    value: str
    sid: str

    def cited(self) -> str:
        return f"{self.value} [S{self.sid}]"


@dataclass
class VehicleFacts:
    name: str
    specs: dict[str, list[Fact]] = field(default_factory=dict)
    features: dict[str, dict[str, Fact]] = field(default_factory=dict)
    corpus: str = ""


def _clean(text: str, limit: int = 140) -> str:
    text = html.unescape(text).replace("<br>", " ").replace("|", " ")
    text = GRID_NOISE.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip(" -•·*:;,|\t^")
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


def _flat(text: str) -> str:
    """Chunk text as one line: table pipes and cell breaks become spaces."""
    return re.sub(r"\s+", " ", html.unescape(text).replace("<br>", " ").replace("|", " "))


def _cell(text: str) -> str:
    return text.replace("|", "/").replace("\n", " ")


def _first_number(text: str) -> float | None:
    nums = [float(n) for n in re.findall(r"\d+(?:\.\d+)?", text.replace(",", ""))]
    return max(nums) if nums else None


# ------------------------------------------------------------------ fact extraction
def _norm_value(v: str) -> str:
    v = re.sub(r"\s+", " ", v).strip()
    return re.sub(r"(\d)\s*(PS|Nm|kgm|kW)\b", r"\1 \2", v)


def _context_ok(flat: str, start: int, end: int) -> bool:
    around = flat[max(0, start - 120):end + 60]
    return not DISCLAIMER.search(around)


BRAND_PAGE = re.compile(r"sales points|service (touch )?points|all cars\.? all variants|hyundai (range|family|line-?up)|"
                        r"wide choice of transmission|multiple fuel options", re.I)


def is_brand_page(text: str, vehicle: str) -> bool:
    """Pages about the whole Hyundai range (common in brochures) must not be read as this car's specs."""
    if BRAND_PAGE.search(text):
        return True
    low = text.lower()
    others = {name for name, aliases in KNOWN_MODELS.items() if name.lower() != vehicle.lower()
              and any(re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", low) for a in aliases)}
    return len(others) >= 3


def extract_facts(vehicle: str) -> VehicleFacts:
    """Collect spec values and feature mentions, each tied to the passage it was copied from."""
    facts = VehicleFacts(vehicle)
    chunks = [c for c in retrieval.chunks_for_model(vehicle) if not is_brand_page(c["text"], vehicle)]
    facts.corpus = "\n".join(c["text"] for c in chunks).lower()
    flats = [(str(c["id"]), _flat(c["text"])) for c in chunks]

    for key, _label, pat, _ in VALUE_SPECS:
        rx = re.compile(pat, re.I)
        found: dict[str, Fact] = {}
        for sid, flat in flats:
            for m in rx.finditer(flat):
                if not _context_ok(flat, m.start(), m.end()):
                    continue
                value = _norm_value(m.group(0))
                if key == "airbags" and (_first_number(value) or 0) > 12:
                    continue
                k = re.sub(r"\W", "", value.lower())
                if k not in found and not any(k in other for other in found):
                    found[k] = Fact(value, sid)
        if found:
            facts.specs[key] = list(found.values())[:5]

    for key, _label, label_pat, unit, (lo, hi) in DIM_SPECS:
        rx = re.compile(r"(?:" + label_pat + r")[^0-9\n]{0,30}?(?P<num>\d{1,2}[ ,]\d{3}|\d{2,4})", re.I)
        found = {}
        for sid, flat in flats:
            for m in rx.finditer(flat):
                n = float(m.group("num").replace(" ", "").replace(",", ""))
                if not lo <= n <= hi or not _context_ok(flat, m.start(), m.end()):
                    continue
                value = f"{_fmt(n)} {unit}"
                if value not in found:
                    found[value] = Fact(value, sid)
        if found:
            facts.specs[key] = list(found.values())[:3]

    for area, items in FEATURES.items():
        facts.features[area] = {}
        for label, pat in items:
            rx = re.compile(pat, re.I)
            for sid, flat in flats:
                m = rx.search(flat)
                if m and _context_ok(flat, m.start(), m.end()):
                    # the brochure's own name for the feature, e.g. "Hill descent control (HDC)"
                    end = m.end() + re.match(r"[\w-]*", flat[m.end():]).end()  # finish the word
                    paren = re.match(r"\s*\([A-Za-z0-9 /&-]{1,12}\)", flat[end:])
                    phrase = flat[m.start():end + (paren.end() if paren else 0)]
                    facts.features[area][label] = Fact(_clean(phrase, 80), sid)
                    break
    return facts


def spec_cell(f: VehicleFacts, key: str) -> str:
    items = f.specs.get(key)
    return " / ".join(_cell(x.cited()) for x in items) if items else "Not stated"


# ------------------------------------------------------------------ understanding the question
@dataclass
class Query:
    text: str
    vehicles: list[str]
    missing: list[str]
    intent: str
    areas: list[str]
    requirements: list[str]


def _mentioned_models(text: str, library: list[str]) -> tuple[list[str], list[str]]:
    low = text.lower()
    found, missing = [], []
    for name, aliases in KNOWN_MODELS.items():
        terms = [name.lower()] + aliases
        pos = min((m.start() for t in terms for m in re.finditer(r"(?<![a-z0-9])" + re.escape(t) + r"(?![a-z0-9])", low)),
                  default=None)
        if pos is None:
            continue
        lib = next((m for m in library if m.lower() == name.lower()), None)
        (found if lib else missing).append((pos, lib or name))
    for m in library:  # library models outside the known list
        if m not in KNOWN_MODELS and re.search(r"(?<![a-z0-9])" + re.escape(m.lower()) + r"(?![a-z0-9])", low):
            found.append((low.find(m.lower()), m))
    found.sort()
    missing.sort()
    return list(dict.fromkeys(n for _, n in found)), list(dict.fromkeys(n for _, n in missing))


def understand(text: str, library: list[str], previous_vehicles: list[str]) -> Query:
    vehicles, missing = _mentioned_models(text, library)
    if not vehicles and not missing and previous_vehicles:
        vehicles = [v for v in previous_vehicles if v in library]  # follow-up question
    low = text.lower()
    intent = "specific"
    direct = re.search(r"\b(which|what|who)\b.{0,30}\b(has|have|offers?|gets?|is|comes?)\b.{0,20}\b(more|less|fewer|bigger|"
                       r"higher|lower|larger|smaller|longer|shorter|most|least|wider|taller)\b", low)
    if re.search(INTENT["variants"], low):
        intent = "variants"
    elif direct and len(vehicles) != 1:
        intent = "compare"
    elif re.search(INTENT["recommend"], low):
        intent = "recommend"
    elif re.search(INTENT["compare"], low) or len(vehicles) >= 2:
        intent = "compare"
    elif re.search(INTENT["features"], low):
        intent = "features"
    areas = [a for a, (_, _, pat) in AREAS.items() if re.search(pat, low)]
    reqs = [k for k, _, pat in REQUIREMENTS if re.search(pat, low)]
    if intent == "compare" and not direct and reqs and len(vehicles) >= 2 and re.search(r"\bor\b", low):
        intent = "recommend"  # "city driver, wants an automatic: i20 or Aura?" asks for a pick, not a table
    return Query(text, vehicles, missing, intent, areas, reqs)


# ------------------------------------------------------------------ answer composition
class Composer:
    def __init__(self, sources: dict):
        self.sources = sources
        self.cache: dict[str, VehicleFacts] = {}
        self.index = {str(c["id"]): c for c in retrieval.all_chunks()}

    def facts(self, vehicle: str) -> VehicleFacts:
        if vehicle not in self.cache:
            self.cache[vehicle] = extract_facts(vehicle)
        return self.cache[vehicle]

    def register(self, markdown: str) -> str:
        """Record every cited chunk so the UI can link it to its brochure page."""
        for sid in re.findall(r"\[S(\d+)\]", markdown):
            c = self.index.get(sid)
            if c:
                self.sources[sid] = {"doc_id": c["doc_id"], "filename": c["filename"],
                                     "model": c["vehicle_model"], "page": c["page"]}
        return markdown

    # -- building blocks
    def passages(self, query: str, vehicle: str | None, k: int = 3) -> list[str]:
        out = []
        for h in retrieval.search(query, vehicle, k):
            out.append(f"> {_clean(h['text'], 300)} [S{h['id']}]")
        return out

    def spec_table(self, vehicles: list[str], areas: list[str], with_features: bool = True) -> list[str]:
        facts = [self.facts(v) for v in vehicles]
        lines = ["| Attribute | " + " | ".join(vehicles) + " |", "|---|" + "---|" * len(vehicles)]
        for area in areas:
            title, spec_keys, _ = AREAS[area]
            rows = [(SPEC_LABEL[k], [spec_cell(f, k) for f in facts]) for k in spec_keys]
            if with_features and area in FEATURES:
                for label, _pat in FEATURES[area]:
                    cells = [(f"✓ Listed [S{f.features[area][label].sid}]" if label in f.features.get(area, {}) else "Not stated")
                             for f in facts]
                    if any(c != "Not stated" for c in cells):
                        rows.append((label, cells))
            if not rows:
                continue
            lines.append(f"| **{title}** |" + " |" * len(vehicles))
            lines += [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows]
        return lines

    def verdict(self, key: str, vehicles: list[str]) -> str:
        """A one-line direct answer for a named spec, e.g. 'Airbags: both list 6'."""
        label = SPEC_LABEL[key]
        listed = "; ".join(f"{v}: {spec_cell(self.facts(v), key)}" for v in vehicles)
        vals = {v: tv[0] for v in vehicles if (tv := self.top_value(v, key))}
        if len(vals) < len(vehicles) or key in ("engine", "transmission", "adas"):
            return f"- **{label}:** {listed}."
        top = max(vals.values())
        leaders = [v for v, n in vals.items() if n == top]
        if len(leaders) == len(vehicles):
            return f"- **{label}:** all list the same top figure ({_fmt(top)}). {listed}."
        return f"- **{label}:** **{' and '.join(leaders)}** leads ({_fmt(top)}). {listed}."

    def top_value(self, vehicle: str, key: str) -> tuple[float, Fact] | None:
        """The highest figure the brochure gives for a spec (a car may list several engines)."""
        best = None
        for item in self.facts(vehicle).specs.get(key, []):
            n = SPEC_NUMBER.get(key, _first_number)(item.value)
            if n is None or (key == "airbags" and n > 12):
                continue
            if best is None or n > best[0]:
                best = (n, item)
        return best

    def differences(self, vehicles: list[str]) -> list[str]:
        out = []
        checks = [("power", "the most powerful engine option", "PS"), ("torque", "the highest torque option", "Nm"),
                  ("airbags", "more airbags", ""), ("seating", "more seats", "seats"),
                  ("boot", "more boot space", "l"), ("clearance", "more ground clearance", "mm"),
                  ("length", "a longer body", "mm"), ("wheelbase", "a longer wheelbase", "mm")]
        for key, phrase, unit in checks:
            vals = [(tv[0], v, tv[1]) for v in vehicles if (tv := self.top_value(v, key))]
            if len(vals) < 2:
                continue
            vals.sort(key=lambda x: x[0], reverse=True)
            u = f" {unit}" if unit else ""
            if vals[0][0] == vals[-1][0]:
                if key in ("power", "torque"):
                    out.append(f"- Same top {SPEC_LABEL[key].lower()}: {_fmt(vals[0][0])}{u} on both "
                               + " and ".join(f"{v} [S{f.sid}]" for _, v, f in vals) + ".")
                continue
            others = ", ".join(f"{_fmt(n)}{u} for {v} [S{f.sid}]" for n, v, f in vals[1:])
            out.append(f"- **{vals[0][1]}** has {phrase}: {_fmt(vals[0][0])}{u} [S{vals[0][2].sid}] vs {others}.")
        for key, noun in (("engine", "engine options"), ("transmission", "transmission options")):
            counts = {v: len(self.facts(v).specs.get(key, [])) for v in vehicles}
            if len(set(counts.values())) > 1 and min(counts.values()) > 0:
                top = max(counts, key=counts.get)
                listing = "; ".join(f"{v}: " + ", ".join(x.cited() for x in self.facts(v).specs[key]) for v in vehicles)
                out.append(f"- **{top}** lists more {noun} ({listing}).")
        for v, only in self.exclusive_features(vehicles).items():
            out.append(f"- Only the **{v}** brochure mentions: {', '.join(only)}.")
        return out

    def exclusive_features(self, vehicles: list[str]) -> dict[str, list[str]]:
        sets = {v: {lab for a in ("safety", "comfort", "technology") for lab in self.facts(v).features.get(a, {})}
                for v in vehicles}
        out = {}
        for v in vehicles:
            only = sets[v] - set().union(*(sets[o] for o in vehicles if o != v))
            if only:
                out[v] = sorted(only)
        return out

    def strengths(self, vehicles: list[str]) -> dict[str, list[str]]:
        """Per car, the brochure-backed reasons it could be the better choice."""
        out = {v: [] for v in vehicles}
        labels = {"power": "more power ({} PS)", "torque": "more torque ({} Nm)", "airbags": "more airbags ({})",
                  "seating": "more seats ({})", "boot": "more boot space ({} l)", "clearance": "more ground clearance ({} mm)",
                  "wheelbase": "a longer wheelbase, usually more cabin room ({} mm)"}
        for key, text in labels.items():
            vals = [(tv[0], v) for v in vehicles if (tv := self.top_value(v, key))]
            if len(vals) >= 2:
                vals.sort(reverse=True)
                if vals[0][0] > vals[1][0]:
                    out[vals[0][1]].append(text.format(_fmt(vals[0][0])))
        for key, noun in (("engine", "engine"), ("transmission", "transmission")):
            counts = {v: len(self.facts(v).specs.get(key, [])) for v in vehicles}
            top = max(counts.values())
            if top and list(counts.values()).count(top) == 1:
                out[max(counts, key=counts.get)].append(f"a wider choice of {noun}s")
        for v, only in self.exclusive_features(vehicles).items():
            out[v].append(", ".join(only[:4]).lower())
        return out

    # -- intents
    def answer(self, q: Query, library: list[str]) -> str:
        notes = []
        if q.missing:
            notes.append(f"_No brochure is uploaded for {', '.join(q.missing)}, so I can't answer about "
                         f"{'it' if len(q.missing) == 1 else 'them'}. Upload the brochure on the Brochures page._")
        if not library:
            return "No brochures are indexed yet. Upload Hyundai brochures on the **Brochures** page, then ask again."
        if not q.vehicles and q.intent != "recommend":
            if q.missing:
                return "\n\n".join(notes)
            if not q.areas:
                return self.help(library)
            q.vehicles = library  # an aspect question without a vehicle: answer across the library
        body = {"features": self.features, "compare": self.compare, "variants": self.variants,
                "recommend": self.recommend, "specific": self.specific}[q.intent](q, library)
        return self.register("\n\n".join(notes + [body]))

    def help(self, library: list[str]) -> str:
        return ("I answer from the uploaded Hyundai brochures. Indexed vehicles: **" + ", ".join(library) + "**.\n\n"
                "Try:\n- *List all the features of the Alcazar*\n- *Compare the Alcazar and the Creta*\n"
                "- *How do the Alcazar variants differ?*\n- *City driver, wants an automatic and good safety: i20 or Aura?*\n"
                "- *What is the boot space of the Creta?*")

    def features(self, q: Query, library: list[str]) -> str:
        parts = []
        for v in q.vehicles:
            f = self.facts(v)
            parts.append(f"## Hyundai {v}: features from the brochure")
            for area in (q.areas or list(AREAS)):
                title, keys, _ = AREAS[area]
                items = [f"- **{SPEC_LABEL[k]}:** " + "; ".join(x.cited() for x in f.specs[k]) for k in keys if k in f.specs]
                items += [f"- **{label}:** {fact.cited()}" for label, fact in f.features.get(area, {}).items()]
                if items:
                    parts.append(f"### {title}\n" + "\n".join(items))
                else:
                    parts.append(f"### {title}\n- The brochure doesn't state details for this area.")
        parts.append("_Everything above is quoted from the uploaded brochures. Feature availability can differ by variant; "
                     "check the brochure's variant table before quoting it to a customer._")
        return "\n\n".join(parts)

    def compare(self, q: Query, library: list[str]) -> str:
        if len(q.vehicles) < 2:
            others = [m for m in library if m not in q.vehicles]
            if not others:
                return self.features(q, library)
            q.vehicles = q.vehicles + others[:1]
        areas = q.areas or list(AREAS)
        parts = [f"## {' vs '.join(q.vehicles)}"]
        named = [k for k, pat in SPEC_MENTION.items() if re.search(pat, q.text, re.I)]
        verdicts = [self.verdict(k, q.vehicles) for k in named]
        if verdicts:
            parts.append("**Answer:**\n" + "\n".join(verdicts))
        parts.append("\n".join(self.spec_table(q.vehicles, areas)))
        diffs = self.differences(q.vehicles)
        parts.append("### Key differences\n" + ("\n".join(diffs) if diffs else
                     "- The brochures don't give enough comparable figures to rank them on these points."))
        parts.append("_Values are copied from the brochures; \"Not stated\" means the brochure doesn't give it. "
                     "Where a brochure lists several engines or variants, the cell shows the brochure's own wording._")
        return "\n\n".join(parts)

    def variants(self, q: Query, library: list[str]) -> str:
        if not q.vehicles:
            return "Which vehicle's variants would you like to see? Indexed: **" + ", ".join(library) + "**."
        parts = []
        for v in q.vehicles:
            chunks = retrieval.chunks_for_model(v)
            names = [n for n in VARIANT_NAMES if any(re.search(r"(?<![A-Za-z])" + re.escape(n) + r"(?![A-Za-z])", c["text"])
                                                     for c in chunks)]
            names = [n for n in names if not any(n != o and n in o for o in names)]  # keep "SX (O)" over "SX"
            parts.append(f"## Hyundai {v}: variants")
            matrices = variant_matrices(chunks, names)
            if matrices:
                names = matrices[0][2]  # the spec table's own column headers are the authoritative list
            parts.append("**Variants named in the brochure:** " + (", ".join(names) if names else "the brochure doesn't name variants clearly."))
            focus = [k for a in q.areas for k in (AREAS[a][2],)]  # optional filter by area keywords
            for page, sid, header, rows in matrices[:2]:
                if focus:
                    rows = [r for r in rows if r[0].startswith("**") or any(re.search(p, r[0], re.I) for p in focus)] or rows
                rows = rows[:45]
                table = ["| Feature | " + " | ".join(header) + " |", "|---|" + "---|" * len(header)]
                table += ["| " + " | ".join([r[0]] + r[1]) + " |" for r in rows]
                parts.append(f"**Variant-wise availability (brochure page {page}) [S{sid}]**\n\n" + "\n".join(table))
            if matrices:
                parts.append("_✓ = marked \"S\" (standard) in the brochure, – = not available; other entries (MT, DCT, AT…) "
                             "are the brochure's own markings._")
            else:
                passages = self.passages(f"{v} variants trim features " + " ".join(names), v, 4)
                parts.append("The brochure has no extractable variant table. Relevant passages:\n\n" +
                             ("\n\n".join(passages) if passages else "_No variant information found._"))
        parts.append("_Tables are rebuilt from the PDF layout; check against the brochure page before quoting to a customer._")
        return "\n\n".join(parts)

    def recommend(self, q: Query, library: list[str]) -> str:
        cands = q.vehicles or library
        if len(cands) == 1:
            others = [m for m in library if m not in cands]
            cands = cands + others[:2]
        reqs = q.requirements or []
        parts = [f"## Recommendation: {' vs '.join(cands)}"]
        if reqs:
            parts.append("**Your requirements as I understood them:** " +
                         ", ".join(label for k, label, _ in REQUIREMENTS if k in reqs) + ".")
        else:
            parts.append("You didn't mention specific needs, so I compared the cars on the main areas. "
                         "Tell me your budget, seating needs, fuel/transmission preference and typical driving for a sharper pick.")
        scores = {v: 0.0 for v in cands}
        rows = []
        for key in reqs or ["safety", "performance", "family", "features"]:
            label = next(l for k, l, _ in REQUIREMENTS if k == key)
            cells, winner = self._judge(key, cands, scores)
            rows.append(f"| {label} | " + " | ".join(cells) + " |")
        parts.append("\n".join(["| Requirement | " + " | ".join(cands) + " |", "|---|" + "---|" * len(cands)] + rows))
        best = sorted(scores.items(), key=lambda x: -x[1])
        if len(best) > 1 and best[0][1] > best[1][1]:
            parts.append(f"### My pick: **Hyundai {best[0][0]}**\nBased on the brochure evidence above, it meets more of your "
                         f"requirements ({_fmt(best[0][1])} vs {', '.join(f'{_fmt(s)} for {v}' for v, s in best[1:])}).")
        else:
            parts.append("### My pick\nOn the requirements you gave, the brochures show these cars as evenly matched, "
                         "so the choice comes down to what else matters to you:")
            for v, reasons in self.strengths(cands).items():
                if reasons:
                    parts.append(f"- **Choose the {v}** if you value {'; '.join(reasons)}.")
            parts.append("A test drive and the on-road price quote should settle it.")
        trade = self.differences(cands)
        if trade:
            parts.append("### Trade-offs to discuss\n" + "\n".join(trade[:6]))
        if "budget" in reqs:
            parts.append("_Brochures usually don't list prices, so budget isn't scored. Compare on-road prices with the dealer._")
        parts.append("**Supporting comparison**\n\n" + "\n".join(self.spec_table(cands, q.areas or ["engine", "safety"], False)))
        return "\n\n".join(parts)

    def _judge(self, key: str, cands: list[str], scores: dict) -> tuple[list[str], str | None]:
        """One requirement row: evidence per car, and +1 score for the car(s) that meet it best."""
        facts = {v: self.facts(v) for v in cands}

        def has(v, pattern):
            return re.search(pattern, facts[v].corpus) is not None

        def spec(v, k):
            items = facts[v].specs.get(k)
            return items[0] if items else None

        cells, winners = [], []
        if key in ("automatic", "manual", "diesel", "petrol"):
            pat = {"automatic": r"\b(dct|ivt|amt|automatic|\d-speed at)\b", "manual": r"\bmanual\b|\b\d-speed mt\b|\bimt\b",
                   "diesel": r"diesel|crdi", "petrol": r"petrol|gdi|mpi|kappa"}[key]
            for v in cands:
                ok = has(v, pat)
                f = spec(v, "transmission" if key in ("automatic", "manual") else "engine")
                cells.append(("✓ " if ok else "✗ Not stated") + (_cell(f.cited()) if ok and f else ""))
                if ok:
                    winners.append(v)
        elif key in ("safety", "performance", "family", "city", "mileage", "highway"):
            k = {"safety": "airbags", "performance": "power", "family": "seating", "city": "length",
                 "mileage": "fuel", "highway": "torque"}[key]
            vals = {}
            for v in cands:
                tv = self.top_value(v, k)
                n, f = (tv if tv else (None, spec(v, k)))
                vals[v] = n
                extra = ""
                if key == "safety" and "adas" in facts[v].specs:
                    extra = f" + {facts[v].specs['adas'][0].cited()}"
                cells.append((_cell(f.cited()) if f else "Not stated") + extra)
            if key == "safety":  # airbags, plus one point for brochure-stated ADAS
                vals = {v: (n or 0) + (1 if "adas" in facts[v].specs else 0) for v, n in vals.items()}
            known = {v: n for v, n in vals.items() if n is not None}
            if known:
                target = min(known.values()) if key == "city" else max(known.values())
                winners = [v for v, n in known.items() if n == target]
        elif key == "features":
            counts = {v: sum(len(facts[v].features.get(a, {})) for a in ("comfort", "technology")) for v in cands}
            cells = [f"{counts[v]} comfort/tech features listed" for v in cands]
            top = max(counts.values())
            winners = [v for v, c in counts.items() if c == top and c > 0]
        else:  # budget
            cells = ["Price not in brochure" for _ in cands]
        for v in winners:
            scores[v] += 1
        return cells, (winners[0] if len(winners) == 1 else None)

    def specific(self, q: Query, library: list[str]) -> str:
        parts = []
        for v in q.vehicles:
            f = self.facts(v)
            keys = [k for a in q.areas for k in AREAS[a][1]]
            # narrow to the specs the question names, if any
            named = [k for k, pat in SPEC_MENTION.items() if re.search(pat, q.text, re.I)]
            keys = named or keys
            rows = [f"- **{SPEC_LABEL[k]}:** " + "; ".join(x.cited() for x in f.specs[k]) for k in keys if k in f.specs]
            feats = [f"- **{label}:** {fact.cited()}" for a in q.areas if a in FEATURES
                     for label, fact in f.features.get(a, {}).items()
                     if any(w in q.text.lower() for w in label.lower().split()[:2]) or not named]
            passages = self.passages(q.text, v, 3)
            block = f"### Hyundai {v}\n"
            if rows or feats:
                block += "\n".join(rows + feats[:8]) + "\n"
            if passages:
                block += "\n**Relevant brochure passages:**\n\n" + "\n\n".join(passages)
            if not (rows or feats or passages):
                block += "The brochure doesn't state this."
            parts.append(block)
        missing_keys = [SPEC_LABEL[k] for k, pat in SPEC_MENTION.items()
                        if re.search(pat, q.text, re.I) and all(k not in self.facts(v).specs for v in q.vehicles)]
        if missing_keys:
            parts.append(f"_The brochures don't state: {', '.join(missing_keys)}._")
        return "\n\n".join(parts)


# ------------------------------------------------------------------ variant tables
def _md_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        cells = [html.unescape(c).strip() for c in line.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) or not c for c in cells):
            continue
        rows.append(cells)
    return rows


def _mark(v: str) -> str:
    v = re.sub(r"\*\*", "", v).strip()
    return {"S": "✓", "-": "–", "–": "–", "": ""}.get(v, v)


def variant_matrices(chunks: list[dict], names: list[str]) -> list[tuple[int, str, list[str], list]]:
    """Rebuild variant x feature tables from a brochure's spec pages.

    Brochure tables are often printed side by side (repeated 'Variant' header columns) and
    PDF extraction packs several lines into one cell with <br>. This splits the side-by-side
    blocks and expands aligned <br> lines into separate rows.
    """
    pages: dict[tuple, dict] = {}
    for c in chunks:  # chunking cut pages into overlapping pieces: rebuild each page's table lines
        p = pages.setdefault((c["doc_id"], c["page"]), {"sid": str(c["id"]), "lines": []})
        for line in c["text"].splitlines():
            if line.strip().startswith("|") and line not in p["lines"]:
                p["lines"].append(line)
    out = []
    for (_doc, page), p in sorted(pages.items(), key=lambda kv: kv[0][1]):
        rows = _md_rows(p["lines"])
        if not rows:
            continue
        header = [re.sub(r"<br>", " ", h) for h in rows[0]]
        starts = [i for i, h in enumerate(header) if h.lower() == "variant"] or [0]
        hits = sum(1 for n in names if any(n.lower() == h.lower() or h.lower().startswith(n.lower()) for h in header))
        if hits < 2:
            continue
        bounds = list(zip(starts, starts[1:] + [len(header)]))
        cols = [i for i in range(bounds[0][0] + 1, bounds[0][1]) if header[i] and not re.fullmatch(r"Col\d+", header[i])]
        vheader = [header[i] for i in cols]
        offsets = [i - bounds[0][0] for i in cols]
        matrix = []
        for a, _b in bounds:  # each side-by-side block uses the same variant columns
            for row in rows[1:]:
                if a >= len(row):
                    continue
                label = row[a]
                vals = [row[a + o] if a + o < len(row) else "" for o in offsets]
                label_lines = label.split("<br>")
                val_lines = [v.split("<br>") for v in vals]
                if len(label_lines) > 1 and all(len(vl) == len(label_lines) for vl in val_lines):
                    for i, ll in enumerate(label_lines):
                        matrix.append([_clean(ll, 60), [_mark(vl[i]) for vl in val_lines]])
                else:
                    matrix.append([_clean(label.replace("<br>", " "), 60), [_mark(_clean(v, 20)) for v in vals]])
        cleaned = []
        for lab, vals in matrix:
            lab = lab.replace("~~", "").strip()
            if not lab or lab.startswith("…"):
                continue  # continuation fragments of merged cells
            if any(re.search(r"[<#~]", v) or len([t for t in v.split() if t != "/"]) >= 3 for v in vals):
                continue  # several cells merged into one by the PDF layout: not reliable
            if any(len(v.split()) >= 2 and all(t in ("S", "O", "-", "–", "✓") for t in v.split()) for v in vals):
                continue  # e.g. "S S": two rows' marks merged into one cell
            if "**" in lab or lab.startswith("S#"):
                continue
            if not any(vals):
                if len(lab) > 32:
                    continue  # merged multi-row label with no values
                lab = f"**{lab.strip('*')}**"  # section heading row
            cleaned.append([lab, vals])
        # a label repeated with different values means the PDF lost the real row names: drop those rows
        counts: dict[str, int] = {}
        for lab, _ in cleaned:
            counts[lab.lower()] = counts.get(lab.lower(), 0) + 1
        cleaned = [r for r in cleaned if counts[r[0].lower()] == 1]
        # drop headings left with no rows under them
        cleaned = [r for i, r in enumerate(cleaned)
                   if not r[0].startswith("**") or (i + 1 < len(cleaned) and not cleaned[i + 1][0].startswith("**"))]
        if cleaned:
            out.append((page, p["sid"], vheader, cleaned))
    return out


def _ps(value: str) -> float | None:
    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*(?:PS|bhp)", value)
    return float(m.group(1)) if m else _first_number(value)


def _nm(value: str) -> float | None:
    m = re.search(r"(\d{2,3}(?:\.\d)?)\s*Nm", value)
    return float(m.group(1)) if m else _first_number(value)


SPEC_NUMBER = {"power": _ps, "torque": _nm}


def _fmt(n: float) -> str:
    return str(int(n)) if float(n).is_integer() else f"{n:g}"


def answer(question: str, previous_vehicles: list[str], sources: dict) -> tuple[str, Query]:
    library = list(retrieval.available_models())
    q = understand(question, library, previous_vehicles)
    return Composer(sources).answer(q, library), q
