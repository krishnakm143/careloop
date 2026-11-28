"""Build data/knowledge/*.yaml: curated drug-safety tables whose every row carries a *verified* citation.

The clinical content (pairs, mechanisms, management, renal thresholds, Beers subset) is hand-curated
below. This script then verifies each row against the real sources and writes the citation:

* interaction pairs: fetch the openFDA label of a drug in group A (and B) and require that its
  boxed warning / contraindications / drug interactions / warnings text mentions the other group; the
  set_id, section and a verbatim quote are stored. Optional PubMed queries add a literature citation
  (the top esearch hit is fetched and its title must contain the expected keywords).
* renal rules: the label text must contain a sentence matching the row's ``anchor`` regex (which pins
  the threshold, e.g. ``eGFR.{0,40}below 30``); the sentence is stored as the quote.
* Beers subset: cites the 2023 AGS Beers Criteria (PMID fetched from PubMed and title-checked).

Rows that cannot be verified make the script exit non-zero, so the YAML never contains an unsourced row.

    python scripts/build_knowledge.py            # live APIs + disk cache
"""
from __future__ import annotations

import re
import sys
from datetime import date
from pathlib import Path

import yaml

from careloop.clinical.http import HttpClient
from careloop.clinical.openfda import DrugLabel, OpenFdaClient, find_mentions
from careloop.clinical.pubmed import PubMedClient

OUT = Path(__file__).resolve().parents[1] / "data" / "knowledge"
TODAY = date.today().isoformat()
SECTIONS = ("boxed_warning", "contraindications", "drug_interactions", "warnings_and_cautions", "warnings",
            "precautions")

# ------------------------------------------------------------------------------------------------
# drug groups (ingredient names are RxNorm IN names, lower case; atc are ATC level-3/4/5 prefixes)
# ------------------------------------------------------------------------------------------------
G = {
    "warfarin": {"label": "warfarin", "ingredients": ["warfarin"], "atc": ["B01AA03"],
                 "terms": ["warfarin", "coumarin", "vitamin K antagonist", "oral anticoagulant"]},
    "nsaid": {"label": "NSAIDs", "ingredients": ["ibuprofen", "naproxen", "diclofenac", "celecoxib", "meloxicam",
              "indomethacin", "ketorolac", "etodolac", "nabumetone", "piroxicam", "ketoprofen", "sulindac",
              "diflunisal", "oxaprozin", "flurbiprofen", "fenoprofen", "mefenamic acid"], "atc": ["M01A"],
              "terms": ["NSAID", "nonsteroidal anti-inflammatory", "non-steroidal anti-inflammatory", "ibuprofen",
                        "naproxen", "indomethacin", "celecoxib"]},
    "antiplatelet": {"label": "antiplatelet agents", "ingredients": ["aspirin", "clopidogrel", "prasugrel",
                     "ticagrelor", "dipyridamole", "cilostazol"], "atc": ["B01AC"],
                     "terms": ["aspirin", "antiplatelet", "clopidogrel", "platelet inhibitor", "platelet aggregation"]},
    "doac": {"label": "direct oral anticoagulants", "ingredients": ["apixaban", "rivaroxaban", "edoxaban", "dabigatran"],
             "atc": ["B01AF", "B01AE07"], "terms": ["apixaban", "rivaroxaban", "dabigatran", "edoxaban",
                                                  "direct oral anticoagulant", "factor Xa inhibitor"]},
    "amiodarone": {"label": "amiodarone", "ingredients": ["amiodarone", "dronedarone"], "atc": ["C01BD01", "C01BD07"],
                   "terms": ["amiodarone"]},
    "smx_tmp": {"label": "trimethoprim (incl. sulfamethoxazole-trimethoprim)", "ingredients": ["trimethoprim",
                "sulfamethoxazole"], "atc": ["J01EA01", "J01EE01"], "terms": ["trimethoprim", "sulfamethoxazole"],
                "label_generics": ["SULFAMETHOXAZOLE AND TRIMETHOPRIM"]},
    "azole_metronidazole": {"label": "azole antifungals / metronidazole", "ingredients": ["fluconazole", "metronidazole",
                            "voriconazole", "miconazole"], "atc": ["J02AC01", "J01XD01", "P01AB01", "J02AC03"],
                            "terms": ["fluconazole", "metronidazole", "azole antifungal", "miconazole"]},
    "ssri_snri": {"label": "SSRIs / SNRIs", "ingredients": ["fluoxetine", "sertraline", "paroxetine", "citalopram",
                  "escitalopram", "fluvoxamine", "venlafaxine", "duloxetine", "desvenlafaxine", "vilazodone",
                  "vortioxetine"], "atc": ["N06AB", "N06AX16", "N06AX21", "N06AX23"],
                  "terms": ["SSRI", "SNRI", "selective serotonin reuptake inhibitor", "serotonin and norepinephrine",
                            "serotonergic", "fluoxetine", "sertraline"]},
    "maoi": {"label": "MAO inhibitors", "ingredients": ["phenelzine", "tranylcypromine", "isocarboxazid", "selegiline",
             "rasagiline", "safinamide"], "atc": ["N06AF", "N06AG", "N04BD"],
             "terms": ["MAOI", "MAO inhibitor", "monoamine oxidase inhibitor"]},
    "linezolid_mb": {"label": "linezolid / methylene blue", "ingredients": ["linezolid", "methylene blue"],
                     "atc": ["J01XX08", "V03AB17"], "terms": ["linezolid", "methylene blue"]},
    "tramadol": {"label": "tramadol", "ingredients": ["tramadol"], "atc": ["N02AX02"], "terms": ["tramadol"]},
    "acei": {"label": "ACE inhibitors", "ingredients": ["lisinopril", "enalapril", "ramipril", "benazepril", "captopril",
             "quinapril", "fosinopril", "perindopril", "trandolapril", "moexipril"], "atc": ["C09A", "C09B"],
             "terms": ["ACE inhibitor", "angiotensin converting enzyme", "angiotensin-converting enzyme", "ACEI"]},
    "arb": {"label": "angiotensin receptor blockers", "ingredients": ["losartan", "valsartan", "irbesartan",
            "candesartan", "olmesartan", "telmisartan", "azilsartan", "eprosartan"], "atc": ["C09C", "C09D"],
            "terms": ["angiotensin receptor blocker", "ARB", "angiotensin II receptor"]},
    "arni": {"label": "sacubitril/valsartan (ARNI)", "ingredients": ["sacubitril"], "atc": ["C09DX04"],
             "terms": ["sacubitril", "neprilysin inhibitor"], "label_generics": ["SACUBITRIL AND VALSARTAN"]},
    "aliskiren": {"label": "aliskiren", "ingredients": ["aliskiren"], "atc": ["C09XA02"], "terms": ["aliskiren"]},
    "k_sparing": {"label": "potassium-sparing diuretics / MRAs", "ingredients": ["spironolactone", "eplerenone",
                  "amiloride", "triamterene", "finerenone"], "atc": ["C03DA", "C03DB"],
                  "terms": ["potassium-sparing diuretic", "potassium sparing diuretic", "spironolactone", "eplerenone",
                            "amiloride", "triamterene", "mineralocorticoid receptor antagonist"]},
    "k_supplement": {"label": "potassium supplements", "ingredients": ["potassium chloride", "potassium citrate",
                     "potassium bicarbonate"], "atc": ["A12BA"],
                     "terms": ["potassium supplement", "potassium-containing", "potassium chloride", "salt substitutes"]},
    "raas": {"label": "ACE inhibitors / ARBs", "ingredients": ["lisinopril", "enalapril", "ramipril", "benazepril",
             "captopril", "quinapril", "fosinopril", "perindopril", "trandolapril", "moexipril", "losartan", "valsartan",
             "irbesartan", "candesartan", "olmesartan", "telmisartan", "azilsartan"], "atc": ["C09A", "C09B", "C09C",
             "C09D"], "terms": ["ACE inhibitor", "angiotensin converting enzyme", "angiotensin receptor blocker",
                                "angiotensin II receptor", "ARB"]},
    "thiazide": {"label": "thiazide diuretics", "ingredients": ["hydrochlorothiazide", "chlorthalidone", "indapamide",
                 "metolazone", "chlorothiazide"], "atc": ["C03AA", "C03BA"],
                 "terms": ["thiazide", "diuretic", "hydrochlorothiazide"]},
    "lithium": {"label": "lithium", "ingredients": ["lithium carbonate", "lithium citrate", "lithium"],
                "atc": ["N05AN01"], "terms": ["lithium"]},
    "clopidogrel": {"label": "clopidogrel", "ingredients": ["clopidogrel"], "atc": ["B01AC04"], "terms": ["clopidogrel"]},
    "ppi_2c19": {"label": "omeprazole / esomeprazole", "ingredients": ["omeprazole", "esomeprazole"],
                 "atc": ["A02BC01", "A02BC05"], "terms": ["omeprazole", "esomeprazole"]},
    "statin_3a4": {"label": "simvastatin / lovastatin", "ingredients": ["simvastatin", "lovastatin"],
                   "atc": ["C10AA01", "C10AA02"], "terms": ["simvastatin", "lovastatin"]},
    "simvastatin": {"label": "simvastatin", "ingredients": ["simvastatin"], "atc": ["C10AA01"], "terms": ["simvastatin"]},
    "strong_3a4": {"label": "strong CYP3A4 inhibitors", "ingredients": ["clarithromycin", "erythromycin",
                   "itraconazole", "ketoconazole", "posaconazole", "voriconazole", "ritonavir", "cobicistat",
                   "nefazodone", "telithromycin", "nelfinavir"], "atc": [],
                   "terms": ["strong CYP3A4 inhibitor", "strong CYP3A inhibitor", "clarithromycin", "ketoconazole",
                             "itraconazole", "ritonavir", "CYP3A4 inhibitor", "CYP3A inhibitor"]},
    "gemfibrozil": {"label": "gemfibrozil", "ingredients": ["gemfibrozil"], "atc": ["C10AB04"], "terms": ["gemfibrozil"]},
    "amlodipine": {"label": "amlodipine", "ingredients": ["amlodipine"], "atc": ["C08CA01"], "terms": ["amlodipine"]},
    "methotrexate": {"label": "methotrexate", "ingredients": ["methotrexate"], "atc": ["L01BA01", "L04AX03"],
                     "terms": ["methotrexate"]},
    "metformin": {"label": "metformin", "ingredients": ["metformin"], "atc": ["A10BA02"], "terms": ["metformin"]},
    "iodinated_contrast": {"label": "iodinated contrast media", "ingredients": ["iohexol", "iopamidol", "iodixanol",
                           "ioversol", "iopromide", "iomeprol"], "atc": ["V08A"],
                           "terms": ["iodinated contrast", "contrast agent", "radiologic studies with intravascular"]},
    "digoxin": {"label": "digoxin", "ingredients": ["digoxin"], "atc": ["C01AA05"], "terms": ["digoxin"]},
    "verapamil_diltiazem": {"label": "verapamil / diltiazem", "ingredients": ["verapamil", "diltiazem"],
                            "atc": ["C08DA01", "C08DB01"], "terms": ["verapamil", "diltiazem", "calcium channel blocker",
                                                                    "calcium channel blocking"]},
    "beta_blocker": {"label": "beta-blockers", "ingredients": ["metoprolol", "atenolol", "carvedilol", "propranolol",
                     "bisoprolol", "nebivolol", "labetalol", "nadolol"], "atc": ["C07"],
                     "terms": ["beta-blocker", "beta blocker", "beta-adrenergic blocking", "beta adrenergic blocking",
                               "metoprolol", "propranolol"]},
    "pde5": {"label": "PDE5 inhibitors", "ingredients": ["sildenafil", "tadalafil", "vardenafil", "avanafil"],
             "atc": ["G04BE03", "G04BE08", "G04BE09", "G04BE10"],
             "terms": ["sildenafil", "PDE5 inhibitor", "phosphodiesterase-5", "phosphodiesterase type 5",
                       "phosphodiesterase 5"]},
    "nitrate": {"label": "nitrates", "ingredients": ["nitroglycerin", "isosorbide mononitrate", "isosorbide dinitrate",
                "isosorbide"], "atc": ["C01DA"], "terms": ["nitrate", "nitric oxide donor", "nitroglycerin"]},
    "opioid": {"label": "opioids", "ingredients": ["oxycodone", "hydrocodone", "morphine", "fentanyl", "hydromorphone",
               "tramadol", "codeine", "methadone", "tapentadol", "oxymorphone", "buprenorphine", "meperidine"],
               "atc": ["N02A", "N07BC"], "terms": ["opioid", "opioid analgesic"]},
    "benzodiazepine": {"label": "benzodiazepines (and other CNS depressants)", "ingredients": ["alprazolam", "lorazepam",
                       "diazepam", "clonazepam", "temazepam", "chlordiazepoxide", "midazolam", "triazolam",
                       "clorazepate", "oxazepam"], "atc": ["N05BA", "N05CD"],
                       "terms": ["benzodiazepine", "benzodiazepines"]},
    "tacrolimus": {"label": "tacrolimus / cyclosporine", "ingredients": ["tacrolimus", "cyclosporine"],
                   "atc": ["L04AD02", "L04AD01"], "terms": ["tacrolimus", "cyclosporine"]},
    "colchicine": {"label": "colchicine", "ingredients": ["colchicine"], "atc": ["M04AC01"], "terms": ["colchicine"]},
    "strong_3a4_pgp": {"label": "strong CYP3A4 / P-gp inhibitors", "ingredients": ["clarithromycin", "ketoconazole",
                       "itraconazole", "ritonavir", "cyclosporine", "posaconazole", "voriconazole", "cobicistat"],
                       "atc": [], "terms": ["strong CYP3A4 inhibitor", "P-gp inhibitor", "clarithromycin",
                                            "CYP3A4 inhibitor", "P-glycoprotein"]},
    "tizanidine": {"label": "tizanidine", "ingredients": ["tizanidine"], "atc": ["M03BX02"], "terms": ["tizanidine"]},
    "cyp1a2_strong": {"label": "ciprofloxacin / fluvoxamine (strong CYP1A2 inhibitors)", "ingredients": ["ciprofloxacin",
                      "fluvoxamine"], "atc": ["J01MA02", "N06AB08"],
                      "terms": ["ciprofloxacin", "fluvoxamine", "CYP1A2 inhibitor"]},
    "xanthine_oxidase": {"label": "allopurinol / febuxostat", "ingredients": ["allopurinol", "febuxostat"],
                         "atc": ["M04AA"], "terms": ["allopurinol", "febuxostat", "xanthine oxidase inhibitor"]},
    "thiopurine": {"label": "azathioprine / mercaptopurine", "ingredients": ["azathioprine", "mercaptopurine"],
                   "atc": ["L04AX01", "L01BB02"], "terms": ["azathioprine", "mercaptopurine"]},
    "theophylline": {"label": "theophylline", "ingredients": ["theophylline", "aminophylline"], "atc": ["R03DA"],
                     "terms": ["theophylline"]},
    "ciprofloxacin": {"label": "ciprofloxacin", "ingredients": ["ciprofloxacin"], "atc": ["J01MA02"],
                      "terms": ["ciprofloxacin"]},
    "fluoroquinolone": {"label": "fluoroquinolones", "ingredients": ["ciprofloxacin", "levofloxacin", "moxifloxacin",
                        "ofloxacin"], "atc": ["J01MA"], "terms": ["fluoroquinolone", "quinolone"]},
    "antidiabetic_hypo": {"label": "insulin / sulfonylureas", "ingredients": ["insulin", "insulin isophane",
                          "insulin regular", "insulin glargine", "insulin lispro", "insulin aspart", "glipizide",
                          "glyburide", "glimepiride"], "atc": ["A10A", "A10BB"],
                          "terms": ["antidiabetic", "insulin", "hypoglycemic agent", "sulfonylurea", "glyburide"]},
}

PAIRS = [
    # id, a, b, severity, mechanism, management, [pubmed queries]
    ("warfarin-nsaid", "warfarin", "nsaid", "high",
     "Additive bleeding risk: NSAIDs inhibit platelet function and injure GI mucosa; some displace warfarin from albumin.",
     "Avoid combination; prefer acetaminophen for analgesia. If unavoidable, shortest course, add PPI gastroprotection, monitor INR and for bleeding."),
    ("warfarin-antiplatelet", "warfarin", "antiplatelet", "high",
     "Pharmacodynamic additive bleeding risk (anticoagulant + platelet inhibition).",
     "Confirm a compelling indication (e.g. recent ACS/stent) and planned duration; minimise duration of combined therapy; PPI; monitor INR and bleeding."),
    ("warfarin-amiodarone", "warfarin", "amiodarone", "high",
     "Amiodarone inhibits CYP2C9/CYP3A4/CYP1A2, reducing warfarin clearance; INR rises over weeks and persists for months.",
     "Empirically reduce warfarin dose (commonly 25-50%) when starting amiodarone; check INR weekly for at least 6-8 weeks."),
    ("warfarin-smx-tmp", "warfarin", "smx_tmp", "high",
     "Sulfamethoxazole inhibits CYP2C9 and displaces warfarin, markedly increasing INR.",
     "Prefer an alternative antibiotic; if required, reduce warfarin dose and check INR within 3-5 days."),
    ("warfarin-azole-metronidazole", "warfarin", "azole_metronidazole", "high",
     "Fluconazole/miconazole/voriconazole (CYP2C9) and metronidazole inhibit S-warfarin metabolism, increasing INR.",
     "Avoid or reduce warfarin dose and monitor INR closely during and after the course."),
    ("warfarin-ssri", "warfarin", "ssri_snri", "warn",
     "Serotonergic antidepressants deplete platelet serotonin and impair aggregation; fluoxetine/fluvoxamine also inhibit CYP2C9.",
     "Monitor for bleeding and INR on initiation/dose changes; consider gastroprotection."),
    ("doac-nsaid", "doac", "nsaid", "high",
     "Additive bleeding risk (anticoagulation + platelet inhibition + GI mucosal injury).",
     "Avoid chronic NSAID use; prefer acetaminophen; if needed use the lowest dose for the shortest time with PPI."),
    ("doac-antiplatelet", "doac", "antiplatelet", "high",
     "Additive bleeding risk when an anticoagulant is combined with aspirin or P2Y12 inhibitors.",
     "Reassess the indication for dual therapy; limit duration (e.g. after PCI), add PPI, monitor for bleeding."),
    ("doac-strong-3a4", "doac", "strong_3a4_pgp", "high",
     "Combined strong CYP3A4 and P-gp inhibition increases apixaban/rivaroxaban exposure.",
     "Avoid for rivaroxaban; reduce apixaban dose or avoid per label; monitor for bleeding."),
    ("acei-k-sparing", "acei", "k_sparing", "high",
     "Both reduce renal potassium excretion (aldosterone suppression + blockade): risk of severe hyperkalaemia, especially with CKD or diabetes.",
     "Check potassium and creatinine within 1 week of starting/titrating and periodically; avoid if K+ > 5.0 mmol/L or eGFR < 30."),
    ("arb-k-sparing", "arb", "k_sparing", "high",
     "ARB-mediated aldosterone suppression plus potassium-sparing diuresis: hyperkalaemia.",
     "Monitor potassium and renal function closely; avoid in advanced CKD."),
    ("raas-k-supplement", "raas", "k_supplement", "high",
     "Reduced potassium excretion with RAAS blockade plus exogenous potassium: hyperkalaemia.",
     "Avoid routine potassium supplements/salt substitutes with ACEi/ARB unless hypokalaemic; monitor serum potassium."),
    ("acei-arb-dual-raas", "acei", "arb", "high",
     "Dual RAAS blockade: more hyperkalaemia, hypotension and acute kidney injury without outcome benefit in most patients.",
     "Avoid combining an ACE inhibitor with an ARB; choose one agent.",
     {"b_terms": ["angiotensin receptor blocker", "ARB", "dual blockade", "dual inhibition of the renin-angiotensin"]}),
    ("acei-arni", "acei", "arni", "critical",
     "Neprilysin inhibition (sacubitril) with an ACE inhibitor greatly increases bradykinin and the risk of angioedema.",
     "Contraindicated. Stop the ACE inhibitor at least 36 hours before starting sacubitril/valsartan."),
    ("arni-arb", "arni", "arb", "high",
     "Sacubitril/valsartan already contains an ARB (valsartan); adding another ARB duplicates angiotensin II blockade.",
     "Do not co-prescribe an ARB with sacubitril/valsartan.",
     {"b_terms": ["angiotensin II receptor blocker", "ARB"], "sections": ("drug_interactions", "contraindications",
                                                                          "warnings_and_cautions")}),
    ("raas-aliskiren", "raas", "aliskiren", "high",
     "Dual RAAS blockade with a direct renin inhibitor: hyperkalaemia, hypotension, renal impairment.",
     "Contraindicated with ACEi/ARB in patients with diabetes; avoid if eGFR < 60."),
    ("raas-nsaid", "raas", "nsaid", "high",
     "NSAIDs block prostaglandin-mediated afferent vasodilation while ACEi/ARB block efferent constriction: reduced GFR, AKI and hyperkalaemia; risk is highest with a diuretic too ('triple whammy').",
     "Avoid NSAIDs in patients on ACEi/ARB (especially with a diuretic, CKD or age >= 65); if used, check creatinine and potassium.",
     {"pubmed": ['Lapi F[au] AND "acute kidney injury" AND (diuretics OR angiotensin) AND non-steroidal']}),
    ("ssri-maoi", "ssri_snri", "maoi", "critical",
     "Excess synaptic serotonin: risk of serotonin syndrome (hyperthermia, rigidity, autonomic instability, death).",
     "Contraindicated. Observe washout periods (typically 14 days after an MAOI; 5 weeks after fluoxetine)."),
    ("ssri-linezolid", "ssri_snri", "linezolid_mb", "high",
     "Linezolid and methylene blue are reversible MAO inhibitors: serotonin syndrome.",
     "Avoid; if urgent treatment is required, stop the serotonergic drug and monitor for serotonin toxicity."),
    ("tramadol-ssri", "tramadol", "ssri_snri", "high",
     "Additive serotonergic effects (serotonin syndrome) and lowered seizure threshold; CYP2D6 inhibitors (fluoxetine, paroxetine) also reduce tramadol's active metabolite.",
     "Avoid if possible; otherwise use the lowest dose and monitor for serotonin syndrome and seizures."),
    ("clopidogrel-omeprazole", "clopidogrel", "ppi_2c19", "warn",
     "Omeprazole/esomeprazole inhibit CYP2C19, reducing activation of clopidogrel to its active metabolite.",
     "Avoid omeprazole and esomeprazole; if a PPI is needed use pantoprazole (or an H2 blocker)."),
    ("statin-strong-3a4", "statin_3a4", "strong_3a4", "critical",
     "Strong CYP3A4 inhibition raises simvastatin/lovastatin exposure many-fold: myopathy and rhabdomyolysis.",
     "Contraindicated. Hold the statin during the course or switch to a statin not dependent on CYP3A4 (pravastatin, rosuvastatin)."),
    ("simvastatin-gemfibrozil", "simvastatin", "gemfibrozil", "critical",
     "Gemfibrozil inhibits statin glucuronidation/OATP1B1 uptake: rhabdomyolysis.",
     "Contraindicated; use fenofibrate if a fibrate is needed."),
    ("simvastatin-amlodipine", "simvastatin", "amlodipine", "warn",
     "Amlodipine modestly inhibits CYP3A4, increasing simvastatin exposure and myopathy risk.",
     "Do not exceed simvastatin 20 mg daily with amlodipine; consider atorvastatin or rosuvastatin."),
    ("simvastatin-amiodarone", "simvastatin", "amiodarone", "high",
     "Amiodarone inhibits CYP3A4: increased simvastatin exposure and myopathy/rhabdomyolysis.",
     "Do not exceed simvastatin 20 mg daily with amiodarone; consider an alternative statin."),
    ("methotrexate-trimethoprim", "methotrexate", "smx_tmp", "critical",
     "Additive antifolate effect and reduced renal tubular secretion of methotrexate: pancytopenia, mucositis.",
     "Avoid co-prescription; choose a different antibiotic. If unavoidable, monitor CBC closely."),
    ("methotrexate-nsaid", "methotrexate", "nsaid", "high",
     "NSAIDs reduce renal clearance of methotrexate, increasing toxicity (marrow suppression, GI, renal).",
     "Avoid with high-dose methotrexate; with low-dose regimens monitor CBC, creatinine and LFTs."),
    ("metformin-contrast", "metformin", "iodinated_contrast", "warn",
     "Iodinated contrast can cause acute kidney injury, leading to metformin accumulation and lactic acidosis.",
     "Hold metformin at the time of (or before) intravascular iodinated contrast in patients with eGFR 30-60, liver disease, alcoholism or heart failure; re-check eGFR 48 h after and restart if stable."),
    ("digoxin-amiodarone", "digoxin", "amiodarone", "high",
     "Amiodarone inhibits P-gp and renal/non-renal digoxin clearance; digoxin levels can double.",
     "Reduce digoxin dose by ~50% when starting amiodarone and monitor serum digoxin levels.",
     {"a_terms": ["digoxin concentration", "digoxin"]}),
    ("digoxin-verapamil", "digoxin", "verapamil_diltiazem", "high",
     "Verapamil (and diltiazem) inhibit P-gp, raising digoxin concentrations, and add AV-nodal depression.",
     "Reduce digoxin dose, monitor levels, heart rate and ECG."),
    ("lithium-thiazide", "lithium", "thiazide", "high",
     "Thiazides reduce renal lithium clearance (increased proximal reabsorption): lithium toxicity.",
     "Avoid or reduce lithium dose with close serum lithium monitoring."),
    ("lithium-nsaid", "lithium", "nsaid", "high",
     "NSAIDs reduce renal prostaglandin synthesis and lithium clearance: increased lithium levels.",
     "Avoid; if necessary monitor serum lithium closely when starting or stopping the NSAID."),
    ("lithium-raas", "lithium", "raas", "high",
     "ACE inhibitors/ARBs reduce lithium excretion: lithium toxicity.",
     "Monitor serum lithium frequently after initiation or dose change; consider dose reduction."),
    ("pde5-nitrate", "pde5", "nitrate", "critical",
     "Both increase cGMP-mediated vasodilation: profound, potentially fatal hypotension.",
     "Contraindicated. Do not give nitrates within 24 h of sildenafil/vardenafil or 48 h of tadalafil."),
    ("opioid-benzodiazepine", "opioid", "benzodiazepine", "critical",
     "Additive CNS and respiratory depression (boxed warning): sedation, respiratory depression, coma, death.",
     "Avoid concurrent prescribing; if unavoidable, lowest doses and shortest duration, naloxone access, monitor sedation and respiration.",
     {"pubmed": ['benzodiazepine prescribing patterns deaths drug overdose veterans opioid analgesics']}),
    ("calcineurin-strong-3a4", "tacrolimus", "strong_3a4", "high",
     "Tacrolimus/cyclosporine are CYP3A4/P-gp substrates; strong inhibitors raise levels: nephrotoxicity, neurotoxicity, QT prolongation.",
     "Avoid or reduce calcineurin-inhibitor dose with close trough-level monitoring."),
    ("colchicine-strong-3a4", "colchicine", "strong_3a4_pgp", "critical",
     "Strong CYP3A4/P-gp inhibitors increase colchicine exposure: fatal colchicine toxicity reported, especially with renal/hepatic impairment.",
     "Contraindicated with renal or hepatic impairment; otherwise reduce colchicine dose per label or choose another agent."),
    ("tizanidine-cyp1a2", "tizanidine", "cyp1a2_strong", "critical",
     "Ciprofloxacin and fluvoxamine are strong CYP1A2 inhibitors raising tizanidine exposure ~10-fold: hypotension, sedation.",
     "Contraindicated; choose another antibiotic/antidepressant or muscle relaxant."),
    ("xanthine-oxidase-thiopurine", "xanthine_oxidase", "thiopurine", "critical",
     "Xanthine oxidase inactivates azathioprine/mercaptopurine; inhibition causes accumulation and severe myelosuppression.",
     "Avoid; if essential, reduce the thiopurine dose to one-third to one-quarter and monitor CBC closely."),
    ("beta-blocker-verapamil", "beta_blocker", "verapamil_diltiazem", "high",
     "Additive negative chronotropic/inotropic and AV-nodal effects: bradycardia, heart block, heart failure.",
     "Avoid the combination in heart failure or conduction disease; otherwise monitor heart rate, BP and ECG."),
    ("k-sparing-k-supplement", "k_sparing", "k_supplement", "high",
     "Potassium-sparing diuretics plus exogenous potassium: severe hyperkalaemia.",
     "Avoid potassium supplements with potassium-sparing diuretics unless documented hypokalaemia; monitor potassium."),
    ("theophylline-ciprofloxacin", "theophylline", "ciprofloxacin", "high",
     "Ciprofloxacin inhibits CYP1A2, raising theophylline levels: seizures, arrhythmias.",
     "Avoid or reduce theophylline dose and monitor serum levels."),
    ("fluoroquinolone-antidiabetic", "fluoroquinolone", "antidiabetic_hypo", "warn",
     "Fluoroquinolones cause dysglycaemia (both hypo- and hyperglycaemia), most often with insulin or sulfonylureas.",
     "Monitor blood glucose closely; consider an alternative antibiotic in older or renally impaired patients."),
]

# Renal dosing: anchor = regex that must match a sentence in the label (pins the threshold)
RENAL = [
    {"drug": "metformin", "ingredients": ["metformin"], "metric": "eGFR",
     "anchor": r"eGFR.{0,60}below 30", "rules": [
        {"below": 30, "action": "Contraindicated (eGFR < 30 mL/min/1.73 m2). Stop metformin.", "severity": "critical"},
        {"below": 45, "at_or_above": 30, "action": "Do not initiate; if already taking, assess benefit-risk of continuing.", "severity": "warn"}]},
    {"drug": "rivaroxaban", "ingredients": ["rivaroxaban"], "metric": "CrCl",
     # some generic rivaroxaban SPLs carve out the AF indication; cite the innovator label
     "label_search": 'openfda.brand_name:"XARELTO"',
     "anchor": r"CrCl 30 to <50 mL/min.{0,80}15 mg once daily", "rules": [
        {"below": 50, "at_or_above": 30, "action": "Non-valvular AF: reduce to 15 mg once daily with the evening meal.", "severity": "warn"},
        {"below": 30, "action": "Severe renal impairment: limited data; avoid if CrCl < 15 mL/min (see label 8.6).", "severity": "high"}]},
    {"drug": "dabigatran", "ingredients": ["dabigatran"], "metric": "CrCl",
     "anchor": r"(CrCl|creatinine clearance) ?15.{0,12}30.{0,100}75 mg", "rules": [
        {"below": 30, "at_or_above": 15, "action": "Non-valvular AF: 75 mg twice daily; avoid for VTE treatment.", "severity": "high"},
        {"below": 15, "action": "Dosing recommendations cannot be provided (CrCl < 15 mL/min or dialysis); avoid.", "severity": "critical"}]},
    {"drug": "edoxaban", "ingredients": ["edoxaban"], "metric": "CrCl",
     "anchor": r"(CrCl|creatinine clearance).{0,30}(15|50)", "rules": [
        {"below": 50, "at_or_above": 15, "action": "Reduce dose to 30 mg once daily.", "severity": "warn"},
        {"below": 15, "action": "Not recommended (CrCl < 15 mL/min).", "severity": "high"}]},
    {"drug": "apixaban", "ingredients": ["apixaban"], "metric": "SCr/age/weight",
     "note": "The label reduces the AF dose on serum creatinine >= 1.5 mg/dL plus age >= 80 or weight <= 60 kg, not on "
             "eGFR; CareLoop uses eGFR < 30 only as a trigger to review those criteria.",
     "anchor": r"serum creatinine (greater than or equal to|≥) ?1\.5", "rules": [
        {"below": 30, "action": "Review dose-reduction criteria (any 2 of: age >= 80 y, weight <= 60 kg, serum creatinine >= 1.5 mg/dL -> 2.5 mg twice daily).", "severity": "warn"}]},
    {"drug": "enoxaparin", "ingredients": ["enoxaparin"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CrCl).{0,30}30", "rules": [
        {"below": 30, "action": "Reduce dose (e.g. 1 mg/kg once daily for treatment; 30 mg once daily for prophylaxis).", "severity": "high"}]},
    {"drug": "gabapentin", "ingredients": ["gabapentin"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CrCl).{0,80}(30|60)", "rules": [
        {"below": 60, "at_or_above": 30, "action": "Reduce total daily dose (400-1400 mg/day in 2 divided doses).", "severity": "warn"},
        {"below": 30, "at_or_above": 15, "action": "Reduce to 200-700 mg/day once daily.", "severity": "high"},
        {"below": 15, "action": "Reduce to 100-300 mg/day; supplemental dose after haemodialysis.", "severity": "high"}]},
    {"drug": "pregabalin", "ingredients": ["pregabalin"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CLcr|CrCl).{0,60}60", "rules": [
        {"below": 60, "action": "Reduce dose according to creatinine clearance (label table).", "severity": "warn"}]},
    {"drug": "nitrofurantoin", "ingredients": ["nitrofurantoin"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CrCl).{0,30}60", "rules": [
        {"below": 60, "action": "Label contraindication (anuria, oliguria or significant renal impairment, CrCl < 60 mL/min); Beers 2023: avoid if CrCl < 30.", "severity": "high"}]},
    {"drug": "spironolactone", "ingredients": ["spironolactone"], "metric": "eGFR",
     "anchor": r"eGFR.{0,40}30", "rules": [
        {"below": 50, "at_or_above": 30, "action": "Heart failure: consider starting at 25 mg every other day; monitor potassium.", "severity": "warn"},
        {"below": 30, "action": "Hyperkalaemia risk high; generally avoid (not studied / not recommended).", "severity": "high"}]},
    {"drug": "NSAIDs (naproxen)", "ingredients": ["naproxen", "ibuprofen", "diclofenac", "meloxicam", "celecoxib",
                                                   "ketorolac", "indomethacin"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CrCl|renal).{0,80}30", "rules": [
        {"below": 30, "action": "Not recommended in advanced renal disease (CrCl < 30); if unavoidable monitor renal function.", "severity": "high"},
        {"below": 60, "at_or_above": 30, "action": "Use lowest dose for shortest duration; monitor creatinine and potassium.", "severity": "warn"}]},
    {"drug": "sitagliptin", "ingredients": ["sitagliptin"], "metric": "eGFR",
     "anchor": r"eGFR.{0,50}(30|45)", "rules": [
        {"below": 45, "at_or_above": 30, "action": "Reduce to 50 mg once daily.", "severity": "warn"},
        {"below": 30, "action": "Reduce to 25 mg once daily.", "severity": "warn"}]},
    {"drug": "empagliflozin", "ingredients": ["empagliflozin"], "metric": "eGFR",
     "anchor": r"eGFR.{0,60}30", "rules": [
        {"below": 30, "action": "Not recommended for glycaemic control; continue only for cardio-renal indications per label.", "severity": "warn"}]},
    {"drug": "dapagliflozin", "ingredients": ["dapagliflozin"], "metric": "eGFR",
     "anchor": r"eGFR (less than|<) ?25", "rules": [
        {"below": 25, "action": "Do not initiate (eGFR < 25 mL/min/1.73 m2); patients already on therapy may continue for CKD/HF indications per label.", "severity": "warn"}]},
    {"drug": "colchicine", "ingredients": ["colchicine"], "metric": "CrCl",
     "anchor": r"Cl ?cr 30 to 50", "rules": [
        {"below": 50, "at_or_above": 30, "action": "Moderate impairment: monitor closely for colchicine toxicity; dose reduction may be necessary.", "severity": "warn"},
        {"below": 30, "action": "Severe impairment: reduce dose (e.g. FMF start 0.3 mg/day; gout-flare course not repeated within 2 weeks).", "severity": "high"}]},
    {"drug": "famotidine", "ingredients": ["famotidine"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CLcr|CrCl) ?(less than|<) ?60", "rules": [
        {"below": 60, "action": "Reduce dose/frequency (CNS adverse reactions reported in renal impairment).", "severity": "warn"}]},
    {"drug": "tramadol", "ingredients": ["tramadol"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CLcr|CrCl).{0,40}30", "rules": [
        {"below": 30, "action": "Increase dosing interval to every 12 h; maximum 200 mg/day (avoid extended-release).", "severity": "high"}]},
    {"drug": "levetiracetam", "ingredients": ["levetiracetam"], "metric": "CrCl",
     "anchor": r"(creatinine clearance|CLcr|CrCl).{0,60}(50|80)", "rules": [
        {"below": 80, "action": "Adjust dose by creatinine clearance (label table).", "severity": "warn"}]},
    {"drug": "sulfamethoxazole-trimethoprim", "ingredients": ["sulfamethoxazole", "trimethoprim"], "metric": "CrCl",
     "label_generic": "SULFAMETHOXAZOLE AND TRIMETHOPRIM",
     "anchor": r"(creatinine clearance|CrCl).{0,60}(15|30)", "rules": [
        {"below": 30, "at_or_above": 15, "action": "Use half the usual dose.", "severity": "warn"},
        {"below": 15, "action": "Not recommended.", "severity": "high"}]},
]

BEERS_PMID_QUERY = 'American Geriatrics Society 2023 updated AGS Beers Criteria potentially inappropriate medication'
BEERS = [
    ("first-gen-antihistamines", "First-generation antihistamines",
     ["diphenhydramine", "hydroxyzine", "chlorpheniramine", "promethazine", "meclizine", "doxylamine", "cyproheptadine",
      "dimenhydrinate", "brompheniramine", "carbinoxamine", "clemastine", "triprolidine", "dexchlorpheniramine"],
     ["R06AA", "R06AB", "R06AD", "R06AE05"], "Avoid.",
     "Highly anticholinergic; reduced clearance with age: confusion, dry mouth, constipation, falls.", None, "warn"),
    ("benzodiazepines", "Benzodiazepines", ["alprazolam", "lorazepam", "diazepam", "clonazepam", "temazepam",
     "chlordiazepoxide", "triazolam", "clorazepate", "oxazepam", "estazolam", "midazolam"], ["N05BA", "N05CD"], "Avoid.",
     "Increased sensitivity and slower metabolism: cognitive impairment, delirium, falls, fractures, motor-vehicle crashes.", None, "high"),
    ("z-drugs", "Nonbenzodiazepine hypnotics (Z-drugs)", ["zolpidem", "eszopiclone", "zaleplon"], ["N05CF"], "Avoid.",
     "Adverse events similar to benzodiazepines (delirium, falls, fractures) with minimal improvement in sleep.", None, "high"),
    ("muscle-relaxants", "Skeletal muscle relaxants", ["cyclobenzaprine", "methocarbamol", "carisoprodol", "metaxalone",
     "orphenadrine", "chlorzoxazone"], ["M03BA", "M03BB", "M03BC", "M03BX08"], "Avoid.",
     "Poorly tolerated (anticholinergic effects, sedation, fracture risk); effectiveness at tolerated doses is questionable.", None, "warn"),
    ("tertiary-tca", "Tricyclic antidepressants (highly anticholinergic)", ["amitriptyline", "imipramine", "clomipramine",
     "doxepin", "desipramine", "nortriptyline", "protriptyline", "trimipramine"], ["N06AA"], "Avoid (doxepin <= 6 mg/day is acceptable).",
     "Highly anticholinergic, sedating; orthostatic hypotension.", None, "warn"),
    ("sulfonylureas", "Sulfonylureas (all)", ["glyburide", "glimepiride", "glipizide", "glibenclamide", "tolbutamide"],
     ["A10BB"], "Avoid as first- or second-line monotherapy or add-on unless substantial barriers to metformin, GLP-1 RA or SGLT2i.",
     "Higher risk of cardiovascular events, all-cause mortality and hypoglycaemia; long-acting agents (glyburide, glimepiride) carry the highest risk.", None, "warn"),
    ("nsaids-chronic", "Non-COX-selective NSAIDs (oral)", ["ibuprofen", "naproxen", "diclofenac", "meloxicam", "indomethacin",
     "ketorolac", "etodolac", "nabumetone", "piroxicam", "ketoprofen", "sulindac", "diflunisal", "oxaprozin", "flurbiprofen"],
     ["M01AB", "M01AC", "M01AE", "M01AX"], "Avoid chronic use unless other alternatives are not effective and a gastroprotective agent can be taken; avoid with CrCl < 30.",
     "GI bleeding/peptic ulcer risk in high-risk groups (age > 75, anticoagulants, antiplatelets, corticosteroids); can raise BP and induce kidney injury.", None, "high"),
    ("ppi-long-term", "Proton-pump inhibitors", ["omeprazole", "esomeprazole", "pantoprazole", "lansoprazole", "rabeprazole",
     "dexlansoprazole"], ["A02BC"], "Avoid scheduled use > 8 weeks unless high-risk (oral corticosteroids, chronic NSAID use), erosive esophagitis, Barrett's or demonstrated need.",
     "Risk of C. difficile infection, pneumonia, GI malignancy, bone loss and fractures.", "duration > 8 weeks", "warn"),
    ("aspirin-primary-prevention", "Aspirin for primary prevention of CVD", ["aspirin"], ["B01AC06", "N02BA01"],
     "Avoid starting aspirin for primary prevention; consider deprescribing in those already taking it for primary prevention.",
     "Risk of major bleeding increases markedly with age; lack of net benefit for primary prevention.",
     "only when there is no established ASCVD (secondary-prevention use is appropriate)", "warn"),
    ("warfarin-initial", "Warfarin (as initial therapy)", ["warfarin"], ["B01AA03"],
     "Avoid starting warfarin as first-line therapy for VTE or non-valvular AF unless DOACs are contraindicated or there are substantial barriers.",
     "Higher risk of major and intracranial bleeding than DOACs, similar or lower effectiveness; continuing in patients well controlled on warfarin may be reasonable.",
     "initiation", "warn"),
    ("rivaroxaban-long-term", "Rivaroxaban (long-term AF/VTE)", ["rivaroxaban"], ["B01AF01"],
     "Avoid for long-term treatment of non-valvular AF or VTE in favour of safer anticoagulant alternatives (e.g. apixaban).",
     "Higher risk of major and GI bleeding in older adults than other DOACs, particularly apixaban.", None, "warn"),
    ("dabigatran-caution", "Dabigatran", ["dabigatran"], ["B01AE07"], "Use with caution.",
     "Increased risk of GI bleeding compared with warfarin and other DOACs in older adults; avoid if CrCl < 30.", None, "info"),
    ("metoclopramide", "Metoclopramide", ["metoclopramide"], ["A03FA01"], "Avoid unless for gastroparesis, with duration not exceeding 12 weeks.",
     "Can cause extrapyramidal effects including tardive dyskinesia; risk greater in frail older adults.", None, "warn"),
    ("meperidine", "Meperidine", ["meperidine", "pethidine"], ["N02AB02"], "Avoid, especially in chronic kidney disease.",
     "Oral analgesic not effective at commonly used doses; neurotoxic metabolite (normeperidine) may cause delirium.", None, "high"),
    ("estrogens", "Estrogens (oral and transdermal)", ["estradiol", "conjugated estrogens", "estrogens, conjugated",
     "esterified estrogens", "estropipate"], ["G03CA", "G03CX"], "Avoid systemic estrogen (vaginal low-dose is acceptable).",
     "Evidence of carcinogenic potential (breast and endometrium); lack of cardioprotection and cognitive protection in older women.", None, "warn"),
    ("megestrol", "Megestrol", ["megestrol"], ["L02AB01", "G03AC05"], "Avoid.",
     "Minimal effect on weight; increases risk of thrombotic events and possibly death.", None, "warn"),
    ("antipsychotics", "Antipsychotics (first and second generation)", ["haloperidol", "quetiapine", "olanzapine",
     "risperidone", "aripiprazole", "ziprasidone", "chlorpromazine", "lurasidone", "clozapine", "paliperidone"], ["N05A"],
     "Avoid, except for schizophrenia, bipolar disorder, adjunct for major depression, or short-term antiemetic use.",
     "Increased risk of stroke, cognitive decline and mortality in persons with dementia.", None, "warn"),
    ("digoxin-first-line", "Digoxin", ["digoxin"], ["C01AA05"],
     "Avoid as first-line therapy for AF or heart failure; if used, avoid doses > 0.125 mg/day.",
     "Decreased renal clearance increases toxicity risk; higher doses give no additional benefit.", "dose > 0.125 mg/day", "warn"),
    ("nitrofurantoin", "Nitrofurantoin", ["nitrofurantoin"], ["J01XE01"],
     "Avoid in individuals with CrCl < 30 mL/min or for long-term suppression.",
     "Potential for pulmonary toxicity, hepatotoxicity and peripheral neuropathy; safer alternatives available.", None, "warn"),
    ("opioid-benzo-combo", "Opioids combined with benzodiazepines", ["oxycodone", "hydrocodone", "morphine", "fentanyl",
     "hydromorphone", "tramadol", "codeine", "methadone", "tapentadol", "oxymorphone"], ["N02A"],
     "Avoid concurrent opioid and benzodiazepine (or gabapentinoid) use.",
     "Increased risk of overdose and respiratory depression.", "only with concurrent benzodiazepine or gabapentinoid", "high"),
]


class _NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data: object) -> bool:
        return True


def _dump(obj: dict) -> str:
    return yaml.dump(obj, Dumper=_NoAliasDumper, sort_keys=False, width=110, allow_unicode=True)


def _quote(text: str, limit: int = 420) -> str:
    t = re.sub(r"\s+", " ", text).strip()
    return t if len(t) <= limit else t[: limit - 1] + "…"


class Builder:
    def __init__(self) -> None:
        http = HttpClient(mode="live")
        self.fda = OpenFdaClient(http)
        self.pubmed = PubMedClient(http)
        self._labels: dict[str, DrugLabel | None] = {}
        self.problems: list[str] = []

    def label(self, ingredient: str, generic: bool = False) -> DrugLabel | None:
        key = f"{'G:' if generic else ''}{ingredient}"
        if key not in self._labels:
            self._labels[key] = self.fda.label(generic=ingredient) if generic else self.fda.label(ingredient)
        return self._labels[key]

    def label_citation(self, lab: DrugLabel, drug: str, section: str, quote: str) -> dict:
        return {"kind": "openfda", "id": lab.set_id, "url": lab.url, "drug": drug, "section": section,
                "label_title": lab.source.label, "effective_time": lab.effective_time, "quote": _quote(quote),
                "retrieved": TODAY}

    def find_side(self, src_group: dict, other_group: dict, terms: list[str] | None = None,
                  sections: tuple[str, ...] = SECTIONS) -> dict | None:
        """Cite a label of ``src_group`` whose safety text mentions ``other_group`` (terms tried in order)."""
        terms = terms or list(dict.fromkeys(other_group["terms"] + other_group["ingredients"]))
        sources = [(g, True) for g in src_group.get("label_generics", [])] + \
            [(i, False) for i in src_group["ingredients"][:4]]
        for ing, is_generic in sources:
            lab = self.label(ing, generic=is_generic)
            if not lab:
                continue
            hits = find_mentions(lab, terms, sections=sections, window=280)
            if hits:
                best = sorted(hits, key=lambda h: sections.index(h.section))[0]
                return self.label_citation(lab, ing, best.section, best.text)
        return None

    def pubmed_citation(self, query: str) -> dict | None:
        res = self.pubmed.esearch(query, n=3)
        if not res.pmids:
            return None
        art = self.pubmed.efetch(res.pmids[:1])[0]
        return {"kind": "pubmed", "id": art.pmid, "url": art.url, "title": art.title, "journal": art.journal,
                "year": art.year, "retrieved": TODAY}

    def interactions(self) -> list[dict]:
        rows = []
        for spec in PAIRS:
            pid, a, b, sev, mech, mgmt = spec[:6]
            opts = spec[6] if len(spec) > 6 else {}
            ga, gb = G[a], G[b]
            secs = opts.get("sections", SECTIONS)
            cites = [c for c in (self.find_side(ga, gb, opts.get("b_terms"), secs),
                                 self.find_side(gb, ga, opts.get("a_terms"), secs)) if c]
            for q in opts.get("pubmed", []):
                c = self.pubmed_citation(q)
                if c:
                    cites.append(c)
            if not cites:
                self.problems.append(f"interaction {pid}: no citation found")
                continue
            rows.append({"id": pid, "severity": sev,
                         "a": {k: ga[k] for k in ("label", "ingredients", "atc")},
                         "b": {k: gb[k] for k in ("label", "ingredients", "atc")},
                         "mechanism": mech, "management": mgmt, "citations": cites})
            print(f"  {pid:34s} {len(cites)} citation(s): " + ", ".join(f"{c['kind']}:{c['id'][:8]}/{c.get('section', '')}" for c in cites))
        return rows

    def renal(self) -> list[dict]:
        rows = []
        for spec in RENAL:
            drug = spec.get("label_generic") or spec["ingredients"][0]
            if spec.get("label_search"):
                found_labels = self.fda.search(spec["label_search"])
                lab = max(found_labels, key=lambda lb: len(lb.sections.get("dosage_and_administration", "")),
                          default=None)
            else:
                lab = self.label(drug, generic=bool(spec.get("label_generic")))
            if not lab:
                self.problems.append(f"renal {spec['drug']}: no label")
                continue
            pat = re.compile(spec["anchor"], re.I | re.S)
            found = None
            for sec in ("renal", "dosage_and_administration", "contraindications", "use_in_specific_populations",
                        "warnings_and_cautions", "warnings", "precautions"):
                text = lab.sections.get(sec, "")
                m = pat.search(text)
                if m:  # quote a window centred on the anchor so the threshold is always in the quote
                    lo, hi = max(0, m.start() - 120), min(len(text), m.end() + 140)
                    found = (sec, ("…" if lo else "") + text[lo:hi] + ("…" if hi < len(text) else ""))
                if found:
                    break
            if not found:
                self.problems.append(f"renal {spec['drug']}: anchor {spec['anchor']!r} not found in label {lab.set_id}")
                continue
            row = {k: v for k, v in spec.items() if k not in ("anchor", "label_generic", "label_search")}
            row["citations"] = [self.label_citation(lab, drug, found[0], found[1])]
            rows.append(row)
            print(f"  renal {spec['drug']:28s} {lab.set_id[:8]} [{found[0]}] {_quote(found[1], 110)}")
        return rows

    def beers(self) -> tuple[list[dict], dict]:
        res = self.pubmed.esearch(BEERS_PMID_QUERY, n=5)
        arts = self.pubmed.efetch(res.pmids)
        guideline = next((a for a in arts if "2023" in a.title and "Beers" in a.title and "updated" in a.title.lower()), None)
        if guideline is None:
            self.problems.append("Beers 2023 guideline PMID not found")
            return [], {}
        cite = {"kind": "pubmed", "id": guideline.pmid, "url": guideline.url, "title": guideline.title,
                "journal": guideline.journal, "year": guideline.year, "retrieved": TODAY}
        rows = []
        for bid, label, ings, atc, rec, why, cond, sev in BEERS:
            rows.append({"id": bid, "label": label, "ingredients": ings, "atc": atc, "recommendation": rec,
                         "rationale": why, "condition": cond, "severity": sev, "min_age": 65, "citations": [dict(cite)]})
        print(f"  Beers: {len(rows)} entries citing PMID {guideline.pmid}: {guideline.title[:90]}")
        return rows, cite


def main() -> int:
    b = Builder()
    OUT.mkdir(parents=True, exist_ok=True)
    print("interaction pairs:")
    inter = b.interactions()
    print("renal dosing:")
    renal = b.renal()
    print("beers:")
    beers, beers_cite = b.beers()
    header = {"version": 1, "generated": TODAY, "generator": "scripts/build_knowledge.py",
              "disclaimer": "Curated decision-support subset for CareLoop demos; not a complete drug-interaction "
                            "compendium. Verify against current labeling and clinical judgement."}
    (OUT / "interactions.yaml").write_text(_dump({**header, "pairs": inter}))
    (OUT / "renal_dosing.yaml").write_text(_dump(
        {**header, "note": "Labels define thresholds by CrCl (Cockcroft-Gault) for most drugs; CareLoop applies them "
                           "to the latest eGFR Observation as an approximation and says so in each finding.",
         "drugs": renal}))
    (OUT / "beers_2023.yaml").write_text(_dump({**header, "source": dict(beers_cite), "min_age": 65, "entries": beers}))
    if b.problems:
        print("\nUNVERIFIED ROWS (excluded):", *b.problems, sep="\n  ")
        return 1
    print(f"\nwrote {len(inter)} pairs, {len(renal)} renal drugs, {len(beers)} Beers entries to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
