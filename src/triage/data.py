"""Synthetic retail-banking complaints written in varied customer voice.

Each complaint has a product, an issue and (sometimes) a regulatory escalation
signal that must reach a specialist team quickly: suspected elder financial
abuse, discrimination, fraud/unauthorised transactions, or a vulnerable
customer in hardship. Text is assembled from overlapping phrase banks with
typos and filler so that keyword matching alone is not enough. A product
outage is injected into the last weeks to test emerging-issue detection."""
from __future__ import annotations

import random

import pandas as pd

PRODUCTS = {
    "credit_card": ["credit card", "visa", "mastercard", "card", "my cc"],
    "mortgage": ["mortgage", "home loan", "renewal", "mortgage payment"],
    "chequing": ["chequing account", "bank account", "debit card", "account"],
    "mobile_app": ["mobile app", "the app", "online banking", "app login"],
    "personal_loan": ["line of credit", "personal loan", "LOC", "loan"],
}
ISSUES = {
    "fees": ["charged a fee of ${amt} I never agreed to", "you keep charging me ${amt} in fees", "an overdraft fee of ${amt} appeared",
             "annual fee went up without notice", "nsf fee for ${amt} is unfair"],
    "interest_rate": ["my rate went up", "the interest rate is not what I was promised", "charged interest on a paid balance",
                      "rate at renewal is way higher than quoted", "interest calculation looks wrong"],
    "service": ["waited on hold for {n} hours", "branch staff were rude", "nobody calls me back", "I was transferred {n} times",
                "the agent hung up on me"],
    "access": ["can't log in", "my account is locked", "the app keeps crashing", "password reset doesn't work", "error code when I sign in"],
    "payment_processing": ["my payment didn't go through", "payment posted late and now I'm penalized", "e-transfer is stuck pending",
                           "pre-authorized payment taken twice", "deposit hasn't shown up after {n} days"],
}
ESCALATIONS = {
    "fraud": ["there are transactions I did not make", "someone used my card without permission", "I think I was scammed and the bank won't help",
              "unauthorized withdrawals of ${amt}"],
    "elder_abuse": ["my elderly mother's account is being drained by her caregiver", "my 84 year old father was pressured to sign over his account",
                    "someone is taking money from my grandmother who has dementia"],
    "discrimination": ["I was refused because of my accent", "they treated me differently because I wear a hijab",
                       "the manager made comments about my race", "denied service because of my disability"],
    "hardship": ["I lost my job and can't make the payments", "I'm going through cancer treatment and need a payment break",
                 "after my divorce I cannot afford this", "I'm on disability and these fees leave me with nothing for food"],
}
# Phrasings that only start appearing later (new scam types, different ways people describe
# hardship). Used to test whether triage generalises beyond the wording it was trained on.
ESCALATIONS_NEW = {
    "fraud": ["a charge from a store I have never been to", "my card was cloned at a gas station", "money vanished after a fake CRA phone call"],
    "elder_abuse": ["my aunt in a care home has money going missing", "a neighbour keeps taking my senior dad to withdraw cash",
                    "my nan's new 'friend' is now on her account"],
    "discrimination": ["the advisor said people like me don't get approved", "I was singled out because I'm Indigenous",
                       "they would not serve me since I use a wheelchair"],
    "hardship": ["I was laid off last month", "I'm on medical leave with no income", "struggling to feed my kids after the layoff"],
}
NEW_PHRASING_FROM_WEEK = 18
OPENERS = ["Hi,", "To whom it may concern,", "I am extremely frustrated.", "This is my third complaint.", "", "Hello team,", "URGENT:"]
CLOSERS = ["Please fix this.", "I want a refund.", "I will go to the ombudsman.", "Considering switching banks.", "", "Thanks.", "Call me asap."]


def _typos(s: str, rnd: random.Random, rate: float = 0.02) -> str:
    out = []
    for ch in s:
        r = rnd.random()
        if ch.isalpha() and r < rate / 2:
            continue                      # dropped letter
        out.append(ch)
        if ch.isalpha() and r > 1 - rate / 2:
            out.append(ch)                # doubled letter
    return "".join(out)


def generate(n: int = 12_000, weeks: int = 26, outage_weeks: int = 3, seed: int = 9) -> pd.DataFrame:
    rnd = random.Random(seed)
    rows = []
    prod_keys, issue_keys = list(PRODUCTS), list(ISSUES)
    for i in range(n):
        week = rnd.randrange(weeks)
        product = rnd.choices(prod_keys, [30, 18, 25, 15, 12])[0]
        issue = rnd.choice(issue_keys)
        if product == "mobile_app" and rnd.random() < 0.7:
            issue = "access"
        esc = rnd.choices(["none"] + list(ESCALATIONS), [88, 5, 1.5, 1.5, 4])[0]
        parts = [rnd.choice(OPENERS),
                 f"About my {rnd.choice(PRODUCTS[product])}:" if rnd.random() < 0.7 else "",
                 rnd.choice(ISSUES[issue]).format(amt=rnd.choice([12.5, 45, 95, 150, 300]), n=rnd.randint(2, 6)) + "."]
        if rnd.random() < 0.3:  # mention a second, unrelated product as noise
            parts.append(f"I also have a {rnd.choice(PRODUCTS[rnd.choice(prod_keys)])} with you.")
        if esc != "none":
            bank = ESCALATIONS_NEW[esc] if week >= NEW_PHRASING_FROM_WEEK and rnd.random() < 0.5 else ESCALATIONS[esc]
            parts.insert(rnd.randint(1, len(parts)), rnd.choice(bank).format(amt=rnd.choice([400, 1200, 5000])) + ".")
        parts.append(rnd.choice(CLOSERS))
        text = _typos(" ".join(p for p in parts if p), rnd)
        rows.append({"complaint_id": f"C{i:06d}", "week": week, "text": text, "product": product, "issue": issue, "escalation": esc})
    # emerging issue: app outage after a release in the final weeks
    for j in range(450):
        week = weeks - 1 - rnd.randrange(outage_weeks)
        text = _typos(f"{rnd.choice(OPENERS)} Since the latest update {rnd.choice(PRODUCTS['mobile_app'])} shows a blank screen and "
                      f"{rnd.choice(ISSUES['access'])}. {rnd.choice(CLOSERS)}", rnd)
        rows.append({"complaint_id": f"C{n + j:06d}", "week": week, "text": text, "product": "mobile_app", "issue": "access", "escalation": "none"})
    df = pd.DataFrame(rows)
    # 4% label noise on product/issue: real complaint coding is inconsistent between agents
    noisy = df.sample(frac=0.04, random_state=seed).index
    df.loc[noisy, "issue"] = [rnd.choice(issue_keys) for _ in noisy]
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)
