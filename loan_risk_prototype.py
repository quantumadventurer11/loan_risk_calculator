#!/usr/bin/env python3
# loan_risk_prototype.py
# Standalone prototype for secured business-loan risk with fairness post-processing
import json, csv, math, random
from typing import List, Dict, Tuple

random.seed(42)

FEATURES = [
    "credit_score", "utilization", "delinquencies", "bankruptcies",
    "revenue_trend", "dscr", "margin", "cash_runway_months",
    "total_debt", "collateral_ltv", "biz_age_years", "industry_risk",
    "owner_experience_years", "tax_compliant", "fraud_flag"
]

PROTECTED_KEY = "minority_ethnicity"  # 1 = minority, 0 = majority
LABEL_KEY = "default_within_2y"

class LogisticRegressionScratch:
    def __init__(self, lr=0.05, epochs=600, l2=0.001):
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.weights = []
        self.bias = 0.0

    @staticmethod
    def _sigmoid(z):
        if z < -700:
            return 0.0
        return 1.0/(1.0+math.exp(-z))

    def fit(self, X: List[List[float]], y: List[int]):
        n = len(X); m = len(X[0])
        self.weights = [0.0]*m; self.bias = 0.0
        for _ in range(self.epochs):
            grad_w = [0.0]*m; grad_b = 0.0
            for i in range(n):
                z = sum(self.weights[j]*X[i][j] for j in range(m)) + self.bias
                p = self._sigmoid(z)
                e = p - y[i]
                for j in range(m):
                    grad_w[j] += e*X[i][j]
                grad_b += e
            for j in range(m):
                grad_w[j] = grad_w[j]/n + self.l2*self.weights[j]
                self.weights[j] -= self.lr*grad_w[j]
            self.bias -= self.lr*(grad_b/n)

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        probs = []
        for xi in X:
            z = sum(self.weights[j]*xi[j] for j in range(len(self.weights))) + self.bias
            probs.append(self._sigmoid(z))
        return probs

def gen_business(n=1200):
    rows = []
    for _ in range(n):
        minority = 1 if random.random() < 0.20 else 0
        credit_score = max(300, min(850, int(random.gauss(680 - 20*minority, 50))))
        utilization = max(0.0, min(1.5, random.gauss(0.45 + 0.05*minority, 0.18)))
        delinq = max(0, int(abs(random.gauss(0.6 + 0.2*minority, 0.9))))
        bankrupt = 1 if random.random() < (0.03 + 0.01*minority) else 0
        revenue_trend = random.gauss(0.05 - 0.01*minority, 0.12)
        dscr = max(0.1, random.gauss(1.5 - 0.1*minority, 0.5))
        margin = random.gauss(0.14 - 0.01*minority, 0.08)
        cash_runway = max(0, int(random.gauss(6 - 0.5*minority, 3)))
        total_debt = max(0.0, random.gauss(200_000 + 20_000*minority, 100_000))
        collateral_ltv = max(0.0, min(2.0, random.gauss(0.65 + 0.02*minority, 0.15)))
        biz_age = max(0.1, random.gauss(4.5 - 0.3*minority, 2.0))
        industry_risk = max(0.0, min(1.0, random.random()))
        owner_exp = max(0.0, random.gauss(7 - 0.5*minority, 3.0))
        tax_comp = 1 if random.random() > (0.06 + 0.02*minority) else 0
        fraud_flag = 1 if random.random() < (0.02 + 0.01*minority) else 0

        z = (
            -0.006*(credit_score-680)
            + 0.8*utilization
            + 0.35*delinq
            + 1.2*bankrupt
            - 2.2*revenue_trend
            - 0.9*dscr
            - 0.7*margin
            - 0.02*cash_runway
            + 0.000003*total_debt
            + 0.9*collateral_ltv
            - 0.1*biz_age
            + 0.8*industry_risk
            - 0.05*owner_exp
            + (0.9 if tax_comp==0 else 0.0)
            + (2.0 if fraud_flag==1 else 0.0)
        )
        z += random.gauss(0, 0.8)
        p_default = 1/(1+math.exp(-z))
        default = 1 if random.random() < p_default else 0

        rows.append({
            PROTECTED_KEY: minority,
            "credit_score": credit_score,
            "utilization": utilization,
            "delinquencies": delinq,
            "bankruptcies": bankrupt,
            "revenue_trend": revenue_trend,
            "dscr": dscr,
            "margin": margin,
            "cash_runway_months": cash_runway,
            "total_debt": total_debt,
            "collateral_ltv": collateral_ltv,
            "biz_age_years": biz_age,
            "industry_risk": industry_risk,
            "owner_experience_years": owner_exp,
            "tax_compliant": tax_comp,
            "fraud_flag": fraud_flag,
            "default_within_2y": default
        })
    return rows

def to_matrix(rows: List[Dict]) -> Tuple[List[List[float]], List[int], List[int]]:
    X = []; y = []; g = []
    for r in rows:
        xi = [
            (r["credit_score"]-680)/200.0,
            r["utilization"],
            r["delinquencies"],
            r["bankruptcies"],
            r["revenue_trend"],
            r["dscr"],
            r["margin"],
            r["cash_runway_months"]/12.0,
            r["total_debt"]/300000.0,
            r["collateral_ltv"],
            r["biz_age_years"]/10.0,
            r["industry_risk"],
            r["owner_experience_years"]/10.0,
            1.0 if r["tax_compliant"]==0 else 0.0,
            1.0 if r["fraud_flag"]==1 else 0.0
        ]
        X.append(xi)
        y.append(r[LABEL_KEY])
        g.append(r[PROTECTED_KEY])
    return X, y, g

def tpr_gap(y_true: List[int], y_pred: List[int], groups: List[int]) -> float:
    def tpr_for(val):
        idx = [i for i,yt in enumerate(y_true) if yt==1 and groups[i]==val]
        if not idx:
            return 0.0
        tp = sum(1 for i in idx if y_pred[i]==1)
        return tp/len(idx)
    return abs(tpr_for(1) - tpr_for(0))

def reason_codes(weights, features, names, top_k=3):
    contribs = [(names[i], weights[i]*features[i]) for i in range(len(weights))]
    contribs.sort(key=lambda x: x[1], reverse=True)
    return [name for name,_ in contribs[:top_k]]

def run_pipeline(n=1200, fairness_target=0.05, review_band=0.03, base_threshold=0.5, top_k_reasons=3):
    rows = gen_business(n)
    split = int(0.7*n)
    train, test = rows[:split], rows[split:]
    Xtr, ytr, gtr = to_matrix(train)
    Xte, yte, gte = to_matrix(test)

    clf = LogisticRegressionScratch()
    clf.fit(Xtr, ytr)

    thr_major = base_threshold
    thr_minor = base_threshold

    def predictions(thr0, thr1, probs):
        preds = []
        for i,p in enumerate(probs):
            thr = thr1 if gte[i]==1 else thr0
            preds.append(1 if p>=thr else 0)
        return preds

    probs = clf.predict_proba(Xte)
    preds = predictions(thr_major, thr_minor, probs)
    gap = tpr_gap(yte, preds, gte)

    step = 0.01; iters = 0
    while gap > fairness_target and iters < 200:
        # adjust minority threshold to equalize opportunity
        def tpr_for_group(val):
            idx = [i for i,yt in enumerate(yte) if yt==1 and gte[i]==val]
            if not idx: return 0.0
            tp = sum(1 for i in idx if preds[i]==1)
            return tp/len(idx)
        tpr_m = tpr_for_group(1); tpr_M = tpr_for_group(0)
        if tpr_m < tpr_M: thr_minor = max(0.05, thr_minor - step)
        else: thr_minor = min(0.95, thr_minor + step)
        preds = predictions(thr_major, thr_minor, probs)
        gap = tpr_gap(yte, preds, gte)
        iters += 1

    outputs = []
    audit = []
    for i, row in enumerate(test):
        xi, _, _ = to_matrix([row])
        p = probs[i]
        thr = thr_minor if gte[i]==1 else thr_major
        decision = "DECLINE"
        route = "AUTO"
        if p < thr - review_band: decision = "APPROVE"
        elif p <= thr + review_band: decision = "REVIEW"; route = "HUMAN_REVIEW"
        rc = reason_codes(clf.weights, xi[0], FEATURES, top_k=top_k_reasons)
        outputs.append({
            "id": split + i,
            "risk_score": round(p, 4),
            "decision": decision,
            "route": route,
            "group": int(row[PROTECTED_KEY]),
            "reasons": rc
        })
        audit.append({
            "id": split + i,
            "protected_group": int(row[PROTECTED_KEY]),
            "threshold_used": round(thr,3),
            "loan_type": "Secured",
            "collateral_ltv": row["collateral_ltv"],
            "dscr": row["dscr"],
            "decision": decision,
            "risk_score": round(p,4)
        })

    preds_final = [1 if o["decision"]=="DECLINE" else 0 for o in outputs]
    gap_final = tpr_gap(yte, preds_final, gte)

    with open("decisions.csv","w",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(outputs[0].keys()))
        writer.writeheader(); writer.writerows(outputs)
    with open("audit_log.jsonl","w") as f:
        for rec in audit:
            f.write(json.dumps(rec)+"\n")

    summary = {
        "samples_test": len(test),
        "fairness_gap_final_EOD": round(gap_final,4),
        "minority_threshold": round(thr_minor,3),
        "majority_threshold": round(thr_major,3),
        "review_band": review_band,
        "outputs_csv": "decisions.csv",
        "audit_log": "audit_log.jsonl"
    }
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    print("Running pipeline...")
    out = run_pipeline()
    print("Done.")
