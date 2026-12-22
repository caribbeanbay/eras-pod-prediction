"""두 가설군의 고정 크기 Holm 보정과 공유용 표·그림. 환자별 배열을 받지 않는다."""
import csv
from stats import AP, COHORTS, CONTRASTS, MODELS, PANELS, check, holm, interventions

MISSING = "별도 보관본 미확인"
MODEL_LABELS = {"A":"Nursing Transformer", "C":"Nursing + physician Transformer",
                "G":"Stage 3 fusion GRU", "G+A":"Original late logistic", "G+C":"New late logistic"}


def write_csv(path,rows,columns):
    with path.open("w",newline="",encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def tables(directory,perf,xai):
    perf_keys = {(c,g,p,m,a) for c in COHORTS for g,p in PANELS for m,a in CONTRASTS}
    hypotheses = [r for r in perf if r["reference"] and r["metric"] == AP]
    check({tuple(r[k] for k in ("cohort","group","pod","model","reference")) for r in hypotheses}
          == perf_keys,"PERFORMANCE_FAMILY_CHANGED")
    holm(hypotheses,12)
    expected = {(c,g,p,m,s) for c in COHORTS for g,p in PANELS for m in MODELS for s in interventions(m,p)}
    check({tuple(r[k] for k in ("cohort","group","pod","model","source")) for r in xai} == expected,
          "XAI_FAMILY_CHANGED")
    holm(xai,len(expected))
    for r in hypotheses:
        r["analysis"] = "exploratory_after_AC_review"
    perf_cols = ["cohort","group","pod","model","reference","metric","estimate","low","high","valid","p","p_holm","status","analysis"]
    xai_cols = ["cohort","group","pod","model","source","coverage","mean_change","mean_abs_change",
                "estimate","low","high","valid","p","p_holm","status"]
    write_csv(directory/"performance.csv",perf,perf_cols)
    placeholders = [dict(model=m,source=s,status=MISSING) for m,s in (
        ("Stage 1 logistic","preoperative coefficients, direction, reference and scale"),
        ("Independent Stage 2 GRU","independent fixed-epoch model"))]
    rename = {"estimate":"delta_ap","low":"delta_ap_ci95_low","high":"delta_ap_ci95_high",
              "valid":"valid_bootstrap","p":"delta_ap_p","p_holm":"delta_ap_p_holm"}
    write_csv(directory/"xai.csv",[{rename.get(k,k):v for k,v in row.items()} for row in [*xai,*placeholders]],
              [rename.get(k,k) for k in xai_cols])
    return hypotheses


def figures(directory,contrasts,xai):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    colors = {"validation":"#245585","test":"#b74f28"}
    def mark(ax,row,y):
        color = colors[row["cohort"]]
        point = row.get("estimate")
        if point is None:
            ax.text(.99,y,"S",transform=ax.get_yaxis_transform(),ha="right",va="center",fontsize=6,color=color)
            return
        ax.plot(point,y,"o",ms=3,color=color)
        if row["low"] is not None:
            ax.hlines(y,row["low"],row["high"],color=color,lw=1.2)
    legend = [Line2D([0],[0],marker="o",color=color,label=c.title(),markersize=4) for c,color in colors.items()]
    fig,ax = plt.subplots(figsize=(8,4),layout="constrained")
    labels = []
    for m,a in CONTRASTS:
        for g,p in PANELS:
            i = len(labels)
            labels.append(f"{m} minus {a}    {g.replace('_','/')} POD{p}")
            for row in contrasts:
                if (row["model"],row["reference"],row["group"],row["pod"]) == (m,a,g,p):
                    mark(ax,row,i+(-.14 if row["cohort"]=="validation" else .14))
    ax.axvline(0,color=".65",lw=.8)
    ax.set_yticks(range(len(labels)),labels)
    ax.invert_yaxis()
    ax.set_xlabel("Difference in failure AP (individual 95% percentile CI)")
    ax.legend(handles=legend)
    fig.savefig(directory/"delta_ap.pdf")
    plt.close(fig)

    names = list(dict.fromkeys((m,s) for m in MODELS for s in interventions(m,4)))
    fig,axes = plt.subplots(1,3,figsize=(13,12),sharey=True,layout="constrained")
    for ax,(g,p) in zip(axes,PANELS):
        ax.set_title(f"{g.replace('_','/')} POD{p}")
        ax.axvline(0,color=".65",lw=.8)
        for row in xai:
            if (row["group"],row["pod"]) == (g,p):
                y = names.index((row["model"],row["source"]))
                mark(ax,row,y+(-.15 if row["cohort"]=="validation" else .15))
        ax.set_xlabel("Full AP minus masked AP")
    axes[0].set_yticks(range(len(names)),[f"{m}   {s}" for m,s in names],fontsize=7)
    axes[0].invert_yaxis()
    axes[-1].legend(handles=legend,fontsize=8)
    fig.suptitle("Fixed model input dependence (individual 95% CI)\nS: suppressed; blank: outside prespecified POD; dot alone: CI unavailable")
    fig.savefig(directory/"input_contributions.pdf")
    plt.close(fig)
