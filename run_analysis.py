"""Reproducible, educational sensitivity benchmark on GEO GSE145197.
Predict *collection-time classes*, not measured intracellular circadian phases.
"""
from pathlib import Path
import argparse, csv, gzip, hashlib, re, tarfile, urllib.request, json
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE145nnn/GSE145197/suppl/GSE145197_RAW.tar"
TIMES = np.array([0,6,12,18])
CORE = ["arntl","clock","npas2","per1","per2","per3","cry1","cry2","nr1d1","nr1d2","dbp","tef","hlf","rora","rorc","bhlhe40","bhlhe41","nfil3","csnk1d","csnk1e"]
DEPTHS = [1., .50, .25, .10]
SEED = 827
N_REPEATS = 5
N_EXTRA = 30

def fetch(data_dir):
    data_dir.mkdir(parents=True, exist_ok=True)
    raw = data_dir / "GSE145197_RAW.tar"
    if not raw.exists():
        print(f"Downloading {URL}", flush=True)
        urllib.request.urlretrieve(URL, raw)
    # Only extract expected flat, regular public-data files.
    with tarfile.open(raw) as t:
        for member in t.getmembers():
            if member.isfile() and re.fullmatch(r"GSM\d+_UMI_tab_ZT\d{2}[ABC]\.txt\.gz", member.name):
                dest = data_dir / member.name
                if not dest.exists():
                    with t.extractfile(member) as f, dest.open("wb") as w:
                        w.write(f.read())
    files = sorted(data_dir.glob("GSM*_UMI_tab_ZT*.txt.gz"))
    assert len(files)==10, f"Expected ten files; found {len(files)}"
    return raw, files

def read_rows(path):
    with gzip.open(path, "rt") as z:
        header = z.readline().rstrip("\n").split("\t")
        assert header[0] == "gene_names"
        cells = header[1:]
        yield cells, None
        for line in z:
            name, rest = line.split("\t", 1)
            x = np.fromstring(rest, sep="\t", dtype=np.int64)
            if len(x)!=len(cells) or (x<0).any():
                raise ValueError(f"Invalid count row: {path.name} {name}")
            yield name.lower(), x

def first_pass(path):
    it = read_rows(path)
    cells,_ = next(it)
    total = np.zeros(len(cells), dtype=np.int64)
    agg, detected, counts = {}, {}, Counter()
    for gene,x in it:
        n=int(x.sum()); d=int(np.count_nonzero(x))
        agg[gene]=agg.get(gene,0)+n; detected[gene]=detected.get(gene,0)+d
        counts[gene]+=1; total += x
    # zero-library cells are not informative at full depth, and are excluded once only
    valid = total>0
    zt = re.search(r"ZT(\d{2})([ABC])",path.name)
    sample=zt.group(0)
    print(f"{sample}: {len(cells)} cells, {int(valid.sum())} retained, median UMI {np.median(total[valid]):.0f}",flush=True)
    return dict(sample=sample, acronym=path.name.split("_")[0], time=int(zt.group(1)), path=path,
                total=total[valid], valid=valid, n_raw=len(cells), n_genes=len(agg), n_cells=int(valid.sum()),
                agg=agg, detect=detected, duplicate={g for g,v in counts.items() if v>1})

def select_extended(samples, train_idx):
    """Select extra genes ONLY from training libraries, using per-library pseudobulk."""
    train=[samples[i] for i in train_idx]
    genes=sorted(set.intersection(*(set(s["agg"]) for s in train)))
    dup=set.union(*(s["duplicate"] for s in train))
    eligible=[g for g in genes if g not in dup and g not in CORE and
              not g.startswith(("mt-","rpl","rps")) and
              sum(s["detect"][g] for s in train)/sum(s["n_cells"] for s in train)>=.10]
    # Log1p counts per million, with each library an observation, not each cell.
    a=np.array([[s["agg"][g] for g in eligible] for s in train],dtype=float)
    a=np.log1p(a/np.array([s["total"].sum() for s in train])[:,None]*1e6)
    y=np.array([s["time"] for s in train]); global_mean=a.mean(0)
    between=np.zeros(a.shape[1]); within=np.zeros(a.shape[1])
    for t in TIMES:
        vals=a[y==t]
        between += len(vals)*(vals.mean(0)-global_mean)**2
        within += ((vals-vals.mean(0))**2).sum(0)
    f=(between/(len(TIMES)-1))/(within/(len(train)-len(TIMES))+1e-8)
    ordered=sorted(zip(eligible,f), key=lambda x:(-x[1],x[0]))
    return CORE + [g for g,_ in ordered[:N_EXTRA]]

def collect_features(sample, features):
    ind={g:i for i,g in enumerate(features)}
    mat=np.zeros((sample["n_cells"],len(features)),dtype=np.int64)
    it=read_rows(sample["path"]); next(it)
    for g,x in it:
        if g in ind: mat[:,ind[g]]+=x[sample["valid"]]
    return mat

def lognorm(x, total):
    return np.log1p(x/np.maximum(total,1)[:,None]*10000.)

def circular_error(a,b):
    return np.abs(((np.asarray(a)-np.asarray(b)+12)%24)-12)

def thin(x,total,p,rng):
    remainder=total-x.sum(axis=1)
    assert np.min(remainder)>=0
    new_x=rng.binomial(x,p)
    new_total=new_x.sum(axis=1)+rng.binomial(remainder,p)
    return new_x,new_total

def score(proba, target):
    assert np.allclose(proba.sum(axis=1),1)
    pred=TIMES[np.argmax(proba,axis=1)]
    onehot=np.zeros_like(proba);onehot[:,np.where(TIMES==target)[0][0]]=1
    entropy=-(proba*np.log(np.clip(proba,1e-15,1))).sum(axis=1)/np.log(4)
    return dict(accuracy=float((pred==target).mean()),
                circular_mae_hours=float(circular_error(pred,target).mean()),
                brier=float(np.square(proba-onehot).sum(1).mean()),
                entropy=float(entropy.mean()),
                max_probability=float(proba.max(1).mean()),
                predicted_time_dispersion=float(1-abs(np.exp(2j*np.pi*pred/24).mean())))

def run(data_dir,out):
    out.mkdir(parents=True,exist_ok=True)
    raw,files=fetch(data_dir)
    samples=[first_pass(p) for p in files]
    assert set(s["time"] for s in samples)==set(TIMES)
    assert all(g in s["agg"] for s in samples for g in CORE)
    folds=[]
    for test in range(len(samples)):
        train=[i for i in range(len(samples)) if i!=test]
        assert set(samples[i]["time"] for i in train)==set(TIMES)
        extended=select_extended(samples,train)
        folds.append((test,train,extended))
    union=sorted(set(g for _,_,ext in folds for g in ext))
    mats=[collect_features(s,union) for s in samples]
    print(f"Extracted {len(union)} unique selected genes across folds.",flush=True)
    stat=[]; panels=[]
    for test,train,extended in folds:
        test_s=samples[test]
        print(f"Held-out {test_s['sample']}: training on {len(train)} independent sample libraries",flush=True)
        train_mat=np.vstack([mats[i] for i in train])
        train_total=np.concatenate([samples[i]["total"] for i in train])
        labels=np.concatenate([np.repeat(samples[i]["time"],samples[i]["n_cells"]) for i in train])
        # Each collection-time class receives equal total weight; within time, each
        # library is equally weighted regardless of recovered cell count.
        counts=Counter(samples[i]["time"] for i in train)
        weights=np.concatenate([np.repeat(1/(counts[samples[i]["time"]]*samples[i]["n_cells"]),samples[i]["n_cells"]) for i in train])
        weights=weights/weights.mean()
        models={}
        for panel,genes in [("Core clock (20)",CORE),("Core + training-selected (50)",extended)]:
            k=[union.index(g) for g in genes]
            X=lognorm(train_mat[:,k],train_total)
            scaler=StandardScaler().fit(X,sample_weight=weights)
            model=LogisticRegression(max_iter=1000,C=1,random_state=SEED).fit(scaler.transform(X),labels,sample_weight=weights)
            assert np.array_equal(model.classes_,TIMES)
            models[panel]=(k,scaler,model)
            panels.append(dict(held_out_sample=test_s["sample"],panel=panel,genes=";".join(genes),
                               training_samples=";".join(samples[i]["sample"] for i in train)))
        for d in DEPTHS:
            for rep in range(1 if d==1 else N_REPEATS):
                if d==1: x,total=mats[test],test_s["total"]
                else: x,total=thin(mats[test],test_s["total"],d,np.random.default_rng(np.random.SeedSequence([SEED,test,int(d*100),rep])))
                for panel,(k,scaler,model) in models.items():
                    p=model.predict_proba(scaler.transform(lognorm(x[:,k],total)))
                    row=score(p,test_s["time"])
                    stat.append(dict(sample=test_s["sample"],collection_ZT=test_s["time"],panel=panel,
                                     depth=d,repeat=rep,n_cells=test_s["n_cells"],median_umi=float(np.median(total)),
                                     zero_umi=int((total==0).sum()),**row))
    f=pd.DataFrame(stat)
    metrics=["accuracy","circular_mae_hours","brier","entropy","max_probability","predicted_time_dispersion","median_umi","zero_umi"]
    per=f.groupby(["sample","collection_ZT","panel","depth"],as_index=False)[metrics].mean()
    summary=per.groupby(["panel","depth"],as_index=False)[metrics].mean()
    f.to_csv(out/"fold_repeats.csv",index=False,float_format="%.8g")
    per.to_csv(out/"per_sample.csv",index=False,float_format="%.8g")
    summary.to_csv(out/"summary.csv",index=False,float_format="%.8g")
    pd.DataFrame(panels).to_csv(out/"fold_genes.csv",index=False)
    pd.DataFrame([dict(sample=s["sample"],geo_sample=s["acronym"],collection_ZT=s["time"],raw_cells=s["n_raw"],retained_cells=s["n_cells"],unique_gene_symbols=s["n_genes"],median_umi=float(np.median(s["total"])),sha256=hashlib.sha256(s["path"].read_bytes()).hexdigest()) for s in samples]).to_csv(out/"sample_manifest.csv",index=False)
    (out/"run_metadata.json").write_text(json.dumps(dict(accession="GSE145197",raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),number_of_libraries=len(samples),cells=sum(s["n_cells"] for s in samples),random_seed=SEED,depth_fractions=DEPTHS,repeats=N_REPEATS,core_genes=CORE,additional_genes=N_EXTRA,target="Library collection Zeitgeber time (ZT), not true intracellular phase"),indent=2)+"\n")
    make_plot(per,summary,out)
    print(summary.to_string(index=False),flush=True)

def make_plot(per,summary,out):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":"#243746","text.color":"#243746","axes.edgecolor":"#8ca2af"})
    fig,axes=plt.subplots(2,2,figsize=(10.5,7.2),layout="constrained")
    colors=["#1d6e80","#b56834"]
    for ax,(metric,label) in zip(axes.flat,[("accuracy","Accuracy (fraction)"),("circular_mae_hours","Circular MAE (hours)"),("entropy","Predictive entropy (0–1)"),("brier","Multiclass Brier score")]):
        for (panel,color) in zip(["Core clock (20)","Core + training-selected (50)"],colors):
            x=summary[summary.panel==panel].sort_values("depth")
            ax.plot(x.depth*100,x[metric],marker="o",linewidth=2,label=panel,color=color)
            # light points represent library-level replicate averages; not cell-level CIs.
            for d, g in per[per.panel==panel].groupby("depth"):
                ax.scatter(np.full(len(g),d*100),g[metric],color=color,s=15,alpha=.16)
        ax.set_xticks([10,25,50,100]); ax.set_xlabel("Retained UMI fraction (%)"); ax.set_ylabel(label)
        ax.grid(axis="y",color="#e7edf0",linewidth=.7)
        if metric in ("accuracy","entropy"):ax.set_ylim(-.03,1.03)
        if metric=="accuracy":ax.axhline(.25,linestyle="--",color="#8ca2af",linewidth=1,label="Four-class chance")
    axes[0,0].legend(loc="best",fontsize=8,frameon=False)
    fig.suptitle("Robustness of single-cell collection-time prediction to UMI thinning\nGSE145197 • leave-one-library-out • dots: individual libraries",fontsize=14,fontweight="bold")
    fig.savefig(out/"depth_benchmark.png",dpi=180,bbox_inches="tight")
    fig.savefig(out/"depth_benchmark.svg",bbox_inches="tight")
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data-dir",type=Path,default=Path("data"))
    p.add_argument("--out",type=Path,default=Path("results"))
    args=p.parse_args()
    run(args.data_dir,args.out)
